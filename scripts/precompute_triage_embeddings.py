#!/usr/bin/env python3
"""Precompute token-a-token do encoder real, com cache content-addressed.

Roda o LFM2.5-Encoder-350M (congelado) uma unica vez sobre todos os textos
unicos dos episodios exportados (segmentos + candidatos) e grava
float16 [L, 1024] por texto em Modules/memory/models/encoder_cache/.
Textos ja cacheados sao pulados (zero reprocessamento); o manifest
registra encoder, revisao, dimensao e contagens.

Uso:
    .venv-triage/bin/python scripts/precompute_triage_embeddings.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "Modules"))
sys.path.insert(0, str(_ROOT / "Modules" / "memory"))

from memory_triage_cache import (  # noqa: E402
    load_cached, read_manifest, store_cached, write_manifest,
)
from memory_triage_seq import build_episodes, find_memory_dbs, find_session_db  # noqa: E402

DEFAULT_ENCODER = "LiquidAI/LFM2.5-Encoder-350M"
DEFAULT_CACHE_DIR = "Modules/memory/models/encoder_cache"


def collect_texts(episodes: list[dict]) -> list[str]:
    seen: set[str] = set()
    texts: list[str] = []
    for ep in episodes:
        for item in list(ep.get("segments") or []) + list(ep.get("candidates") or []):
            text = item.get("text") or ""
            if text.strip() and text not in seen:
                seen.add(text)
                texts.append(text)
    return texts


def load_episodes(data_path: str) -> list[dict]:
    if data_path and Path(data_path).is_file():
        return [json.loads(line) for line in
                Path(data_path).read_text("utf-8").splitlines() if line.strip()]
    dbs = find_memory_dbs()
    if not dbs:
        raise SystemExit("Nenhum ava_memory.db encontrado.")
    return build_episodes(dbs, find_session_db())


def encoder_version_for(repo: str) -> tuple[str, str]:
    """(<repo>@<rev12>, caminho do snapshot). Cai para o nome do repo."""
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, local_files_only=False)
        rev = Path(path).name
        if len(rev) >= 12:
            return f"{repo}@{rev[:12]}", path
    except Exception as e:  # noqa: BLE001
        print(f"aviso: sem revisao do Hub ({type(e).__name__}: {e}); "
              f"usando o nome do repo como versao")
    return repo, ""


def load_encoder_body(repo: str, snapshot_path: str):
    """Corpo do encoder com os pesos DO checkpoint, verificado.

    O checkpoint foi salvo pelo wrapper ForMaskedLM (chaves `lfm2.*`);
    AutoModel direto ignora o prefixo e inicializa tudo aleatorio em
    silencio. Carregamos pelo wrapper, pegamos o corpo `.lfm2` e conferimos
    o embedding contra o safetensors -- divergiu, aborta.
    """
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForMaskedLM

    wrapped = AutoModelForMaskedLM.from_pretrained(repo, trust_remote_code=True)
    body = getattr(wrapped, "lfm2", wrapped)
    body.eval()
    weights_file = Path(snapshot_path) / "model.safetensors" if snapshot_path else None
    if weights_file and weights_file.is_file():
        ref = load_file(str(weights_file))
        key = next((k for k in ref if k.endswith("embed_tokens.weight")), None)
        mine = dict(body.named_parameters()).get("embed_tokens.weight")
        if key and mine is not None and not torch.equal(ref[key], mine):
            raise SystemExit("FALHA: pesos do encoder nao batem com o checkpoint "
                             "(embedding divergente); abortando precompute.")
    return body


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Modules/memory/models/triage_episodes.jsonl")
    ap.add_argument("--encoder", default=os.getenv("AVA_TRIAGE_ENCODER", DEFAULT_ENCODER))
    ap.add_argument("--cache-dir", default=os.getenv("AVA_TRIAGE_CACHE_DIR", DEFAULT_CACHE_DIR))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="so para smoke")
    ap.add_argument("--force", action="store_true", help="recomputa mesmo com cache")
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoTokenizer

    t0 = time.time()
    episodes = load_episodes(args.data)
    texts = collect_texts(episodes)
    if args.limit:
        texts = texts[:args.limit]
    print(f"Textos unicos: {len(texts)}")

    version, snapshot_path = encoder_version_for(args.encoder)
    print(f"Encoder: {version}")

    missing = [t for t in texts
               if args.force or load_cached(args.cache_dir, t, version) is None]
    skipped = len(texts) - len(missing)
    print(f"Cache: {skipped} reaproveitados, {len(missing)} para computar")

    dim = None
    total_tokens = 0
    if missing:
        torch.set_num_threads(max(1, min(12, os.cpu_count() or 4)))
        tok = AutoTokenizer.from_pretrained(args.encoder, trust_remote_code=True)
        model = load_encoder_body(args.encoder, snapshot_path)

        # Agrupa por comprimento para minimizar padding entre lotes.
        ordered = sorted(missing, key=len, reverse=True)
        done = 0
        with torch.no_grad():
            for i in range(0, len(ordered), args.batch):
                chunk = ordered[i:i + args.batch]
                enc = tok(chunk, return_tensors="pt", padding=True,
                          truncation=True, max_length=8192)
                hidden = model(**enc).last_hidden_state  # (B, L, D)
                dim = int(hidden.shape[-1])
                lengths = enc["attention_mask"].sum(dim=1).tolist()
                for text, vec, n in zip(chunk, hidden, lengths):
                    arr = vec[:int(n)].float().cpu().numpy()
                    store_cached(args.cache_dir, text, version, arr)
                    total_tokens += int(n)
                done += len(chunk)
                if done % (args.batch * 10) == 0 or i + args.batch >= len(ordered):
                    elapsed = time.time() - t0
                    print(f"  {done}/{len(missing)} textos "
                          f"({elapsed:.0f}s, ~{done / max(elapsed, 1e-9):.2f}/s)",
                          flush=True)
        del model

    if dim is None:
        manifest = read_manifest(args.cache_dir)
        dim = int(manifest.get("dim") or 0)
    cache_dir = Path(args.cache_dir)
    n_files = len(list(cache_dir.glob("*.npy"))) if cache_dir.is_dir() else 0
    total_bytes = sum(p.stat().st_size for p in cache_dir.glob("*.npy")) if cache_dir.is_dir() else 0
    summary = {
        "encoder": args.encoder,
        "encoder_version": version,
        "dim": dim,
        "dtype": "float16",
        "n_texts_requested": len(texts),
        "n_computed": len(missing),
        "n_skipped_cache": skipped,
        "tokens_computed": total_tokens,
        "n_cache_files": n_files,
        "cache_bytes": total_bytes,
        "elapsed_s": round(time.time() - t0, 1),
    }
    prior = read_manifest(args.cache_dir)
    merged = {**prior, **summary}
    write_manifest(args.cache_dir, merged)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
