"""Cache content-addressed de embeddings por token do encoder da triagem.

Chave = sha1(encoder_version + '\\0' + texto). Memoria editada tem texto
novo, hash novo, recalculo automatico -- nao ha invalidacao manual nem
migracao de schema. Um arquivo .npy float16 [L, D] por texto.

Fica de fora do builder de sequencias: o builder emite texto; quem tem o
encoder (treino offline hoje, serving futuro) troca texto por vetor aqui.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

CACHE_MANIFEST = "manifest.json"


def encoder_cache_key(text: str, encoder_version: str) -> str:
    payload = f"{encoder_version}\x00{text or ''}"
    return hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()


def cache_path(cache_dir: str | Path, text: str, encoder_version: str) -> Path:
    return Path(cache_dir) / f"{encoder_cache_key(text, encoder_version)}.npy"


def load_cached(cache_dir: str | Path, text: str,
                encoder_version: str) -> Optional[np.ndarray]:
    path = cache_path(cache_dir, text, encoder_version)
    if not path.is_file():
        return None
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    return arr


def store_cached(cache_dir: str | Path, text: str, encoder_version: str,
                 arr: np.ndarray) -> Path:
    path = cache_path(cache_dir, text, encoder_version)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr.astype(np.float16, copy=False))
    os.replace(tmp, path)
    return path


def read_manifest(cache_dir: str | Path) -> dict:
    path = Path(cache_dir) / CACHE_MANIFEST
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text("utf-8"))
    except (TypeError, ValueError):
        return {}


def write_manifest(cache_dir: str | Path, manifest: dict) -> Path:
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CACHE_MANIFEST
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return path


def encode_episode_cached(episode: dict, cache_dir: str | Path,
                          encoder_version: str, max_tokens: int = 128,
                          dim_fallback: int = 1024) -> dict:
    """Episodio -> dict de collate_cached: um array [L, D] por item.

    Texto sem cache vira um token zero (registrado em n_missing) para o
    episodio continuar treinavel; no fluxo normal o precompute cobre tudo.
    """
    try:
        from memory_triage_seq import ACTION_CLASSES
    except ImportError:  # import como pacote (Modules.memory.*)
        from Modules.memory.memory_triage_seq import ACTION_CLASSES  # type: ignore

    action_index = {name: i for i, name in enumerate(ACTION_CLASSES)}
    items = list(episode.get("segments") or []) + list(episode.get("candidates") or [])
    embs: list[np.ndarray] = []
    missing = 0
    dim = dim_fallback
    for item in items:
        arr = load_cached(cache_dir, item.get("text") or "", encoder_version)
        if arr is None:
            missing += 1
            arr = np.zeros((1, dim), dtype=np.float16)
        else:
            dim = int(arr.shape[1])
        embs.append(arr[:max_tokens])
    return {
        "embs": embs,
        "n_missing": missing,
        "n_segments": len(episode.get("segments") or []),
        "n_candidates": len(episode.get("candidates") or []),
        "action_labels": [action_index.get(s.get("action") or "", -1)
                          if s.get("action") in ACTION_CLASSES else -1
                          for s in (episode.get("segments") or [])],
        "action_weights": [float(s.get("weight") or 0.0)
                           for s in (episode.get("segments") or [])],
        "label_sources": [s.get("label_source") or ""
                          for s in (episode.get("segments") or [])],
        "pointer_targets": [list(s.get("pointer_targets") or [])
                            for s in (episode.get("segments") or [])],
        "candidate_scores": [c.get("score")
                             for c in (episode.get("candidates") or [])],
    }


__all__ = [
    "CACHE_MANIFEST", "encoder_cache_key", "cache_path", "load_cached",
    "store_cached", "read_manifest", "write_manifest",
    "encode_episode_cached",
]
