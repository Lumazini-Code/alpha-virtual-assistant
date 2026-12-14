#!/usr/bin/env python3
"""Gera Manager/assets/providers.json a partir do snapshot do models.dev.

O catálogo é embutido no binário do tray (include_str!), então regenerar
exige rebuild do ava-tray. Sem teto por provedor: entram todos os modelos
de texto (modalidade de saída "text"), ordenados por release_date desc.
O provedor `opencode` (OpenCode Zen) fica fora, como sempre foi.

Uso:
    python3 scripts/build_provider_catalog.py [--input api.json] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

MODELS_DEV_URL = "https://models.dev/api.json"
EXCLUDED_PROVIDERS = {"opencode"}
DEFAULT_POPULAR = [
    "anthropic", "openai", "google", "openrouter", "github-copilot",
    "vercel", "xai", "deepseek", "groq", "mistral", "zai", "cerebras",
    "togetherai", "deepinfra", "minimax", "alibaba", "cohere", "nvidia",
    "cloudflare-workers-ai", "lmstudio",
]


def _is_text_model(model: dict) -> bool:
    modalities = model.get("modalities") or {}
    output = modalities.get("output")
    if output is None:
        return True
    return "text" in output


def build(api: dict, popular: list[str]) -> dict:
    providers: dict[str, dict] = {}
    for pid, prov in api.items():
        if pid in EXCLUDED_PROVIDERS:
            continue
        models = []
        for mid, m in (prov.get("models") or {}).items():
            if not _is_text_model(m):
                continue
            models.append({
                "id": m.get("id") or mid,
                "name": m.get("name") or mid,
                "release": str(m.get("release_date") or "")[:10],
            })
        if not models:
            continue
        models.sort(key=lambda x: x["id"])
        models.sort(key=lambda x: x["release"], reverse=True)
        providers[pid] = {
            "id": prov.get("id") or pid,
            "name": prov.get("name") or pid,
            "doc": prov.get("doc") or "",
            "env": prov.get("env") or [],
            "base_url": prov.get("api") or "",
            "models": models,
        }
    popular_present = [p for p in popular if p in providers]
    return {"popular": popular_present, "providers": providers}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="",
                    help="snapshot local do api.json (default: baixar)")
    ap.add_argument("--out", default="Manager/assets/providers.json")
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    popular = list(DEFAULT_POPULAR)
    if out_path.is_file():
        try:
            old = json.loads(out_path.read_text("utf-8"))
            if old.get("popular"):
                popular = list(old["popular"])
        except (TypeError, ValueError):
            pass

    if args.input:
        api = json.loads(Path(args.input).read_text("utf-8"))
    else:
        with urllib.request.urlopen(MODELS_DEV_URL, timeout=120) as resp:
            api = json.loads(resp.read().decode("utf-8"))

    catalog = build(api, popular)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(text + "\n", encoding="utf-8")

    total = sum(len(p["models"]) for p in catalog["providers"].values())
    print(f"Provedores: {len(catalog['providers'])} · modelos: {total} · "
          f"{out_path} ({out_path.stat().st_size} bytes)")
    top = sorted(catalog["providers"].items(),
                 key=lambda kv: -len(kv[1]["models"]))[:5]
    for pid, prov in top:
        print(f"  {pid}: {len(prov['models'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
