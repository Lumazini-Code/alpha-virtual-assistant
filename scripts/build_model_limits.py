"""Gera Manager/assets/model_limits.json a partir do catálogo models.dev.

O arquivo gerado é estático e versionado: o runtime nunca faz chamada de rede
para resolver a janela de contexto de um modelo.
"""

import json
import urllib.request
from pathlib import Path

URL = "https://models.dev/api.json"
OUTPUT = Path(__file__).resolve().parents[1] / "Manager" / "assets" / "model_limits.json"


def build(data: dict) -> dict[str, dict[str, int]]:
    limits: dict[str, dict[str, int]] = {}
    for provider, info in data.items():
        for model_id, model in (info.get("models") or {}).items():
            raw = model.get("limit") or {}
            context = int(raw.get("context") or 0)
            if context <= 0:
                continue
            entry = {"context": context, "output": int(raw.get("output") or 0)}
            if raw.get("input"):
                entry["input"] = int(raw["input"])
            limits[f"{provider}/{model_id}"] = entry
    return dict(sorted(limits.items()))


def main() -> None:
    request = urllib.request.Request(URL, headers={"User-Agent": "alpha-ai-model-limits/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)
    limits = build(data)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(limits, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"{len(limits)} modelos -> {OUTPUT}")


if __name__ == "__main__":
    main()
