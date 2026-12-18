"""Converte o corpus de segmentação para o formato de treino LoRA do wtpsplit.

Uso:
  .conda/bin/python scripts/prepare_sat_lora_data.py --out /tmp/opencode/sat-lora-ptbr-data.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch

from Modules.segment_memory.benchmark import load_cases

DEFAULT_FIXTURE = REPO_ROOT / "Modules" / "segment_memory" / "fixtures" / "segmentation_ptbr.json"


def sentences_from_case(case: object) -> list[str]:
    text = case.text
    parts: list[str] = []
    start = 0
    for end in case.boundaries:
        parts.append(text[start:end].strip())
        start = end
    parts.append(text[start:].strip())
    return [p for p in parts if p and "\n" not in p]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cases = load_cases(args.fixture)
    train: list[str] = []
    evaluation: list[str] = []
    for case in cases:
        ordinal = int(case.id[1:])
        is_train = (case.style == "punctuated" and ordinal <= 24) or (
            case.style == "unpunctuated" and ordinal <= 16
        )
        (train if is_train else evaluation).extend(sentences_from_case(case))

    payload = {
        "pt": {
            "sentence": {
                "segment_memory_ptbr": {
                    "meta": {"train_data": train},
                    "data": evaluation,
                }
            }
        }
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(f"treino: {len(train)} frases; avaliação: {len(evaluation)} frases; destino: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
