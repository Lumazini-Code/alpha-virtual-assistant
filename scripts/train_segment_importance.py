"""Treina o modelo de importância do segment_memory (Estágio 3).

Uso:
  .conda/bin/python scripts/train_segment_importance.py \
    --db Modules/memory/db/lt.db \
    --out Modules/segment_memory/models/importance_v1.json

O modelo é treinado OFFLINE com GroupKFold por turn_id, calibração isotônica
e limiar escolhido por custo assimétrico (COST_FALSE_NEGATIVE=5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
# memory_db importa memory_config como top-level (o processo da API roda com
# cwd=Modules/memory); sem isso o script falha com ModuleNotFoundError.
sys.path.insert(0, str(REPO_ROOT / "Modules" / "memory"))

from Modules.segment_memory.importance import train_importance_model
from Modules.memory.memory_db import MemoryDB


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="Caminho do SQLite (ex: Modules/memory/db/lt.db)")
    parser.add_argument("--out", required=True, help="Caminho do artefato JSON")
    parser.add_argument("--horizon-days", type=float, default=30.0)
    args = parser.parse_args()

    db = MemoryDB(args.db)
    import time
    now = time.time()

    print(f"Treinando com horizonte {args.horizon_days} dias...")
    artifact = train_importance_model(db, now, horizon_days=args.horizon_days)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(artifact, ensure_ascii=False, indent=2))
    print(f"Artefato salvo em {args.out}")
    print(f"  threshold: {artifact['threshold']:.4f}")
    print(f"  n_train: {artifact['n_train']}")
    print(f"  authority: {artifact['authority']}")

    # Sanity check: carrega e testa
    from Modules.segment_memory.importance import load_importance_model
    model = load_importance_model(args.out)
    print("Modelo carregado OK")
    return 0


if __name__ == "__main__":
    import json
    sys.exit(main())