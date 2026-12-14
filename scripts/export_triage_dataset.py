#!/usr/bin/env python3
"""Exporta episodios por turno (segmentos + candidatos + rotulos + alvos).

Usa o builder unico `memory_triage_seq` (o mesmo do treino e do serving
futuro). Escreve um JSONL com um episodio por linha e imprime a auditoria
de cobertura. Roda com a biblioteca padrao.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "Modules"))
sys.path.insert(0, str(_ROOT / "Modules" / "memory"))

from memory_triage_seq import (  # noqa: E402
    audit_counts, build_episodes, find_memory_dbs, find_session_db,
    sequence_fingerprint,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--memory-db-dir", default="",
                    help="diretorio ou arquivo dos bancos de memoria")
    ap.add_argument("--session-db", default="",
                    help="caminho do ava_sessions.db")
    ap.add_argument("--out", default="Modules/memory/models/triage_episodes.jsonl",
                    help="arquivo JSONL de destino")
    args = ap.parse_args(argv)

    dbs = find_memory_dbs(args.memory_db_dir)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2
    session_db = find_session_db(args.session_db)
    episodes = build_episodes(dbs, session_db)
    if not episodes:
        print("Nenhum episodio montado.", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")

    audit = audit_counts(episodes)
    audit["sequence_fingerprint"] = sequence_fingerprint()
    audit["output"] = str(out)
    audit["bytes"] = out.stat().st_size
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
