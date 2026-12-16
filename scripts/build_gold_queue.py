#!/usr/bin/env python3
"""Fila de revisao gold priorizada por discordancia entre execucoes.

Segmentos onde as execucoes do professor divergem (voto ambiguo ou
concordancia < 1) sao exatamente os casos fronteira mais informativos
para rotulo humano. Saida: JSONL com texto, rotulo atual e razao da
prioridade. Rode depois:

    python scripts/triage_gold_review.py review   (revisao interativa)
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "Modules"))
sys.path.insert(0, str(_ROOT / "Modules" / "memory"))

from memory_triage_seq import build_episodes, find_memory_dbs, find_session_db  # noqa: E402


def priority(seg: dict) -> tuple[int, str]:
    if seg.get("vote_ambiguous"):
        return 3, "vote_tie"
    if int(seg.get("n_votes") or 0) >= 2 and float(seg.get("vote_agreement") or 1.0) < 1.0:
        return 2, "vote_discordant"
    if seg.get("label_source") == "gate":
        return 1, "gate_only"
    return 0, ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--memory-db-dir", default="")
    ap.add_argument("--out", default="Modules/memory/models/gold_review_queue.jsonl")
    ap.add_argument("--include-gate", action="store_true",
                    help="inclui segmentos so com rotulo do gate (prioridade 1)")
    args = ap.parse_args(argv)

    dbs = find_memory_dbs(args.memory_db_dir)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2
    episodes = build_episodes(dbs, find_session_db())

    items: list[dict] = []
    reasons: collections.Counter = collections.Counter()
    for ep in episodes:
        for seg in ep["segments"]:
            if seg.get("label_source") == "gold":
                continue
            prio, reason = priority(seg)
            if prio == 0 or (reason == "gate_only" and not args.include_gate):
                continue
            reasons[reason] += 1
            # Candidatos do turno: sem eles o revisor julga o segmento no
            # vacuo e a fronteira MERGE/NOOP que ele aprende nao e a que o
            # modelo enfrenta (mediana 7-10 candidatos em producao).
            cands = [{"id": c.get("ref_id"), "text": c.get("text") or "",
                      "score": c.get("score"), "rank": c.get("rank")}
                     for c in (ep.get("candidates") or [])]
            items.append({
                "priority": prio,
                "reason": reason,
                "db": ep["db"],
                "turn_id": ep["turn_id"],
                "session_id": ep["session_id"],
                "segment_index": seg["index"],
                "segment_hash": seg["hash"],
                "segment_text": seg["text"],
                "role": seg["role"],
                "current_action": seg.get("action") or "",
                "current_label_raw": seg.get("label_raw") or "",
                "label_source": seg.get("label_source") or "",
                "vote_agreement": seg.get("vote_agreement"),
                "vote_ambiguous": seg.get("vote_ambiguous"),
                "n_votes": seg.get("n_votes"),
                "n_pointer_targets": len(seg.get("pointer_targets") or []),
                "candidates": cands,
                "n_candidates": len(cands),
            })
    items.sort(key=lambda x: (-x["priority"], x["vote_agreement"] if x["vote_agreement"] is not None else 1.0,
                              x["turn_id"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Itens na fila: {len(items)}")
    for reason, n in reasons.most_common():
        print(f"  {reason}: {n}")
    print(f"Saida: {out}")
    print("Revise com: python scripts/triage_gold_review.py review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
