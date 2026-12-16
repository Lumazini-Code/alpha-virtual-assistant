#!/usr/bin/env python3
"""Backfill de cross_encoder_score nas linhas de memory_triage_sample.

Por que existe: a coluna cross_encoder_score esta no schema desde a Fase 1 e o
builder de features da Fase 2 a consome, mas NADA nunca a preencheu -- o gate
de dedup so grava gate_score nos 30 casos de possible_update. Resultado medido:
0 de 3395 linhas preenchidas, o que mata uma das features mais informativas da
cabeca B (o cross-encoder e o unico sinal que olha o par inteiro, nao vetores
independentes).

O backfill e possivel sem reprocessar nada porque os dois textos necessarios ja
estao gravados: segment_text e candidate_text_snapshot (99.8% preenchidos).
Nao ha chamada de LLM, nao ha re-embedding -- so /v1/score no onnxManager.

Uso:
    python scripts/triage_backfill_ce.py --dry-run
    python scripts/triage_backfill_ce.py --limit 200
    python scripts/triage_backfill_ce.py --all

Idempotente: so toca linhas com cross_encoder_score NULL. Rodar duas vezes nao
muda nada na segunda.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from typing import Optional

DEFAULT_ONNX_URL = os.environ.get("AVA_ONNX_URL", "http://127.0.0.1:2002")
BATCH = 32


def _find_dbs(explicit: Optional[str]) -> list[str]:
    if explicit:
        return [explicit]
    roots = [
        os.environ.get("AVA_MEMORY_DB_DIR", ""),
        os.path.join(os.environ.get("AVA_INSTALL_DIR",
                                    os.path.expanduser("~/.local/opt/alpha-ai")),
                     "Modules", "memory", "db"),
        "/app/Modules/memory/db",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "Modules", "memory", "db"),
    ]
    found: list[str] = []
    for root in roots:
        if root and os.path.isdir(root):
            found.extend(glob.glob(os.path.join(root, "**", "ava_memory.db"),
                                   recursive=True))
    seen: set[str] = set()
    out = []
    for p in found:
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            out.append(p)
    return sorted(out)


def _post_json(url: str, payload: dict, token: str = "",
               timeout: float = 120.0) -> dict:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _score_pairs(base_url: str, pairs: list[tuple[str, str]],
                 token: str) -> list[float]:
    """Um round-trip por segmento: /v1/score aceita 1 query e N passages."""
    out: list[float] = []
    by_query: dict[str, list[tuple[int, str]]] = {}
    for i, (q, p) in enumerate(pairs):
        by_query.setdefault(q, []).append((i, p))
    for query, items in by_query.items():
        passages = [p for _, p in items]
        data = _post_json(f"{base_url}/v1/score",
                          {"query": query, "passages": passages,
                           "priority": 0}, token)
        scores = data.get("scores") or []
        if len(scores) != len(passages):
            raise RuntimeError(
                f"/v1/score devolveu {len(scores)} scores para "
                f"{len(passages)} passages"
            )
        out.extend(scores)
    return out


def backfill_db(db_path: str, base_url: str, token: str, limit: int,
                dry_run: bool) -> dict:
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    stats = {"db": db_path, "candidates": 0, "updated": 0, "failed": 0,
             "skipped_no_text": 0}
    try:
        sql = (
            "select sample_id, segment_text, candidate_text_snapshot "
            "from memory_triage_sample "
            "where cross_encoder_score is null "
            "and segment_text is not null and segment_text != '' "
            "and candidate_text_snapshot is not null "
            "and candidate_text_snapshot != ''"
        )
        params: tuple = ()
        if limit > 0:
            sql += " limit ?"
            params = (limit,)
        rows = conn.execute(sql, params).fetchall()
        stats["candidates"] = len(rows)
        if not rows:
            return stats

        for start in range(0, len(rows), BATCH):
            chunk = rows[start:start + BATCH]
            pairs = [(r["segment_text"], r["candidate_text_snapshot"])
                     for r in chunk]
            try:
                scores = _score_pairs(base_url, pairs, token)
            except (urllib.error.URLError, RuntimeError, OSError) as e:
                stats["failed"] += len(chunk)
                print(f"  ! lote {start//BATCH} falhou: {type(e).__name__}: {e}",
                      file=sys.stderr)
                continue
            if dry_run:
                stats["updated"] += len(chunk)
                continue
            conn.executemany(
                "update memory_triage_sample set cross_encoder_score = ? "
                "where sample_id = ?",
                [(float(s), int(r["sample_id"]))
                 for r, s in zip(chunk, scores)],
            )
            conn.commit()
            stats["updated"] += len(chunk)
            print(f"  {stats['updated']}/{len(rows)}", end="\r", flush=True)
        print()
        return stats
    finally:
        conn.close()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="um ava_memory.db especifico")
    ap.add_argument("--onnx-url", default=DEFAULT_ONNX_URL)
    ap.add_argument("--token", default=os.environ.get("AVA_INTERNAL_TOKEN", ""))
    ap.add_argument("--limit", type=int, default=0,
                    help="maximo de linhas por banco (0 = todas)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="processa todos os bancos encontrados")
    args = ap.parse_args(argv)

    dbs = _find_dbs(args.db)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2
    if not args.db and not args.all:
        print("Bancos encontrados:")
        for p in dbs:
            print(f"  {p}")
        print("\nUse --all para processar todos, ou --db <caminho>.")
        return 0

    t0 = time.time()
    total = 0
    failed = 0
    for p in dbs:
        print(f"== {p}")
        st = backfill_db(p, args.onnx_url, args.token, args.limit, args.dry_run)
        total += st["updated"]
        failed += st["failed"]
        print(f"   candidatos={st['candidates']} atualizados={st['updated']} "
              f"falhas={st['failed']}")
    print(f"\n{'[dry-run] ' if args.dry_run else ''}"
          f"{total} linha(s) em {time.time()-t0:.1f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
