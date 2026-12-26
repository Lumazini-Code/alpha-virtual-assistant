#!/usr/bin/env python3
# Alpha AI (AVA) — Backfill do grafo Hebbiano de memórias antigas
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conecta memórias antigas isoladas por vizinhança semântica + reranker,
respeitando MAX_NEIGHBOR_DEGREE, e completa arestas context_of dos segmentos.

Seguro para rodar com o container de pé (SQLite WAL + leitura do LanceDB):
não reinicia nem altera o índice vetorial; só grava arestas em memory_edges.

Uso:
  python scripts/backfill_memory_graph.py --dry-run
  python scripts/backfill_memory_graph.py --apply
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np


def _find_memory_dir() -> Path:
    env = os.getenv("AVA_MEMORY_DIR")
    if env:
        return Path(env)
    for root in (Path("/app"), Path(__file__).resolve().parent.parent):
        cand = root / "Modules" / "memory"
        if cand.is_dir():
            return cand
    return Path("/app/Modules/memory")


MEM_DIR = _find_memory_dir()
if str(MEM_DIR) not in sys.path:
    sys.path.insert(0, str(MEM_DIR))

from memory_config import (  # noqa: E402
    AUTO_LINK_INITIAL_WEIGHT,
    AUTO_LINK_MAX_EDGES,
    AUTO_LINK_MIN_COSINE,
    AUTO_LINK_MIN_CROSS,
    AUTO_LINK_TOP_K,
    EMBED_PASSAGE_PREFIX,
    EDGE_CO_ACTIVATION,
    MAX_NEIGHBOR_DEGREE,
    ONNX_SERVING_URL,
)
from memory_graph_maintenance import backfill_context_of  # noqa: E402


def _load_nonbook_memories(conn: sqlite3.Connection) -> dict[int, dict]:
    rows = conn.execute(
        "SELECT id, text, source FROM memories "
        "WHERE source IS NULL OR source != 'book' ORDER BY id ASC"
    ).fetchall()
    return {
        int(r["id"]): {"id": int(r["id"]), "text": r["text"] or "", "source": r["source"] or ""}
        for r in rows
    }


def _load_coact_degrees(conn: sqlite3.Connection) -> dict[int, int]:
    rows = conn.execute(
        "SELECT id, COUNT(*) AS degree FROM ("
        " SELECT memory_id_a AS id FROM memory_edges WHERE edge_type = ?"
        " UNION ALL"
        " SELECT memory_id_b AS id FROM memory_edges WHERE edge_type = ?"
        ") GROUP BY id",
        (EDGE_CO_ACTIVATION, EDGE_CO_ACTIVATION),
    ).fetchall()
    return {int(r["id"]): int(r["degree"]) for r in rows}


def _load_vectors(lance_dir: Path) -> tuple[list[int], np.ndarray]:
    import lancedb  # type: ignore
    import pyarrow.compute as pc  # type: ignore

    db = lancedb.connect(str(lance_dir))
    if "vectors_384" not in list(db.table_names()):
        raise SystemExit(f"tabela vectors_384 ausente em {lance_dir}")
    tbl = db.open_table("vectors_384").to_arrow()
    mask = pc.equal(tbl["memory_type"], "long_term")
    tbl = tbl.filter(mask)
    ids = [int(x) for x in tbl["id"].to_pylist()]
    vecs = np.asarray(tbl["vector"].to_pylist(), dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] == 0:
        return [], np.empty((0, 0), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = vecs / norms
    return ids, vecs


class _Scorer:
    def __init__(self, base_url: str, token: str):
        import httpx  # type: ignore
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers,
            timeout=httpx.Timeout(60.0, connect=5.0),
        )

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        r = self.client.post("/v1/score", json={"query": query, "passages": passages, "priority": 1})
        r.raise_for_status()
        data = r.json()
        scores = [float(x) for x in data.get("scores", [])]
        if len(scores) < len(passages):
            scores.extend([0.0] * (len(passages) - len(scores)))
        return scores[:len(passages)]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        r = self.client.post("/v1/embed", json={"texts": texts, "prefix": "passage"})
        r.raise_for_status()
        data = r.json()
        return np.asarray(data.get("embeddings", []), dtype=np.float32)

    def close(self) -> None:
        self.client.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--lance", default=None)
    ap.add_argument("--apply", action="store_true", help="grava no banco (default: dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="só calcula/reporta")
    ap.add_argument("--max-degree", type=int, default=MAX_NEIGHBOR_DEGREE)
    ap.add_argument("--max-edges", type=int, default=AUTO_LINK_MAX_EDGES)
    ap.add_argument("--top-k-candidates", type=int, default=max(AUTO_LINK_TOP_K, 8))
    ap.add_argument("--min-cosine", type=float, default=AUTO_LINK_MIN_COSINE)
    ap.add_argument("--min-cross", type=float, default=AUTO_LINK_MIN_CROSS)
    ap.add_argument("--initial-weight", type=float, default=AUTO_LINK_INITIAL_WEIGHT)
    ap.add_argument("--limit", type=int, default=0, help="limita nº de memórias processadas")
    ap.add_argument("--skip-context-of", action="store_true")
    ap.add_argument("--no-semantic", action="store_true")
    ap.add_argument("--onnx-url", default=os.getenv("AVA_ONNX_URL", ONNX_SERVING_URL))
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    apply = bool(args.apply and not args.dry_run)
    db_path = Path(args.db) if args.db else (
        Path("/app/Modules/memory/db/ava_memory.db")
        if Path("/app/Modules/memory/db/ava_memory.db").exists()
        else Path.home() / ".local/opt/alpha-ai/Modules/memory/db/ava_memory.db"
    )
    lance_dir = Path(args.lance) if args.lance else db_path.parent / "ava_lance"
    print(f"[backfill] db={db_path} lance={lance_dir} apply={apply}", flush=True)

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")

    # ── 1) context_of (átomos de segmento antigos) ────────────────────────
    context_stats = {}
    if not args.skip_context_of:
        from memory_db import MemoryDB  # noqa: E402

        mdb = MemoryDB(str(db_path))
        try:
            context_stats = backfill_context_of(mdb, apply=apply)
        finally:
            try:
                mdb.close()
            except Exception:
                pass
        print(f"[backfill] context_of: {json.dumps(context_stats, ensure_ascii=False)}", flush=True)

    semantic_stats = {"processed": 0, "linked_nodes": 0, "edges": 0, "skipped_no_vector": 0,
                      "skipped_no_candidates": 0, "cross_calls": 0, "errors": 0}
    if not args.no_semantic:
        memories = _load_nonbook_memories(conn)
        degrees = _load_coact_degrees(conn)
        ids, vecs = _load_vectors(lance_dir)
        vec_by_id = {mid: vecs[i] for i, mid in enumerate(ids) if mid in memories}
        token = os.environ.get("AVA_INTERNAL_TOKEN", "").strip()
        scorer = _Scorer(args.onnx_url, token)
        # Memórias antigas sem vetor no índice (ex.: átomos-pai segment:turn)
        # ganham embedding passage na hora para entrar no backfill.
        missing = [mid for mid in memories if mid not in vec_by_id]
        if missing:
            print(f"[backfill] embeddando {len(missing)} memória(s) sem vetor...", flush=True)
            batch = 64
            for i in range(0, len(missing), batch):
                mids = missing[i:i + batch]
                try:
                    embs = scorer.embed_passages([memories[mid]["text"] for mid in mids])
                    for mid, emb in zip(mids, embs):
                        n = float(np.linalg.norm(emb))
                        vec_by_id[mid] = (emb / n if n > 0 else emb).astype(np.float32)
                except Exception as exc:
                    print(f"[backfill] erro embed lote {i}: {exc}", flush=True)
        print(
            f"[backfill] memórias não-livro={len(memories)} vetores={len(vec_by_id)} "
            f"isoladas={sum(1 for mid in memories if degrees.get(mid, 0) == 0)} "
            f"max_degree={args.max_degree}",
            flush=True,
        )

        pool_ids = [mid for mid in memories if mid in vec_by_id]
        pool_ids.sort()
        pool_index = {mid: i for i, mid in enumerate(pool_ids)}
        if pool_ids:
            pool_mat = np.stack([vec_by_id[mid] for mid in pool_ids])
        else:
            pool_mat = np.empty((0, 0), dtype=np.float32)

        isolated = [mid for mid in pool_ids if degrees.get(mid, 0) == 0]
        if args.limit:
            isolated = isolated[: max(0, int(args.limit))]

        planned_edges: list[tuple[int, int]] = []
        t0 = time.time()
        try:
            for n, mid in enumerate(isolated, 1):
                try:
                    if degrees.get(mid, 0) >= args.max_degree:
                        continue
                    q = vec_by_id.get(mid)
                    if q is None:
                        semantic_stats["skipped_no_vector"] += 1
                        continue
                    # cosine contra o pool (exclui book/self)
                    sims = pool_mat @ q
                    qidx = pool_index.get(mid)
                    if qidx is not None:
                        sims[qidx] = -1.0
                    if pool_mat.shape[0] == 0:
                        semantic_stats["skipped_no_candidates"] += 1
                        continue
                    k_take = min(len(pool_ids), max(args.top_k_candidates * 6, 32))
                    if k_take >= len(pool_ids):
                        top_idx = np.argsort(sims)[::-1]
                    else:
                        top_idx = np.argpartition(sims, -k_take)[-k_take:]
                        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
                    cand_ids: list[int] = []
                    cand_sims: dict[int, float] = {}
                    for idx in top_idx:
                        cid = pool_ids[int(idx)]
                        sim = float(sims[int(idx)])
                        if cid == mid or sim < args.min_cosine:
                            continue
                        if degrees.get(cid, 0) >= args.max_degree:
                            continue
                        cand_ids.append(cid)
                        cand_sims[cid] = sim
                        if len(cand_ids) >= args.top_k_candidates:
                            break
                    if not cand_ids:
                        semantic_stats["skipped_no_candidates"] += 1
                        continue
                    text = memories[mid]["text"]
                    passages = [memories[cid]["text"] for cid in cand_ids]
                    try:
                        scores = scorer.score(text, passages)
                        semantic_stats["cross_calls"] += 1
                    except Exception as exc:
                        semantic_stats["errors"] += 1
                        if semantic_stats["errors"] <= 5:
                            print(f"[backfill] erro score LT #{mid}: {exc}", flush=True)
                        continue
                    ranked = sorted(
                        zip(cand_ids, scores),
                        key=lambda item: (-float(item[1]), degrees.get(item[0], 0),
                                          -cand_sims.get(item[0], 0.0)),
                    )
                    linked_here = 0
                    for cid, cross in ranked:
                        if float(cross) < args.min_cross:
                            continue
                        if degrees.get(mid, 0) >= args.max_degree:
                            break
                        if degrees.get(cid, 0) >= args.max_degree:
                            continue
                        a, b = min(mid, cid), max(mid, cid)
                        planned_edges.append((a, b))
                        degrees[mid] = degrees.get(mid, 0) + 1
                        degrees[cid] = degrees.get(cid, 0) + 1
                        linked_here += 1
                        if linked_here >= args.max_edges:
                            break
                    if linked_here:
                        semantic_stats["linked_nodes"] += 1
                        semantic_stats["edges"] += linked_here
                except Exception as exc:
                    semantic_stats["errors"] += 1
                    if semantic_stats["errors"] <= 5:
                        print(f"[backfill] erro LT #{mid}: {type(exc).__name__}: {exc}", flush=True)
                semantic_stats["processed"] += 1
                if n % 50 == 0 or n == len(isolated):
                    print(
                        f"[backfill] {n}/{len(isolated)} isoladas · nós ligados="
                        f"{semantic_stats['linked_nodes']} arestas={semantic_stats['edges']} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
        finally:
            scorer.close()

        if apply and planned_edges:
            now = time.time()
            inserted = 0
            conn.execute("BEGIN IMMEDIATE")
            try:
                for a, b in planned_edges:
                    cur = conn.execute(
                        "INSERT OR IGNORE INTO memory_edges "
                        "(memory_id_a, memory_id_b, edge_type, weight, coactivation_count, last_coactivated) "
                        "VALUES (?, ?, ?, ?, 1, ?)",
                        (a, b, EDGE_CO_ACTIVATION, float(args.initial_weight), now),
                    )
                    inserted += int(cur.rowcount or 0)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            semantic_stats["inserted"] = inserted
        elif planned_edges:
            semantic_stats["would_insert"] = len(planned_edges)

    total_after = None
    if apply:
        units = conn.execute(
            "SELECT COUNT(DISTINCT id) FROM ("
            " SELECT memory_id_a AS id FROM memory_edges WHERE edge_type = ?"
            " UNION ALL"
            " SELECT memory_id_b AS id FROM memory_edges WHERE edge_type = ?"
            ")",
            (EDGE_CO_ACTIVATION, EDGE_CO_ACTIVATION),
        ).fetchone()[0]
        total_after = int(units)
    report = {
        "applied": apply,
        "context_of": context_stats,
        "semantic": semantic_stats,
        "coactivation_nodes_after": total_after,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[backfill] RESULT {json.dumps(report, ensure_ascii=False)}", flush=True)
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
