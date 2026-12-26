# Alpha AI (AVA) — Manutenção do grafo Hebbiano
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Backfills/migrações do grafo de memórias.

Funções puras de manutenção (sem `state`), reutilizadas pelo script
`scripts/backfill_memory_graph.py` e testáveis isoladamente.
"""
from __future__ import annotations

import time
from typing import Any

from memory_config import (
    EDGE_CONTEXT_OF,
    EDGE_EXPLICIT_LINK_WEIGHT,
)


def backfill_context_of(db, *, apply: bool = False, now: float | None = None) -> dict[str, Any]:
    """Gera arestas `context_of` faltantes para átomos de segmento antigos.

    Fontes, em ordem de prioridade:
      1. `memories.context_parent_id` (vínculo já gravado no átomo);
      2. espinha shadow (`segment_shadow_edges` context_of) remapeada para
         os átomos reais via `(turn_id, ordinal)`;
      3. irmão anterior do mesmo turno (por `segment_ordinal`) quando o
         átomo ainda não tem nenhum `context_of` de saída.

    `apply=False` só calcula/reporta. Retorna contadores e amostra das
    arestas novas.
    """
    now = time.time() if now is None else float(now)
    rows = db._conn.execute(
        "SELECT id, insert_turn_id, segment_ordinal, context_parent_id "
        "FROM memories WHERE source LIKE 'segment:%' AND source != 'segment:turn' "
        "ORDER BY id ASC"
    ).fetchall()
    valid_ids = {
        int(r["id"]) for r in db._conn.execute("SELECT id FROM memories").fetchall()
    }
    by_key: dict[tuple[str, int], int] = {}
    by_turn: dict[str, list[tuple[int | None, int]]] = {}
    for r in rows:
        mid = int(r["id"])
        turn = r["insert_turn_id"] or ""
        ordinal = r["segment_ordinal"]
        if turn and ordinal is not None:
            by_key.setdefault((turn, int(ordinal)), mid)
            by_turn.setdefault(turn, []).append((int(ordinal), mid))

    existing: set[tuple[int, int]] = {
        (int(r["memory_id_a"]), int(r["memory_id_b"]))
        for r in db._conn.execute(
            "SELECT memory_id_a, memory_id_b FROM memory_edges WHERE edge_type = ?",
            (EDGE_CONTEXT_OF,),
        ).fetchall()
    }
    out_ids: set[int] = {a for a, _b in existing}
    proposed: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add(src: Any, dst: Any) -> None:
        try:
            a, b = int(src), int(dst)
        except (TypeError, ValueError):
            return
        if a == b or a not in valid_ids or b not in valid_ids:
            return
        if a in out_ids or (a, b) in existing or (a, b) in seen:
            return
        seen.add((a, b))
        out_ids.add(a)
        proposed.append((a, b))

    # 1) context_parent_id já persistido no átomo
    for r in rows:
        if r["context_parent_id"] is not None:
            add(int(r["id"]), r["context_parent_id"])

    # 2) espinha shadow (context_of e antecedent_id)
    try:
        shadow_rows = db._conn.execute(
            "SELECT s.id AS sid, s.turn_id, s.ordinal, s.antecedent_id, "
            "       st.turn_id AS tturn, st.ordinal AS tord "
            "FROM segment_shadow s LEFT JOIN segment_shadow st "
            "  ON st.id = s.antecedent_id"
        ).fetchall()
        for r in shadow_rows:
            src = by_key.get((r["turn_id"] or "", int(r["ordinal"])))
            if src is None:
                continue
            if r["antecedent_id"] is not None and r["tturn"] is not None and r["tord"] is not None:
                dst = by_key.get((r["tturn"] or "", int(r["tord"])))
                if dst is not None:
                    add(src, dst)
        for e in db._conn.execute(
            "SELECT source_id, target_id FROM segment_shadow_edges WHERE edge_type = ?",
            (EDGE_CONTEXT_OF,),
        ).fetchall():
            s = db._conn.execute(
                "SELECT turn_id, ordinal FROM segment_shadow WHERE id = ?",
                (e["source_id"],),
            ).fetchone()
            t = db._conn.execute(
                "SELECT turn_id, ordinal FROM segment_shadow WHERE id = ?",
                (e["target_id"],),
            ).fetchone()
            if not s or not t:
                continue
            src = by_key.get((s["turn_id"] or "", int(s["ordinal"])))
            dst = by_key.get((t["turn_id"] or "", int(t["ordinal"])))
            if src is not None and dst is not None:
                add(src, dst)
    except Exception:
        pass

    # 3) fallback: segmento anterior do mesmo turno (antecedente natural)
    for _turn, items in by_turn.items():
        items.sort(key=lambda x: x[0])
        prev_mid: int | None = None
        for _ord, mid in items:
            if prev_mid is not None and mid not in out_ids:
                add(mid, prev_mid)
            prev_mid = mid

    created: list[tuple[int, int]] = []
    if apply and proposed:
        for a, b in proposed:
            try:
                db.upsert_edge(
                    a, b, 0.0, now,
                    edge_type=EDGE_CONTEXT_OF,
                    initial_weight=EDGE_EXPLICIT_LINK_WEIGHT,
                )
                created.append((a, b))
            except Exception:
                continue
    return {
        "existing_context_of": len(existing),
        "proposed": len(proposed),
        "created": len(created) if apply else 0,
        "sample": (created or proposed)[:10],
    }
