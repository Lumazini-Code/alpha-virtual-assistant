"""Expansão de contexto na recuperação: context_of + temporal + irmãos do turno.

Seguindo o padrão dos livros: contexto é recuperado, marcado como role=context,
e NUNCA recebe boost de confiança.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from Modules.memory.memory_config import (
    EDGE_CONTEXT_OF,
    EDGE_PART_OF,
    EDGE_TEMPORAL,
)


@dataclass
class ExpansionResult:
    main: dict                 # o átomo principal (role="main")
    context: list[dict]        # átomos de contexto (role="context")
    all_ordered: list[dict]    # principal + contexto, ordenados para o prompt


CONTEXT_MAX = 3   # vizinhos por lado


def expand_segment(
    db,
    memory_id: int,
    main_atom: dict,
    max_context: int = CONTEXT_MAX,
) -> ExpansionResult:
    """Busca contexto do segmento via arestas da espinha (grafo real).

    Prioridade:
    1. `context_of` — antecedente do trecho dêitico
    2. `temporal_precedence` — vizinhos imediatos no turno
    3. irmãos por `insert_turn_id` + `segment_ordinal` ± 1 (fallback)
    O átomo-pai (`source='segment:turn'`) não entra no contexto narrativo.
    """
    row = db.get_by_id(memory_id)
    context_atoms: list[dict] = []
    seen: set[int] = {int(memory_id)}

    def _add(atom) -> None:
        if atom is None:
            return
        d = dict(atom)
        aid = int(d.get("id", -1))
        if aid in seen:
            return
        if (d.get("source") or "") == "segment:turn":
            return
        seen.add(aid)
        d["role"] = "context"
        context_atoms.append(d)

    # 1. context_of no grafo real (memory_edges, dirigido)
    try:
        rows = db._conn.execute(
            "SELECT CASE WHEN memory_id_a = ? THEN memory_id_b ELSE memory_id_a END AS id "
            "FROM memory_edges WHERE edge_type = ? "
            "AND (memory_id_a = ? OR memory_id_b = ?)",
            (memory_id, EDGE_CONTEXT_OF, memory_id, memory_id),
        ).fetchall()
        for r in rows:
            _add(db.get_by_id(r["id"]))
    except Exception:
        pass

    # 2. temporal_precedence (ambas direções)
    try:
        rows = db._conn.execute(
            "SELECT CASE WHEN memory_id_a = ? THEN memory_id_b ELSE memory_id_a END AS id "
            "FROM memory_edges WHERE edge_type = ? "
            "AND (memory_id_a = ? OR memory_id_b = ?)",
            (memory_id, EDGE_TEMPORAL, memory_id, memory_id),
        ).fetchall()
        for r in rows:
            _add(db.get_by_id(r["id"]))
    except Exception:
        pass

    # 3. irmãos do mesmo turno por ordinal ± 1
    try:
        if row is not None:
            turn_id = row["insert_turn_id"] or ""
            ordinal = row["segment_ordinal"]
            if turn_id and ordinal is not None:
                for op, order in (("<", "DESC"), (">", "ASC")):
                    sib = db._conn.execute(
                        f"SELECT * FROM memories WHERE insert_turn_id = ? "
                        f"AND source LIKE 'segment:%' AND source != 'segment:turn' "
                        f"AND segment_ordinal {op} ? "
                        f"ORDER BY segment_ordinal {order} LIMIT 1",
                        (turn_id, int(ordinal)),
                    ).fetchone()
                    if sib is not None:
                        _add(sib)
    except Exception:
        pass

    unique_context = context_atoms[:max_context]

    main = dict(main_atom)
    main["role"] = "main"

    all_ordered = [main] + unique_context
    return ExpansionResult(main, unique_context, all_ordered)


def apply_context_budget(
    bundles: list[ExpansionResult],
    max_items: int = 3,
    max_chars: int = 2400,
) -> list[dict]:
    """Aplica o orçamento de 3 itens / 2400 chars do `/read`.

    Prioridade: principais primeiro; contexto entra se houver espaço.
    Contexto NUNCA recebe boost de confiança.
    """
    result = []
    total_chars = 0
    for bundle in bundles:
        if not bundle.main:
            continue
        main = bundle.main
        if total_chars + len(main.get("text", "")) <= max_chars and len(result) < max_items:
            result.append(main)
            total_chars += len(main.get("text", ""))
        for ctx in bundle.context:
            if total_chars + len(ctx.get("text", "")) <= max_chars and len(result) < max_items:
                result.append(ctx)
                total_chars += len(ctx.get("text", ""))
    return result
