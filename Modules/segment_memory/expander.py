"""Expansão de contexto na recuperação: part_of + context_of + ordinal±1.

Seguindo o padrão dos livros: contexto é recuperado, marcado como role=context,
e NUNCA recebe boost de confiança.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from Modules.memory.memory_config import EDGE_CONTEXT_OF, EDGE_PART_OF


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
    """Busca contexto do segmento via arestas estruturais.

    1. part_of → átomo-pai do turno
    2. temporal_precedence / context_of → antecedente + sucessor
    3. ordinal ± 1 (irmãos na tabela shadow)
    """
    context_atoms: list[dict] = []

    # 1. pai do turno via part_of
    parent = db._conn.execute(
        "SELECT memory_id_b AS id FROM memory_edges "
        "WHERE memory_id_a = ? AND edge_type = 'part_of'",
        (memory_id,)
    ).fetchone()
    if parent:
        context_atoms.append(dict(parent))

    # 2. context_of (ambas direções) — consulta tabela shadow
    ctx_edges = db._conn.execute(
        "SELECT CASE WHEN source_id = ? THEN target_id ELSE source_id END AS id "
        "FROM segment_shadow_edges WHERE edge_type = 'context_of' "
        "AND (source_id = ? OR target_id = ?) AND target_table = 'memories'",
        (memory_id, memory_id, memory_id)
    ).fetchall()
    for row in ctx_edges:
        atom = db.get_by_id(row["id"])
        if atom:
            context_atoms.append(dict(atom))

    # 3. irmãos por ordinal (tabela shadow)
    # Placeholder: usa temporal_precedence como fallback
    temp_edges = db._conn.execute(
        "SELECT CASE WHEN memory_id_a = ? THEN memory_id_b ELSE memory_id_a END AS id "
        "FROM memory_edges WHERE edge_type = 'temporal_precedence' "
        "AND (memory_id_a = ? OR memory_id_b = ?)",
        (memory_id, memory_id, memory_id)
    ).fetchall()
    for row in temp_edges:
        atom = db.get_by_id(row["id"])
        if atom:
            context_atoms.append(dict(atom))

    # Dedupe e limita
    seen = set()
    unique_context = []
    for atom in context_atoms:
        if atom["id"] == memory_id or atom["id"] in seen:
            continue
        seen.add(atom["id"])
        atom["role"] = "context"
        unique_context.append(atom)
        if len(unique_context) >= max_context:
            break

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
        if total_chars + len(main["text"]) <= max_chars and len(result) < max_items:
            result.append(main)
            total_chars += len(main["text"])
        # Contexto só se ainda couber
        for ctx in bundle.context:
            if total_chars + len(ctx["text"]) <= max_chars and len(result) < max_items:
                result.append(ctx)
                total_chars += len(ctx["text"])
    return result