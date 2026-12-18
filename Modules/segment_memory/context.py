"""Constrói a espinha de contexto por turno: átomo-pai + arestas estruturais.

Nenhum segmento é escrito em `memories` nesta etapa (modo shadow).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from Modules.memory.memory_config import (
    EDGE_CONTEXT_OF,
    EDGE_CONTAINS,
    EDGE_PART_OF,
    EDGE_TEMPORAL,
    EDGE_EXPLICIT_LINK_WEIGHT,
)


@dataclass
class SegmentEdge:
    source_id: int
    target_id: int
    edge_type: str
    weight: float
    description: str = ""


@dataclass
class TurnSpine:
    turn_id: str
    session_id: str
    parent_atom_id: Optional[int] = None
    segments: list[dict] = None  # cada um: {ordinal, text, role, has_deictic, hash}
    edges: list[SegmentEdge] = None

    def __post_init__(self):
        self.segments = self.segments or []
        self.edges = self.edges or []


def build_turn_spine(
    turn_id: str,
    session_id: str,
    parent_atom_id: int,
    segments: list[dict],
) -> TurnSpine:
    """Cria a espinha completa do turno.

    Arestas criadas (todas persistidas em shadow, não em `memories`):
    - part_of: cada segmento → átomo-pai do turno
    - temporal_precedence: segmento i → i-1 (sequência narrativa)
    - context_of: segmento dêitico → antecedente mais provável
    """
    spine = TurnSpine(
        turn_id=turn_id,
        session_id=session_id,
        parent_atom_id=parent_atom_id,
        segments=segments,
    )

    # part_of + temporal_precedence entre segmentos
    prev_seg_id: Optional[int] = None
    for i, seg in enumerate(segments):
        seg_id = seg.get("shadow_id")  # id atribuído na tabela shadow
        if seg_id is None:
            continue
        # part_of → pai
        spine.edges.append(SegmentEdge(
            source_id=seg_id, target_id=parent_atom_id,
            edge_type="part_of", weight=EDGE_EXPLICIT_LINK_WEIGHT,
            description=f"part_of turn parent"))
        # temporal_precedence
        if prev_seg_id is not None:
            spine.edges.append(SegmentEdge(
                source_id=prev_seg_id, target_id=seg_id,
                edge_type="temporal_precedence", weight=1.0,
                description=f"temporal {i-1}->{i}"))
        prev_seg_id = seg_id

    # context_of para segmentos dêiticos
    for i, seg in enumerate(segments):
        if not seg.get("has_deictic") or i == 0:
            continue
        antecedent = find_antecedent(segments[:i])
        if antecedent is not None:
            ante_id = antecedent.get("shadow_id")
            seg_id = seg.get("shadow_id")
            if ante_id and seg_id:
                seg["antecedent_shadow_id"] = ante_id
                seg["antecedent_id"] = ante_id
                seg["antecedent_found"] = 1
                spine.edges.append(SegmentEdge(
                    source_id=seg_id, target_id=ante_id,
                    edge_type="context_of", weight=0.8,
                    description=f"context_of deictic segment {i}->{antecedent['ordinal']}"))

    return spine


def find_antecedent(previous_segments: list[dict]) -> Optional[dict]:
    """Heurística simples para achar o antecedente mais provável.

    Prioridade: 1) segmento anterior imediato; 2) segmento com maior
    sobreposição léxica (entidades/números); 3) primeiro segmento do turno.
    """
    if not previous_segments:
        return None
    # Padrão: segmento anterior imediato
    return previous_segments[-1]


def upsert_shadow_edges(db, edges: list[SegmentEdge], scope: str = "general") -> None:
    """Persiste arestas na tabela shadow de arestas (não toca memory_edges).

    `part_of` aponta para o átomo-pai (tabela memories); as demais apontam
    para segmentos shadow (target_table='segment_shadow').
    """
    import time
    now = time.time()
    for e in edges:
        target_table = "memories" if e.edge_type == EDGE_PART_OF else "segment_shadow"
        try:
            db._conn.execute(
                "INSERT OR REPLACE INTO segment_shadow_edges "
                "(source_id, target_id, target_table, edge_type, weight, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (e.source_id, e.target_id, target_table, e.edge_type, e.weight, now),
            )
        except Exception:
            pass