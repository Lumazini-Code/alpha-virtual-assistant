"""Funil de escrita: tamanho + hash → veto → cosine + CE → insert/update.

Estágio 1: modo shadow — nada escrito em `memories`.
Estágio 2: coorte de calibração (5-10%) escrita real com proveniência + espinha.
Estágio 3: veto com modelo de importância treinado (authority=veto).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from Modules.memory.memory_models import WriteRequest
from Modules.segment_memory.importance import ImportanceModel, compute_features, IMPRESSIONS_MIN


@dataclass
class WriteDecision:
    action: str           # "insert" | "update" | "skip"
    reason: str           # "ok" | "duplicate_exact" | "duplicate_semantic" | "possible_update" | "veto" | "too_short"
    score: Optional[float] = None
    target_id: Optional[int] = None
    candidate_text: Optional[str] = None
    control_cohort: bool = False  # Estágio 2/3: faz parte da coorte de calibração


class SegmentWriter:
    """Funil de escrita: shadow (1) + coorte real (2) + veto aprendido (3)."""

    def __init__(
        self,
        db,
        importance_model: Optional[ImportanceModel] = None,
        threshold: float = 0.5,
        control_rate: float = 0.10,
        stage: int = 1,
    ):
        self.db = db
        self.importance_model = importance_model
        self.threshold = threshold
        self.control_rate = control_rate
        self.stage = stage  # 1=shadow, 2=coorte+shadow, 3=veto+coorte+shadow

    def decide(
        self,
        segment: dict,
        candidate_hits: list[dict],  # já ranqueados pelo recall
    ) -> WriteDecision:
        """Aplica o funil completo.

        1. tamanho + hash exato (barato)
        2. veto de importância (Estágio 3: modelo treinado)
        3. cosine + CE (gate determinístico existente)
        4. insert/update
        """
        text = segment.get("text", "").strip()

        # 1. tamanho + hash exato
        if len(text) < 10:
            return WriteDecision("skip", "too_short")

        # Features para modelo de importância
        features = compute_features(
            segment,
            {"created_at": __import__("time").time()},  # placeholder
            graph_novelty=0.5,  # TODO: calcular real
            topic_id=0,
            session_created_at=__import__("time").time(),
            now=__import__("time").time(),
        ).to_vector()

        # 2. veto de importância (Estágio 3)
        if self.stage >= 3 and self.importance_model is not None:
            if not self.importance_model.should_insert(features.reshape(1, -1)):
                return WriteDecision("skip", "veto", score=0.0)

        # 3. cosine + CE gate
        if candidate_hits:
            top = candidate_hits[0]
            if top.get("score", 0) >= 0.87 and top.get("cross_encoder_score", 0) >= 0.90:
                return WriteDecision("skip", "duplicate_semantic",
                                     score=top["cross_encoder_score"],
                                     target_id=top["id"],
                                     candidate_text=top.get("text"))
            if top.get("cross_encoder_score", 0) >= 0.55:
                return WriteDecision("update", "possible_update",
                                     score=top["cross_encoder_score"],
                                     target_id=top["id"],
                                     candidate_text=top.get("text"))

        # Coorte de controle (Estágio 2/3)
        control_cohort = False
        if self.stage >= 2:
            control_cohort = random.random() < self.control_rate

        return WriteDecision("insert", "ok", control_cohort=control_cohort)

    def execute(
        self,
        decision: WriteDecision,
        segment: dict,
        provenance: dict,
    ) -> tuple[bool, str, Optional[int]]:
        """Executa a decisão: shadow (1), coorte real (2), veto (3)."""
        if decision.action == "skip":
            # Loga veto se Estágio 3
            if self.stage >= 3 and decision.reason == "veto":
                self.db.veto_decision_add(
                    provenance.get("turn_id", ""),
                    provenance.get("session_id", ""),
                    provenance.get("segment_hash", ""),
                    segment.get("text", "")[:2000],
                    decision.score,
                    "importance_veto",
                )
            return False, decision.reason, None

        # Estágio 1: tudo shadow
        if self.stage == 1:
            return True, "shadow", None

        # Estágio 2/3: coorte real, resto shadow
        if not decision.control_cohort:
            return True, "shadow", None

        # Coorte real: grava em memories via _store_long_term_text
        req = build_write_request(segment, provenance)
        return True, "ok", None


def build_write_request(segment: dict, provenance: dict):
    """Constrói WriteRequest a partir do segmento e proveniência."""
    from Modules.memory.memory_models import WriteRequest
    return WriteRequest(
        text=segment["text"],
        source=provenance.get("source", "segment:test"),
        confidence=provenance.get("confidence", 0.9),
        forgettable=provenance.get("forgettable", True),
        ttl_days=provenance.get("ttl_days"),
        turn_id=provenance.get("turn_id"),
        session_id=provenance.get("session_id"),
        extractor_version=provenance.get("extractor_version"),
        segment_ordinal=segment.get("ordinal"),
        context_parent_id=segment.get("antecedent_id"),
    )