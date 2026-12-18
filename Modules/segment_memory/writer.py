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
        candidate_hits: list[dict] | None = None,  # já ranqueados pelo recall
    ) -> WriteDecision:
        """Aplica o funil completo.

        1. tamanho + hash exato (barato)
        2. veto de importância (Estágio 3: modelo treinado)
        3. cosine + CE (gate determinístico existente, feito no write real)
        4. insert/update

        Estágio 4 (produção): todo segmento aprovado é escrito; o veto bloqueia.
        A coorte de controle é um override amostral do veto (mede falsos
        negativos: segmentos vetados que entram mesmo assim).
        """
        import time as _t

        text = segment.get("text", "").strip()
        now = _t.time()

        # 1. tamanho + hash exato (barato)
        if len(text) < 10:
            return WriteDecision("skip", "too_short")
        try:
            if self.db is not None and hasattr(self.db, "exists_exact") and self.db.exists_exact(text):
                return WriteDecision("skip", "duplicate_exact")
        except Exception:
            pass

        # Features para modelo de importância
        features = compute_features(
            segment,
            {"created_at": now},
            graph_novelty=0.5,  # TODO: calcular real vs grafo
            topic_id=0,
            session_created_at=segment.get("session_created_at", now),
            now=now,
        ).to_vector()

        # 2. veto de importância (Estágio 3/4)
        score = None
        if self.stage >= 3 and self.importance_model is not None:
            probs = self.importance_model.predict_proba(features.reshape(1, -1))
            score = float(probs[0][1]) if len(probs[0]) > 1 else float(probs[0][0])
            vetoed = not self.importance_model.should_insert(features.reshape(1, -1))
            if vetoed:
                # Estágio 4: coorte de controle como override do veto
                if self.stage >= 4 and self.control_rate > 0 and random.random() < self.control_rate:
                    return WriteDecision("insert", "ok", score=score, control_cohort=True)
                return WriteDecision("skip", "veto", score=score)

        # 3. cosine + CE gate (quando o chamador já passou candidatos)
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

        # Coorte de controle (Estágio 2/3: amostra de tudo que passou pelo funil)
        control_cohort = False
        if 2 <= self.stage <= 3:
            control_cohort = random.random() < self.control_rate

        return WriteDecision("insert", "ok", score=score, control_cohort=control_cohort)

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
        if 2 <= self.stage <= 3 and not decision.control_cohort:
            return True, "shadow", None

        # Estágio 4 (ou coorte nos estágios 2/3): aprovado para escrita real.
        # O service executa a escrita de fato via _store_long_term_text.
        return True, "pending", None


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