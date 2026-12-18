"""API pública do subsistema segment_memory (Estágio 3: veto + coorte + shadow)."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from Modules.segment_memory.segmenters import SatSegmenter
from Modules.memory.memory_models import WriteRequest
from Modules.segment_memory.context import build_turn_spine, upsert_shadow_edges
from Modules.segment_memory.shadow_schema import init_shadow_schema
from Modules.segment_memory.writer import SegmentWriter, build_write_request
from Modules.segment_memory.expander import expand_segment, apply_context_budget
from Modules.segment_memory.importance import (
    ImportanceModel,
    load_importance_model,
    compute_features,
    IMPRESSIONS_MIN,
    HORIZON_DAYS,
)
from Modules.segment_memory.online_trainer import OnlineImportanceTrainer


@dataclass
class SegmentResult:
    segments: list[dict]      # cada um com ordinal, text, role, has_deictic, hash
    parent_atom_id: int       # id do átomo-pai em memories
    shadow_edges: list        # arestas shadow para auditoria
    write_decisions: list     # decisão do funil por segmento (shadow/real)


class SegmentMemoryAPI:
    """Interface única para o Estágio 3: segmenta, monta espinha, decide escrita
    (coorte real + shadow + veto aprendido) e coleta amostras para treino online."""

    def __init__(
        self,
        db,
        sat_model: str = "sat-3l-sm",
        sat_threshold: float = 0.1,
        model_dir: str | Path = "Modules/segment_memory/models",
        veto_threshold: float = 0.5,
        control_rate: float = 0.10,
        stage: int = 3,
        every_samples: int = 100,
        every_hours: float = 24.0,
    ):
        self.db = db
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.sat = SatSegmenter(model_name=sat_model, threshold=sat_threshold)

        # Carrega modelo existente, se houver
        self.importance_model = self._load_latest_model()
        self.writer = SegmentWriter(
            db,
            importance_model=self.importance_model,
            threshold=veto_threshold,
            control_rate=control_rate,
            stage=stage,
        )

        # Treinador online periódico
        self.trainer = OnlineImportanceTrainer(
            db,
            model_dir=self.model_dir,
            every_samples=every_samples,
            every_hours=every_hours,
            horizon_days=HORIZON_DAYS,
        )
        self._last_retrain_check = time.time()

        init_shadow_schema(db)

    # ── Carregamento quente do modelo ─────────────────────────────────────
    def _load_latest_model(self) -> Optional[ImportanceModel]:
        """Carrega o artefato mais recente do diretório de modelos."""
        if not self.model_dir.exists():
            return None
        candidates = sorted(
            self.model_dir.glob("importance_v*.json"),
            key=lambda p: int(p.stem.split("_v")[1]) if "_v" in p.stem else 0,
        )
        if not candidates:
            return None
        return load_importance_model(str(candidates[-1]))

    def _maybe_retrain(self) -> None:
        """Dispara retreinamento periódico se houver novas amostras."""
        now = time.time()
        if now - self._last_retrain_check < 300:  # checa no máximo a cada 5 min
            return
        self._last_retrain_check = now
        try:
            result = self.trainer.retrain()
            if result.trained:
                self.importance_model = self.trainer.load_current_model()
                if self.importance_model is not None:
                    self.writer.importance_model = self.importance_model
        except Exception as exc:  # nunca deixa o treino derrubar o turno
            import logging
            logging.getLogger("segment_memory").warning(
                f"retreinamento online falhou: {exc}"
            )

    # ── Coleta de amostra de treino ────────────────────────────────────────
    def collect_usage_sample(
        self,
        memory_id: int,
        turn_id: str,
        session_id: str,
        scope: str,
        segment: dict,
        atom_row: dict,
        used_in_answer: int,
        rank: Optional[int] = None,
        provenance: Optional[dict] = None,
    ) -> Optional[int]:
        """Grava uma amostra de treino para o modelo de importância.

        Chamada quando um átomo da coorte aparece em um /read e sabemos se
        foi usado na resposta (used_in_answer) ou não.
        """
        now = time.time()
        features = compute_features(
            segment,
            atom_row,
            graph_novelty=0.5,  # TODO: calcular real vs grafo
            topic_id=0,
            session_created_at=atom_row.get("created_at", now),
            now=now,
        ).to_vector()

        # Rótulo: usado dentro do horizonte (usado_in_answer=1) ou não
        used = used_in_answer == 1
        label = 1 if used else 0

        # Censura: se impressões < IMPRESSIONS_MIN, NÃO podemos afirmar que é
        # inútil — o negativo fica censurado (excluído do treino). Um positivo
        # (usado) nunca é censurado.
        impressions = int(atom_row.get("impression_count", 0)) + 1
        censored = 1 if (not used and impressions < IMPRESSIONS_MIN) else 0

        weight = 1.0
        if provenance and provenance.get("control_cohort"):
            weight = 1.0 / 0.10  # IPS para coorte de controle

        return self.trainer.collect_sample(
            memory_id=memory_id,
            turn_id=turn_id,
            session_id=session_id,
            scope=scope,
            features=features.tolist(),
            label=label,
            censored=censored,
            weight=weight,
        )

    def maybe_retrain(self) -> None:
        """Chamado periodicamente (ex: a cada turno) para verificar retreino."""
        self._maybe_retrain()

    # ── Interface principal ────────────────────────────────────────────────
    def process_turn(
        self,
        user_input: str,
        assistant_response: str,
        turn_id: str,
        session_id: str,
        provenance: dict,
    ) -> SegmentResult:
        """Processa um turno completo: segmenta ambos os lados, cria átomo-pai,
        monta espinha, roda funil (coorte real + shadow), retorna decisões.
        """
        # Dispara retreinamento periódico (não bloqueia o turno)
        self.maybe_retrain()

        # 1. Segmenta
        user_segs = self._segment_with_metadata(user_input, "user")
        assistant_segs = self._segment_with_metadata(assistant_response, "assistant")
        all_segments = user_segs + assistant_segs
        # Numeração global do turno (user + assistant): evita colisão de
        # (turn_id, ordinal) na tabela shadow e ordena a narrativa inteira.
        for i, seg in enumerate(all_segments):
            seg["ordinal"] = i

        # 2. Cria átomo-pai do turno em memories (source='segment:turn')
        parent_text = self._build_parent_text(user_input, assistant_response, turn_id)
        parent_hash = hashlib.sha256(parent_text.encode()).hexdigest()
        existing = self.db._conn.execute(
            "SELECT id FROM memories WHERE text_hash = ?", (parent_hash,)
        ).fetchone()
        if existing:
            parent_id = existing["id"]
        else:
            parent_id = self.db.insert(
                parent_text, "segment:turn", 0.9, forgettable=False,
                turn_id=turn_id, session_id=session_id,
                extractor_version="sat-3l-sm-v1",
            )

        # 3. Persiste segmentos na tabela shadow E atribui shadow_id
        self._persist_segments(all_segments, turn_id, session_id)

        # Re-lê os segmentos com shadow_id atribuído
        rows = self.db._conn.execute(
            "SELECT id, ordinal FROM segment_shadow WHERE turn_id = ? ORDER BY ordinal",
            (turn_id,)
        ).fetchall()
        seg_by_ordinal = {r["ordinal"]: r["id"] for r in rows}
        for seg in all_segments:
            seg["shadow_id"] = seg_by_ordinal.get(seg["ordinal"])

        # 4. Monta espinha (part_of, temporal, context_of) em shadow
        spine = build_turn_spine(turn_id, session_id, parent_id, all_segments)
        upsert_shadow_edges(self.db, spine.edges)
        for seg in all_segments:
            seg.setdefault("antecedent_found", 0)
            sid = seg.get("shadow_id")
            if sid is not None:
                self.db._conn.execute(
                    "UPDATE segment_shadow SET antecedent_id = ? WHERE id = ?",
                    (seg.get("antecedent_shadow_id"), sid),
                )

        # 5. Roda funil de escrita (coorte real + shadow + veto)
        write_decisions = []
        for seg in all_segments:
            decision = self.writer.decide(seg, [])  # candidate_hits vazio em shadow
            executed, reason, mem_id = self.writer.execute(decision, seg, provenance)
            write_decisions.append({
                "segment_id": seg.get("shadow_id"),
                "ordinal": seg.get("ordinal"),
                "action": decision.action,
                "reason": reason,
                "score": decision.score,
                "control_cohort": decision.control_cohort,
                "executed": executed,
                "memory_id": mem_id,
            })

        return SegmentResult(
            segments=all_segments,
            parent_atom_id=parent_id,
            shadow_edges=spine.edges,
            write_decisions=write_decisions,
        )

    def expand_on_recall(self, memory_id: int, max_context: int = 3) -> list[dict]:
        """Chamado pelo /read quando um átomo de segmento entra no conjunto final."""
        from Modules.segment_memory.expander import expand_segment, apply_context_budget
        main = self.db.get_by_id(memory_id)
        if not main:
            return [{"id": memory_id, "role": "main"}]
        result = expand_segment(self.db, memory_id, main, max_context)
        return apply_context_budget([result])

    def _segment_with_metadata(self, text: str, role: str) -> list[dict]:
        raw = self.sat.segment(text)
        _deictic = ("ele","ela","isso","aquilo","aquele","desses","este","esta","isto",
                    "it","this","that","he","she","meu","minha","meus","minhas")
        return [{
            "ordinal": i,
            "text": seg.text,
            "start": seg.start,
            "end": seg.end,
            "role": role,
            "has_deictic": 1 if any(w in seg.text.lower().split() for w in _deictic) else 0,
            "hash": hashlib.sha1(seg.text.strip().lower().encode()).hexdigest(),
        } for i, seg in enumerate(raw)]

    def _build_parent_text(self, user: str, assistant: str, turn_id: str = "") -> str:
        # Prefixo determinístico curto; o LLM continua escrevendo o summary rico
        # no episódio. Aqui só serve para o átomo-pai ter texto único por turno.
        u = user[:120].strip()
        a = assistant[:120].strip()
        prefix = f"Turno {turn_id}: " if turn_id else "Turno: "
        return f"{prefix}{u} → {a}"

    def _persist_segments(self, segments: list[dict], turn_id: str, session_id: str) -> None:
        now = __import__("time").time()
        for seg in segments:
            self.db._conn.execute(
                "INSERT OR REPLACE INTO segment_shadow "
                "(turn_id, session_id, ordinal, text, text_hash, role, has_deictic, "
                "shadow_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (turn_id, session_id, seg["ordinal"], seg["text"],
                 seg["hash"], seg["role"], seg["has_deictic"],
                 None, now),
            )
        # Atribui shadow_id = rowid recém-inserido
        rows = self.db._conn.execute(
            "SELECT id, ordinal FROM segment_shadow WHERE turn_id = ? ORDER BY ordinal",
            (turn_id,)
        ).fetchall()
        for row in rows:
            self.db._conn.execute(
                "UPDATE segment_shadow SET shadow_id = id WHERE id = ?", (row["id"],)
            )