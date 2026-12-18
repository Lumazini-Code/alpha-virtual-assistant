# Alpha AI (AVA) — Camada de persistência SQLite (sem lógica de rede/vetor)
# Copyright (C) 2026  Felipe lumazini
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
from __future__ import annotations

"""
memory_db.py — Camada de persistência SQLite (sem lógica de rede/vetor).

MemoryDB (longo prazo), ShortTermDB (turnos), IndexedFilesDB (arquivos +
chunks), VisualDictDB / FaceDictDB / VoiceDictDB (dicionários multimodais)
e ToolsDB (RAG de tool selection). MemoryDB e ToolsDB herdam EdgeGraphMixin.
"""

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

from memory_config import (
    BLOCK_MEMBER_DECAY_FACTOR,
    BLOCK_MIN_MEMBERS,
    BOOK_CONFIDENCE_FLOOR,
    BOOK_DECAY_HALF_LIFE_DAYS,
    LTP_ACCESS_BOOST,
    log,
)
from memory_graph import EdgeGraphMixin
from memory_models import Turn

# ── Banco de dados de longo prazo ──────────────────────────────────────────────

class MemoryDB(EdgeGraphMixin):
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        # ITEM 4 da revisão: esta conexão é usada tanto pelo event loop quanto
        # por threads do executor (endpoints e jobs em background). O módulo
        # sqlite3 não serializa automaticamente chamadas concorrentes vindas
        # de threads diferentes sobre a MESMA conexão — este lock garante que
        # cada statement de escrita rode de forma atômica em relação aos
        # outros.
        self._lock = threading.Lock()
        self._create_tables()

    def close(self):
        """Fecha a conexão SQLite — usado ao remover/descartar um escopo de
        projeto (memory_state.close_scope). Silencioso: escopo sendo apagado
        nunca pode derrubar o processo."""
        try:
            self._conn.close()
        except Exception:
            pass

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                text          TEXT    NOT NULL,
                text_hash     TEXT    NOT NULL UNIQUE,
                source        TEXT    NOT NULL DEFAULT 'chat',
                confidence    REAL    NOT NULL DEFAULT 1.0,
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_confidence    ON memories(confidence);
            CREATE INDEX IF NOT EXISTS idx_last_accessed ON memories(last_accessed);
        """)
        # ── NEW: grafo Hebbiano com arestas tipadas (cria/migra memory_edges)
        self._create_edge_table()
        # ── NEW (blocos): ponteiros que agrupam átomos em 1 item de recall.
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memory_blocks (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                name             TEXT    NOT NULL,
                kind             TEXT    NOT NULL DEFAULT 'topic',
                gist             TEXT    NOT NULL,
                cues             TEXT    NOT NULL DEFAULT '[]',
                summary_hash     TEXT    NOT NULL UNIQUE,
                parent_block_id  INTEGER DEFAULT NULL,
                level            INTEGER NOT NULL DEFAULT 1,
                confidence       REAL    NOT NULL DEFAULT 1.0,
                created_at       REAL    NOT NULL,
                updated_at       REAL    NOT NULL,
                last_accessed    REAL    NOT NULL,
                access_count     INTEGER NOT NULL DEFAULT 0,
                member_count     INTEGER NOT NULL DEFAULT 0,
                source           TEXT    NOT NULL DEFAULT 'consolidation',
                guide            TEXT    NOT NULL DEFAULT '',
                guide_version    INTEGER NOT NULL DEFAULT 1,
                guide_source     TEXT    NOT NULL DEFAULT 'consolidation',
                guide_hash       TEXT    NOT NULL DEFAULT '',
                guide_updated_at REAL    DEFAULT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_block_parent ON memory_blocks(parent_block_id);
            CREATE INDEX IF NOT EXISTS idx_block_kind   ON memory_blocks(kind);

            CREATE TABLE IF NOT EXISTS memory_block_member (
                block_id   INTEGER NOT NULL,
                memory_id  INTEGER NOT NULL,
                role       TEXT    NOT NULL DEFAULT 'core',
                weight     REAL    NOT NULL DEFAULT 1.0,
                created_at REAL    NOT NULL,
                PRIMARY KEY (block_id, memory_id)
            );
            CREATE INDEX IF NOT EXISTS idx_bm_memory ON memory_block_member(memory_id);

            CREATE TABLE IF NOT EXISTS memory_block_guide_history (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                block_id   INTEGER NOT NULL,
                version    INTEGER NOT NULL,
                guide      TEXT    NOT NULL,
                source     TEXT    NOT NULL,
                created_at REAL    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_bgh_block ON memory_block_guide_history(block_id);

            -- Episódios: resumo de UM turno. É um átomo narrativo (o ledger
            -- guarda o texto bruto); o vetor vive no índice memory_episode.
            CREATE TABLE IF NOT EXISTS memory_episodes (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id       TEXT    NOT NULL,
                turn_id          TEXT    NOT NULL,
                scope            TEXT    NOT NULL DEFAULT '',
                summary          TEXT    NOT NULL,
                intent           TEXT    NOT NULL DEFAULT '',
                outcome          TEXT    NOT NULL DEFAULT '',
                tools            TEXT    NOT NULL DEFAULT '[]',
                tool_results     TEXT    NOT NULL DEFAULT '[]',
                entities         TEXT    NOT NULL DEFAULT '[]',
                decisions        TEXT    NOT NULL DEFAULT '[]',
                open_questions   TEXT    NOT NULL DEFAULT '[]',
                message_ids      TEXT    NOT NULL DEFAULT '[]',
                importance       REAL    NOT NULL DEFAULT 0.5,
                created_at       REAL    NOT NULL,
                last_accessed    REAL    NOT NULL,
                access_count     INTEGER NOT NULL DEFAULT 0,
                parent_episode_id INTEGER DEFAULT NULL,
                UNIQUE(session_id, turn_id)
            );
            CREATE INDEX IF NOT EXISTS idx_ep_session ON memory_episodes(session_id);
            CREATE INDEX IF NOT EXISTS idx_ep_created ON memory_episodes(created_at);
            CREATE INDEX IF NOT EXISTS idx_ep_parent  ON memory_episodes(parent_episode_id);
            -- Livros: o texto-fonte é o Markdown importado; cada chunk é um
            -- átomo LT (source='book') ligado pela espinha estrutural
            -- contains/part_of/temporal_precedence (sem decay). Eventos de
            -- leitura registram a ativação deliberada da Alpha.
            CREATE TABLE IF NOT EXISTS books (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                title         TEXT    NOT NULL,
                author        TEXT    NOT NULL DEFAULT '',
                source_path   TEXT,
                content_hash  TEXT    NOT NULL,
                memory_id     INTEGER,
                chunk_count   INTEGER NOT NULL DEFAULT 0,
                section_count INTEGER NOT NULL DEFAULT 0,
                created_at    REAL    NOT NULL,
                updated_at    REAL    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_books_hash ON books(content_hash);
            CREATE TABLE IF NOT EXISTS book_sections (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id    INTEGER NOT NULL,
                parent_id  INTEGER,
                level      INTEGER NOT NULL DEFAULT 1,
                title      TEXT    NOT NULL DEFAULT '',
                ordinal    INTEGER NOT NULL DEFAULT 0,
                memory_id  INTEGER,
                char_start INTEGER NOT NULL DEFAULT 0,
                char_end   INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_booksec_book ON book_sections(book_id, ordinal);
            CREATE TABLE IF NOT EXISTS book_chunks (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id       INTEGER NOT NULL,
                section_id    INTEGER,
                ordinal       INTEGER NOT NULL DEFAULT 0,
                memory_id     INTEGER,
                char_start    INTEGER NOT NULL DEFAULT 0,
                char_end      INTEGER NOT NULL DEFAULT 0,
                prev_chunk_id INTEGER,
                next_chunk_id INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_bookchunk_book ON book_chunks(book_id, ordinal);
            CREATE INDEX IF NOT EXISTS idx_bookchunk_mem ON book_chunks(memory_id);
            CREATE TABLE IF NOT EXISTS book_reading_events (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id  INTEGER NOT NULL,
                memory_id INTEGER,
                event     TEXT    NOT NULL DEFAULT 'read',
                created_at REAL   NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_bookev_chunk ON book_reading_events(chunk_id, created_at);

            -- Estágio 0: auditoria de decaimento/poda e ledger de uso por átomo.
            -- O decaimento antes sobrescrevia confidence em silêncio e a poda
            -- apagava a linha; sem estes eventos o destino de um átomo inserido
            -- não pode ser reconstruído depois do fato.
            CREATE TABLE IF NOT EXISTS decay_events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id   INTEGER NOT NULL,
                ts          REAL NOT NULL,
                conf_before REAL NOT NULL,
                conf_after  REAL NOT NULL,
                half_life   REAL NOT NULL,
                reason      TEXT NOT NULL DEFAULT 'decay'
            );
            CREATE INDEX IF NOT EXISTS idx_decay_mem ON decay_events(memory_id, ts);

            CREATE TABLE IF NOT EXISTS prune_events (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id        INTEGER NOT NULL,
                text_hash        TEXT NOT NULL DEFAULT '',
                source           TEXT NOT NULL DEFAULT '',
                created_at       REAL NOT NULL,
                pruned_at        REAL NOT NULL,
                final_confidence REAL NOT NULL,
                access_count     INTEGER NOT NULL DEFAULT 0,
                last_accessed    REAL NOT NULL,
                insert_turn_id   TEXT NOT NULL DEFAULT '',
                insert_session_id TEXT NOT NULL DEFAULT '',
                extractor_version TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_prune_mem ON prune_events(memory_id, pruned_at);
            CREATE INDEX IF NOT EXISTS idx_prune_turn ON prune_events(insert_turn_id);

            CREATE TABLE IF NOT EXISTS atom_usage (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id     INTEGER NOT NULL,
                turn_id       TEXT NOT NULL DEFAULT '',
                query         TEXT NOT NULL DEFAULT '',
                score         REAL DEFAULT NULL,
                match_type    TEXT NOT NULL DEFAULT '',
                role          TEXT NOT NULL DEFAULT 'surfaced',
                used_in_answer INTEGER DEFAULT NULL,
                rank          INTEGER DEFAULT NULL,
                created_at    REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_atom_usage_mem  ON atom_usage(memory_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_atom_usage_turn ON atom_usage(turn_id);

            CREATE TABLE IF NOT EXISTS veto_decisions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id      TEXT NOT NULL DEFAULT '',
                session_id   TEXT NOT NULL DEFAULT '',
                segment_hash TEXT NOT NULL DEFAULT '',
                text         TEXT NOT NULL DEFAULT '',
                score        REAL DEFAULT NULL,
                decided_at   REAL NOT NULL,
                reason       TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_veto_turn ON veto_decisions(turn_id, decided_at);
        """)
        # Migração leve: bancos criados antes do campo "esquecível?" existir
        # não têm a coluna — adiciona com default 1 (esquecível, comportamento
        # anterior) sem quebrar instalações já em uso.
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(memories)")}
        if "forgettable" not in cols:
            self._conn.execute(
                "ALTER TABLE memories ADD COLUMN forgettable INTEGER NOT NULL DEFAULT 1"
            )
        # ── NEW (solução 3): mesma migração leve de sempre — bancos criados
        # antes de ttl_days existir não têm a coluna; adiciona como NULL
        # (== "usar o default global DECAY_HALF_LIFE_DAYS"), sem quebrar
        # instalações já em uso.
        if "ttl_days" not in cols:
            self._conn.execute(
                "ALTER TABLE memories ADD COLUMN ttl_days REAL DEFAULT NULL"
            )
        # Instrumentação (Estágio 0): proveniência e contadores separados de
        # exposição/uso. Todas as colunas são aditivas e com default que
        # preserva o comportamento de bancos antigos.
        for col, ddl in (
            ("insert_turn_id", "TEXT NOT NULL DEFAULT ''"),
            ("insert_session_id", "TEXT NOT NULL DEFAULT ''"),
            ("extractor_version", "TEXT NOT NULL DEFAULT ''"),
            ("impression_count", "INTEGER NOT NULL DEFAULT 0"),
            ("surfaced_count", "INTEGER NOT NULL DEFAULT 0"),
            ("used_count", "INTEGER NOT NULL DEFAULT 0"),
            ("last_recalled_at", "REAL DEFAULT NULL"),
            ("segment_ordinal", "INTEGER DEFAULT NULL"),
            ("context_parent_id", "INTEGER DEFAULT NULL"),
        ):
            if col not in cols:
                self._conn.execute(f"ALTER TABLE memories ADD COLUMN {col} {ddl}")
        # ── Triagem de memória (Fase 1): log estruturado das decisões do
        # extrator. Tabelas novas — CREATE IF NOT EXISTS já é a migração.
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memory_triage_turn (
                turn_id           TEXT NOT NULL,
                session_id        TEXT NOT NULL,
                scope             TEXT NOT NULL DEFAULT '',
                created_at        REAL NOT NULL,
                extractor_model   TEXT NOT NULL,
                fallback_model    TEXT NOT NULL DEFAULT '',
                attempt_index     INTEGER NOT NULL DEFAULT 1,
                prompt_version    TEXT NOT NULL DEFAULT '',
                schema_version    TEXT NOT NULL DEFAULT '',
                budget_variant    TEXT NOT NULL DEFAULT 'normal',
                propensity        REAL NOT NULL DEFAULT 1.0,
                latency_ms        REAL NOT NULL DEFAULT 0,
                user_hash         TEXT NOT NULL DEFAULT '',
                assistant_hash    TEXT NOT NULL DEFAULT '',
                n_facts           INTEGER NOT NULL DEFAULT 0,
                n_segments        INTEGER NOT NULL DEFAULT 0,
                n_suppressed      INTEGER NOT NULL DEFAULT 0,
                n_candidates      INTEGER NOT NULL DEFAULT 0,
                status            TEXT NOT NULL DEFAULT 'ok',
                episode_importance REAL DEFAULT NULL,
                task_status       TEXT NOT NULL DEFAULT '',
                -- Novos campos v1:
                candidates_json   TEXT NOT NULL DEFAULT '[]',
                sequence_reduced  INTEGER NOT NULL DEFAULT 0,
                encoder_version   TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (session_id, turn_id)
            );
        """)
        # Migração leve para colunas novas do v1 (candidates_json,
        # sequence_reduced, encoder_version) — adiciona se não existirem.
        turn_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(memory_triage_turn)")}
        if "candidates_json" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE memory_triage_turn ADD COLUMN candidates_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "sequence_reduced" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE memory_triage_turn ADD COLUMN sequence_reduced INTEGER NOT NULL DEFAULT 0"
            )
        if "encoder_version" not in turn_cols:
            self._conn.execute(
                "ALTER TABLE memory_triage_turn ADD COLUMN encoder_version TEXT NOT NULL DEFAULT ''"
            )

        # ── Triagem de memória (Fase 1): log estruturado das decisões do
        # extrator. Tabelas novas — CREATE IF NOT EXISTS já é a migração.
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memory_triage_sample (
                sample_id           INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id             TEXT NOT NULL,
                session_id          TEXT NOT NULL,
                scope               TEXT NOT NULL DEFAULT '',
                segment_index       INTEGER NOT NULL,
                segment_text        TEXT NOT NULL,
                segment_hash        TEXT NOT NULL,
                role                TEXT NOT NULL,
                n_chars             INTEGER NOT NULL,
                has_deictic         INTEGER NOT NULL DEFAULT 0,
                candidate_id        INTEGER DEFAULT NULL,
                candidate_text_snapshot TEXT NOT NULL DEFAULT '',
                candidate_created_at   REAL DEFAULT NULL,
                cosine              REAL DEFAULT NULL,
                cross_encoder_score REAL DEFAULT NULL,
                used_in_answer      INTEGER NOT NULL DEFAULT 0,
                rank                INTEGER DEFAULT NULL,
                teacher_variant     TEXT NOT NULL DEFAULT 'base',
                teacher_emitted     INTEGER NOT NULL DEFAULT 0,
                suppression_reason  TEXT NOT NULL DEFAULT '',
                propensity          REAL NOT NULL DEFAULT 1.0,
                proposed_label      TEXT NOT NULL DEFAULT '',
                proposed_targets    TEXT NOT NULL DEFAULT '[]',
                proposed_type       TEXT NOT NULL DEFAULT 'fact',
                proposed_validity   TEXT NOT NULL DEFAULT 'temporal',
                applied_label       TEXT NOT NULL DEFAULT 'unlabeled',
                applied_reason      TEXT NOT NULL DEFAULT '',
                frame_label         TEXT NOT NULL DEFAULT '',
                fragment_index      INTEGER DEFAULT NULL,
                slot_entity         TEXT NOT NULL DEFAULT '',
                slot_value          TEXT NOT NULL DEFAULT '',
                slot_date           TEXT NOT NULL DEFAULT '',
                rendered_text       TEXT NOT NULL DEFAULT '',
                render_source       TEXT NOT NULL DEFAULT '',
                evidence_aligned    TEXT NOT NULL DEFAULT 'none',
                origin              TEXT NOT NULL DEFAULT 'live',
                weight              REAL NOT NULL DEFAULT 1.0,
                embed_model_version TEXT NOT NULL DEFAULT '',
                shadow_pred         TEXT NOT NULL DEFAULT '',
                -- Gate cross-encoder (§5.2.4): rótulo LOCAL e barato. Não
                -- sobrescreve applied_label — é sinal auxiliar com peso 0.6.
                gate_label          TEXT NOT NULL DEFAULT '',
                gate_reason         TEXT NOT NULL DEFAULT '',
                gate_candidate_id   INTEGER DEFAULT NULL,
                gate_score          REAL DEFAULT NULL,
                created_at          REAL NOT NULL,
                UNIQUE (turn_id, segment_hash, candidate_id, teacher_variant)
            );
            -- SQLite não considera NULL duplicado em UNIQUE: segmentos
            -- suprimidos (candidate_id NULL) precisam de chave explícita.
            CREATE UNIQUE INDEX IF NOT EXISTS idx_tri_sample_uniq
                ON memory_triage_sample(turn_id, segment_hash,
                                        IFNULL(candidate_id, -1), teacher_variant);
            CREATE INDEX IF NOT EXISTS idx_tri_sample_turn    ON memory_triage_sample(turn_id);
            CREATE INDEX IF NOT EXISTS idx_tri_sample_label   ON memory_triage_sample(applied_label);
            CREATE INDEX IF NOT EXISTS idx_tri_sample_origin  ON memory_triage_sample(origin);
            CREATE INDEX IF NOT EXISTS idx_tri_sample_suppress ON memory_triage_sample(teacher_emitted);
            CREATE INDEX IF NOT EXISTS idx_tri_sample_variant ON memory_triage_sample(teacher_variant);
            CREATE INDEX IF NOT EXISTS idx_tri_turn_session ON memory_triage_turn(session_id);

            -- Fronteiras de tópico (Fase 4): o único ground truth honesto de
            -- "aqui mudou de assunto" é o comportamento humano — abrir um chat
            -- novo, corrigir o escopo, ou o intervalo entre turnos. A migração
            -- da Fase 4 (§5.4) transforma chats em blocos e DESTRÓI essa fonte,
            -- então ela precisa ser colhida antes. Tabela separada porque a
            -- unidade é o PAR de turnos, não o segmento.
            CREATE TABLE IF NOT EXISTS memory_topic_boundary (
                session_id      TEXT NOT NULL,
                turn_id         TEXT NOT NULL,
                next_turn_id    TEXT NOT NULL DEFAULT '',
                gap_seconds     REAL DEFAULT NULL,
                label           INTEGER NOT NULL DEFAULT 0,
                boundary_source TEXT NOT NULL DEFAULT '',
                weight          REAL NOT NULL DEFAULT 1.0,
                scope           TEXT NOT NULL DEFAULT '',
                created_at      REAL NOT NULL,
                PRIMARY KEY (session_id, turn_id)
            );
            CREATE INDEX IF NOT EXISTS idx_topic_boundary_label
                ON memory_topic_boundary(label);

            -- Gold set imutável (§7): 200-300 exemplos revisados por humano.
            -- É a única calibração independente do viés do teacher.
            CREATE TABLE IF NOT EXISTS memory_triage_gold (
                sample_id       INTEGER PRIMARY KEY,
                reviewed_label  TEXT NOT NULL,
                reviewed_by     TEXT NOT NULL DEFAULT '',
                reviewed_at     REAL NOT NULL,
                notes           TEXT NOT NULL DEFAULT '',
                origin          TEXT NOT NULL DEFAULT '',
                FOREIGN KEY(sample_id) REFERENCES memory_triage_sample(sample_id)
            );
            CREATE INDEX IF NOT EXISTS idx_tri_gold_label ON memory_triage_gold(reviewed_label);

            -- Estágio 3: buffer de treino online do modelo de importância.
            -- Uma linha por segmento do turno, com features JSON e rótulo de
            -- uso real observado (censurado se impressões < IMPRESSIONS_MIN).
            CREATE TABLE IF NOT EXISTS importance_training_samples (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id       INTEGER NOT NULL,
                turn_id         TEXT NOT NULL,
                session_id      TEXT NOT NULL,
                scope           TEXT NOT NULL DEFAULT '',
                features_json   TEXT NOT NULL,
                label           INTEGER NOT NULL,
                censored        INTEGER NOT NULL DEFAULT 0,
                weight          REAL NOT NULL DEFAULT 1.0,
                artifact_version TEXT NOT NULL DEFAULT '',
                created_at      REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_its_created ON importance_training_samples(created_at);
            CREATE INDEX IF NOT EXISTS idx_its_version ON importance_training_samples(artifact_version);
            CREATE INDEX IF NOT EXISTS idx_its_memory ON importance_training_samples(memory_id);
        """)
        # Migração leve para bancos que já tinham a tabela de triagem sem as
        # colunas do gate cross-encoder (aditiva, mesma regra de L164-176).
        tri_cols = {
            row["name"] for row in
            self._conn.execute("PRAGMA table_info(memory_triage_sample)")
        }
        for col, ddl in (
            ("gate_label", "TEXT NOT NULL DEFAULT ''"),
            ("gate_reason", "TEXT NOT NULL DEFAULT ''"),
            ("gate_candidate_id", "INTEGER DEFAULT NULL"),
            ("gate_score", "REAL DEFAULT NULL"),
            # Estágio 0: o átomo realmente escrito e o uso verificado. O campo
            # antigo used_in_answer continua significando "foi exibido" para
            # não invalidar o dataset histórico.
            ("inserted_memory_id", "INTEGER DEFAULT NULL"),
            ("answer_usage", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col not in tri_cols:
                self._conn.execute(
                    f"ALTER TABLE memory_triage_sample ADD COLUMN {col} {ddl}"
                )

    def insert(
        self,
        text: str,
        source: str,
        confidence: float,
        forgettable: bool = True,
        ttl_days: Optional[float] = None,
        turn_id: str = "",
        session_id: str = "",
        extractor_version: str = "",
        segment_ordinal: Optional[int] = None,
        context_parent_id: Optional[int] = None,
    ) -> int:
        text_hash = hashlib.sha256(text.encode()).hexdigest()
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memories (text, text_hash, source, confidence, forgettable, "
                "ttl_days, created_at, last_accessed, insert_turn_id, insert_session_id, "
                "extractor_version, segment_ordinal, context_parent_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    text, text_hash, source, confidence, int(forgettable), ttl_days, now, now,
                    turn_id or "", session_id or "", extractor_version or "",
                    segment_ordinal, context_parent_id,
                ),
            )
            return cur.lastrowid

    def exists_exact(self, text: str) -> bool:
        h = hashlib.sha256(text.encode()).hexdigest()
        return self._conn.execute(
            "SELECT 1 FROM memories WHERE text_hash = ?", (h,)
        ).fetchone() is not None

    def get_by_id(self, memory_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()

    def get_by_ids(self, ids: list[int]) -> list[sqlite3.Row]:
        if not ids:
            return []
        ph = ",".join("?" * len(ids))
        return self._conn.execute(
            f"SELECT * FROM memories WHERE id IN ({ph})", ids
        ).fetchall()

    # ── Episódios ─────────────────────────────────────────────────────────────
    def episode_insert(self, data: dict) -> int:
        """Insere/atualiza por (session_id, turn_id). Devolve o id."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO memory_episodes
                    (session_id, turn_id, scope, summary, intent, outcome, tools,
                     tool_results, entities, decisions, open_questions, message_ids,
                     importance, created_at, last_accessed, parent_episode_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, turn_id) DO UPDATE SET
                    summary=excluded.summary,
                    intent=excluded.intent,
                    outcome=excluded.outcome,
                    tools=excluded.tools,
                    tool_results=excluded.tool_results,
                    entities=excluded.entities,
                    decisions=excluded.decisions,
                    open_questions=excluded.open_questions,
                    message_ids=excluded.message_ids,
                    importance=excluded.importance,
                    last_accessed=excluded.last_accessed
                """,
                (
                    data.get("session_id", ""),
                    data.get("turn_id", ""),
                    data.get("scope", "") or "",
                    data.get("summary", ""),
                    data.get("intent", ""),
                    data.get("outcome", ""),
                    json.dumps(data.get("tools") or [], ensure_ascii=False),
                    json.dumps(data.get("tool_results") or [], ensure_ascii=False),
                    json.dumps(data.get("entities") or [], ensure_ascii=False),
                    json.dumps(data.get("decisions") or [], ensure_ascii=False),
                    json.dumps(data.get("open_questions") or [], ensure_ascii=False),
                    json.dumps(data.get("message_ids") or [], ensure_ascii=False),
                    float(data.get("importance") or 0.5),
                    now,
                    now,
                    data.get("parent_episode_id"),
                ),
            )
            row = self._conn.execute(
                "SELECT id FROM memory_episodes WHERE session_id=? AND turn_id=?",
                (data.get("session_id", ""), data.get("turn_id", "")),
            ).fetchone()
            return int(row["id"]) if row else 0

    def episode_get(self, episode_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_episodes WHERE id = ?", (episode_id,)
        ).fetchone()

    def episode_get_by_turn(self, session_id: str, turn_id: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_episodes WHERE session_id=? AND turn_id=?",
            (session_id, turn_id),
        ).fetchone()

    def episode_list(self, session_id: Optional[str] = None, limit: int = 50) -> list[sqlite3.Row]:
        if session_id:
            return self._conn.execute(
                "SELECT * FROM memory_episodes WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return self._conn.execute(
            "SELECT * FROM memory_episodes ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()

    def episode_recent(self, session_id: str, limit: int = 6) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_episodes WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()

    def episode_update_access(self, episode_id: int) -> None:
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE memory_episodes SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    (time.time(), episode_id),
                )
        except sqlite3.OperationalError:
            pass

    def update_access(self, memory_id: int):
        try:
            with self._lock:
                # ── NEW (LTP): reforço saturante de confiança a cada
                # acesso — "use it and improve it". Compõe com o decay:
                # o decay multiplica o que quer que a confiança seja; o
                # reforço puxa pra cima no acesso, o decay puxa pra baixo
                # com o tempo. Caminho único — nenhum outro lugar incrementa
                # access_count de LT.
                self._conn.execute(
                    "UPDATE memories SET access_count = access_count + 1, "
                    "impression_count = impression_count + 1, last_accessed = ?, "
                    "confidence = confidence + ? * (1 - confidence) WHERE id = ?",
                    (time.time(), LTP_ACCESS_BOOST, memory_id),
                )
        except sqlite3.OperationalError:
            pass

    def batch_update_access(self, memory_ids: list[int]):
        """NEW (Plano 3 / T4): mesma matemática do update_access (LTP: reforço
        saturante de confiança), mas para N memórias em UMA passagem — o /read
        pode acessar dezenas de ids por recall e N executor round-trips viram 1.
        IDs duplicados reforçam só 1x (mesma semântica do recall: cada
        memória aparece uma vez no resultado)."""
        if not memory_ids:
            return
        now = time.time()
        try:
            with self._lock:
                self._conn.executemany(
                    "UPDATE memories SET access_count = access_count + 1, "
                    "impression_count = impression_count + 1, last_accessed = ?, "
                    "confidence = confidence + ? * (1 - confidence) WHERE id = ?",
                    [(now, LTP_ACCESS_BOOST, mid) for mid in set(memory_ids)],
                )
        except sqlite3.OperationalError:
            pass

    def update(
        self,
        memory_id: int,
        text: str,
        source: Optional[str]      = None,
        confidence: Optional[float] = None,
        forgettable: Optional[bool] = None,
        ttl_days: Optional[float]   = None,
        ttl_days_set: bool          = False,
    ) -> bool:
        """
        Atualiza o texto (e opcionalmente source/confidence/forgettable/
        ttl_days) de uma memória já existente, em vez de inserir uma nova
        — usado pelo fluxo action="update" (solução 2 da revisão), quando
        o extrator identifica que um texto novo é uma correção de um fato
        já gravado, e não um fato adicional.

        `text_hash` é recalculado a partir do novo texto para que a
        dedup exata (`exists_exact`) continue funcionando corretamente
        depois da correção. `created_at` não é alterado — só o conteúdo,
        a confiança e o "relógio" de acesso.

        `ttl_days_set` distingue "não mexer no ttl_days atual" (default)
        de "setar ttl_days para None explicitamente" (chamador passou
        ttl_days=None de propósito) — sem isso não daria pra diferenciar
        os dois casos só olhando `ttl_days is None`.
        """
        row = self.get_by_id(memory_id)
        if row is None:
            return False

        new_text        = text.strip()
        new_text_hash   = hashlib.sha256(new_text.encode()).hexdigest()
        new_source      = source if source is not None else row["source"]
        new_confidence  = confidence if confidence is not None else row["confidence"]
        new_forgettable = int(forgettable) if forgettable is not None else row["forgettable"]
        new_ttl_days    = ttl_days if ttl_days_set else row["ttl_days"]
        now = time.time()

        with self._lock:
            try:
                self._conn.execute(
                    "UPDATE memories SET text = ?, text_hash = ?, source = ?, "
                    "confidence = ?, forgettable = ?, ttl_days = ?, last_accessed = ? "
                    "WHERE id = ?",
                    (
                        new_text, new_text_hash, new_source, new_confidence,
                        new_forgettable, new_ttl_days, now, memory_id,
                    ),
                )
            except sqlite3.IntegrityError:
                # O texto novo já é idêntico (mesmo text_hash) a OUTRA
                # memória existente — não faz sentido duplicar o hash.
                return False
        return True

    def apply_decay(self, half_life_days: float):
        now  = time.time()
        with self._lock:
            # forgettable = 0 → memória marcada como "não esquecível":
            # fica de fora do decay por completo, mesmo que fique muito
            # tempo sem ser acessada.
            # Membros de um bloco vivo decaem mais devagar: o detalhe é
            # recuperável pelo bloco, então não precisa ficar "quente".
            block_members = {
                int(r["memory_id"]) for r in self._conn.execute(
                    "SELECT memory_id FROM memory_block_member"
                ).fetchall()
            }
            rows = self._conn.execute(
                "SELECT id, confidence, last_accessed, ttl_days, source FROM memories "
                "WHERE confidence > 0.01 AND forgettable = 1"
            ).fetchall()
            updates = []
            decay_events: list[tuple] = []
            for row in rows:
                # ── NEW (solução 3): ttl_days por linha tem prioridade
                # sobre o half_life_days global quando presente (> 0);
                # cai para o default global quando ausente/NULL.
                row_ttl = row["ttl_days"]
                effective_half_life = row_ttl if (row_ttl is not None and row_ttl > 0) else half_life_days
                # Livros: meia-vida própria (mais longa) — um chunk indexado
                # não pode evaporar na velocidade de um fato de chat.
                is_book = (row["source"] or "") == "book"
                if is_book:
                    effective_half_life = BOOK_DECAY_HALF_LIFE_DAYS
                if int(row["id"]) in block_members and BLOCK_MEMBER_DECAY_FACTOR > 0:
                    effective_half_life = effective_half_life / BLOCK_MEMBER_DECAY_FACTOR
                days_idle    = (now - row["last_accessed"]) / 86400.0
                decay_factor = 0.5 ** (days_idle / effective_half_life)
                new_conf = row["confidence"] * decay_factor
                # Livros nunca expiram: clamp no piso em vez de cair abaixo
                # de 0.01 e ser deletado — o trecho continua recuperável
                # pela leitura manual sequencial.
                if is_book:
                    new_conf = max(new_conf, BOOK_CONFIDENCE_FLOOR)
                updates.append((new_conf, row["id"]))
                decay_events.append(
                    (int(row["id"]), now, float(row["confidence"]), float(new_conf),
                     float(effective_half_life), "decay")
                )
            if updates:
                self._conn.executemany("UPDATE memories SET confidence = ? WHERE id = ?", updates)
                self._conn.executemany(
                    "INSERT INTO decay_events "
                    "(memory_id, ts, conf_before, conf_after, half_life, reason) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    decay_events,
                )
                # ── NEW (Hebbian graph): antes de apagar as memórias
                # expiradas, apaga as arestas que apontam pra elas — o
                # grafo nunca mantém aresta pra linha morta.
                # ── NEW (Plano 3 / T7): 1 statement com IN em vez de N
                # deletes individuais (job roda a cada 3600s, fora do
                # caminho crítico — simplifica e corta round-trips).
                expired = [r["id"] for r in self._conn.execute(
                    "SELECT id FROM memories WHERE confidence < 0.01"
                ).fetchall()]
                if expired:
                    ph = ",".join("?" * len(expired))
                    self._conn.execute(
                        f"DELETE FROM memory_edges WHERE "
                        f"memory_id_a IN ({ph}) OR memory_id_b IN ({ph})",
                        [*expired, *expired],
                    )
                    # Remove os átomos dos blocos e recalcula member_count.
                    affected = [r["block_id"] for r in self._conn.execute(
                        f"SELECT DISTINCT block_id FROM memory_block_member "
                        f"WHERE memory_id IN ({ph})",
                        expired,
                    ).fetchall()]
                    self._conn.execute(
                        f"DELETE FROM memory_block_member WHERE memory_id IN ({ph})",
                        expired,
                    )
                    for bid in affected:
                        self._conn.execute(
                            "UPDATE memory_blocks SET member_count = "
                            "(SELECT COUNT(*) FROM memory_block_member WHERE block_id = ?) "
                            "WHERE id = ?",
                            (bid, bid),
                        )
                    # Dissolve blocos que ficaram pequenos demais; blocos-pai
                    # (com filhos) são estruturais e permanecem.
                    for row in self._conn.execute(
                        "SELECT id, member_count FROM memory_blocks"
                    ).fetchall():
                        if int(row["member_count"] or 0) >= BLOCK_MIN_MEMBERS:
                            continue
                        has_children = self._conn.execute(
                            "SELECT COUNT(*) FROM memory_blocks WHERE parent_block_id = ?",
                            (row["id"],),
                        ).fetchone()[0]
                        if has_children:
                            continue
                        self._conn.execute(
                            "DELETE FROM memory_block_member WHERE block_id = ?", (row["id"],)
                        )
                        self._conn.execute(
                            "DELETE FROM memory_block_guide_history WHERE block_id = ?", (row["id"],)
                        )
                        self._conn.execute(
                            "DELETE FROM memory_edges WHERE memory_id_a = ? OR memory_id_b = ?",
                            (-int(row["id"]), -int(row["id"])),
                        )
                        self._conn.execute("DELETE FROM memory_blocks WHERE id = ?", (row["id"],))
                # Tombstone: a linha vai desaparecer, então o destino do átomo
                # precisa ser gravado ANTES do DELETE.
                now_row = time.time()
                pruned = self._conn.execute(
                    "SELECT id, text_hash, source, created_at, confidence, access_count, "
                    "last_accessed, insert_turn_id, insert_session_id, extractor_version "
                    "FROM memories WHERE confidence < 0.01"
                ).fetchall()
                self._conn.executemany(
                    "INSERT INTO prune_events "
                    "(memory_id, text_hash, source, created_at, pruned_at, final_confidence, "
                    "access_count, last_accessed, insert_turn_id, insert_session_id, "
                    "extractor_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            int(r["id"]), r["text_hash"], r["source"], r["created_at"], now_row,
                            float(r["confidence"]), int(r["access_count"] or 0), r["last_accessed"],
                            r["insert_turn_id"], r["insert_session_id"], r["extractor_version"],
                        )
                        for r in pruned
                    ],
                )
                self._conn.execute("DELETE FROM memories WHERE confidence < 0.01")
                log.info(f"Decay aplicado em {len(updates)} memórias de longo prazo")

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    # ── Ledger de uso e decisões (Estágio 0) ────────────────────────────────
    def atom_usage_add(
        self,
        memory_id: int,
        turn_id: str = "",
        query: str = "",
        score: Optional[float] = None,
        match_type: str = "",
        role: str = "surfaced",
        used_in_answer: Optional[int] = None,
        rank: Optional[int] = None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO atom_usage (memory_id, turn_id, query, score, match_type, "
                "role, used_in_answer, rank, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (memory_id, turn_id, query, score, match_type, role, used_in_answer, rank,
                 time.time()),
            )
            return int(cur.lastrowid)

    def veto_decision_add(
        self,
        turn_id: str,
        session_id: str = "",
        segment_hash: str = "",
        text: str = "",
        score: Optional[float] = None,
        reason: str = "",
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO veto_decisions (turn_id, session_id, segment_hash, text, "
                "score, decided_at, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (turn_id, session_id, segment_hash, text[:2000], score, time.time(), reason[:200]),
            )
            return int(cur.lastrowid)

    # ── Treino online do modelo de importância (Estágio 3+) ───────────────────
    def importance_sample_add(
        self,
        memory_id: int,
        turn_id: str,
        session_id: str,
        scope: str,
        features_json: str,
        label: int,
        censored: int = 0,
        weight: float = 1.0,
        artifact_version: str = "",
    ) -> int:
        """Grava uma amostra de treino para o modelo de importância.

        Uma linha por segmento do turno, com features JSON (8 dimensões) e
        rótulo de uso real observado. Censurado se impressões < IMPRESSIONS_MIN.
        """
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO importance_training_samples "
                "(memory_id, turn_id, session_id, scope, features_json, "
                "label, censored, weight, artifact_version, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (memory_id, turn_id, session_id, scope, features_json,
                 int(label), int(censored), float(weight),
                 artifact_version, time.time()),
            )
            return int(cur.lastrowid)

    def importance_all_samples(self) -> list[sqlite3.Row]:
        """Todas as amostras de treino acumuladas (online re-treina com tudo)."""
        return self._conn.execute(
            "SELECT * FROM importance_training_samples ORDER BY created_at ASC"
        ).fetchall()

    def importance_samples_since_version(
        self, artifact_version: str
    ) -> list[sqlite3.Row]:
        """Retorna amostras ainda não usadas em nenhum treino (versão vazia ou
        anterior à informada)."""
        return self._conn.execute(
            "SELECT * FROM importance_training_samples "
            "WHERE (artifact_version = '' OR artifact_version < ?) "
            "ORDER BY created_at ASC",
            (artifact_version,),
        ).fetchall()

    def importance_latest_version(self) -> str:
        """Retorna a versão do último artefato de treino gravado."""
        row = self._conn.execute(
            "SELECT artifact_version FROM importance_training_samples "
            "WHERE artifact_version != '' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return row["artifact_version"] if row else ""

    def importance_count_unlabeled(self) -> int:
        """Conta amostras ainda não consumidas por nenhum treino."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM importance_training_samples "
            "WHERE artifact_version = ''"
        ).fetchone()
        return int(row["c"]) if row else 0

    def importance_mark_version(
        self, version: str, sample_ids: list[int]
    ) -> None:
        """Marca amostras como consumidas pela versão do artefato."""
        if not sample_ids:
            return
        ph = ",".join("?" * len(sample_ids))
        with self._lock:
            self._conn.execute(
                f"UPDATE importance_training_samples SET artifact_version = ? "
                f"WHERE id IN ({ph})", [version, *sample_ids],
            )

    # ── Blocos de memória (ponteiros para conjuntos de átomos) ────────────────
    def block_insert(
        self,
        name: str,
        kind: str,
        gist: str,
        cues: list[str],
        summary_hash: str,
        parent_block_id: Optional[int] = None,
        level: int = 1,
        confidence: float = 1.0,
        source: str = "consolidation",
        guide: str = "",
        guide_source: str = "consolidation",
        guide_hash: str = "",
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memory_blocks (name, kind, gist, cues, summary_hash, "
                "parent_block_id, level, confidence, created_at, updated_at, "
                "last_accessed, access_count, member_count, source, guide, "
                "guide_version, guide_source, guide_hash, guide_updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, 1, ?, ?, ?)",
                (name, kind, gist, json.dumps(cues, ensure_ascii=False), summary_hash,
                 parent_block_id, level, confidence, now, now, now, source,
                 guide, guide_source, guide_hash, now if guide else None),
            )
            return cur.lastrowid

    def block_update(self, block_id: int, **fields) -> bool:
        allowed = {
            "name", "kind", "gist", "cues", "summary_hash", "parent_block_id",
            "level", "confidence", "member_count", "source", "guide",
            "guide_version", "guide_source", "guide_hash", "guide_updated_at",
            "last_accessed", "access_count",
        }
        sets, vals = [], []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "cues" and not isinstance(v, str):
                v = json.dumps(v, ensure_ascii=False)
            sets.append(f"{k} = ?")
            vals.append(v)
        if not sets:
            return False
        sets.append("updated_at = ?")
        vals.append(time.time())
        vals.append(block_id)
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE memory_blocks SET {', '.join(sets)} WHERE id = ?", vals
            )
            return cur.rowcount > 0

    def block_get(self, block_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_blocks WHERE id = ?", (block_id,)
        ).fetchone()

    def block_get_by_hash(self, summary_hash: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_blocks WHERE summary_hash = ?", (summary_hash,)
        ).fetchone()

    def block_get_by_name(self, name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_blocks WHERE name = ? COLLATE NOCASE ORDER BY id LIMIT 1",
            (name,),
        ).fetchone()

    def block_list(
        self, kind: Optional[str] = None, parent_block_id: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> list[sqlite3.Row]:
        sql = "SELECT * FROM memory_blocks"
        where, params = [], []
        if kind:
            where.append("kind = ?"); params.append(kind)
        if parent_block_id is not None:
            where.append("parent_block_id = ?"); params.append(parent_block_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY confidence DESC, last_accessed DESC"
        if limit:
            sql += " LIMIT ?"; params.append(limit)
        return self._conn.execute(sql, params).fetchall()

    def block_members(self, block_id: int) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_block_member WHERE block_id = ? ORDER BY weight DESC",
            (block_id,),
        ).fetchall()

    def block_member_ids(self, block_id: int) -> list[int]:
        return [r["memory_id"] for r in self.block_members(block_id)]

    def block_add_member(
        self, block_id: int, memory_id: int, role: str = "core", weight: float = 1.0,
    ) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memory_block_member (block_id, memory_id, role, weight, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(block_id, memory_id) DO UPDATE SET role=excluded.role, weight=excluded.weight",
                (block_id, memory_id, role, weight, time.time()),
            )
            self._conn.execute(
                "UPDATE memory_blocks SET member_count = "
                "(SELECT COUNT(*) FROM memory_block_member WHERE block_id = ?) WHERE id = ?",
                (block_id, block_id),
            )
            return cur.rowcount > 0

    def block_remove_member(self, block_id: int, memory_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM memory_block_member WHERE block_id = ? AND memory_id = ?",
                (block_id, memory_id),
            )
            self._conn.execute(
                "UPDATE memory_blocks SET member_count = "
                "(SELECT COUNT(*) FROM memory_block_member WHERE block_id = ?) WHERE id = ?",
                (block_id, block_id),
            )
            return cur.rowcount > 0

    def block_memberships_for_memory(self, memory_id: int) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_block_member WHERE memory_id = ?", (memory_id,)
        ).fetchall()

    def block_delete(self, block_id: int) -> bool:
        with self._lock:
            self._conn.execute("DELETE FROM memory_block_member WHERE block_id = ?", (block_id,))
            self._conn.execute("DELETE FROM memory_block_guide_history WHERE block_id = ?", (block_id,))
            self._conn.execute(
                "DELETE FROM memory_edges WHERE memory_id_a = ? OR memory_id_b = ?",
                (-block_id, -block_id),
            )
            cur = self._conn.execute("DELETE FROM memory_blocks WHERE id = ?", (block_id,))
            return cur.rowcount > 0

    def block_set_guide(
        self, block_id: int, guide: str, source: str = "manual", guide_hash: str = "",
    ) -> bool:
        row = self.block_get(block_id)
        if row is None:
            return False
        version = int(row["guide_version"] or 1) + 1
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO memory_block_guide_history (block_id, version, guide, source, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (block_id, version, guide, source, now),
            )
            self._conn.execute(
                "UPDATE memory_blocks SET guide = ?, guide_version = ?, guide_source = ?, "
                "guide_hash = ?, guide_updated_at = ?, updated_at = ? WHERE id = ?",
                (guide, version, source, guide_hash, now, now, block_id),
            )
        return True

    def block_guide_history(self, block_id: int) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM memory_block_guide_history WHERE block_id = ? ORDER BY version DESC",
            (block_id,),
        ).fetchall()

    def block_update_access(self, block_id: int):
        with self._lock:
            self._conn.execute(
                "UPDATE memory_blocks SET last_accessed = ?, access_count = access_count + 1 "
                "WHERE id = ?",
                (time.time(), block_id),
            )

    def block_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM memory_blocks").fetchone()[0]

    def block_member_count(self, block_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM memory_block_member WHERE block_id = ?", (block_id,)
        ).fetchone()[0]


# ── Banco de dados de curto prazo ──────────────────────────────────────────────

class ShortTermDB:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def _create_tables(self):
        # ATENÇÃO: o índice idx_st_person NÃO entra aqui — em bancos criados
        # antes do campo person_id existir, a tabela não é recriada (IF NOT
        # EXISTS) e o CREATE INDEX falharia com "no such column: person_id".
        # Ele é criado no fim deste método, DEPOIS da migração abaixo.
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS turn_groups (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id    TEXT    NOT NULL,
                person_id     INTEGER,                  -- NEW (people cards): card vinculado
                turns_json    TEXT    NOT NULL,
                embed_text    TEXT    NOT NULL,
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_st_session  ON turn_groups(session_id);
            CREATE INDEX IF NOT EXISTS idx_st_accessed ON turn_groups(last_accessed);
        """)
        # ── NEW (people cards): migração leve — bancos criados antes do campo
        # person_id existir não têm a coluna; adiciona como NULL (sem vínculo)
        # sem quebrar instalações já em uso.
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(turn_groups)")}
        if "person_id" not in cols:
            self._conn.execute("ALTER TABLE turn_groups ADD COLUMN person_id INTEGER")
        # Índice criado SEMPRE aqui (coluna garantida acima): cobre tanto os
        # bancos novos (coluna nasce com a tabela) quanto os migrados.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_st_person ON turn_groups(person_id)"
        )

    def insert(self, session_id: str, turns: list[Turn], embed_text: str,
               person_id: Optional[int] = None) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO turn_groups (session_id, person_id, turns_json, embed_text, created_at, last_accessed) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, person_id, json.dumps([t.model_dump() for t in turns]), embed_text, now, now),
            )
            return cur.lastrowid

    def get_by_ids(self, ids: list[int]) -> list[sqlite3.Row]:
        if not ids:
            return []
        ph = ",".join("?" * len(ids))
        return self._conn.execute(
            f"SELECT * FROM turn_groups WHERE id IN ({ph})", ids
        ).fetchall()

    def get_recent_turns_text(self, n_groups: int,
                              person_id: Optional[int] = None) -> list[str]:
        """SESSÕES REMOVIDAS: leitura GLOBAL — os N grupos mais recentes do ST,
        independente de sessão (session_id virou metadado de proveniência da
        escrita; o histórico tem que sobreviver a troca de sessão).
        `person_id` filtra os grupos por card de pessoa (None = sem filtro)."""
        if person_id is not None:
            rows = self._conn.execute(
                "SELECT turns_json FROM turn_groups "
                "WHERE person_id = ? ORDER BY created_at DESC LIMIT ?",
                (person_id, n_groups),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT turns_json FROM turn_groups "
                "ORDER BY created_at DESC LIMIT ?",
                (n_groups,),
            ).fetchall()
        lines: list[str] = []
        for row in reversed(rows):
            for t in json.loads(row["turns_json"]):
                lines.append(f"{t['role']}: {t['content']}")
        return lines

    def get_recent_turn_groups(self, n_groups: int,
                               person_id: Optional[int] = None) -> tuple[list[dict], int]:
        """
        Leitura crua (sem busca semântica) das N duplas pergunta-resposta mais
        recentes do ST, em ordem cronológica (mais antiga primeiro) — GLOBAL,
        sem filtro de sessão (session_id virou metadado de proveniência; o
        histórico tem que sobreviver a troca de sessão).
        Usada pelo /read_st — contexto de conversa direto, sem embeddings.
        `person_id` filtra os grupos por card de pessoa (None = sem filtro).
        """
        if person_id is not None:
            rows = self._conn.execute(
                "SELECT turns_json FROM turn_groups "
                "WHERE person_id = ? ORDER BY created_at DESC LIMIT ?",
                (person_id, n_groups),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT turns_json FROM turn_groups "
                "ORDER BY created_at DESC LIMIT ?",
                (n_groups,),
            ).fetchall()
        turns: list[dict] = []
        for row in reversed(rows):
            turns.extend(json.loads(row["turns_json"]))
        return turns, len(rows)

    def update_access(self, group_id: int):
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE turn_groups SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                    (time.time(), group_id),
                )
        except sqlite3.OperationalError:
            pass

    def batch_update_access(self, group_ids: list[int]):
        """NEW (Plano 3 / T4): update_access em lote — 1 executemany por
        recall em vez de N writes individuais via executor."""
        if not group_ids:
            return
        now = time.time()
        try:
            with self._lock:
                self._conn.executemany(
                    "UPDATE turn_groups SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                    [(now, gid) for gid in set(group_ids)],
                )
        except sqlite3.OperationalError:
            pass

    def expire_old(self, ttl_hours: float) -> int:
        cutoff = time.time() - ttl_hours * 3600
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM turn_groups WHERE last_accessed < ?", (cutoff,)
            )
            removed = cur.rowcount
        if removed:
            log.info(f"Curto prazo: {removed} grupos expirados (TTL={ttl_hours}h)")
        return removed

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM turn_groups").fetchone()[0]

    def get_ids_by_session(self, session_id: str) -> list[int]:
        rows = self._conn.execute(
            "SELECT id FROM turn_groups WHERE session_id = ?", (session_id,)
        ).fetchall()
        return [row["id"] for row in rows]

    def delete_by_session(self, session_id: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM turn_groups WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount


# ── NEW: Banco de dados de arquivos indexados ──────────────────────────────────

class IndexedFilesDB:
    """
    Armazena o conteúdo COMPLETO dos arquivos indexados pelo local-scraping,
    com hash para detectar mudanças e chunks para busca semântica via FAISS.
    """

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def close(self):
        """Fecha a conexão SQLite — usado ao remover/descartar um escopo de
        projeto (memory_state.close_scope). Silencioso."""
        try:
            self._conn.close()
        except Exception:
            pass

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS indexed_files (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path     TEXT    NOT NULL UNIQUE,
                file_name     TEXT    NOT NULL,
                extension     TEXT    NOT NULL DEFAULT '',
                content       TEXT    NOT NULL,
                content_hash  TEXT    NOT NULL,
                file_hash     TEXT    NOT NULL DEFAULT '',
                size          INTEGER NOT NULL DEFAULT 0,
                modified      TEXT    NOT NULL DEFAULT '',
                source        TEXT    NOT NULL DEFAULT 'local_scraping',
                confidence    REAL    NOT NULL DEFAULT 1.0,
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_if_path      ON indexed_files(file_path);
            CREATE INDEX IF NOT EXISTS idx_if_file_hash ON indexed_files(file_hash);

            CREATE TABLE IF NOT EXISTS indexed_file_chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id     INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text  TEXT    NOT NULL,
                char_start  INTEGER NOT NULL DEFAULT 0,
                char_end    INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (file_id) REFERENCES indexed_files(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_ifc_file_id ON indexed_file_chunks(file_id);
        """)

    # ── File operations ──

    def insert_file(
        self,
        file_path:   str,
        file_name:   str,
        extension:   str,
        content:     str,
        content_hash: str,
        file_hash:   str,
        size:        int,
        modified:    str,
        source:      str,
        confidence:  float,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO indexed_files "
                "(file_path, file_name, extension, content, content_hash, file_hash, "
                "size, modified, source, confidence, created_at, last_accessed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (file_path, file_name, extension, content, content_hash, file_hash,
                 size, modified, source, confidence, now, now),
            )
            return cur.lastrowid

    def update_file(
        self,
        file_id:     int,
        content:     str,
        content_hash: str,
        file_hash:   str,
        size:        int,
        modified:    str,
    ):
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE indexed_files SET content=?, content_hash=?, file_hash=?, "
                "size=?, modified=?, last_accessed=? WHERE id=?",
                (content, content_hash, file_hash, size, modified, now, file_id),
            )

    def get_by_path(self, file_path: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM indexed_files WHERE file_path = ?", (file_path,)
        ).fetchone()

    def get_by_id(self, file_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM indexed_files WHERE id = ?", (file_id,)
        ).fetchone()

    def update_access(self, file_id: int):
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE indexed_files SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    (time.time(), file_id),
                )
        except sqlite3.OperationalError:
            pass

    def batch_update_access(self, file_ids: list[int]):
        """NEW (Plano 3 / T4): update_access em lote para chunks/arquivos —
        1 executemany por recall em vez de N writes individuais."""
        if not file_ids:
            return
        now = time.time()
        try:
            with self._lock:
                self._conn.executemany(
                    "UPDATE indexed_files SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    [(now, fid) for fid in set(file_ids)],
                )
        except sqlite3.OperationalError:
            pass

    def delete_file(self, file_id: int) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM indexed_files WHERE id = ?", (file_id,))
            return cur.rowcount

    def count_files(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]

    def list_files(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT id, file_path, file_name, extension, content_hash, file_hash, "
            "size, modified, created_at, access_count FROM indexed_files "
            "ORDER BY last_accessed DESC"
        ).fetchall()

    # ── Chunk operations ──

    def insert_chunks(self, file_id: int, chunks: list[dict]):
        """Insert multiple chunks for a file. chunks = [{text, index, char_start, char_end}]"""
        rows = [
            (file_id, c["index"], c["text"], c["char_start"], c["char_end"])
            for c in chunks
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT INTO indexed_file_chunks (file_id, chunk_index, chunk_text, char_start, char_end) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    def get_chunks_by_file(self, file_id: int) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM indexed_file_chunks WHERE file_id = ? ORDER BY chunk_index",
            (file_id,),
        ).fetchall()

    def get_chunk_ids_by_file(self, file_id: int) -> list[int]:
        rows = self._conn.execute(
            "SELECT id FROM indexed_file_chunks WHERE file_id = ?", (file_id,)
        ).fetchall()
        return [row["id"] for row in rows]

    def count_chunks(self, file_id: Optional[int] = None) -> int:
        if file_id:
            return self._conn.execute(
                "SELECT COUNT(*) FROM indexed_file_chunks WHERE file_id = ?", (file_id,)
            ).fetchone()[0]
        return self._conn.execute(
            "SELECT COUNT(*) FROM indexed_file_chunks"
        ).fetchone()[0]

    def delete_chunks_by_file(self, file_id: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM indexed_file_chunks WHERE file_id = ?", (file_id,)
            )
            return cur.rowcount

    def get_chunks_by_ids(self, chunk_ids: list[int]) -> list[sqlite3.Row]:
        if not chunk_ids:
            return []
        ph = ",".join("?" * len(chunk_ids))
        return self._conn.execute(
            f"SELECT * FROM indexed_file_chunks WHERE id IN ({ph})", chunk_ids
        ).fetchall()

    def get_total_chunks(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM indexed_file_chunks").fetchone()[0]


# ── NEW: Banco de dados do Dicionário Visual ───────────────────────────────────

class VisualDictDB:
    """
    Persiste os "conceitos visuais" do módulo vision.py: um conceito é um
    objeto/tipo de objeto (ex.: "caneca azul", "controle remoto da TV"),
    com uma descrição textual e N embeddings de exemplo (um por crop
    registrado — permite reconhecer o mesmo conceito em ângulos/condições
    de luz diferentes).

    Os embeddings em si moram no FAISS (`vd_index`); aqui só ficam o texto
    e o mapeamento embedding_id → concept_id.
    """

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS visual_concepts (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                concept_name  TEXT    NOT NULL,
                concept_key   TEXT    NOT NULL UNIQUE,   -- nome normalizado (lower/strip)
                description   TEXT    NOT NULL,
                source        TEXT    NOT NULL DEFAULT 'vision_pipeline',
                confidence    REAL    NOT NULL DEFAULT 1.0,
                memory_id     INTEGER,                    -- FK lógica p/ memories.id
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_vc_key ON visual_concepts(concept_key);

            CREATE TABLE IF NOT EXISTS visual_concept_embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                concept_id INTEGER NOT NULL,
                created_at REAL    NOT NULL,
                FOREIGN KEY (concept_id) REFERENCES visual_concepts(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_vce_concept ON visual_concept_embeddings(concept_id);
        """)

    @staticmethod
    def _normalize_key(name: str) -> str:
        return re.sub(r"\s+", " ", name.strip().lower())

    # ── Concept operations ──

    def insert_concept(
        self, concept_name: str, description: str, source: str,
        confidence: float, memory_id: Optional[int],
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO visual_concepts "
                "(concept_name, concept_key, description, source, confidence, memory_id, "
                "created_at, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (concept_name, self._normalize_key(concept_name), description, source,
                 confidence, memory_id, now, now),
            )
            return cur.lastrowid

    def get_by_name(self, concept_name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM visual_concepts WHERE concept_key = ?",
            (self._normalize_key(concept_name),),
        ).fetchone()

    def get_concept_by_id(self, concept_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM visual_concepts WHERE id = ?", (concept_id,)
        ).fetchone()

    def update_access(self, concept_id: int):
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE visual_concepts SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    (time.time(), concept_id),
                )
        except sqlite3.OperationalError:
            pass

    def delete_concept(self, concept_id: int) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM visual_concepts WHERE id = ?", (concept_id,))
            return cur.rowcount

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM visual_concepts").fetchone()[0]

    def list_concepts(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT c.*, "
            "(SELECT COUNT(*) FROM visual_concept_embeddings e WHERE e.concept_id = c.id) "
            "AS examples_count "
            "FROM visual_concepts c ORDER BY c.last_accessed DESC"
        ).fetchall()

    # ── Embedding-row operations (mapeamento embedding_id → concept_id) ──

    def insert_embedding(self, concept_id: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO visual_concept_embeddings (concept_id, created_at) VALUES (?, ?)",
                (concept_id, time.time()),
            )
            return cur.lastrowid

    def get_concept_id_by_embedding(self, embedding_id: int) -> Optional[int]:
        row = self._conn.execute(
            "SELECT concept_id FROM visual_concept_embeddings WHERE id = ?",
            (embedding_id,),
        ).fetchone()
        return row["concept_id"] if row else None

    def get_embedding_ids_by_concept(self, concept_id: int) -> list[int]:
        rows = self._conn.execute(
            "SELECT id FROM visual_concept_embeddings WHERE concept_id = ?", (concept_id,)
        ).fetchall()
        return [r["id"] for r in rows]

    def count_examples(self, concept_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM visual_concept_embeddings WHERE concept_id = ?",
            (concept_id,),
        ).fetchone()[0]


# ── NEW: Dicionário de Rostos ──────────────────────────────────────────────────

class FaceDictDB:
    """
    Persiste as pessoas cadastradas pro reconhecimento facial: uma pessoa
    tem N embeddings de exemplo (um por rosto registrado — permite
    reconhecer o mesmo rosto em ângulos/luz diferentes).

    Os embeddings em si moram no LanceDB (`fd_index`); aqui só ficam o nome
    e o mapeamento embedding_id → person_id. `memory_id` é OPCIONAL (default
    NULL): só é preenchido quando o cadastro pede link_to_memory — reconhecimento
    facial não precisa, por padrão, de descrição gravada na memória geral, mas o
    link dá ao rosto um nó no grafo Hebbiano.
    """

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS face_people (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name   TEXT    NOT NULL,
                person_key    TEXT    NOT NULL UNIQUE,   -- nome normalizado (lower/strip)
                description   TEXT    NOT NULL DEFAULT '',  -- quem é a pessoa (relação/contexto)
                source        TEXT    NOT NULL DEFAULT 'vision_pipeline',
                confidence    REAL    NOT NULL DEFAULT 1.0,
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_fp_key ON face_people(person_key);

            CREATE TABLE IF NOT EXISTS face_embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id  INTEGER NOT NULL,
                created_at REAL    NOT NULL,
                FOREIGN KEY (person_id) REFERENCES face_people(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_fe_person ON face_embeddings(person_id);
        """)
        # Migração leve: bancos criados antes deste campo existir não têm a
        # coluna `description` — adiciona se estiver faltando, sem quebrar
        # instalações já em uso.
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(face_people)")}
        if "description" not in cols:
            self._conn.execute("ALTER TABLE face_people ADD COLUMN description TEXT NOT NULL DEFAULT ''")
        # NEW: link opcional com a memória de longo prazo (nó no grafo Hebbiano)
        if "memory_id" not in cols:
            self._conn.execute("ALTER TABLE face_people ADD COLUMN memory_id INTEGER DEFAULT NULL")

    @staticmethod
    def _normalize_key(name: str) -> str:
        return re.sub(r"\s+", " ", name.strip().lower())

    # ── Person operations ──

    def insert_person(
        self, person_name: str, description: str, source: str, confidence: float,
        memory_id: Optional[int] = None,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO face_people "
                "(person_name, person_key, description, source, confidence, memory_id, "
                "created_at, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (person_name, self._normalize_key(person_name), description, source,
                 confidence, memory_id, now, now),
            )
            return cur.lastrowid

    def set_memory_id(self, person_id: int, memory_id: Optional[int]):
        with self._lock:
            self._conn.execute(
                "UPDATE face_people SET memory_id = ? WHERE id = ?", (memory_id, person_id)
            )

    def get_by_name(self, person_name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM face_people WHERE person_key = ?",
            (self._normalize_key(person_name),),
        ).fetchone()

    def get_person_by_id(self, person_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM face_people WHERE id = ?", (person_id,)
        ).fetchone()

    def update_description(self, person_id: int, description: str):
        """Atualiza/edita a descrição de uma pessoa já cadastrada. Chamado
        quando `person_name` já existe e um `description` não-vazio é
        enviado num novo /face-dict/write (ex.: cadastrando mais um
        exemplo de rosto e aproveitando pra corrigir/completar o texto)."""
        with self._lock:
            self._conn.execute(
                "UPDATE face_people SET description = ? WHERE id = ?",
                (description, person_id),
            )

    def update_access(self, person_id: int):
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE face_people SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    (time.time(), person_id),
                )
        except sqlite3.OperationalError:
            pass

    def delete_person(self, person_id: int) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM face_people WHERE id = ?", (person_id,))
            return cur.rowcount

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM face_people").fetchone()[0]

    def list_people(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM face_embeddings e WHERE e.person_id = p.id) "
            "AS examples_count "
            "FROM face_people p ORDER BY p.last_accessed DESC"
        ).fetchall()

    # ── Embedding-row operations (mapeamento embedding_id → person_id) ──

    def insert_embedding(self, person_id: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO face_embeddings (person_id, created_at) VALUES (?, ?)",
                (person_id, time.time()),
            )
            return cur.lastrowid

    def get_person_id_by_embedding(self, embedding_id: int) -> Optional[int]:
        row = self._conn.execute(
            "SELECT person_id FROM face_embeddings WHERE id = ?",
            (embedding_id,),
        ).fetchone()
        return row["person_id"] if row else None

    def get_embedding_ids_by_person(self, person_id: int) -> list[int]:
        rows = self._conn.execute(
            "SELECT id FROM face_embeddings WHERE person_id = ?", (person_id,)
        ).fetchall()
        return [r["id"] for r in rows]

    def count_examples(self, person_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE person_id = ?",
            (person_id,),
        ).fetchone()[0]


# ── NEW: Dicionário de Voz ─────────────────────────────────────────────────────

class VoiceDictDB:
    """
    Persiste as pessoas cadastradas pela identificação de locutor: uma
    pessoa tem N embeddings de exemplo (um por frase falada registrada —
    permite reconhecer a mesma voz em condições de captação diferentes).

    Os embeddings em si moram no FAISS (`vo_index`); aqui ficam o nome, a
    descrição, o `memory_id` (link para a memória de longo prazo onde a
    descrição também foi gravada) e o mapeamento embedding_id → person_id.
    Estrutura idêntica à FaceDictDB, com a coluna extra `memory_id`.
    """

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS voice_people (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name   TEXT    NOT NULL,
                person_key    TEXT    NOT NULL UNIQUE,   -- nome normalizado (lower/strip)
                description   TEXT    NOT NULL DEFAULT '',  -- quem é a pessoa (relação/contexto)
                source        TEXT    NOT NULL DEFAULT 'voice_pipeline',
                confidence    REAL    NOT NULL DEFAULT 1.0,
                memory_id     INTEGER,                    -- FK lógica p/ memories.id
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_vp_key ON voice_people(person_key);

            CREATE TABLE IF NOT EXISTS voice_embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id  INTEGER NOT NULL,
                created_at REAL    NOT NULL,
                FOREIGN KEY (person_id) REFERENCES voice_people(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_ve_person ON voice_embeddings(person_id);
        """)

    @staticmethod
    def _normalize_key(name: str) -> str:
        return re.sub(r"\s+", " ", name.strip().lower())

    # ── Person operations ──

    def insert_person(self, person_name: str, description: str, source: str,
                      confidence: float, memory_id: Optional[int]) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO voice_people "
                "(person_name, person_key, description, source, confidence, memory_id, "
                "created_at, last_accessed) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (person_name, self._normalize_key(person_name), description, source,
                 confidence, memory_id, now, now),
            )
            return cur.lastrowid

    def get_by_name(self, person_name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM voice_people WHERE person_key = ?",
            (self._normalize_key(person_name),),
        ).fetchone()

    def get_person_by_id(self, person_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM voice_people WHERE id = ?", (person_id,)
        ).fetchone()

    def update_description(self, person_id: int, description: str):
        """Atualiza/edita a descrição de uma pessoa já cadastrada."""
        with self._lock:
            self._conn.execute(
                "UPDATE voice_people SET description = ? WHERE id = ?",
                (description, person_id),
            )

    def update_access(self, person_id: int):
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE voice_people SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    (time.time(), person_id),
                )
        except sqlite3.OperationalError:
            pass

    def delete_person(self, person_id: int) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM voice_people WHERE id = ?", (person_id,))
            return cur.rowcount

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM voice_people").fetchone()[0]

    def list_people(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM voice_embeddings e WHERE e.person_id = p.id) "
            "AS examples_count "
            "FROM voice_people p ORDER BY p.last_accessed DESC"
        ).fetchall()

    # ── Embedding-row operations (mapeamento embedding_id → person_id) ──

    def insert_embedding(self, person_id: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO voice_embeddings (person_id, created_at) VALUES (?, ?)",
                (person_id, time.time()),
            )
            return cur.lastrowid

    def get_person_id_by_embedding(self, embedding_id: int) -> Optional[int]:
        row = self._conn.execute(
            "SELECT person_id FROM voice_embeddings WHERE id = ?",
            (embedding_id,),
        ).fetchone()
        return row["person_id"] if row else None

    def get_embedding_ids_by_person(self, person_id: int) -> list[int]:
        rows = self._conn.execute(
            "SELECT id FROM voice_embeddings WHERE person_id = ?", (person_id,)
        ).fetchall()
        return [r["id"] for r in rows]

    def count_examples(self, person_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM voice_embeddings WHERE person_id = ?",
            (person_id,),
        ).fetchone()[0]


# ── NEW: Unificação — PeopleDB (Card de Pessoa) ────────────────────────────────

class PeopleDB:
    """
    Persiste as pessoas cadastradas em um único "card" (People Card),
    unificando os dicionários de voz (VoiceDictDB) e de rosto (FaceDictDB).

    Uma pessoa tem:
    - Metadados ricos (nome completo, descrição, gostos, religião, etc.) na
      tabela `people` (o card em si).
    - N embeddings de voz (CAM++ etc.) na tabela `voice_embeddings`.
    - N embeddings de rosto (EdgeFace etc.) na tabela `face_embeddings`.
    - Ambos os conjuntos de embeddings apontam para o mesmo `person_id`.

    Os vetores em si moram nos índices vetoriais (LanceDB/FAISS); aqui fica
    o mapeamento embedding_id → person_id para ambos os tipos.
    """

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS people (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name   TEXT    NOT NULL,
                person_key    TEXT    NOT NULL UNIQUE,   -- nome normalizado (lower/strip)
                description   TEXT    NOT NULL DEFAULT '',  -- quem é a pessoa (relação/contexto)
                likes         TEXT    NOT NULL DEFAULT '',  -- gostos/preferências
                religion      TEXT    NOT NULL DEFAULT '',  -- crenças/religião
                additional_info TEXT  NOT NULL DEFAULT '',  -- informações adicionais
                source        TEXT    NOT NULL DEFAULT 'people_card',
                confidence    REAL    NOT NULL DEFAULT 1.0,
                memory_id     INTEGER,                    -- FK lógica p/ memories.id
                created_at    REAL    NOT NULL,
                last_accessed REAL    NOT NULL,
                access_count  INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_p_key ON people(person_key);

            -- NEW: card de identidade da própria assistente (Alpha) —
            -- SINGLETON (id=1 check): uma linha por instância. Mesmo desenho
            -- do card de pessoa (nome/descrição/extras + memory_id p/ a
            -- memória de identidade LT) — é essa memória que dá à Alpha o nó
            -- no grafo Hebbiano (aresta identity_memory no viewer).
            CREATE TABLE IF NOT EXISTS identity (
                id              INTEGER PRIMARY KEY CHECK (id = 1),
                name            TEXT    NOT NULL DEFAULT 'Alpha',
                description     TEXT    NOT NULL DEFAULT '',  -- quem é a Alpha
                roles           TEXT    NOT NULL DEFAULT '',  -- papéis/valores
                additional_info TEXT    NOT NULL DEFAULT '',  -- informações extras
                memory_id       INTEGER,                    -- FK lógica p/ memories.id
                source          TEXT    NOT NULL DEFAULT 'identity',
                created_at      REAL    NOT NULL,
                updated_at      REAL    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS voice_embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id  INTEGER NOT NULL,
                created_at REAL    NOT NULL,
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_ve_person ON voice_embeddings(person_id);

            CREATE TABLE IF NOT EXISTS face_embeddings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id  INTEGER NOT NULL,
                created_at REAL    NOT NULL,
                FOREIGN KEY (person_id) REFERENCES people(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_fe_person ON face_embeddings(person_id);
        """)

    @staticmethod
    def _normalize_key(name: str) -> str:
        return re.sub(r"\s+", " ", name.strip().lower())

    # ── Person operations ──

    def insert_person(
        self, person_name: str, description: str = "", likes: str = "",
        religion: str = "", additional_info: str = "",
        source: str = "people_card", confidence: float = 1.0,
        memory_id: Optional[int] = None,
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO people "
                "(person_name, person_key, description, likes, religion, additional_info, "
                "source, confidence, memory_id, created_at, last_accessed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (person_name, self._normalize_key(person_name), description, likes,
                 religion, additional_info, source, confidence, memory_id, now, now),
            )
            return cur.lastrowid

    def set_memory_id(self, person_id: int, memory_id: Optional[int]):
        with self._lock:
            self._conn.execute(
                "UPDATE people SET memory_id = ? WHERE id = ?", (memory_id, person_id)
            )

    def get_by_name(self, person_name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM people WHERE person_key = ?",
            (self._normalize_key(person_name),),
        ).fetchone()

    def get_person_by_id(self, person_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM people WHERE id = ?", (person_id,)
        ).fetchone()

    def update_card(
        self, person_id: int, description: Optional[str] = None,
        likes: Optional[str] = None, religion: Optional[str] = None,
        additional_info: Optional[str] = None, person_name: Optional[str] = None,
    ):
        """Atualiza campos do card de pessoa. Apenas campos não-nulos são alterados.
        Permite editar o card sem precisar mandar um novo embedding."""
        with self._lock:
            updates = []
            params = []
            if person_name is not None and person_name.strip():
                updates.append("person_name = ?, person_key = ?")
                params.extend([person_name.strip(), self._normalize_key(person_name)])
            if description is not None:
                updates.append("description = ?")
                params.append(description)
            if likes is not None:
                updates.append("likes = ?")
                params.append(likes)
            if religion is not None:
                updates.append("religion = ?")
                params.append(religion)
            if additional_info is not None:
                updates.append("additional_info = ?")
                params.append(additional_info)
            if not updates:
                return
            params.append(person_id)
            self._conn.execute(
                f"UPDATE people SET {', '.join(updates)} WHERE id = ?", params
            )

    def update_access(self, person_id: int):
        try:
            with self._lock:
                self._conn.execute(
                    "UPDATE people SET access_count = access_count + 1, "
                    "last_accessed = ? WHERE id = ?",
                    (time.time(), person_id),
                )
        except sqlite3.OperationalError:
            pass

    def delete_person(self, person_id: int) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
            return cur.rowcount

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]

    def list_people(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT p.*, "
            "(SELECT COUNT(*) FROM voice_embeddings e WHERE e.person_id = p.id) "
            "AS voice_examples_count, "
            "(SELECT COUNT(*) FROM face_embeddings f WHERE f.person_id = p.id) "
            "AS face_examples_count "
            "FROM people p ORDER BY p.last_accessed DESC"
        ).fetchall()

    # ── NEW: Identity (card singleton da própria assistente — Alpha) ──
    #
    # Mesma idéia do card de pessoa, mas com UMA linha só (id=1, CHECK na
    # tabela): quem é a própria assistente. memory_id aponta pra memória LT
    # de identidade (source="identity") que ancora o nó no grafo.

    def get_identity(self) -> Optional[sqlite3.Row]:
        return self._conn.execute("SELECT * FROM identity WHERE id = 1").fetchone()

    def insert_identity(
        self, name: str = "Alpha", description: str = "", roles: str = "",
        additional_info: str = "", source: str = "identity",
        memory_id: Optional[int] = None,
    ) -> None:
        """Cria o card singleton. `OR IGNORE` + id=1 explícito: corrida com
        outro writer (seed × edit) não sobrescreve o card existente."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO identity "
                "(id, name, description, roles, additional_info, memory_id, "
                " source, created_at, updated_at) "
                "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)",
                (name, description, roles, additional_info, memory_id,
                 source, now, now),
            )

    def update_identity(
        self, name: Optional[str] = None, description: Optional[str] = None,
        roles: Optional[str] = None, additional_info: Optional[str] = None,
    ) -> None:
        """Atualiza campos do card singleton. Apenas campos não-nulos são
        alterados (mesmo contrato do update_card — string vazia limpa)."""
        with self._lock:
            updates, params = [], []
            if name is not None and name.strip():
                updates.append("name = ?")
                params.append(name.strip())
            if description is not None:
                updates.append("description = ?")
                params.append(description)
            if roles is not None:
                updates.append("roles = ?")
                params.append(roles)
            if additional_info is not None:
                updates.append("additional_info = ?")
                params.append(additional_info)
            if not updates:
                return
            updates.append("updated_at = ?")
            params.append(time.time())
            self._conn.execute(
                f"UPDATE identity SET {', '.join(updates)} WHERE id = 1", params
            )

    def set_identity_memory_id(self, memory_id: Optional[int]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE identity SET memory_id = ?, updated_at = ? WHERE id = 1",
                (memory_id, time.time()),
            )

    # ── Embedding-row operations (mapeamento embedding_id → person_id) ──

    def insert_embedding(self, person_id: int, kind: str) -> int:
        """Insere um embedding de voz ('voice') ou de rosto ('face') na tabela
        correspondente, ambos apontando para o mesmo person_id."""
        table = "voice_embeddings" if kind == "voice" else "face_embeddings"
        with self._lock:
            cur = self._conn.execute(
                f"INSERT INTO {table} (person_id, created_at) VALUES (?, ?)",
                (person_id, time.time()),
            )
            return cur.lastrowid

    def get_person_id_by_embedding(self, embedding_id: int, kind: str) -> Optional[int]:
        table = "voice_embeddings" if kind == "voice" else "face_embeddings"
        row = self._conn.execute(
            f"SELECT person_id FROM {table} WHERE id = ?",
            (embedding_id,),
        ).fetchone()
        return row["person_id"] if row else None

    def get_embedding_ids_by_person(self, person_id: int, kind: str) -> list[int]:
        table = "voice_embeddings" if kind == "voice" else "face_embeddings"
        rows = self._conn.execute(
            f"SELECT id FROM {table} WHERE person_id = ?", (person_id,)
        ).fetchall()
        return [r["id"] for r in rows]

    def count_examples(self, person_id: int, kind: str) -> int:
        table = "voice_embeddings" if kind == "voice" else "face_embeddings"
        return self._conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE person_id = ?",
            (person_id,),
        ).fetchone()[0]


# ── NEW: Banco de tools (RAG de tool selection) ────────────────────────────────

class ToolsDB(EdgeGraphMixin):
    """
    Registro das tools expostas ao LLM. Cada tool tem N vetores no LanceDB
    (`tl_index`, memory_type="tool"): 1 do "documento" (nome + descrição), 1 por
    exemplo de query fornecido no cadastro (kind="example") e 1 por query real
    aprendida com o uso (kind="learned"). A busca faz max-pooling por tool.

    O grafo de co-uso vive aqui mesmo (tabela `tool_edges`, mesma lógica de
    arestas tipadas do grafo Hebbiano de memórias): temporal_precedence captura
    sequências (listar → ler → editar) e co_activation, tools usadas juntas.
    """
    EDGE_TABLE = "tool_edges"
    GRAPH_LABEL = "tools"

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS tools (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT    NOT NULL,
                name_key    TEXT    NOT NULL UNIQUE,
                description TEXT    NOT NULL,
                is_core     INTEGER NOT NULL DEFAULT 0,
                doc_hash    TEXT    NOT NULL,
                created_at  REAL    NOT NULL,
                last_used   REAL,
                use_count   INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS tool_vectors (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_id    INTEGER NOT NULL,
                kind       TEXT    NOT NULL,      -- doc | example | learned
                text       TEXT    NOT NULL,
                created_at REAL    NOT NULL,
                FOREIGN KEY (tool_id) REFERENCES tools(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_tv_tool ON tool_vectors(tool_id);
            CREATE TABLE IF NOT EXISTS tool_tips (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                tool_id    INTEGER NOT NULL,
                text       TEXT    NOT NULL,
                active     INTEGER NOT NULL DEFAULT 1,
                created_at REAL    NOT NULL,
                FOREIGN KEY (tool_id) REFERENCES tools(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_ttips_tool ON tool_tips(tool_id);
        """)
        self._create_edge_table()

    @staticmethod
    def _normalize_key(name: str) -> str:
        return re.sub(r"\s+", " ", name.strip().lower())

    # ── Tools ──
    def insert_tool(self, name: str, description: str, is_core: bool, doc_hash: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO tools (name, name_key, description, is_core, doc_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (name, self._normalize_key(name), description, int(is_core), doc_hash, time.time()),
            )
            return cur.lastrowid

    def update_tool(self, tool_id: int, description: str, is_core: bool, doc_hash: str):
        with self._lock:
            self._conn.execute(
                "UPDATE tools SET description = ?, is_core = ?, doc_hash = ? WHERE id = ?",
                (description, int(is_core), doc_hash, tool_id),
            )

    def set_core(self, tool_id: int, is_core: bool):
        with self._lock:
            self._conn.execute("UPDATE tools SET is_core = ? WHERE id = ?", (int(is_core), tool_id))

    def get_by_name(self, name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM tools WHERE name_key = ?", (self._normalize_key(name),)
        ).fetchone()

    def get_by_ids(self, ids: list[int]) -> list[sqlite3.Row]:
        if not ids:
            return []
        ph = ",".join("?" * len(ids))
        return self._conn.execute(f"SELECT * FROM tools WHERE id IN ({ph})", list(ids)).fetchall()

    def list_tools(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT t.*, (SELECT COUNT(*) FROM tool_vectors v WHERE v.tool_id = t.id) "
            "AS vectors_count FROM tools t ORDER BY t.name"
        ).fetchall()

    def list_core(self) -> list[sqlite3.Row]:
        return self._conn.execute("SELECT * FROM tools WHERE is_core = 1").fetchall()

    def mark_used(self, tool_ids: list[int]):
        if not tool_ids:
            return
        now = time.time()
        with self._lock:
            self._conn.executemany(
                "UPDATE tools SET use_count = use_count + 1, last_used = ? WHERE id = ?",
                [(now, tid) for tid in tool_ids],
            )

    def delete_tool(self, tool_id: int) -> int:
        """Apaga a tool (vetores em cascata) e todas as arestas dela."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM tools WHERE id = ?", (tool_id,))
            self._conn.execute(
                "DELETE FROM tool_edges WHERE memory_id_a = ? OR memory_id_b = ?",
                (tool_id, tool_id),
            )
            return cur.rowcount

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM tools").fetchone()[0]

    # ── Tool Tips (dicas de execução gravadas pelo modelo — ver memory_ops_tips) ──
    def tips_active_for_tools(self, name_keys: list[str]) -> list[sqlite3.Row]:
        """Dicas ATIVAS das tools pedidas (batch, mais antigas primeiro — ids
        estáveis na exibição). Linhas com `name` da tool (JOIN) para o handler
        montar o dicionário graph_name → [tips]."""
        if not name_keys:
            return []
        ph = ",".join("?" * len(name_keys))
        return self._conn.execute(
            f"SELECT tt.id AS tip_id, tt.text, tt.created_at, t.name, "
            f"t.last_used, t.use_count "
            f"FROM tool_tips tt JOIN tools t ON t.id = tt.tool_id "
            f"WHERE t.name_key IN ({ph}) AND tt.active = 1 "
            f"ORDER BY tt.created_at DESC, tt.id DESC",
            name_keys,
        ).fetchall()

    def tip_active_count(self, tool_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM tool_tips WHERE tool_id = ? AND active = 1",
            (tool_id,),
        ).fetchone()[0]

    def tip_insert(self, tool_id: int, text: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO tool_tips (tool_id, text, active, created_at) "
                "VALUES (?, ?, 1, ?)",
                (tool_id, text, time.time()),
            )
            return cur.lastrowid

    def tip_update_text(self, tip_id: int, text: str):
        with self._lock:
            self._conn.execute(
                "UPDATE tool_tips SET text = ? WHERE id = ?", (text, tip_id)
            )

    def tip_deactivate(self, tip_id: int) -> int:
        """Retratação (soft delete) — a linha fica para auditoria."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE tool_tips SET active = 0 WHERE id = ? AND active = 1",
                (tip_id,),
            )
            return cur.rowcount

    def tip_get(self, tip_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT tt.*, t.name AS tool_name FROM tool_tips tt "
            "JOIN tools t ON t.id = tt.tool_id WHERE tt.id = ?",
            (tip_id,),
        ).fetchone()

    # ── Vetores (mapeamento vector_id → tool_id) ──
    def insert_vector(self, tool_id: int, kind: str, text: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO tool_vectors (tool_id, kind, text, created_at) VALUES (?, ?, ?, ?)",
                (tool_id, kind, text, time.time()),
            )
            return cur.lastrowid

    def get_vector_ids(self, tool_id: int, kinds: Optional[tuple[str, ...]] = None) -> list[int]:
        if kinds:
            ph = ",".join("?" * len(kinds))
            rows = self._conn.execute(
                f"SELECT id FROM tool_vectors WHERE tool_id = ? AND kind IN ({ph})",
                (tool_id, *kinds),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id FROM tool_vectors WHERE tool_id = ?", (tool_id,)
            ).fetchall()
        return [r["id"] for r in rows]

    def get_tool_ids_by_vectors(self, vector_ids: list[int]) -> dict[int, int]:
        if not vector_ids:
            return {}
        ph = ",".join("?" * len(vector_ids))
        rows = self._conn.execute(
            f"SELECT id, tool_id FROM tool_vectors WHERE id IN ({ph})", list(vector_ids)
        ).fetchall()
        return {r["id"]: r["tool_id"] for r in rows}

    def get_vector_rows(self, vector_ids: list[int]) -> list[sqlite3.Row]:
        """Linhas (id, text) dos vetores pedidos — insumo do self-heal do
        índice vetorial (re-embedar exatamente o texto que sumiu do LanceDB,
        sem depender do doc atual da tool)."""
        if not vector_ids:
            return []
        ph = ",".join("?" * len(vector_ids))
        return self._conn.execute(
            f"SELECT id, text FROM tool_vectors WHERE id IN ({ph})", list(vector_ids)
        ).fetchall()

    def delete_vectors(self, vector_ids: list[int]):
        if not vector_ids:
            return
        ph = ",".join("?" * len(vector_ids))
        with self._lock:
            self._conn.execute(f"DELETE FROM tool_vectors WHERE id IN ({ph})", list(vector_ids))

    def count_learned(self, tool_id: int) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM tool_vectors WHERE tool_id = ? AND kind = 'learned'", (tool_id,)
        ).fetchone()[0]



# ── NEW: Banco de planos (macro/modelo) ────────────────────────────────────────

class PlansDB:
    """
    Persiste planos de execução híbridos (steps "macro" rodados por script/
    Playwright determinístico e steps "modelo" conduzidos pelo LLM).

    Cada plano é versionado: qualquer update incrementa `version` e grava
    `updated_at`. `corrections_json` acumula os seletores corrigidos pelo
    modelo em recuperação de falha de macro (chave = índice do step).

    Os steps e as correções ficam serializados em JSON — o formato completo
    (PlanStep etc.) é validado na camada Pydantic (memory_models.py), aqui é
    só storage. SQLite puro, mesmo padrão das demais DBs.
    """

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._lock = threading.Lock()  # ITEM 4 — ver comentário em MemoryDB
        self._create_tables()

    def close(self):
        """Fecha a conexão SQLite — usado ao remover/descartar um escopo de
        projeto (memory_state.close_scope). Silencioso."""
        try:
            self._conn.close()
        except Exception:
            pass

    def _create_tables(self):
        # ATENÇÃO: o índice idx_plans_person NÃO entra aqui — em bancos criados
        # antes do campo person_id existir, a tabela não é recriada (IF NOT
        # EXISTS) e o CREATE INDEX falharia com "no such column: person_id".
        # Ele é criado no fim deste método, DEPOIS da migração abaixo.
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS plans (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                name             TEXT    NOT NULL,
                name_key         TEXT    NOT NULL UNIQUE,  -- nome normalizado (lower/strip)
                description      TEXT    NOT NULL DEFAULT '',
                version          INTEGER NOT NULL DEFAULT 1,
                steps_json       TEXT    NOT NULL,         -- lista de PlanStep serializada
                corrections_json TEXT    NOT NULL DEFAULT '{}',  -- {step_index: seletor corrigido}
                person_id        INTEGER,                 -- NEW (people cards): card vinculado
                tools_json       TEXT    NOT NULL DEFAULT '[]',  -- NEW (tools ↔ planos): tool_ids
                created_at       REAL    NOT NULL,
                updated_at       REAL    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_plans_key ON plans(name_key);
        """)
        # ── NEW: migração leve — bancos criados antes de person_id/tools_json
        # existirem não têm as colunas; adiciona sem quebrar instalações em uso.
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(plans)")}
        if "person_id" not in cols:
            self._conn.execute("ALTER TABLE plans ADD COLUMN person_id INTEGER")
        # Índice criado SEMPRE aqui (coluna garantida acima): cobre tanto os
        # bancos novos (coluna nasce com a tabela) quanto os migrados.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_plans_person ON plans(person_id)"
        )
        if "tools_json" not in cols:
            self._conn.execute(
                "ALTER TABLE plans ADD COLUMN tools_json TEXT NOT NULL DEFAULT '[]'"
            )

    @staticmethod
    def _normalize_key(name: str) -> str:
        return re.sub(r"\s+", " ", name.strip().lower())

    def insert_plan(self, name: str, description: str, steps_json: str,
                    person_id: Optional[int] = None,
                    tools_json: str = "[]") -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO plans (name, name_key, description, steps_json, person_id, tools_json, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (name, self._normalize_key(name), description, steps_json,
                 person_id, tools_json, now, now),
            )
            return cur.lastrowid

    def get_by_name(self, name: str) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM plans WHERE name_key = ?", (self._normalize_key(name),)
        ).fetchone()

    def get_by_id(self, plan_id: int) -> Optional[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM plans WHERE id = ?", (plan_id,)
        ).fetchone()

    def update_plan(self, plan_id: int, description: Optional[str],
                    steps_json: Optional[str], corrections_json: Optional[str],
                    name: Optional[str] = None, person_id: Optional[int] = None,
                    tools_json: Optional[str] = None) -> int:
        """Atualiza o plano e incrementa a versão. Campos None preservam o
        valor atual. `name` renomeia o plano (name_key recalculado — a
        checagem de duplicidade fica na camada de handlers, sob o mesmo lock;
        aqui um UNIQUE violado ainda assim levanta sqlite3.IntegrityError).
        NEW (people cards / tools ↔ planos): `person_id` vincula o plano a um
        card de pessoa e `tools_json` regrava o conjunto de tool_ids usados
        pelos steps (None = mantém o atual).
        Retorna a nova versão (0 se o plano não existe)."""
        row = self._conn.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            return 0
        with self._lock:
            new_version = row["version"] + 1
            self._conn.execute(
                "UPDATE plans SET "
                "name            = ?, "
                "name_key        = ?, "
                "description      = ?, "
                "steps_json       = ?, "
                "corrections_json = ?, "
                "person_id        = ?, "
                "tools_json       = ?, "
                "version          = ?, "
                "updated_at       = ? "
                "WHERE id = ?",
                (
                    name if name is not None else row["name"],
                    self._normalize_key(name) if name is not None else row["name_key"],
                    description if description is not None else row["description"],
                    steps_json if steps_json is not None else row["steps_json"],
                    corrections_json if corrections_json is not None else row["corrections_json"],
                    person_id if person_id is not None else row["person_id"],
                    tools_json if tools_json is not None else row["tools_json"],
                    new_version,
                    time.time(),
                    plan_id,
                ),
            )
        return new_version

    def delete_plan(self, plan_id: int) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM plans WHERE id = ?", (plan_id,))
            return cur.rowcount

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0]

    def list_plans(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT id, name, description, version, created_at, updated_at "
            "FROM plans ORDER BY name"
        ).fetchall()


__all__ = [
    'FaceDictDB',
    'IndexedFilesDB',
    'MemoryDB',
    'PeopleDB',
    'PlansDB',
    'ShortTermDB',
    'ToolsDB',
    'VisualDictDB',
    'VoiceDictDB',
]
