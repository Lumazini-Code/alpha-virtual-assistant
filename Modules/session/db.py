# Alpha AI (AVA) — SQLite do session store
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "db" / "ava_sessions.db"


def default_db_path() -> Path:
    """Caminho do banco de sessões.

    Separado do banco de memória de propósito: migrações de sessão não podem
    arriscar o grafo/LanceDB. ``AVA_SESSION_DB_PATH`` permite apontar para
    outro volume em produção.
    """
    raw = os.getenv("AVA_SESSION_DB_PATH", "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_DB_PATH


def canonical_json(value: Any) -> str:
    """JSON canônico para hash/armazenamento determinístico."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class SessionDatabase:
    """Conexão SQLite única, serializada por um RLock.

    O volume de escrita é baixo (uma mensagem por step/tool), então um lock
    global é suficiente e evita surpresas de concorrência entre threads do
    uvicorn. Um lock por sessão pode ser adicionado se o volume crescer.
    """

    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path).expanduser() if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
            isolation_level=None,  # autocommit; transações explícitas abaixo
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._lock = threading.RLock()
        self._migrate()

    # ── schema ────────────────────────────────────────────────────────────
    def _migrate(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session (
                    id            TEXT PRIMARY KEY,
                    parent_id     TEXT,
                    project_id    TEXT,
                    person_id     INTEGER,
                    agent         TEXT,
                    model         TEXT,
                    title         TEXT,
                    time_created  REAL NOT NULL,
                    time_updated  REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_message (
                    id            TEXT PRIMARY KEY,
                    session_id    TEXT NOT NULL,
                    seq           INTEGER NOT NULL,
                    type          TEXT NOT NULL,
                    data          TEXT NOT NULL,
                    time_created  REAL NOT NULL,
                    UNIQUE(session_id, seq)
                );
                CREATE INDEX IF NOT EXISTS idx_msg_session_seq
                    ON session_message(session_id, seq);
                CREATE INDEX IF NOT EXISTS idx_msg_session_type
                    ON session_message(session_id, type);

                CREATE TABLE IF NOT EXISTS session_part (
                    message_id    TEXT NOT NULL,
                    ordinal       INTEGER NOT NULL,
                    type          TEXT NOT NULL,
                    data          TEXT NOT NULL,
                    PRIMARY KEY(message_id, ordinal)
                );

                CREATE TABLE IF NOT EXISTS session_blob (
                    hash          TEXT PRIMARY KEY,
                    data          BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_usage (
                    session_id    TEXT NOT NULL,
                    message_id    TEXT,
                    input_tokens  INTEGER,
                    output_tokens INTEGER,
                    cache_read    INTEGER,
                    cache_write   INTEGER,
                    cost          REAL,
                    time_created  REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_usage_session
                    ON session_usage(session_id, time_created);

                CREATE TABLE IF NOT EXISTS instruction_state (
                    session_id     TEXT PRIMARY KEY,
                    baseline_text  TEXT NOT NULL,
                    values_json    TEXT NOT NULL,
                    deltas_json    TEXT NOT NULL,
                    time_updated   REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS instruction_blob (
                    hash          TEXT PRIMARY KEY,
                    value         TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_job (
                    id            TEXT PRIMARY KEY,
                    parent_id     TEXT NOT NULL,
                    child_id      TEXT,
                    kind          TEXT NOT NULL,
                    status        TEXT NOT NULL,
                    description   TEXT,
                    error         TEXT,
                    time_created  REAL NOT NULL,
                    time_updated  REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_job_parent
                    ON session_job(parent_id, time_created);
                CREATE INDEX IF NOT EXISTS idx_job_status
                    ON session_job(status);

                CREATE TABLE IF NOT EXISTS session_task_state (
                    session_id    TEXT PRIMARY KEY,
                    task_id       TEXT NOT NULL,
                    data          TEXT NOT NULL,
                    time_created  REAL NOT NULL,
                    time_updated  REAL NOT NULL
                );

                -- Turno adiado (ex.: shell job em background): o orchestrator
                -- reagenda a continuação DESTE turno no próximo boot, a
                -- partir do histórico já persistido (termina em role=tool).
                CREATE TABLE IF NOT EXISTS session_resume (
                    session_id    TEXT PRIMARY KEY,
                    execution_id  TEXT,
                    data          TEXT NOT NULL,
                    attempts      INTEGER NOT NULL DEFAULT 0,
                    time_created  REAL NOT NULL,
                    time_updated  REAL NOT NULL
                );

                -- Job de shell em background (host_shell background=true):
                -- o processo vive no host (Manager); aqui fica só o vínculo
                -- sessão↔job para o watcher injetar o resultado no loop.
                CREATE TABLE IF NOT EXISTS shell_job (
                    job_id        TEXT PRIMARY KEY,
                    session_id    TEXT NOT NULL,
                    execution_id  TEXT,
                    command       TEXT NOT NULL,
                    cwd           TEXT,
                    status        TEXT NOT NULL DEFAULT 'running',
                    exit_code     INTEGER,
                    log_path      TEXT,
                    notified      INTEGER NOT NULL DEFAULT 0,
                    time_created  REAL NOT NULL,
                    time_updated  REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_shell_job_session
                    ON shell_job(session_id, status);

                -- Persona efetivamente usada em cada turno. Rede de
                -- segurança: uma reinstalação extrai o zip por cima e
                -- sobrescreve resource/persona.json com o texto
                -- do pacote; o boot recupera a última persona usada daqui.
                CREATE TABLE IF NOT EXISTS persona_history (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id    TEXT,
                    persona       TEXT NOT NULL,
                    time_created  REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_persona_time
                    ON persona_history(time_created);
                """
            )
            # Migração: origin ('desktop' | 'mobile') — sessão criada por um
            # turno vindo do celular. Guardado por PRAGMA table_info (ALTER em
            # coluna existente daria erro).
            cols = [r[1] for r in self._conn.execute("PRAGMA table_info(session)")]
            if "origin" not in cols:
                self._conn.execute(
                    "ALTER TABLE session ADD COLUMN origin TEXT NOT NULL DEFAULT 'desktop'"
                )

    # ── transações ────────────────────────────────────────────────────────
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    # ── consultas ─────────────────────────────────────────────────────────
    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def fetchone(self, sql: str, params: tuple | list = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple | list = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
