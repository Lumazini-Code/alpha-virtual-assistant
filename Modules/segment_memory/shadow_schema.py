"""Esquema de tabelas shadow para Estágio 1.

Estas tabelas vivem no MESMO arquivo SQLite (escopo geral) mas são
isoladas logicamente: o grafo real (memory_edges) NÃO é tocado.
"""

SHADOW_SQL = """
-- Segmentos shadow: cada segmento classificado ganha uma linha aqui.
-- Não é átomo de memória; torna-se átomo só se passar no funil de escrita.
CREATE TABLE IF NOT EXISTS segment_shadow (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    ordinal         INTEGER NOT NULL,
    text            TEXT NOT NULL,
    text_hash       TEXT NOT NULL,
    role            TEXT NOT NULL DEFAULT 'user',      -- user|assistant
    has_deictic     INTEGER NOT NULL DEFAULT 0,
    antecedent_id   INTEGER DEFAULT NULL,              -- FK para segment_shadow.id
    shadow_id       INTEGER DEFAULT NULL,              -- id atribuído na espinha
    created_at      REAL NOT NULL,
    UNIQUE(turn_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_seg_shadow_turn ON segment_shadow(turn_id);
CREATE INDEX IF NOT EXISTS idx_seg_shadow_turn_ord ON segment_shadow(turn_id, ordinal);

-- Átomos-pai por turno (source='segment:turn', forgettable=0)
-- Não entram no recall primário (filtrados por source).
-- Aqui só o id do átomo real; a tabela pai é memories.
-- Nada de tabela extra — o átomo-pai É um átomo em memories com source='segment:turn'.

-- Arestas shadow (não tocam memory_edges real)
CREATE TABLE IF NOT EXISTS segment_shadow_edges (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id       INTEGER NOT NULL,      -- segment_shadow.id
    target_id       INTEGER NOT NULL,      -- segment_shadow.id OU memories.id (pai)
    target_table    TEXT NOT NULL DEFAULT 'segment_shadow',  -- 'segment_shadow'|'memories'
    edge_type       TEXT NOT NULL,         -- part_of|temporal_precedence|context_of
    weight          REAL NOT NULL,
    created_at      REAL NOT NULL,
    UNIQUE(source_id, target_id, edge_type, target_table)
);
CREATE INDEX IF NOT EXISTS idx_sse_source ON segment_shadow_edges(source_id);
CREATE INDEX IF NOT EXISTS idx_sse_target ON segment_shadow_edges(target_id, target_table);

-- Decisões de veto (log para auditoria)
CREATE TABLE IF NOT EXISTS veto_decisions_shadow (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    segment_hash    TEXT NOT NULL,
    segment_text    TEXT NOT NULL,
    score           REAL,
    decided_at      REAL NOT NULL,
    reason          TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_veto_shadow_turn ON veto_decisions_shadow(turn_id, decided_at);

-- Ledger de uso shadow (separado do atom_usage real)
CREATE TABLE IF NOT EXISTS atom_usage_shadow (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id      INTEGER NOT NULL,      -- segment_shadow.id
    turn_id         TEXT NOT NULL,
    query           TEXT NOT NULL DEFAULT '',
    score           REAL DEFAULT NULL,
    match_type      TEXT NOT NULL DEFAULT '',
    role            TEXT NOT NULL DEFAULT 'surfaced',
    used_in_answer  INTEGER DEFAULT NULL,
    rank            INTEGER DEFAULT NULL,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_shadow_seg ON atom_usage_shadow(segment_id, created_at);
CREATE INDEX IF NOT EXISTS idx_usage_shadow_turn ON atom_usage_shadow(turn_id);
"""


def init_shadow_schema(db) -> None:
    """Executa o DDL shadow no mesmo arquivo SQLite do escopo geral."""
    # Remove comentários --... mas preserva estrutura do SQL
    import re
    sql = re.sub(r"--[^\n]*", "", SHADOW_SQL)
    # Junta linhas e divide por ;
    sql = " ".join(line.strip() for line in sql.splitlines())
    for stmt in sql.split(";"):
        stmt = stmt.strip()
        if stmt:
            db._conn.execute(stmt)