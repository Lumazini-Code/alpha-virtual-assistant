# Alpha AI (AVA) — Livros: ingestão e leitura da Alpha
# Copyright (C) 2026  Felipe Lumazini
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
from __future__ import annotations

"""
memory_books.py — Sistema de leitura de livros da Alpha.

Um livro importado (Markdown) é segmentado respeitando títulos, e cada
chunk vira um átomo de longo prazo (source='book') no grafo Hebbiano.
A espinha livro → seção → chunk usa arestas estruturais sem decay
(contains/part_of) e temporal_precedence entre chunks vizinhos, então a
estrutura do livro nunca é podada por inatividade. Indexar não é ler:
chunk recém-importado nasce com confidence baixa; a ativação forte vem da
leitura deliberada (Etapa 2, tools book_read*), registrada em
book_reading_events.

O texto-fonte é o Markdown importado: book_chunks guarda apenas posição
(char_start/char_end) e o memory_id do átomo. Sem vetor, o chunk continua
recuperável por leitura manual sequencial.
"""

import asyncio
import hashlib
import re
import time
from typing import Optional

from memory_config import (
    BOOKS_ENABLED,
    BOOK_CHUNK_CONFIDENCE,
    BOOK_CHUNK_TTL_DAYS,
    BOOK_MAX_CHUNKS,
    BOOK_MAX_CONTENT_SIZE,
    BOOK_READ_BOOST,
    BOOK_STRUCT_CONFIDENCE,
    EDGE_CONTAINS,
    EDGE_PART_OF,
    EDGE_TEMPORAL,
    log,
)
from memory_models import (
    BookChunkOut,
    BookImportRequest,
    BookImportResponse,
    BookListResponse,
    BookOut,
    BookReadChunk,
    BookMarkRequest,
    BookMarkResponse,
    BookReadRequest,
    BookReadResponse,
    BookSectionOut,
    MemoryToolError,
)
from memory_state import state
from memory_vector import _chunk_text

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^\s*(`{3}|~{3})")


def _db_for(scope: Optional[str] = None):
    name = (scope or "").strip()
    if name:
        sc = state.scopes.get(name)
        if sc is not None:
            return sc.lt_db
    return state.scope.lt_db


def _index_for(scope: Optional[str] = None):
    name = (scope or "").strip()
    if name:
        sc = state.scopes.get(name)
        if sc is not None:
            return sc.lt_index
    return state.scope.lt_index


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _insert_atom(db, text: str, confidence: float, forgettable: bool,
                 ttl_days=None) -> int:
    """Insere o átomo ou reutiliza o existente com o mesmo texto.

    Dois livros podem compartilhar um chunk idêntico (epígrafe, sumário):
    o nó é o mesmo no grafo — reutilizar é semanticamente correto e evita
    colidir no text_hash único de memories.
    """
    h = _sha256(text)
    with db._lock:
        row = db._conn.execute(
            "SELECT id FROM memories WHERE text_hash = ?", (h,)).fetchone()
    if row is not None:
        return int(row["id"])
    return db.insert(text, source="book", confidence=confidence,
                     forgettable=forgettable, ttl_days=ttl_days)


def _parse_sections(content: str) -> list[dict]:
    """Seções do Markdown por títulos ATX, com offsets de caractere.

    Retorna [{level, title, char_start, char_end}] em ordem. Texto antes do
    primeiro título vira uma seção implícita de nível 1 sem título.
    """
    lines = content.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    heads: list[tuple[int, int, str]] = []
    in_fence = False
    for i, ln in enumerate(lines):
        if _FENCE_RE.match(ln):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(ln.rstrip("\r\n"))
        if m:
            heads.append((offsets[i], len(m.group(1)), m.group(2).strip()))
    sections: list[dict] = []
    if not heads or heads[0][0] > 0:
        end = heads[0][0] if heads else len(content)
        if content[:end].strip():
            sections.append({"level": 1, "title": "", "char_start": 0, "char_end": end})
    for j, (start, level, title) in enumerate(heads):
        end = heads[j + 1][0] if j + 1 < len(heads) else len(content)
        sections.append({"level": level, "title": title,
                         "char_start": start, "char_end": end})
    return sections


def _section_parents(sections: list[dict]) -> list[Optional[int]]:
    """parent = índice da seção anterior de nível menor (pilha por nível)."""
    parents: list[Optional[int]] = []
    stack: list[tuple[int, int]] = []
    for idx, sec in enumerate(sections):
        level = int(sec["level"])
        while stack and stack[-1][0] >= level:
            stack.pop()
        parents.append(stack[-1][1] if stack else None)
        stack.append((level, idx))
    return parents


def _chunks_in_range(content: str, start: int, end: int) -> list[dict]:
    """Chunks de _chunk_text restritos a [start, end), com offsets absolutos."""
    segment = content[start:end]
    if not segment.strip():
        return []
    out = []
    for c in _chunk_text(segment):
        out.append({
            "text": c["text"],
            "char_start": start + int(c.get("char_start", 0)),
            "char_end": start + int(c.get("char_end", 0)),
        })
    return out


def _row_to_section(row) -> BookSectionOut:
    return BookSectionOut(
        section_id=int(row["id"]),
        parent_id=row["parent_id"],
        level=int(row["level"] or 1),
        title=row["title"] or "",
        ordinal=int(row["ordinal"] or 0),
        chunk_start=0,
        chunk_end=0,
        memory_id=row["memory_id"],
    )


def _book_row(db, row, scope: Optional[str] = None,
              include_sections: bool = False) -> BookOut:
    sections: list[BookSectionOut] = []
    if include_sections:
        sec_rows = db._conn.execute(
            "SELECT * FROM book_sections WHERE book_id = ? ORDER BY ordinal",
            (row["id"],),
        ).fetchall()
        ranges = db._conn.execute(
            "SELECT section_id, MIN(ordinal) AS lo, MAX(ordinal) AS hi "
            "FROM book_chunks WHERE book_id = ? GROUP BY section_id",
            (row["id"],),
        ).fetchall()
        by_sec = {int(r["section_id"]): (int(r["lo"]), int(r["hi"]))
                  for r in ranges if r["section_id"] is not None}
        for sr in sec_rows:
            s = _row_to_section(sr)
            lo_hi = by_sec.get(s.section_id)
            if lo_hi:
                s.chunk_start, s.chunk_end = lo_hi
            sections.append(s)
    return BookOut(
        book_id=int(row["id"]),
        title=row["title"] or "",
        author=row["author"] or "",
        source_path=row["source_path"],
        content_hash=row["content_hash"] or "",
        chunk_count=int(row["chunk_count"] or 0),
        section_count=int(row["section_count"] or 0),
        memory_id=row["memory_id"],
        scope=scope,
        sections=sections,
    )


async def _embed_atom(memory_id: int, text: str, scope: Optional[str] = None) -> None:
    """Indexa o átomo no LanceDB do escopo. Nunca levanta (best-effort)."""
    try:
        idx = _index_for(scope)
        if idx is None or state.embed_engine is None:
            return
        emb = await state.embed_engine.embed_passage_one(text)

        def _upsert():
            idx.remove_ids({int(memory_id)})
            idx.add(emb, int(memory_id))

        await asyncio.get_running_loop().run_in_executor(None, _upsert)
    except Exception as e:
        log.debug(f"Livro: embedding do átomo #{memory_id} ignorado ({type(e).__name__}: {e})")


async def book_import(req: BookImportRequest) -> BookImportResponse:
    if not BOOKS_ENABLED:
        return BookImportResponse(stored=False, reason="books_disabled")
    title = (req.title or "").strip()
    content = req.content or ""
    if not title:
        return BookImportResponse(stored=False, reason="missing_title")
    if not content.strip():
        return BookImportResponse(stored=False, reason="empty_content")
    if len(content) > BOOK_MAX_CONTENT_SIZE:
        return BookImportResponse(
            stored=False,
            reason=f"content_too_large:{len(content)}>{BOOK_MAX_CONTENT_SIZE}",
        )

    db = _db_for(req.scope)
    content_hash = _sha256(content)
    now = time.time()

    sections = _parse_sections(content)
    parents = _section_parents(sections)

    per_section: list[list[dict]] = []
    total = 0
    for sec in sections:
        chunks = _chunks_in_range(content, sec["char_start"], sec["char_end"])
        per_section.append(chunks)
        total += len(chunks)
    if total == 0:
        return BookImportResponse(stored=False, reason="no_chunks")
    if total > BOOK_MAX_CHUNKS:
        return BookImportResponse(
            stored=False, reason=f"too_many_chunks:{total}>{BOOK_MAX_CHUNKS}")

    # Idempotência: mesmo conteúdo já importado neste escopo → devolve o
    # livro existente em vez de colidir no text_hash único dos átomos.
    def _existing():
        with db._lock:
            return db._conn.execute(
                "SELECT id, chunk_count, section_count FROM books"
                " WHERE content_hash = ? ORDER BY id LIMIT 1",
                (content_hash,)).fetchone()

    existing = await asyncio.get_running_loop().run_in_executor(None, _existing)
    if existing is not None:
        return BookImportResponse(
            stored=True, book_id=int(existing["id"]),
            reason="already_imported",
            chunk_count=int(existing["chunk_count"] or 0),
            section_count=int(existing["section_count"] or 0))

    def _insert_all() -> tuple[int, int, list[int]]:
        # Sem lock externo nem BEGIN manual: db.insert/upsert_edge já pegam
        # db._lock (threading.Lock não-reentrante) por escrita — segurar o
        # lock aqui deadlockaria. A conexão é autocommit (isolation_level=None).
        if True:
                cur = db._conn.execute(
                    "INSERT INTO books (title, author, source_path, content_hash,"
                    " memory_id, chunk_count, section_count, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)",
                    (title, req.author or "", req.source_path, content_hash,
                     total, len(sections), now, now),
                )
                book_id = int(cur.lastrowid)

                book_mem = _insert_atom(
                    db, f"Livro: {title}" + (f" — {req.author}" if req.author else ""),
                    confidence=BOOK_STRUCT_CONFIDENCE, forgettable=False,
                )
                db._conn.execute(
                    "UPDATE books SET memory_id = ? WHERE id = ?", (book_mem, book_id))

                section_mem: list[int] = []
                section_ids: list[int] = []
                for idx, sec in enumerate(sections):
                    label = sec["title"] or f"Seção {idx + 1}"
                    mem_id = _insert_atom(
                        db, f"{title} — {label}",
                        confidence=BOOK_STRUCT_CONFIDENCE, forgettable=False,
                    )
                    cur = db._conn.execute(
                        "INSERT INTO book_sections (book_id, parent_id, level,"
                        " title, ordinal, memory_id, char_start, char_end)"
                        " VALUES (?, NULL, ?, ?, ?, ?, ?, ?)",
                        (book_id, int(sec["level"]), sec["title"], idx, mem_id,
                         sec["char_start"], sec["char_end"]),
                    )
                    section_ids.append(int(cur.lastrowid))
                    section_mem.append(mem_id)

                for idx, parent_idx in enumerate(parents):
                    if parent_idx is None:
                        continue
                    db._conn.execute(
                        "UPDATE book_sections SET parent_id = ? WHERE id = ?",
                        (section_ids[parent_idx], section_ids[idx]),
                    )

                chunk_rows: list[tuple[int, int, int, int, int]] = []
                ordinal = 0
                for s_idx, chunks in enumerate(per_section):
                    for c in chunks:
                        mem_id = _insert_atom(
                            db, c["text"],
                            confidence=BOOK_CHUNK_CONFIDENCE, forgettable=True,
                            ttl_days=BOOK_CHUNK_TTL_DAYS,
                        )
                        chunk_rows.append((ordinal, mem_id, s_idx,
                                           c["char_start"], c["char_end"]))
                        ordinal += 1

                chunk_ids: list[int] = []
                for ordinal_i, mem_id, s_idx, cs, ce in chunk_rows:
                    prev_id = chunk_ids[-1] if chunk_ids else None
                    cur = db._conn.execute(
                        "INSERT INTO book_chunks (book_id, section_id, ordinal,"
                        " memory_id, char_start, char_end, prev_chunk_id, next_chunk_id)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                        (book_id, section_ids[s_idx], ordinal_i, mem_id, cs, ce, prev_id),
                    )
                    cid = int(cur.lastrowid)
                    if prev_id is not None:
                        db._conn.execute(
                            "UPDATE book_chunks SET next_chunk_id = ? WHERE id = ?",
                            (cid, prev_id),
                        )
                    chunk_ids.append(cid)

                for idx, mem_id in enumerate(section_mem):
                    db.upsert_edge(book_mem, mem_id, 1.0, now,
                                   edge_type=EDGE_CONTAINS, initial_weight=1.0)
                    db.upsert_edge(mem_id, book_mem, 1.0, now,
                                   edge_type=EDGE_PART_OF, initial_weight=1.0)
                for idx, parent_idx in enumerate(parents):
                    if parent_idx is None:
                        continue
                    db.upsert_edge(section_mem[parent_idx], section_mem[idx], 1.0, now,
                                   edge_type=EDGE_CONTAINS, initial_weight=1.0)
                    db.upsert_edge(section_mem[idx], section_mem[parent_idx], 1.0, now,
                                   edge_type=EDGE_PART_OF, initial_weight=1.0)
                for ordinal_i, mem_id, s_idx, _cs, _ce in chunk_rows:
                    db.upsert_edge(section_mem[s_idx], mem_id, 1.0, now,
                                   edge_type=EDGE_CONTAINS, initial_weight=1.0)
                    db.upsert_edge(mem_id, section_mem[s_idx], 1.0, now,
                                   edge_type=EDGE_PART_OF, initial_weight=1.0)
                for i in range(len(chunk_rows) - 1):
                    db.upsert_edge(chunk_rows[i][1], chunk_rows[i + 1][1], 1.0, now,
                                   edge_type=EDGE_TEMPORAL, initial_weight=1.0)

                return book_id, total, [r[1] for r in chunk_rows]

    try:
        book_id, chunk_count, mem_ids = await asyncio.get_running_loop().run_in_executor(
            None, _insert_all)
    except Exception as e:
        log.error(f"Livro '{title}': falha na importação ({type(e).__name__}: {e})")
        raise MemoryToolError(f"book import failed: {e}") from e

    if mem_ids:
        # Indexação em lotes: um lote gigante (livro inteiro) pode estourar
        # timeout/memória do embedder e perder TODOS os vetores de uma vez.
        # Lotes de 64 com retry isolam a falha — e o log é WARNING, não DEBUG:
        # chunk sem vetor continua legível, mas invisível à busca semântica.
        idx = _index_for(req.scope)
        if idx is not None and state.embed_engine is not None:
            texts = []
            for mid in mem_ids:
                row = db.get_by_id(mid)
                texts.append(row["text"] if row else "")
            _B = 64
            for _i in range(0, len(texts), _B):
                _bt = texts[_i:_i + _B]
                _bi = mem_ids[_i:_i + _B]
                try:
                    _embs = await state.embed_engine.embed_passages(_bt)
                except Exception as e:
                    log.warning(
                        f"Livro '{title}': lote de embeddings falhou "
                        f"({_i}–{_i + len(_bt)}): {type(e).__name__}: {e}")
                    continue

                def _add_all(_bi=_bi, _embs=_embs):
                    for mid, emb in zip(_bi, _embs):
                        idx.remove_ids({int(mid)})
                        idx.add(emb, int(mid))

                await asyncio.get_running_loop().run_in_executor(None, _add_all)

    log.info(f"Livro importado: '{title}' (#{book_id}, {chunk_count} chunks, "
             f"{len(sections)} seções)")
    return BookImportResponse(
        stored=True, book_id=book_id, chunk_count=chunk_count,
        section_count=len(sections),
    )


async def book_list(scope: Optional[str] = None) -> BookListResponse:
    if not BOOKS_ENABLED:
        return BookListResponse(books=[])
    db = _db_for(scope)

    def _q():
        with db._lock:
            return db._conn.execute(
                "SELECT * FROM books ORDER BY id").fetchall()

    rows = await asyncio.get_running_loop().run_in_executor(None, _q)
    return BookListResponse(books=[_book_row(db, r, scope=scope) for r in rows])


async def book_get(book_id: int, scope: Optional[str] = None) -> Optional[BookOut]:
    if not BOOKS_ENABLED:
        return None
    db = _db_for(scope)

    def _q():
        with db._lock:
            return db._conn.execute(
                "SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()

    row = await asyncio.get_running_loop().run_in_executor(None, _q)
    if row is None:
        return None
    return _book_row(db, row, scope=scope, include_sections=True)


async def book_chunk_get(book_id: int, ordinal: int,
                         scope: Optional[str] = None) -> Optional[BookChunkOut]:
    if not BOOKS_ENABLED:
        return None
    db = _db_for(scope)

    def _q():
        with db._lock:
            row = db._conn.execute(
                "SELECT * FROM book_chunks WHERE book_id = ? AND ordinal = ?",
                (book_id, ordinal),
            ).fetchone()
            if row is None:
                return None
            mem = db.get_by_id(row["memory_id"]) if row["memory_id"] else None
            return row, (mem["text"] if mem else "")

    got = await asyncio.get_running_loop().run_in_executor(None, _q)
    if got is None:
        return None
    row, text = got
    return BookChunkOut(
        chunk_id=int(row["id"]),
        book_id=int(row["book_id"]),
        section_id=row["section_id"],
        ordinal=int(row["ordinal"] or 0),
        memory_id=row["memory_id"],
        char_start=int(row["char_start"] or 0),
        char_end=int(row["char_end"] or 0),
        text=text,
        prev_chunk_id=row["prev_chunk_id"],
        next_chunk_id=row["next_chunk_id"],
    )


__all__ = [
    "book_import",
    "book_list",
    "book_get",
    "book_chunk_get",
    "book_read",
    "book_mark",
    "book_import_file",
    "book_link",
    "convert_book_file",
    "convert_pdf_to_markdown",
    "convert_epub_to_markdown",
]



# ── Leitura (Etapa 2): sequencial, busca literal e busca semântica ────────────
# Uma única operação com três modos. A ativação é explícita: leitura
# sequencial ativa por padrão (ler = ativar); busca NÃO ativa por padrão —
# um hit incidental não pode inflar igual a um trecho lido deliberadamente.
# Chunks de contexto (vizinhos arrastados) nunca são ativados.

_MAX_CONTEXT = 3
_MAX_COUNT = 50
_MAX_TOP_K = 20


def _clamp_ctx(v: int) -> int:
    return max(0, min(_MAX_CONTEXT, int(v or 0)))


def _chunk_rows(db, book_id: int, ordinals: list[int]) -> dict[int, object]:
    """{ordinal: row} dos chunks pedidos (só os que existem)."""
    if not ordinals:
        return {}
    ph = ",".join("?" * len(ordinals))
    rows = db._conn.execute(
        f"SELECT * FROM book_chunks WHERE book_id = ? AND ordinal IN ({ph})",
        (book_id, *ordinals),
    ).fetchall()
    return {int(r["ordinal"]): r for r in rows}


def _to_read_chunk(row, db, role: str, score=None,
                   conf_before=None, conf_after=None,
                   activated: bool = False) -> BookReadChunk:
    mem = db.get_by_id(row["memory_id"]) if row["memory_id"] else None
    book = db._conn.execute(
        "SELECT title FROM books WHERE id = ?", (row["book_id"],)).fetchone()
    sec_title = ""
    if row["section_id"]:
        srow = db._conn.execute(
            "SELECT title FROM book_sections WHERE id = ?",
            (row["section_id"],)).fetchone()
        if srow:
            sec_title = srow["title"] or ""
    return BookReadChunk(
        chunk_id=int(row["id"]),
        book_id=int(row["book_id"]),
        book_title=(book["title"] if book else ""),
        section_id=row["section_id"],
        section_title=sec_title,
        ordinal=int(row["ordinal"] or 0),
        memory_id=row["memory_id"],
        char_start=int(row["char_start"] or 0),
        char_end=int(row["char_end"] or 0),
        text=(mem["text"] if mem else ""),
        role=role,
        score=score,
        confidence_before=conf_before,
        confidence_after=conf_after,
        activated=activated,
    )


def _activate_chunks(db, rows: list, event: str) -> dict[int, tuple[float, float]]:
    """Boost saturante de leitura + evento. Retorna {memory_id: (antes, depois)}.

    Mesma matemática do LTP de recall, com BOOK_READ_BOOST (maior): ler
    deliberadamente vale mais que ser recuperado por acidente.
    """
    now = time.time()
    out: dict[int, tuple[float, float]] = {}
    with db._lock:
        for row in rows:
            mid = row["memory_id"]
            if mid is None:
                continue
            mem = db.get_by_id(mid)
            if mem is None:
                continue
            before = float(mem["confidence"] or 0.0)
            after = before + BOOK_READ_BOOST * (1.0 - before)
            db._conn.execute(
                "UPDATE memories SET access_count = access_count + 1,"
                " last_accessed = ?, confidence = ? WHERE id = ?",
                (now, after, mid),
            )
            db._conn.execute(
                "INSERT INTO book_reading_events (chunk_id, memory_id, event, created_at)"
                " VALUES (?, ?, ?, ?)",
                (int(row["id"]), int(mid), event, now),
            )
            out[int(mid)] = (before, after)
    return out


def _expand_context(db, mains: list, before: int, after: int) -> list[BookReadChunk]:
    """Chunks principais + vizinhos de contexto (role='context', sem ativação)."""
    out: list[BookReadChunk] = []
    seen: set[int] = set()
    for row in mains:
        book_id = int(row["book_id"])
        ordinal = int(row["ordinal"] or 0)
        wanted = [ordinal - d for d in range(before, 0, -1)] + [ordinal] + \
                 [ordinal + d for d in range(1, after + 1)]
        by_ord = _chunk_rows(db, book_id, wanted)
        for o in wanted:
            r = by_ord.get(o)
            if r is None or int(r["id"]) in seen:
                continue
            seen.add(int(r["id"]))
            role = "main" if o == ordinal else "context"
            out.append(_to_read_chunk(r, db, role))
    return out


async def book_read(req: BookReadRequest) -> BookReadResponse:
    if not BOOKS_ENABLED:
        return BookReadResponse(mode="disabled")
    db = _db_for(req.scope)
    query = (req.query or "").strip()
    before = _clamp_ctx(req.context_before)
    after = _clamp_ctx(req.context_after)

    # ── Resolução do modo: query presente → busca; senão → sequencial ──
    if query:
        mode = "literal" if req.literal else "semantic"
        activate = bool(req.activate) if req.activate is not None else False
    else:
        mode = "sequential"
        activate = True if req.activate is None else bool(req.activate)
        if req.book_id is None:
            raise MemoryToolError("book_read sequencial exige book_id")

    def _sequential() -> list:
        start = max(0, int(req.ordinal or 0))
        count = max(1, min(_MAX_COUNT, int(req.count or 1)))
        with db._lock:
            rows = db._conn.execute(
                "SELECT * FROM book_chunks WHERE book_id = ? AND ordinal >= ?"
                " ORDER BY ordinal LIMIT ?",
                (req.book_id, start, count),
            ).fetchall()
        return list(rows)

    def _literal() -> list[tuple[object, float]]:
        top_k = max(1, min(_MAX_TOP_K, int(req.top_k or 5)))
        like = "%" + query.replace("%", "\\%").replace("_", "\\_") + "%"
        sql = (
            "SELECT c.*, m.text AS _text FROM book_chunks c"
            " JOIN memories m ON m.id = c.memory_id"
            " WHERE m.text LIKE ? ESCAPE '\\'"
        )
        params: list = [like]
        if req.book_id is not None:
            sql += " AND c.book_id = ?"
            params.append(req.book_id)
        sql += " ORDER BY c.book_id, c.ordinal LIMIT ?"
        params.append(top_k)
        with db._lock:
            rows = db._conn.execute(sql, params).fetchall()
        return [(r, 1.0) for r in rows]

    async def _semantic() -> list[tuple[object, float]]:
        top_k = max(1, min(_MAX_TOP_K, int(req.top_k or 5)))
        idx = _index_for(req.scope)
        if idx is None or state.embed_engine is None:
            return []
        emb = await state.embed_engine.embed_query_one(query)
        # pool maior quando restrito a um livro: o filtro é pós-busca
        # Pool sempre maior: o índice LT mistura fatos de chat/tools com
        # chunks de livro — buscar só top_k e filtrar depois pode zerar o
        # resultado mesmo com chunks relevantes logo abaixo no ranking.
        pool = max(top_k * 10, 100)
        hits = await asyncio.get_running_loop().run_in_executor(
            None, lambda: idx.search(emb, pool))
        if not hits:
            return []
        mem_ids = [int(mid) for mid, _sc in hits]
        scores = {int(mid): float(sc) for mid, sc in hits}

        def _rows():
            with db._lock:
                ph = ",".join("?" * len(mem_ids))
                rows = db._conn.execute(
                    f"SELECT * FROM book_chunks WHERE memory_id IN ({ph})",
                    mem_ids,
                ).fetchall()
                by_mem = {int(r["memory_id"]): r for r in rows}
            out = []
            for mid in mem_ids:
                r = by_mem.get(mid)
                if r is None:
                    continue
                if req.book_id is not None and int(r["book_id"]) != int(req.book_id):
                    continue
                out.append((r, scores[mid]))
                if len(out) >= top_k:
                    break
            return out

        return await asyncio.get_running_loop().run_in_executor(None, _rows)

    if mode == "sequential":
        main_rows = await asyncio.get_running_loop().run_in_executor(None, _sequential)
        scored = [(r, None) for r in main_rows]
    elif mode == "literal":
        scored = await asyncio.get_running_loop().run_in_executor(None, _literal)
    else:
        scored = await _semantic()

    if not scored:
        return BookReadResponse(mode=mode, activated=False, chunks=[])

    main_rows = [r for r, _s in scored]
    score_by_chunk = {int(r["id"]): s for r, s in scored}

    conf_map: dict[int, tuple[float, float]] = {}
    if activate:
        conf_map = await asyncio.get_running_loop().run_in_executor(
            None, lambda: _activate_chunks(db, main_rows, mode))

    def _build() -> list[BookReadChunk]:
        with db._lock:
            expanded = _expand_context(db, main_rows, before, after)
        for c in expanded:
            if c.role == "main":
                c.score = score_by_chunk.get(c.chunk_id)
                if c.memory_id is not None and int(c.memory_id) in conf_map:
                    b, a = conf_map[int(c.memory_id)]
                    c.confidence_before, c.confidence_after = b, a
                    c.activated = True
        return expanded

    chunks = await asyncio.get_running_loop().run_in_executor(None, _build)
    return BookReadResponse(mode=mode, activated=activate, chunks=chunks)


async def book_mark(req: BookMarkRequest) -> BookMarkResponse:
    """Marcação manual de um trecho na WebUI: ativa o chunk como leitura
    deliberada, registrando o evento manual_mark (distinto da leitura
    sequencial e da busca, que não ativam por padrão)."""
    if not BOOKS_ENABLED:
        return BookMarkResponse(stored=False, book_id=req.book_id,
                                ordinal=req.ordinal, reason="books disabled")
    db = _db_for(req.scope)

    def _row():
        with db._lock:
            return db._conn.execute(
                "SELECT * FROM book_chunks WHERE book_id = ? AND ordinal = ?",
                (req.book_id, req.ordinal)).fetchone()

    row = await asyncio.get_running_loop().run_in_executor(None, _row)
    if row is None:
        return BookMarkResponse(stored=False, book_id=req.book_id,
                                ordinal=req.ordinal, reason="chunk not found")
    conf = await asyncio.get_running_loop().run_in_executor(
        None, lambda: _activate_chunks(db, [row], "manual_mark"))
    mid = row["memory_id"]
    before, after = conf.get(int(mid), (None, None)) if mid is not None else (None, None)
    return BookMarkResponse(stored=mid is not None and int(mid) in conf,
                            book_id=int(req.book_id), ordinal=int(req.ordinal),
                            memory_id=mid, confidence_before=before,
                            confidence_after=after)



# ── Conversão PDF/EPUB → Markdown (Etapa 5) ───────────────────────────────────
# PDF com texto embutido: PyMuPDF4LLM (rápido, CPU). EPUB: descompacta e
# segue a ordem do spine — já é XHTML estruturado, sem modelo. PDF sem
# texto (escaneado) é recusado por enquanto: OCR entra como trilha separada
# (GLM-OCR) quando houver GPU/API — nunca fingir que converteu.

_WATERMARK_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:<u>)?\s*Download from finelybook[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _clean_markdown(md: str) -> str:
    """Remove a marca d'água repetida do finelybook (vira heading no PDF)."""
    return _WATERMARK_RE.sub("", md or "")


def _pdf_has_text_layer(path: str, sample_pages: int = 5) -> bool:
    """True se as primeiras páginas têm texto embutido suficiente."""
    try:
        import fitz  # PyMuPDF, dependência do pymupdf4llm
    except Exception:
        return False
    try:
        doc = fitz.open(path)
        n = min(sample_pages, doc.page_count)
        total = 0
        for i in range(n):
            total += len(doc[i].get_text().strip())
        doc.close()
        return total >= 200
    except Exception:
        return False


def convert_pdf_to_markdown(path: str) -> str:
    """PDF (com texto) → Markdown via PyMuPDF4LLM. Levanta MemoryToolError
    se a lib faltar ou se o PDF for escaneado (sem camada de texto)."""
    try:
        import pymupdf4llm
    except Exception as e:
        raise MemoryToolError(
            "pymupdf4llm não instalado — instale com: pip install pymupdf4llm") from e
    if not _pdf_has_text_layer(path):
        raise MemoryToolError(
            "PDF sem camada de texto (escaneado?) — OCR ainda não implementado; "
            "converta com uma ferramenta de OCR antes de importar")
    md = pymupdf4llm.to_markdown(path)
    return _clean_markdown(md)


def convert_epub_to_markdown(path: str) -> str:
    """EPUB → Markdown seguindo a ordem do spine (OPF). Cada capítulo vira
    uma seção com título; XHTML básico é convertido sem dependências novas."""
    import zipfile
    import xml.etree.ElementTree as ET

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    def _find_child(elem, name: str):
        for child in elem:
            if _local(child.tag) == name:
                return child
        return None

    def _html_to_md(html: str) -> str:
        # Conversão mínima e determinística: títulos, parágrafos, listas,
        # ênfase e links. Não tenta layout — EPUB já é estruturado.
        text = re.sub(r"(?is)<(script|style).*?</\1>", "", html)
        text = re.sub(r"(?i)<br\s*/?>", "\n", text)
        for lvl in (6, 5, 4, 3, 2, 1):
            text = re.sub(rf"(?is)<h{lvl}[^>]*>(.*?)</h{lvl}>",
                          lambda m: "\n" + "#" * lvl + " " + m.group(1).strip() + "\n", text)
        text = re.sub(r"(?is)<p[^>]*>(.*?)</p>", r"\n\n\1\n", text)
        text = re.sub(r"(?is)<li[^>]*>(.*?)</li>", r"- \1\n", text)
        text = re.sub(r"(?is)<(strong|b)[^>]*>(.*?)</\1>", r"**\2**", text)
        text = re.sub(r"(?is)<(em|i)[^>]*>(.*?)</\1>", r"*\2*", text)
        text = re.sub(r"(?is)<a[^>]*href=\"([^\"]*)\"[^>]*>(.*?)</a>", r"[\2](\1)", text)
        text = re.sub(r"(?s)<[^>]+>", "", text)
        import html as _html
        text = _html.unescape(text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        # container.xml → OPF
        opf_path = None
        if "META-INF/container.xml" in names:
            root = ET.fromstring(zf.read("META-INF/container.xml"))
            for el in root.iter():
                if _local(el.tag) == "rootfile":
                    opf_path = el.get("full-path")
                    break
        if not opf_path or opf_path not in names:
            # fallback: primeiro .opf do pacote
            opfs = sorted(n for n in names if n.lower().endswith(".opf"))
            if not opfs:
                raise MemoryToolError("EPUB sem OPF — arquivo inválido?")
            opf_path = opfs[0]
        opf_root = ET.fromstring(zf.read(opf_path))
        manifest_el = _find_child(opf_root, "manifest")
        spine_el = _find_child(opf_root, "spine")
        if manifest_el is None or spine_el is None:
            raise MemoryToolError("EPUB sem manifest/spine — arquivo inválido?")
        manifest = {}
        for item in manifest_el:
            if _local(item.tag) == "item" and item.get("id") and item.get("href"):
                manifest[item.get("id")] = item.get("href")
        base_dir = opf_path.rsplit("/", 1)[0] + "/" if "/" in opf_path else ""
        parts: list[str] = []
        for itemref in spine_el:
            if _local(itemref.tag) != "itemref":
                continue
            href = manifest.get(itemref.get("idref") or "")
            if not href:
                continue
            full = base_dir + href
            if full not in names:
                continue
            html = zf.read(full).decode("utf-8", "replace")
            md = _html_to_md(html)
            if md:
                parts.append(md)
    if not parts:
        raise MemoryToolError("EPUB sem capítulos legíveis no spine")
    return "\n\n".join(parts)


def convert_book_file(path: str) -> tuple[str, str]:
    """(markdown, formato) para PDF ou EPUB. Formato: 'pdf' | 'epub'."""
    lower = (path or "").lower()
    if lower.endswith(".pdf"):
        return convert_pdf_to_markdown(path), "pdf"
    if lower.endswith(".epub"):
        return convert_epub_to_markdown(path), "epub"
    raise MemoryToolError(f"formato não suportado: {path} (use .pdf ou .epub)")


async def book_import_file(req) -> BookImportResponse:
    """Importa um PDF/EPUB do disco: converte → Markdown → book_import."""
    import os as _os
    path = (getattr(req, "file_path", "") or "").strip()
    if not path or not _os.path.isfile(path):
        return BookImportResponse(stored=False, reason=f"file_not_found:{path}")
    try:
        content, fmt = await asyncio.get_running_loop().run_in_executor(
            None, convert_book_file, path)
    except MemoryToolError as e:
        return BookImportResponse(stored=False, reason=str(e.detail)[:200])
    except Exception as e:
        log.error(f"Livro: falha ao converter {path} ({type(e).__name__}: {e})")
        return BookImportResponse(stored=False, reason=f"conversion_failed:{e}")
    title = (getattr(req, "title", "") or "").strip() or _os.path.basename(path)
    return await book_import(BookImportRequest(
        title=title,
        author=getattr(req, "author", "") or "",
        content=content,
        source_path=path,
        scope=getattr(req, "scope", None),
    ))


async def book_link(req) -> dict:
    """Cria ligação explícita entre livros/trechos. Nunca automática:
    co-ativação cruzada não cria aresta — só este endpoint (ou sugestão
    confirmada pelo usuário) liga dois livros."""
    from memory_config import EDGE_CITES, EDGE_SAME_CONCEPT, EDGE_CONTRADICTS
    db = _db_for(getattr(req, "scope", None))
    a_book = int(req.from_book_id)
    b_book = int(req.to_book_id)
    edge_type = (req.edge_type or EDGE_SAME_CONCEPT).strip()
    if edge_type not in (EDGE_CITES, EDGE_SAME_CONCEPT, EDGE_CONTRADICTS):
        raise MemoryToolError(f"edge_type inválido para link de livro: {edge_type}")

    def _mem_of(book_id: int, ordinal):
        if ordinal is not None:
            row = db._conn.execute(
                "SELECT memory_id FROM book_chunks WHERE book_id = ? AND ordinal = ?",
                (book_id, int(ordinal))).fetchone()
            if row is None:
                raise MemoryToolError(f"chunk {ordinal} não existe no livro {book_id}")
            return int(row["memory_id"])
        row = db._conn.execute(
            "SELECT memory_id FROM books WHERE id = ?", (book_id,)).fetchone()
        if row is None or row["memory_id"] is None:
            raise MemoryToolError(f"livro {book_id} não encontrado")
        return int(row["memory_id"])

    def _link() -> dict:
        # Sem lock externo: upsert_edge já pega db._lock (não-reentrante).
        a_mem = _mem_of(a_book, req.from_ordinal)
        b_mem = _mem_of(b_book, req.to_ordinal)
        db.upsert_edge(a_mem, b_mem, 1.0, time.time(),
                       edge_type=edge_type, initial_weight=0.8)
        return {"linked": True, "from_memory_id": a_mem,
                "to_memory_id": b_mem, "edge_type": edge_type}

    return await asyncio.get_running_loop().run_in_executor(None, _link)

