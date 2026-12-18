# Alpha AI (AVA) — API REST (FastAPI) sobre a infraestrutura de memory.py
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
"""
memory_rest_api.py — API REST (FastAPI) sobre a infraestrutura de memory.py
═══════════════════════════════════════════════════════════════════════════

Este módulo NÃO reimplementa nenhuma lógica de negócio. memory.py já foi
desenhado como uma camada de domínio agnóstica de transporte:
  - `startup()` / `shutdown()` inicializam/encerram o AppState global
    (SQLite + LanceDB + jobs em background) e já eram chamados pelo antigo
    `lifespan` do FastAPI, e hoje pelo MCP server.
  - cada handler (`write_memory`, `read_memory`, `indexed_file_write`, ...)
    já recebe/retorna os modelos Pydantic corretos.
  - `MemoryToolError` já é o equivalente ao antigo `HTTPException`, só que
    sem código de status HTTP — aqui é mapeado para 400.

Este arquivo só liga essa infraestrutura pronta em rotas REST convencionais,
usando os mesmos nomes de rota que o resto do projeto AVA já referencia
(vision.py → /visual-dict/*, alpha_code.py → /indexed-file/*, etc.).

Rodar:
    python memory_rest_api.py
ou:
    uvicorn memory_rest_api:app --host 127.0.0.1 --port 3000

Config via env vars (mesmo padrão MCP_HOST/MCP_PORT do memory_server.py):
    MEMORY_REST_HOST  (default: 127.0.0.1)
    MEMORY_REST_PORT  (default: 3000)
"""

from __future__ import annotations

import os
import sys
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

# Garante que `Modules.segment_memory` seja importável mesmo quando o processo
# é iniciado com cwd=Modules/memory (start.sh).
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import memory as mem

# ── Auth interna — importar ANTES de qualquer uso em top-level ────────────────
# REST_HOST abaixo chama internal_bind_host() no escopo do módulo: o import
# precisa vir antes, senão NameError no boot (bug real: o bloco estava mais
# abaixo, depois da criação do app, e a linha 42 rodava primeiro).
try:
    from Modules.internal_auth import install_internal_auth, internal_bind_host
except ImportError:
    import internal_auth as _ia
    install_internal_auth = _ia.install_internal_auth
    internal_bind_host = _ia.internal_bind_host

log = logging.getLogger("memory_api")

REST_HOST = os.environ.get("MEMORY_REST_HOST", internal_bind_host())
REST_PORT = int(os.environ.get("MEMORY_REST_PORT", "3000"))


# ── Lifespan — delega 100% para memory.startup()/shutdown() ───────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await mem.startup()
    yield
    await mem.shutdown()


app = FastAPI(
    title="AVA Memory REST API",
    description="Camada REST sobre a infraestrutura de memória do projeto AVA (memory.py).",
    version="1.0.0",
    lifespan=lifespan,
)

install_internal_auth(app, service_name="memory_api")


# ── MemoryToolError → HTTP 400, uma vez só, para todas as rotas ───────────────

@app.exception_handler(mem.MemoryToolError)
async def _memory_tool_error_handler(request: Request, exc: mem.MemoryToolError):
    return JSONResponse(status_code=400, content={"error": exc.detail})


@app.get("/")
async def root():
    return {"service": "ava-memory-rest", "status": "ok", "docs": "/docs"}


# ── Memória de longo / curto prazo ─────────────────────────────────────────────

@app.post("/write", response_model=mem.WriteResponse)
async def write(req: mem.WriteRequest):
    return await mem.write_memory(req)


@app.post("/write/batch", response_model=mem.WriteBatchResponse)
async def write_batch(req: mem.WriteBatchRequest):
    return await mem.write_memory_batch(req)


@app.post("/write-short-term", response_model=mem.WriteSTResponse)
async def write_short_term(req: mem.WriteSTRequest):
    return await mem.write_short_term(req)


@app.post("/read-short-term", response_model=mem.ReadSTResponse)
async def read_short_term(req: mem.ReadSTRequest):
    return await mem.read_short_term(req)


@app.post("/read", response_model=mem.ReadResponse)
async def read(req: mem.ReadRequest):
    return await mem.read_memory(req)


# ── Blocos de memória (ponteiros para conjuntos de átomos) ────────────────────

@app.post("/blocks/write", response_model=mem.BlockWriteResponse)
async def blocks_write(req: mem.BlockWriteRequest):
    return await mem.block_write(req)


@app.post("/blocks/consolidate", response_model=mem.BlockConsolidateResponse)
async def blocks_consolidate(req: mem.BlockConsolidateRequest):
    return await mem.consolidate_blocks(req)


@app.get("/blocks", response_model=mem.BlockListResponse)
async def blocks_list(kind: Optional[str] = None, scope: Optional[str] = None):
    return await mem.block_list(kind=kind, scope=scope)


@app.get("/blocks/{block_id}", response_model=mem.MemoryBlock)
async def blocks_get(block_id: int, scope: Optional[str] = None):
    block = await mem.block_get(block_id, scope=scope)
    if block is None:
        raise HTTPException(status_code=404, detail="block not found")
    return block


@app.put("/blocks/{block_id}/guide", response_model=mem.BlockGuideResponse)
async def blocks_set_guide(block_id: int, req: mem.BlockGuideRequest):
    return await mem.block_set_guide(block_id, req.guide, "manual", scope=req.scope)


@app.delete("/blocks/{block_id}")
async def blocks_delete(block_id: int, scope: Optional[str] = None):
    ok = await mem.block_delete(block_id, scope=scope)
    return {"deleted": bool(ok)}


# ── Episódios ─────────────────────────────────────────────────────────────────
@app.post("/episodes/write", response_model=mem.EpisodeWriteResponse)
async def episodes_write(req: mem.EpisodeWriteRequest):
    return await mem.episode_write(req)


@app.post("/episodes/search", response_model=mem.EpisodeSearchResponse)
async def episodes_search(req: mem.EpisodeSearchRequest):
    return await mem.episode_search(req)


@app.get("/episodes")
async def episodes_list(session_id: Optional[str] = None, scope: Optional[str] = None,
                        limit: int = 50):
    return {"episodes": [e.model_dump() for e in mem.episode_list(
        session_id=session_id, scope=scope, limit=limit)]}


# ── Livros (leitura da Alpha) ─────────────────────────────────────────────────

@app.post("/books/import", response_model=mem.BookImportResponse)
async def books_import(req: mem.BookImportRequest):
    return await mem.book_import(req)


@app.get("/books", response_model=mem.BookListResponse)
async def books_list(scope: Optional[str] = None):
    return await mem.book_list(scope=scope)


@app.get("/books/{book_id}", response_model=mem.BookOut)
async def books_get(book_id: int, scope: Optional[str] = None):
    book = await mem.book_get(book_id, scope=scope)
    if book is None:
        raise HTTPException(status_code=404, detail="book not found")
    return book


@app.post("/books/import-file", response_model=mem.BookImportResponse)
async def books_import_file(req: mem.BookImportFileRequest):
    return await mem.book_import_file(req)


@app.post("/books/link")
async def books_link(req: mem.BookLinkRequest):
    return await mem.book_link(req)


@app.post("/books/read", response_model=mem.BookReadResponse)
async def books_read(req: mem.BookReadRequest):
    return await mem.book_read(req)


@app.post("/books/mark", response_model=mem.BookMarkResponse)
async def books_mark(req: mem.BookMarkRequest):
    return await mem.book_mark(req)


@app.get("/books/{book_id}/chunks/{ordinal}", response_model=mem.BookChunkOut)
async def books_chunk(book_id: int, ordinal: int, scope: Optional[str] = None):
    chunk = await mem.book_chunk_get(book_id, ordinal, scope=scope)
    if chunk is None:
        raise HTTPException(status_code=404, detail="book chunk not found")
    return chunk


# ── Triagem de memória (Fase 1: dataset de treino da rede local) ──────────────
# Best-effort por design: o extrator não espera por estas rotas e falhas aqui
# nunca derrubam o turno. Auth interna já aplicada pelo install_internal_auth.
@app.post("/triage/log", response_model=mem.TriageLogResponse)
async def triage_log(req: mem.TriageLogRequest):
    return await mem.triage_log(req)


@app.get("/triage/labels", response_model=mem.TriageLabelsResponse)
async def triage_labels(limit: int = 500, since: Optional[float] = None,
                        scope: Optional[str] = None, origin: Optional[str] = None,
                        variant: Optional[str] = None,
                        include_unlabeled: bool = False):
    return await mem.triage_labels(
        limit=limit, since=since, scope=scope, origin=origin,
        variant=variant, include_unlabeled=include_unlabeled,
    )


@app.post("/triage/classify")
async def triage_classify(req: dict):
    """Ponte para o /v1/triage do onnxManager.

    O LLM.py nao fala ONNX direto (so a API de memoria), entao esta rota
    repassa. Devolve degraded=True quando o artefato nao esta carregado --
    o chamador trata como "sem triagem", nunca como erro.
    """
    from memory_triage_shadow import run_shadow  # noqa: F401  (import check)
    import httpx

    onnx_url = os.getenv("AVA_ONNX_URL", "http://127.9.12.22:2002")
    token = os.getenv("AVA_INTERNAL_TOKEN", "")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{onnx_url}/v1/triage", json=req,
                                     headers=headers)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:  # noqa: BLE001
        return {"pairs": [], "degraded": True,
                "reason": f"{type(e).__name__}: {e}", "latency_ms": 0.0}


@app.get("/triage/shadow")
async def triage_shadow_stats(scope: Optional[str] = None):
    """Concordancia teacher x rede no shadow. Vazio antes do primeiro treino."""
    from memory_triage_shadow import shadow_summary
    return shadow_summary(scope=scope)


@app.get("/triage/stats", response_model=mem.TriageStatsResponse)
async def triage_stats(scope: Optional[str] = None):
    return await mem.triage_stats(scope=scope)


@app.get("/triage/gold/candidates", response_model=mem.TriageLabelsResponse)
async def triage_gold_candidates(limit: int = 300, scope: Optional[str] = None,
                                orphans_only: bool = False):
    return await mem.triage_gold_candidates(
        limit=limit, scope=scope, orphans_only=orphans_only)


@app.get("/triage/gold", response_model=mem.TriageGoldListResponse)
async def triage_gold_list(limit: int = 300, scope: Optional[str] = None):
    return await mem.triage_gold_list(limit=limit, scope=scope)


@app.post("/triage/gold", response_model=mem.TriageGoldResponse)
async def triage_gold_write(req: mem.TriageGoldRequest):
    return await mem.triage_gold_write(req)


@app.delete("/triage/log")
async def triage_log_delete(scope: Optional[str] = None):
    return await mem.triage_delete(scope=scope)


@app.post("/triage/topic-boundary")
async def triage_topic_boundary(session_id: str, new_session_id: str = "",
                                scope: Optional[str] = None):
    """Marca o último turno de `session_id` como fronteira de tópico.

    Chamado pelo cliente quando um chat novo é aberto. Precisa rodar ANTES da
    migração da Fase 4 (§5.4), que converte chats em blocos e apaga a única
    fonte humana de rótulo de "mudou de assunto".
    """
    return await mem.triage_topic_boundary(
        session_id=session_id, new_session_id=new_session_id, scope=scope
    )


@app.get("/triage/topic-boundaries")
async def triage_topic_boundaries(limit: int = 500, scope: Optional[str] = None):
    return await mem.triage_topic_boundaries(limit=limit, scope=scope)


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    return await mem.clear_session(session_id)


# ── Arquivos indexados (local-scraping) ────────────────────────────────────────
# Rotas estáticas ANTES de /indexed-file/{file_id} para não colidirem no
# roteamento (FastAPI casa na ordem de declaração).

@app.post("/indexed-file/write", response_model=mem.IndexedFileWriteResponse)
async def indexed_file_write(req: mem.IndexedFileWriteRequest):
    return await mem.indexed_file_write(req)


@app.post("/indexed-file/read", response_model=mem.IndexedFileReadResponse)
async def indexed_file_read(req: mem.IndexedFileReadRequest):
    return await mem.indexed_file_read(req)


@app.get("/indexed-file/check", response_model=mem.IndexedFileCheckResponse)
async def indexed_file_check(file_path: str = Query(...)):
    return await mem.indexed_file_check(file_path)


@app.get("/indexed-file/list")
async def indexed_file_list():
    return await mem.indexed_file_list()


@app.get("/indexed-file/chunk/{chunk_id}")
async def get_chunk_by_id(chunk_id: int):
    return await mem.get_chunk_by_id(chunk_id)


@app.delete("/indexed-file/by-path")
async def indexed_file_delete_by_path(file_path: str = Query(...)):
    return await mem.indexed_file_delete_by_path(file_path)


@app.get("/indexed-file/{file_id}")
async def indexed_file_get(file_id: int):
    return await mem.indexed_file_get(file_id)


@app.delete("/indexed-file/{file_id}")
async def indexed_file_delete(file_id: int):
    return await mem.indexed_file_delete(file_id)


# ── Dicionário visual (vision.py — Tradução de Objetos) ────────────────────────

@app.post("/visual-dict/write", response_model=mem.VisualDictWriteResponse)
async def visual_dict_write(req: mem.VisualDictWriteRequest):
    return await mem.visual_dict_write(req)


@app.post("/visual-dict/read", response_model=mem.VisualDictReadResponse)
async def visual_dict_read(req: mem.VisualDictReadRequest):
    return await mem.visual_dict_read(req)


@app.get("/visual-dict/list")
async def visual_dict_list():
    return await mem.visual_dict_list()


@app.get("/visual-dict/{concept_id}")
async def visual_dict_get(concept_id: int):
    return await mem.visual_dict_get(concept_id)


@app.delete("/visual-dict/{concept_id}")
async def visual_dict_delete(concept_id: int):
    return await mem.visual_dict_delete(concept_id)


# ── Dicionário de rostos ────────────────────────────────────────────────────────

@app.post("/face-dict/write", response_model=mem.FaceDictWriteResponse)
async def face_dict_write(req: mem.FaceDictWriteRequest):
    return await mem.face_dict_write(req)


@app.post("/face-dict/read", response_model=mem.FaceDictReadResponse)
async def face_dict_read(req: mem.FaceDictReadRequest):
    return await mem.face_dict_read(req)


@app.get("/face-dict/list")
async def face_dict_list():
    return await mem.face_dict_list()


@app.get("/face-dict/{person_id}")
async def face_dict_get(person_id: int):
    return await mem.face_dict_get(person_id)


@app.patch("/face-dict/{person_id}")
async def face_dict_update(person_id: int, req: mem.FaceDictUpdateRequest):
    return await mem.face_dict_update(person_id, req)


@app.delete("/face-dict/{person_id}")
async def face_dict_delete(person_id: int):
    return await mem.face_dict_delete(person_id)


# ── Dicionário de voz ────────────────────────────────────────────────────────────

@app.post("/voice-dict/write", response_model=mem.VoiceDictWriteResponse)
async def voice_dict_write(req: mem.VoiceDictWriteRequest):
    return await mem.voice_dict_write(req)


@app.post("/voice-dict/read", response_model=mem.VoiceDictReadResponse)
async def voice_dict_read(req: mem.VoiceDictReadRequest):
    return await mem.voice_dict_read(req)


@app.get("/voice-dict/list")
async def voice_dict_list():
    return await mem.voice_dict_list()


@app.get("/voice-dict/{person_id}")
async def voice_dict_get(person_id: int):
    return await mem.voice_dict_get(person_id)


@app.patch("/voice-dict/{person_id}")
async def voice_dict_update(person_id: int, req: mem.VoiceDictUpdateRequest):
    return await mem.voice_dict_update(person_id, req)


@app.delete("/voice-dict/{person_id}")
async def voice_dict_delete(person_id: int):
    return await mem.voice_dict_delete(person_id)


# ── NEW: People Card — card textual de pessoa (MCP alpha-mcp) ────────────────
#
# Card textual puro (sem embedding biométrico) sobre a mesma tabela `people`
# unificada (PeopleDB). Usado pelo MCP alpha-mcp para criar/editar pessoas
# pela conversa; face-dict e voice-dict continuam cuidando dos embeddings.

@app.post("/people-card/write", response_model=mem.PeopleCardWriteResponse)
async def people_card_write(req: mem.PeopleCardWriteRequest):
    return await mem.people_card_write(req)


@app.get("/people-card/list")
async def people_card_list():
    return await mem.people_card_list()


@app.get("/people-card/{person_id}")
async def people_card_get(person_id: int):
    return await mem.people_card_get(person_id)


@app.patch("/people-card/{person_id}")
async def people_card_update(person_id: int, req: mem.PeopleCardUpdateRequest):
    return await mem.people_card_update(person_id, req)


# ── NEW: Identity Card — card singleton da própria assistente (Alpha) ────────
#
# Mesmo padrão do people card, aplicado à ALPHa: UMA linha (tabela `identity`
# em ava_people.db) com quem é a assistente + memória de identidade LT no
# grafo. Sem POST de create — o card nasce no seed do boot (identity_seed a
# partir de resource/persona.json); aqui só leitura e edição.

@app.get("/identity", response_model=mem.IdentityEntry)
async def identity_get():
    return await mem.identity_get()


@app.patch("/identity", response_model=mem.IdentityEntry)
async def identity_update(req: mem.IdentityUpdateRequest):
    return await mem.identity_update(req)


# ── RAG de seleção de tools ──────────────────────────────────────────────────────

@app.post("/tools/register", response_model=mem.ToolRegisterResponse)
async def tools_register(req: mem.ToolRegisterRequest):
    return await mem.tools_register(req)


@app.post("/tools/register/batch", response_model=mem.ToolRegisterBatchResponse)
async def tools_register_batch(req: mem.ToolRegisterBatchRequest):
    return await mem.tools_register_batch(req)


@app.post("/tools/select", response_model=mem.ToolSelectResponse)
async def tools_select(req: mem.ToolSelectRequest):
    return await mem.tools_select(req)


@app.post("/tools/record-usage")
async def tools_record_usage(req: mem.ToolUsageRequest):
    return await mem.tools_record_usage(req)


@app.get("/tools/list")
async def tools_list():
    return await mem.tools_list()


@app.delete("/tools/{name}")
async def tools_delete(name: str):
    return await mem.tools_delete(name)


# ── NEW: Tool Tips — dicas de execução gravadas pelo modelo (memory_ops_tips) ──

@app.post("/tools/tips", response_model=mem.ToolTipAddResponse)
async def tool_tip_add(req: mem.ToolTipAddRequest):
    return await mem.tool_tip_add(req)


@app.get("/tools/tips", response_model=mem.ToolTipsListResponse)
async def tool_tips_list(names: str = Query("")):
    """`names` = graph_names das tools carregadas na rodada, separados por vírgula."""
    return await mem.tool_tips_list(names)


@app.delete("/tools/tips/{tip_id}")
async def tool_tip_remove(tip_id: int, tool: str = Query("")):
    return await mem.tool_tip_remove(mem.ToolTipRemoveRequest(tool=tool, tip_id=tip_id))


# ── NEW: Agent Skills (SKILL.md) — seleção semântica (mesmo ToolsDB, filtro por prefixo)

@app.post("/agent-skills/select", response_model=mem.AgentSkillSelectResponse)
async def agent_skills_select(req: mem.AgentSkillSelectRequest):
    return await mem.agent_skills_select(req)


# ── Planos de execução híbridos (macro + modelo) ─────────────────────────────────

@app.post("/plans/write", response_model=mem.PlanCreateResponse)
async def plans_create(req: mem.PlanCreateRequest):
    return await mem.plan_create(req)


@app.post("/plans/read", response_model=mem.PlanReadResponse)
async def plans_read(req: mem.PlanReadRequest):
    return await mem.plan_read(req)


@app.post("/plans/list", response_model=mem.PlanListResponse)
async def plans_list(scope: Optional[str] = None):
    return await mem.plan_list(scope)


@app.patch("/plans/update", response_model=mem.PlanUpdateResponse)
async def plans_update(req: mem.PlanUpdateRequest):
    return await mem.plan_update(req)


@app.delete("/plans/delete", response_model=mem.PlanDeleteResponse)
async def plans_delete(req: mem.PlanDeleteRequest):
    return await mem.plan_delete(req)


# ── Segment memory (Estágio 4 — produção por segmentos) ─────────────────────────

@app.post("/segment/process_turn")
async def segment_process_turn(req: dict):
    """Segmenta um turno (user + assistant), monta a espinha e aplica o funil
    de escrita (veto de importância + dedup/rerank) gravando em LT."""
    try:
        from Modules.segment_memory import service as seg_service
    except ImportError:  # pragma: no cover
        from segment_memory import service as seg_service  # type: ignore
    return await seg_service.process_turn(
        user_input=req.get("user_input", "") or "",
        assistant_response=req.get("assistant_response", "") or "",
        turn_id=req.get("turn_id", "") or "",
        session_id=req.get("session_id", "") or "",
        scope=req.get("scope"),
        provenance=req.get("provenance"),
    )


@app.post("/segment/record_usage")
async def segment_record_usage(req: dict):
    """Registra uso verificado de segmentos recuperados (ledger + treino online)."""
    try:
        from Modules.segment_memory import service as seg_service
    except ImportError:  # pragma: no cover
        from segment_memory import service as seg_service  # type: ignore
    return await seg_service.record_usage(
        turn_id=req.get("turn_id", "") or "",
        session_id=req.get("session_id", "") or "",
        query=req.get("query", "") or "",
        items=req.get("items") or [],
    )


@app.get("/segment/status")
async def segment_status():
    try:
        from Modules.segment_memory import service as seg_service
    except ImportError:  # pragma: no cover
        from segment_memory import service as seg_service  # type: ignore
    api = seg_service.get_api()
    model = api.importance_model
    return {
        "enabled": True,
        "stage": int(api.writer.stage),
        "control_rate": float(api.writer.control_rate),
        "model_loaded": model is not None,
        "model_threshold": getattr(model, "threshold", None),
        "model_dir": str(api.model_dir),
        "n_training_samples": api.db.importance_count_unlabeled() if api.db is not None else 0,
    }


# ── Status ───────────────────────────────────────────────────────────────────────

@app.get("/status")
async def status():
    return await mem.status()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "memory_api:app",
        host=REST_HOST,
        port=REST_PORT,
        reload=False,
    )
