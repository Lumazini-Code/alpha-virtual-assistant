# Alpha AI (AVA) — Unified ONNX Serving — Single REST API for all ONNX models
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
AVA Unified ONNX Serving — Single REST API for all ONNX models.

Consolidates two models under one FastAPI server:
  - multilingual-e5-small  → /v1/embed      (bi-encoder embeddings)
  - ms-marco-MiniLM-L-6-v2 → /v1/rerank     (cross-encoder reranking)

Optimizations:
  - Single process, single GPU — models loaded once and shared
  - IoBinding for zero-copy GPU→CPU transfers (when CUDA available)
  - Thread-pool isolation: embedding vs reranker on separate executors
  - Tokenizer pre-warmed at startup
  - Structured concurrency with asyncio + run_in_executor
  - Batched inference with automatic padding to power-of-2 sizes
  - Health/metrics endpoint for monitoring
"""

from __future__ import annotations

import ctypes
import os
import time
import asyncio
import logging
import concurrent.futures
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from tokenizers import Tokenizer
    HAS_TOKENIZERS = True
except ImportError:
    HAS_TOKENIZERS = False

# ── Configuration ──────────────────────────────────────────────────────────────
# Tudo por env para trocar modelo/afinar consumo SEM rebuild: basta reiniciar
# o container (Modules/ é montado por volume).

# Embedding model — troca de modelo não requer mudança de código: aponte
# ONNX_EMBED_MODEL_PATH/ONNX_EMBED_TOKENIZER/ONNX_EMBED_DIM pro novo modelo.
# Candidatas com recall melhor que o e5-small (testar com rebuild_indices.py):
#   - intfloat/multilingual-e5-base   (278M, dim 768, int8 ≈ 280MB)
#   - Alibaba-NLP/gte-multilingual-base (305M, dim 768)
#   - BAAI/bge-m3 (568M, dim 1024) — só em máquina boa
# ── Base de modelos — resolvida relativa a ESTE arquivo, não ao CWD ──────────
# No start.sh antigo funcionava porque fazia `cd /app/Modules` antes de subir
# o onnxManager. No launcher unificado (CWD=/app) o "./Models/..." resolveria
# para /app/Models (inexistente). Path(__file__).parent = /app/Modules nos
# dois modos — o container monta Models/ dentro de Modules/ por volume.
_MODELS_BASE = Path(__file__).resolve().parent / "Models"

EMBED_MODEL_PATH   = os.getenv("ONNX_EMBED_MODEL_PATH",  str(_MODELS_BASE / "multilingual-e5-small/multilingual-e5-small.onnx"))
EMBED_TOKENIZER    = os.getenv("ONNX_EMBED_TOKENIZER", str(_MODELS_BASE / "multilingual-e5-small/tokenizer.json"))
EMBED_MAX_LENGTH   = max(32, int(os.getenv("ONNX_EMBED_MAX_LENGTH", "128")))
EMBED_DIM          = int(os.getenv("ONNX_EMBED_DIM", "384"))
EMBED_THREADS      = max(1, int(os.getenv("ONNX_EMBED_THREADS", "2")))
# Padding dinâmico: cada batch é paddado só até o texto mais longo dele,
# arredondado para múltiplo de PAD_MULTIPLE (shapes alinhados rendem melhor
# nos kernels SIMD e limitam a variedade de shapes). Antes era fixo em
# max_length (128 no embed / 512 no rerank) — ~10x de cálculo em texto curto.
# 0 ou 1 = sem arredondamento.
PAD_MULTIPLE       = max(1, int(os.getenv("ONNX_PAD_MULTIPLE", "8")))
# Teto de textos por chamada de inferência. A arena do ORT cresce com o batch
# e com workers concorrentes (medido: 3 batches de 128 → +850MB que não voltam).
# Chunkar aqui bounda o pico sem mudar a API.
EMBED_MAX_BATCH    = max(8, int(os.getenv("ONNX_EMBED_MAX_BATCH", "64")))
# Quantização: NÃO é feita em runtime. O serviço usa o `<nome>_int8.onnx` já
# armazenado ao lado do modelo base (ver _resolve_embed_model_path).

# Reranker model (ms-marco-MiniLM-L-6-v2)
RERANK_MODEL_PATH  = str(_MODELS_BASE / "ms-marco-MiniLM-L-6-v2/ms-marco-MiniLM-L-6-v2.onnx")
RERANK_TOKENIZER   = str(_MODELS_BASE / "ms-marco-MiniLM-L-6-v2/tokenizer.json")
RERANK_MAX_LENGTH  = 512
RERANK_THREADS     = max(1, int(os.getenv("ONNX_RERANK_THREADS", "2")))
RERANK_MAX_BATCH   = max(8, int(os.getenv("ONNX_RERANK_MAX_BATCH", "32")))

# Server
SERVER_HOST        = os.environ.get("AVA_BIND_HOST", "127.9.12.22")
SERVER_PORT        = 2002

# Thread pools — isolate embedding and reranker workloads.
# 4 workers × sessão intra-op concorrente era o que explodia a arena + arenas
# glibc; 2 já dão paralelismo suficiente para query + indexação.
EMBED_POOL_WORKERS  = max(1, int(os.getenv("ONNX_EMBED_POOL_WORKERS", "2")))
RERANK_POOL_WORKERS = max(1, int(os.getenv("ONNX_RERANK_POOL_WORKERS", "1")))
# Pool dedicado de ALTA PRIORIDADE (recall interativo de um chat ativo). Um
# worker reservado garante que indexação/extração em background não atrasem a
# resposta do turno que o usuário está esperando. `priority>0` no request
# roteia para estes pools.
EMBED_HI_WORKERS  = max(1, int(os.getenv("ONNX_EMBED_HI_WORKERS", "1")))
RERANK_HI_WORKERS = max(1, int(os.getenv("ONNX_RERANK_HI_WORKERS", "1")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [ONNX Manager] %(message)s")
log = logging.getLogger("ava.onnx_serving")


# ── Request / Response Models ──────────────────────────────────────────────────

class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)
    prefix: Optional[str] = Field(
        None,
        description="Optional prefix for each text: 'query' or 'passage' (e5 convention)."
    )
    # 0 = pool normal (indexação/background); >0 = pool dedicado de recall
    # interativo, para não ficar atrás de trabalho em background.
    priority: int = Field(0, ge=0, le=1)

class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int
    count: int
    latency_ms: float

class RerankRequest(BaseModel):
    query: str
    passages: list[str] = Field(..., min_length=1, max_length=256)
    priority: int = Field(0, ge=0, le=1)

class RerankResult(BaseModel):
    index: int
    score: float
    text: str

class RerankResponse(BaseModel):
    results: list[RerankResult]
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    embed_model: str
    rerank_model: str
    embed_provider: str
    rerank_provider: str
    uptime_s: float


# ── Tokenizer wrapper ─────────────────────────────────────────────────────────

class TokenizerWrapper:
    """Wraps the HuggingFace tokenizers library for batch encoding."""

    def __init__(self, path: str, max_length: int):
        self._max_length = max_length
        if HAS_TOKENIZERS:
            self._tok = Tokenizer.from_file(path)
            # Padding dinâmico (BatchLongest): sem `length`, paddar até o mais
            # longo do batch. Máscara de atenção zera o padding, então o
            # resultado do pooling não muda.
            self._tok.enable_padding(pad_to_multiple_of=PAD_MULTIPLE if PAD_MULTIPLE > 1 else None)
            self._tok.enable_truncation(max_length=max_length)
            self._backend = "tokenizers"
        else:
            self._backend = "simple"
            log.warning("tokenizers lib not found — using fallback tokenizer (reduced quality).")

    @property
    def backend(self) -> str:
        return self._backend

    def use_fixed_padding(self) -> None:
        """Volta ao padding fixo em max_length. Usado se o .onnx foi exportado
        com comprimento de sequência estático (dynamic padding quebraria)."""
        if self._backend == "tokenizers":
            self._tok.enable_padding(length=self._max_length)
            log.warning("Modelo ONNX com seq_len estático — usando padding fixo em %d.", self._max_length)

    def encode_batch(self, texts: list[str]) -> dict[str, np.ndarray]:
        if self._backend == "tokenizers":
            encoded = self._tok.encode_batch(texts)
            return {
                "input_ids":      np.array([e.ids            for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            }
        return self._simple_encode(texts)

    def encode_pairs(self, pairs: list[tuple[str, str]]) -> dict[str, np.ndarray]:
        if self._backend == "tokenizers":
            # Par nativo (query, passage): o post-processor do tokenizer insere
            # [CLS]/[SEP] corretamente e gera type_ids (0 = query, 1 = passage),
            # como o cross-encoder foi treinado. Truncamento longest_first.
            encoded = self._tok.encode_batch([(q, p) for q, p in pairs])
            return {
                "input_ids":      np.array([e.ids            for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids       for e in encoded], dtype=np.int64),
            }
        texts = [f"{q} [SEP] {p}" for q, p in pairs]
        out = self._simple_encode(texts)
        out["token_type_ids"] = np.zeros_like(out["input_ids"])
        return out

    def _simple_encode(self, texts: list[str]) -> dict[str, np.ndarray]:
        ml = self._max_length
        ids, masks = [], []
        for t in texts:
            tokens = t.lower().split()[:ml - 2]
            pad    = ml - len(tokens) - 2
            ids.append([101] + [hash(w) % 30000 + 100 for w in tokens] + [102] + [0] * pad)
            masks.append([1] * (len(tokens) + 2) + [0] * pad)
        return {
            "input_ids":      np.array(ids,   dtype=np.int64),
            "attention_mask": np.array(masks, dtype=np.int64),
        }


# ── Session options (memória) ─────────────────────────────────────────────────

def _memory_opts(intra: int, inter: int) -> ort.SessionOptions:
    """SessionOptions com tuning de memória.

    O default do ORT (arena CPU ativada + extend power-of-two) faz o RSS
    crescer até o PICO histórico e nunca voltar (medido: +850MB após 3
    batches de 128 textos). Aqui:
      - arena desativada → cada run aloca/desaloca direto (heap glibc, que
        o malloc_trim watchdog devolve ao OS);
      - mem_pattern off → não cacheia plano por shape (batches variam);
      - intra/inter-op baixos → menos buffers intermediários e menos
        threads concorrentes na mesma sessão.
    Custo: ~5-10% mais lento por run; ganho: RSS estável sob uso prolongado.
    """
    opts = ort.SessionOptions()
    opts.intra_op_num_threads     = intra
    opts.inter_op_num_threads     = inter
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode           = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena     = False
    opts.enable_mem_pattern       = False
    return opts


def _malloc_trim_watchdog(interval_s: float = 60.0) -> None:
    """Thread daemon: devolve ao OS o heap glibc liberado pelo free().

    glibc mantém memória free()da no heap do processo (brk/mmap trimming só
    acontece nas pontas). malloc_trim(0) força a devolução — essencial aqui
    porque os runs do ORT + numpy geram picos repetidos de alocação."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        return

    def _loop():
        while True:
            time.sleep(interval_s)
            try:
                libc.malloc_trim(0)
            except Exception:
                return

    threading.Thread(target=_loop, daemon=True, name="malloc-trim").start()


def _resolve_embed_model_path(base_path: str) -> str:
    """Retorna o modelo int8 pré-quantizado `<nome>_int8.onnx`, armazenado no
    mesmo diretório do modelo base (ex.: multilingual-e5-small.onnx →
    multilingual-e5-small_int8.onnx). Não quantiza nem converte nada em runtime.

    - Se o caminho já aponta para um arquivo *int8*, ou não é .onnx: usa como está.
    - Se o int8 não existe: cai no modelo base com warning (o ORT converte fp16→fp32
    na carga, mas ocupa mais RAM) — gere o int8 fora do serviço."""
    p = Path(base_path)
    if p.suffix != ".onnx" or "int8" in p.stem.lower():
        return base_path
    int8 = p.with_name(f"{p.stem}_int8.onnx")
    if int8.exists():
        return str(int8)
    log.warning(f"Modelo int8 não encontrado: {int8} — usando o modelo base sem quantizar ({p.name}). "
                "Coloque o int8 ao lado do modelo base para reduzir o consumo de RAM.")
    return base_path


# ── Embedding Model ────────────────────────────────────────────────────────────

class EmbeddingModel:
    """ONNX bi-encoder: multilingual-e5-small with mean pooling + L2 norm."""

    def __init__(self, model_path: str, tokenizer_path: str):
        opts = _memory_opts(EMBED_THREADS, 1)

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        # O int8 já vem pronto (resolvido em _resolve_embed_model_path). Se não
        # carregar, o erro sobe e o lifespan trata como fatal (rc=78).
        self._model_path = model_path
        self._session = ort.InferenceSession(model_path, opts, providers=providers)
        self._tokenizer = TokenizerWrapper(tokenizer_path, EMBED_MAX_LENGTH)
        self._provider  = self._session.get_providers()[0]

        # Se o eixo de sequência for estático (int), padding dinâmico não é possível.
        _seq_dim = self._session.get_inputs()[0].shape[1]
        if isinstance(_seq_dim, int):
            self._tokenizer.use_fixed_padding()

        # Pre-compute token_type_ids shape for models that need it
        self._needs_token_type_ids = "token_type_ids" in {
            i.name for i in self._session.get_inputs()
        }

        log.info(f"EmbeddingModel loaded — provider: {self._provider}")

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def provider(self) -> str:
        return self._provider

    def embed(self, texts: list[str], prefix: Optional[str] = None) -> np.ndarray:
        """
        Generate L2-normalized embeddings with mean pooling.

        Args:
            texts: List of input strings.
            prefix: Optional prefix per e5 convention ('query' or 'passage').

        Returns:
            np.ndarray of shape (len(texts), EMBED_DIM), float32, L2-normalized.
        """
        if prefix:
            texts = [f"{prefix}: {t}" for t in texts]

        # Chunking: bounda o tamanho de cada run do ORT (arena/alocador não
        # explode com requests grandes) preservando a ordem dos resultados.
        # Ordena por tamanho (textos parecidos no mesmo chunk → menos padding)
        # e restaura a ordem original no final.
        order   = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        chunks = [sorted_texts[i:i + EMBED_MAX_BATCH] for i in range(0, len(sorted_texts), EMBED_MAX_BATCH)]
        out: list[np.ndarray] = []
        for chunk in chunks:
            out.append(self._embed_batch(chunk))
        sorted_emb = np.concatenate(out, axis=0)
        result = np.empty_like(sorted_emb)
        result[np.asarray(order)] = sorted_emb
        return result

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        inputs = self._tokenizer.encode_batch(texts)
        ort_inputs: dict = {
            "input_ids":      inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }
        if self._needs_token_type_ids:
            ort_inputs["token_type_ids"] = np.zeros_like(inputs["input_ids"])

        # Run inference — output[0] = last_hidden_state (batch, seq_len, dim)
        token_embeddings = self._session.run(None, ort_inputs)[0]

        # Mean pooling with attention mask
        mask    = inputs["attention_mask"][:, :, np.newaxis].astype(np.float32)
        summed  = (token_embeddings * mask).sum(axis=1)
        counts  = mask.sum(axis=1).clip(min=1e-9)
        pooled  = (summed / counts).astype(np.float32)

        # L2 normalization — makes cosine = dot product (FAISS IndexFlatIP)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        return pooled / norms


# ── Reranker Model ─────────────────────────────────────────────────────────────

class RerankerModel:
    """ONNX cross-encoder: ms-marco-MiniLM-L-6-v2 with sigmoid scoring."""

    def __init__(self, model_path: str, tokenizer_path: str):
        opts = _memory_opts(RERANK_THREADS, 1)

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session   = ort.InferenceSession(model_path, opts, providers=providers)
        self._tokenizer = TokenizerWrapper(tokenizer_path, RERANK_MAX_LENGTH)
        self._provider  = self._session.get_providers()[0]

        # Se o eixo de sequência for estático (int), padding dinâmico não é possível.
        _seq_dim = self._session.get_inputs()[0].shape[1]
        if isinstance(_seq_dim, int):
            self._tokenizer.use_fixed_padding()

        self._needs_token_type_ids = "token_type_ids" in {
            i.name for i in self._session.get_inputs()
        }

        log.info(f"RerankerModel loaded — provider: {self._provider}")

    @property
    def provider(self) -> str:
        return self._provider

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """
        Score (query, passage) pairs via cross-encoder.

        Returns:
            np.ndarray of shape (len(passages),), float32, sigmoid-normalized [0, 1].
        """
        if not passages:
            return np.array([], dtype=np.float32)

        # Chunking igual ao embed: bounda cada run do ORT (passages de 256 ×
        # 512 tokens alocavam centenas de MB por request).
        # Ordena por tamanho para reduzir padding; restaura a ordem original.
        order   = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        sorted_p = [passages[i] for i in order]
        chunks = [sorted_p[i:i + RERANK_MAX_BATCH] for i in range(0, len(sorted_p), RERANK_MAX_BATCH)]
        sorted_scores = np.concatenate([self._score_batch(query, c) for c in chunks]).astype(np.float32)
        result = np.empty_like(sorted_scores)
        result[np.asarray(order)] = sorted_scores
        return result

    def _score_batch(self, query: str, passages: list[str]) -> np.ndarray:
        pairs  = [(query, p) for p in passages]
        inputs = self._tokenizer.encode_pairs(pairs)

        ort_inputs: dict = {
            "input_ids":      inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }
        if self._needs_token_type_ids:
            ort_inputs["token_type_ids"] = inputs.get(
                "token_type_ids", np.zeros_like(inputs["input_ids"])
            )

        # Run inference — logits shape: (batch, 1) or (batch, 2)
        logits = self._session.run(None, ort_inputs)[0].astype(np.float32)

        # Extract relevance score
        if logits.shape[-1] == 1:
            scores = logits[:, 0]
        else:
            scores = logits[:, 1]

        # Sigmoid normalization → [0, 1]
        scores = 1.0 / (1.0 + np.exp(-scores))
        return scores.astype(np.float32)

    def rerank(
        self,
        query: str,
        candidates: list[str],
        top_k: Optional[int] = None,
    ) -> list[tuple[int, float, str]]:
        """
        Rerank candidates by relevance to query.

        Returns:
            List of (original_index, score, text), sorted descending by score,
            truncated to top_k.
        """
        if not candidates:
            return []

        scores = self.score(query, candidates)
        ranked = sorted(
            [(i, float(scores[i]), candidates[i]) for i in range(len(candidates))],
            key=lambda x: x[1],
            reverse=True,
        )
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked


# ── Application State ──────────────────────────────────────────────────────────

@dataclass
class AppState:
    embed_model:    Optional[EmbeddingModel] = field(default=None)
    rerank_model:   Optional[RerankerModel]  = field(default=None)
    embed_pool:     concurrent.futures.ThreadPoolExecutor = field(default=None)
    rerank_pool:    concurrent.futures.ThreadPoolExecutor = field(default=None)
    embed_hi_pool:  concurrent.futures.ThreadPoolExecutor = field(default=None)
    rerank_hi_pool: concurrent.futures.ThreadPoolExecutor = field(default=None)
    start_time:     float = field(default=0.0)
    # Metrics
    embed_calls:    int = field(default=0)
    rerank_calls:   int = field(default=0)
    embed_latency_ms: float = field(default=0.0)
    rerank_latency_ms: float = field(default=0.0)

state = AppState()


# ── Lifespan ───────────────────────────────────────────────────────────────────

# Exit code EX_CONFIG (sysexits): config/dados irrecuperáveis. O supervisor
# restart_on_fail do start.sh NÃO reinicia serviços que saíram com 78 —
# sem isso um modelo corrompido gerava crash-loop eterno (restart a cada 5s).
EXIT_CONFIG = 78

# ── Modo unificado (launcher.py — AVA_UNIFIED=1) ─────────────────────────────
# No processo único, os._exit aqui mataria o orchestrator/memory junto. Com a
# flag de ambiente, _fatal_exit levanta SystemExit e marca _UNIFIED_FATAL —
# o canal pelo qual o launcher distingue 78 (fica fora, SEM restart) de crash
# comum (restart em 5s). Necessário porque o uvicorn engole SystemExit de
# lifespan (testado: captura BaseException no main() do LifespanOn e sai com
# SystemExit(3) DELE) — a flag é o único canal confiável.
_UNIFIED_FATAL = False

# Piso de tamanho de um .onnx válido — e5-small/MiniLM têm dezenas de MB.
# Arquivo truncado (download/zip interrompido) fica bem abaixo disso.
MIN_MODEL_BYTES = 10 * 1024 * 1024

_FATAL_FIX_HINT = (
    "Correção: rode `python3 scripts/verify_models.py` (revalida/rebaixa os "
    "modelos) e reinicie o container. O serviço fica fora até o modelo "
    "ser reparado — reiniciar em loop não resolve."
)


def _fatal_exit(msg: str) -> None:
    """Erro de startup irrecuperável: loga acionável e sai com EX_CONFIG.
    os._exit garante o código no container (o uvicorn captura exceções de
    lifespan e sairia com o código DELE, mascarando o 78).
    No modo unificado (launcher.py) os._exit mataria o processo único inteiro:
    levanta SystemExit + marca _UNIFIED_FATAL (canal p/ o launcher — ver
    comentário em EXIT_CONFIG acima)."""
    for h in log.handlers:
        try:
            h.flush()
        except Exception:
            pass
    log.error(msg)
    if os.environ.get("AVA_UNIFIED", "0") == "1":
        global _UNIFIED_FATAL
        _UNIFIED_FATAL = True
        raise SystemExit(EXIT_CONFIG)
    os._exit(EXIT_CONFIG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting AVA ONNX Serving...")

    # ── Validação de integridade dos modelos ──
    # ONNX truncado/corrompido (download ou extração interrompida — caso
    # real em instalação Windows) estoura InvalidProtobuf em
    # ort.InferenceSession. Valida existência + tamanho mínimo ANTES e
    # captura falha de carga com mensagem acionável — em vez de crash
    # opaque + loop de restart.
    # Só o EMBED é exigido no boot (toda turn faz recall). O RERANKER é
    # lazy (ver _ensure_rerank_model): seus ~35MB ficam fora da RAM
    # enquanto ninguém pede rerank.
    # Modelo efetivo = `<nome>_int8.onnx` ao lado do base (sem quantização em runtime).
    embed_model_file = _resolve_embed_model_path(EMBED_MODEL_PATH)
    for path, label in [
        (embed_model_file,  "Embedding model"),
        (EMBED_TOKENIZER,   "Embedding tokenizer"),
    ]:
        p = Path(path)
        if not p.exists():
            _fatal_exit(f"[FATAL] {label} não encontrado: {path} — {_FATAL_FIX_HINT}")
        if p.suffix == ".onnx" and p.stat().st_size < MIN_MODEL_BYTES:
            _fatal_exit(
                f"[FATAL] {label} TRUNCADO/corrompido: {path} tem "
                f"{p.stat().st_size} bytes (< {MIN_MODEL_BYTES} esperados) — {_FATAL_FIX_HINT}"
            )

    try:
        state.embed_model  = EmbeddingModel(embed_model_file, EMBED_TOKENIZER)
    except Exception as e:
        name = type(e).__name__
        hint = ""
        if "INVALID_PROTOBUF" in str(e) or "Protobuf" in name:
            hint = f" — arquivo do modelo CORROMPIDO. {_FATAL_FIX_HINT}"
        _fatal_exit(f"[FATAL] falha ao carregar modelo ONNX de embedding: {name}: {e}{hint}")

    # Create thread pools — isolate workloads to avoid contention
    state.embed_pool  = concurrent.futures.ThreadPoolExecutor(
        max_workers=EMBED_POOL_WORKERS, thread_name_prefix="embed"
    )
    state.rerank_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=RERANK_POOL_WORKERS, thread_name_prefix="rerank"
    )
    # Pools dedicados ao recall interativo (priority>0) — não competem com
    # indexação/extração em background.
    state.embed_hi_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=EMBED_HI_WORKERS, thread_name_prefix="embed-hi"
    )
    state.rerank_hi_pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=RERANK_HI_WORKERS, thread_name_prefix="rerank-hi"
    )

    # Warm up models — first inference is always slower (kernel compilation, etc.)
    log.info("Warming up embedding model...")
    _ = state.embed_model.embed(["warmup text"])
    log.info("Reranker fica LAZY — carrega na 1ª chamada de rerank (economia de ~35MB)")

    # Triagem: pre-aquecimento em background. Artefato ausente NAO e erro de
    # boot -- a rede e shadow e o sistema funciona sem ela.
    threading.Thread(target=_triage_warmup, name="triage-warmup",
                     daemon=True).start()

    # Watchdog de memória: devolve heap glibc ao OS a cada minuto.
    _malloc_trim_watchdog()

    state.start_time = time.time()
    log.info(
        f"AVA ONNX Serving ready — embed({state.embed_model.provider}, "
        f"dim={EMBED_DIM}, max_batch={EMBED_MAX_BATCH}) "
        f"+ rerank(lazy — carrega na 1ª chamada)"
    )
    yield

    state.embed_pool.shutdown(wait=False)
    state.rerank_pool.shutdown(wait=False)
    for pool in (state.embed_hi_pool, state.rerank_hi_pool):
        if pool is not None:
            pool.shutdown(wait=False)
    log.info("AVA ONNX Serving shut down")


# ── Reranker lazy (carrega na 1ª chamada) ──────────────────────────────────────

_rerank_lock = threading.Lock()

_RERANK_FIX_HINT = (
    "Correção: rode `python3 scripts/verify_models.py` dentro do container "
    "e reinicie — o serviço de embedding segue no ar."
)


def _ensure_rerank_model() -> RerankerModel:
    """Garante o reranker carregado — cria na 1ª chamada (lazy).

    O ms-marco-MiniLM só é usado quando o pipeline de memória/busca pede
    rerank; carregá-lo no boot custava ~35MB de RAM residente mesmo sem
    uso. Com o lock, chamadas concorrentes esperam a carga em vez de
    duplicar sessões do ORT. Falha de carga → HTTP 503 acionável — o
    embedding segue de pé (não é EX_CONFIG).
    """
    if state.rerank_model is not None:
        return state.rerank_model
    with _rerank_lock:
        if state.rerank_model is not None:  # double-checked locking
            return state.rerank_model
        # Mesma validação de integridade do boot (arquivo truncado →
        # InvalidProtobuf opaque); aqui a falha é SOFT (503), não fatal.
        for path, label in [
            (RERANK_MODEL_PATH,  "Reranker model"),
            (RERANK_TOKENIZER,   "Reranker tokenizer"),
        ]:
            p = Path(path)
            if not p.exists():
                raise HTTPException(
                    status_code=503,
                    detail=f"Reranker indisponível: {label} não encontrado: {path} — {_RERANK_FIX_HINT}",
                )
            if p.suffix == ".onnx" and p.stat().st_size < MIN_MODEL_BYTES:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"Reranker indisponível: {label} TRUNCADO/corrompido: "
                        f"{path} tem {p.stat().st_size} bytes (< {MIN_MODEL_BYTES} "
                        f"esperados) — {_RERANK_FIX_HINT}"
                    ),
                )
        try:
            log.info("Carregando reranker (lazy — 1ª chamada de rerank)...")
            model = RerankerModel(RERANK_MODEL_PATH, RERANK_TOKENIZER)
            _ = model.score("warmup", ["test passage"])  # kernels do 1º run
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Reranker indisponível (falha ao carregar: {type(e).__name__}: {e}) — {_RERANK_FIX_HINT}",
            )
        state.rerank_model = model
        log.info(f"Reranker pronto — provider: {model.provider}")
        return model


# ── FastAPI App ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AVA ONNX Serving",
    version="1.0.0",
    description="Unified REST API for ONNX embedding and reranking models.",
    lifespan=lifespan,
)

try:
    from Modules.internal_auth import install_internal_auth, internal_bind_host
except ImportError:
    import internal_auth as _ia
    install_internal_auth = _ia.install_internal_auth
    internal_bind_host = _ia.internal_bind_host

install_internal_auth(app, service_name="onnxManager")


# ── POST /v1/embed ─────────────────────────────────────────────────────────────

@app.post("/v1/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    """
    Generate L2-normalized embeddings for a batch of texts.

    Supports optional e5 prefix convention:
    - prefix="query"   → prepends "query: " to each text
    - prefix="passage" → prepends "passage: " to each text
    - prefix=None      → no prefix (original text as-is)

    Returns embeddings as float32 arrays, ready for FAISS IndexFlatIP.
    """
    t0   = time.perf_counter()
    loop = asyncio.get_event_loop()

    embeddings = await loop.run_in_executor(
        state.embed_hi_pool if req.priority > 0 else state.embed_pool,
        state.embed_model.embed,
        req.texts,
        req.prefix,
    )

    latency = (time.perf_counter() - t0) * 1000
    state.embed_calls += 1
    state.embed_latency_ms += latency

    return EmbedResponse(
        embeddings  = embeddings.tolist(),
        dim         = EMBED_DIM,
        count       = len(req.texts),
        latency_ms  = round(latency, 2),
    )


# ── POST /v1/rerank ───────────────────────────────────────────────────────────

@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(req: RerankRequest):
    """
    Score and rank passages against a query using cross-encoder.

    Returns results sorted by descending relevance score (sigmoid-normalized [0, 1]).
    Each result includes the original index, score, and passage text.
    """
    t0   = time.perf_counter()
    loop = asyncio.get_event_loop()

    model = _ensure_rerank_model()  # lazy-load na 1ª chamada (503 se indisponível)
    scored = await loop.run_in_executor(
        state.rerank_hi_pool if req.priority > 0 else state.rerank_pool,
        model.rerank,
        req.query,
        req.passages,
    )

    latency = (time.perf_counter() - t0) * 1000
    state.rerank_calls += 1
    state.rerank_latency_ms += latency

    results = [
        RerankResult(index=idx, score=round(score, 6), text=text)
        for idx, score, text in scored
    ]

    return RerankResponse(
        results    = results,
        latency_ms = round(latency, 2),
    )


# ── POST /v1/score ────────────────────────────────────────────────────────────

class ScoreRequest(BaseModel):
    query: str
    passages: list[str] = Field(..., min_length=1, max_length=256)
    priority: int = Field(0, ge=0, le=1)

class ScoreResponse(BaseModel):
    scores: list[float]
    latency_ms: float

@app.post("/v1/score", response_model=ScoreResponse)
async def score(req: ScoreRequest):
    """
    Raw cross-encoder scoring — returns scores for each (query, passage) pair.

    Unlike /v1/rerank, this does NOT sort or truncate results.
    Useful when the caller wants to handle ranking themselves.
    """
    t0   = time.perf_counter()
    loop = asyncio.get_event_loop()

    model = _ensure_rerank_model()  # lazy-load na 1ª chamada (503 se indisponível)
    scores = await loop.run_in_executor(
        state.rerank_hi_pool if req.priority > 0 else state.rerank_pool,
        model.score,
        req.query,
        req.passages,
    )

    latency = (time.perf_counter() - t0) * 1000
    state.rerank_calls += 1
    state.rerank_latency_ms += latency

    return ScoreResponse(
        scores     = scores.tolist(),
        latency_ms = round(latency, 2),
    )


# ── Triagem de memoria (Fase 2) ───────────────────────────────────────────────
# A rede de triagem NAO tem autoridade de escrita: em shadow mode ela so
# registra o que faria. Por isso o load e lazy e a ausencia do artefato degrada
# para "sem triagem" -- nunca _fatal_exit, que e reservado ao embed.

TRIAGE_MODEL_DIR = Path(os.getenv(
    "AVA_TRIAGE_MODEL_DIR",
    str(Path(__file__).resolve().parent / "memory" / "models"),
))
TRIAGE_MODEL_VERSION = os.getenv("AVA_TRIAGE_MODEL_VERSION", "triage_v1")
TRIAGE_ENABLED = os.getenv("AVA_MEMORY_TRIAGE", "1") != "0"
# Limiar de abstencao por confianca. O run_shadow aplica o mesmo valor
# (AVA_MEMORY_TRIAGE_SHADOW_MIN_CONF); ler a MESMA env var aqui evita que
# /v1/triage responda abstain=false num caso que o shadow trataria como
# abstenção -- era o bug de contrato da §5.8 do documento de pendencias.
TRIAGE_MIN_CONFIDENCE = float(
    os.getenv("AVA_MEMORY_TRIAGE_SHADOW_MIN_CONF", "0.55"))


class TriageModel:
    """Wrapper lazy do ONNX de triagem + metadados do artefato.

    O artefato e um par: <version>.onnx (o grafo) e <version>.json (dimensoes,
    ordem das classes, fingerprint das features). Ler o JSON e obrigatorio --
    assumir PAIR_CLASSES completo quando o treino viu 4 de 6 classes faria o
    servico nomear as probabilidades erradas.
    """

    def __init__(self, model_dir: Path, version: str):
        self.model_dir = Path(model_dir)
        self.version = version
        self.onnx_path = self.model_dir / f"{version}.onnx"
        self.meta_path = self.model_dir / f"{version}.json"
        self.session: Optional[ort.InferenceSession] = None
        self.meta: dict = {}
        self.error: str = ""
        self.loaded_at: float = 0.0

    @property
    def available(self) -> bool:
        return self.session is not None

    def load(self) -> bool:
        """Carrega o artefato. Devolve False (sem excecao) se indisponivel."""
        if self.session is not None:
            return True
        if not TRIAGE_ENABLED:
            self.error = "disabled_by_flag"
            return False
        if not self.onnx_path.is_file():
            self.error = f"modelo ausente: {self.onnx_path}"
            return False
        try:
            import json as _json
            if self.meta_path.is_file():
                self.meta = _json.loads(self.meta_path.read_text("utf-8"))
            else:
                self.meta = {}
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(self.onnx_path), sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.loaded_at = time.time()
            self.error = ""
            log.info(
                f"[TRIAGE] modelo {self.version} carregado "
                f"({self.onnx_path.name}, classes={self.meta.get('pair_classes')})"
            )
            return True
        except Exception as e:  # noqa: BLE001
            self.session = None
            self.error = f"{type(e).__name__}: {e}"
            log.warning(f"[TRIAGE] falha ao carregar {self.onnx_path}: {self.error}")
            return False

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probabilidades (n, k) na ordem de meta['pair_classes']."""
        if self.session is None:
            raise RuntimeError("modelo de triagem nao carregado")
        return self.session.run(None, {"input": X.astype(np.float32)})[0]


_triage_model: Optional[TriageModel] = None
_triage_lock = threading.Lock()


def _ensure_triage_model() -> Optional[TriageModel]:
    """Lazy-load com lock. None quando indisponivel (degradacao limpa)."""
    global _triage_model
    if _triage_model is not None and _triage_model.available:
        return _triage_model
    with _triage_lock:
        if _triage_model is None:
            _triage_model = TriageModel(TRIAGE_MODEL_DIR, TRIAGE_MODEL_VERSION)
        if _triage_model.load():
            return _triage_model
        return None


def _triage_warmup() -> None:
    """Pre-aquecimento em background: nao bloqueia o boot."""
    try:
        m = _ensure_triage_model()
        if m is not None:
            log.info("[TRIAGE] pre-aquecido")
    except Exception as e:  # noqa: BLE001
        log.info(f"[TRIAGE] warmup ignorado: {type(e).__name__}: {e}")


class TriageSegment(BaseModel):
    id: int
    text: str = ""
    role: str = "user"
    embedding: Optional[list[float]] = None


class TriageCandidate(BaseModel):
    id: int
    text: str = ""
    embedding: Optional[list[float]] = None


class TriageRequest(BaseModel):
    segments: list[TriageSegment] = Field(..., min_length=1, max_length=64)
    candidates: list[TriageCandidate] = Field(default_factory=list,
                                              max_length=256)
    # Vetores ja calculados dos segmentos, na ordem de segments. Quando vem
    # preenchido, nao ha custo de embed.
    embeddings: Optional[list[list[float]]] = None
    compute_cross_encoder: bool = True
    priority: int = Field(0, ge=0, le=1)


class TriagePair(BaseModel):
    segment_id: int
    candidate_id: int
    cosine: float
    ce_score: Optional[float] = None
    probs: dict[str, float] = Field(default_factory=dict)
    label: str = ""
    confidence: float = 0.0
    abstain: bool = False


class TriageSegmentDecision(BaseModel):
    """Decisao no nivel do SEGMENTO (artefato com unit='segment')."""
    segment_id: int
    label: str = ""
    confidence: float = 0.0
    abstain: bool = False
    probs: dict[str, float] = Field(default_factory=dict)


class TriageResponse(BaseModel):
    pairs: list[TriagePair]
    # Preenchido so quando o artefato carregado tem unit='segment'. Os dois
    # layouts nao sao intercambiaveis: o de par decide por candidato, o de
    # segmento decide se o segmento vira memoria. Manter os dois campos
    # explicitos impede que um chamador leia 'pairs' vazio como "sem decisao".
    segments: list[TriageSegmentDecision] = Field(default_factory=list)
    unit: str = "pair"
    model_version: str = ""
    feature_fingerprint: str = ""
    # Autoridade declarada no artefato ("none" | "veto"). O shadow le isto
    # para saber se pode agir; hoje o artefato declara "none" e a rede so
    # observa. Sem propagar, o campo no JSON seria decorativo.
    authority: str = "none"
    degraded: bool = False
    reason: str = ""
    latency_ms: float = 0.0


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


async def _triage_segment(req: "TriageRequest", model: "TriageModel",
                         ce_scores: dict, ce_failed: bool,
                         t0: float, *, seg_embs: np.ndarray,
                         cand_embs: np.ndarray) -> "TriageResponse":
    """Inferencia com artefato de SEGMENTO (unit='segment').

    Uma linha por segmento: o builder agrega os pares daquele segmento
    (max + media do bloco escalar). O modelo responde "este segmento vira
    memoria?" -- ADD vs DISCARD -- e o limiar vem do artefato, calibrado sob
    custo assimetrico no treino.

    O estagio 2 (novo vs ja existe) NAO e previsto aqui: medido AUC 0,564 no
    nivel do segmento e a cosine invertida (o "ja existe" tem cosine maior).
    Quando o artefato declara stage2.trained=false, a resposta marca
    abstain=True para tudo que nao for DISCARD -- o chamador manda ao LLM.
    """
    try:
        from memory.memory_triage_features import (
            build_segment_batch, segment_fingerprint)
    except ImportError:
        from Modules.memory.memory_triage_features import (  # type: ignore
            build_segment_batch, segment_fingerprint)

    want_fp = model.meta.get("feature_fingerprint")
    got_fp = segment_fingerprint()
    if want_fp and want_fp != got_fp:
        log.warning(
            f"[TRIAGE] artefato de segmento {model.version} treinado com "
            f"features {want_fp}, builder atual e {got_fp}: degradado")
        return TriageResponse(
            pairs=[], segments=[], unit="segment",
            model_version=model.version, feature_fingerprint=got_fp,
            degraded=True, reason=f"feature_mismatch:{want_fp}!={got_fp}",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    classes = model.meta.get("classes") or []
    if not classes:
        return TriageResponse(
            pairs=[], segments=[], unit="segment",
            model_version=model.version, feature_fingerprint=got_fp,
            degraded=True, reason="classes_missing",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    threshold = float(model.meta.get("threshold") or 0.5)
    stage2_trained = bool((model.meta.get("stage2") or {}).get("trained"))
    add_idx = classes.index("ADD") if "ADD" in classes else 1

    groups: list[list[dict]] = []
    for si, s in enumerate(req.segments):
        rows = []
        for ci, c in enumerate(req.candidates):
            ce = ce_scores.get((s.id, c.id))
            rows.append({
                # Embeddings ja calculados pelo chamador (o endpoint calcula
                # uma vez, com fallback para o embedder). Usar s.embedding
                # aqui daria cosine 0 sempre que o cliente nao mandasse o
                # vetor -- e o cliente nao manda.
                "cosine": _cosine(seg_embs[si], cand_embs[ci]),
                "cross_encoder_score": ce,
                "used_in_answer": 0,
                "rank": ci + 1,
                "role": s.role,
                "n_chars": len(s.text or ""),
                "has_deictic": 0,
                "segment_index": 0,
                "weight": 1.0,
                "n_candidates": len(req.candidates),
                "candidate_id": c.id,
                "candidate_text_snapshot": c.text or "",
            })
        groups.append(rows)

    X = build_segment_batch(groups)
    probs = await asyncio.get_event_loop().run_in_executor(
        None, model.predict, X)

    out: list[TriageSegmentDecision] = []
    for i, s in enumerate(req.segments):
        p = probs[i]
        named = {classes[j]: round(float(p[j]), 6) for j in range(len(classes))}
        # A decisao vem do LIMIAR calibrado no treino, nao do argmax. O limiar
        # saiu da varredura do custo assimetrico (perder ADD vale 5x gravar
        # duplicata) e pode ser bem diferente de 0,5 -- medido, 0,29 no
        # artefato atual. Usar argmax aqui ignoraria a calibracao inteira.
        p_add = float(p[add_idx])
        label = "ADD" if p_add >= threshold else "DISCARD"
        conf = p_add if label == "ADD" else (1.0 - p_add)
        # Abstenção: sem cross-encoder, abaixo do limiar de confianca, ou
        # quando o estagio 2 nao existe e o segmento NAO foi descartado --
        # nesse caso "vira memoria" e tudo que a rede sabe dizer, e quem
        # decide novo-vs-existente e o LLM.
        abstain = bool(
            ce_failed
            or conf < TRIAGE_MIN_CONFIDENCE
            or (not stage2_trained and label != "DISCARD")
        )
        out.append(TriageSegmentDecision(
            segment_id=s.id, label=label, confidence=round(conf, 6),
            abstain=abstain, probs=named,
        ))

    return TriageResponse(
        pairs=[], segments=out, unit="segment",
        model_version=model.version,
        feature_fingerprint=model.meta.get("feature_fingerprint", ""),
        degraded=False,
        reason="cross_encoder_unavailable" if ce_failed else "",
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.post("/v1/triage", response_model=TriageResponse)
async def triage(req: TriageRequest):
    """Score de pares (segmento, candidato) pela rede de triagem.

    Uma passada, tudo de uma vez: o chamador manda o turno inteiro e recebe
    todas as probabilidades. priority=0 sempre -- triagem e background e
    nunca disputa pool com o recall interativo.
    """
    t0 = time.perf_counter()
    model = _ensure_triage_model()
    if model is None:
        # Degradacao explicita: o chamador precisa saber que nao houve score,
        # nao receber zeros que pareceriam "confianca baixa".
        return TriageResponse(
            pairs=[], model_version=TRIAGE_MODEL_VERSION, degraded=True,
            reason=(_triage_model.error if _triage_model else "unavailable"),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    if not req.candidates:
        return TriageResponse(pairs=[], model_version=model.version,
                              feature_fingerprint=model.meta.get(
                                  "feature_fingerprint", ""),
                              authority=str(model.meta.get("authority") or "none"),
                              latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    loop = asyncio.get_event_loop()

    # ── Embeddings dos segmentos ─────────────────────────────────────────────
    if req.embeddings and len(req.embeddings) == len(req.segments):
        seg_embs = np.asarray(req.embeddings, dtype=np.float32)
    else:
        texts = [s.text for s in req.segments]
        seg_embs = await loop.run_in_executor(
            state.embed_pool, state.embed_model.embed, texts, "query")
        seg_embs = np.asarray(seg_embs, dtype=np.float32)

    # ── Embeddings dos candidatos ────────────────────────────────────────────
    cand_embs = np.zeros((len(req.candidates), EMBED_DIM), dtype=np.float32)
    missing = []
    for i, c in enumerate(req.candidates):
        if c.embedding and len(c.embedding) == EMBED_DIM:
            cand_embs[i] = np.asarray(c.embedding, dtype=np.float32)
        else:
            missing.append(i)
    if missing:
        got = await loop.run_in_executor(
            state.embed_pool, state.embed_model.embed,
            [req.candidates[i].text for i in missing], "passage")
        got = np.asarray(got, dtype=np.float32)
        for j, i in enumerate(missing):
            cand_embs[i] = got[j]

    # ── Cross-encoder (opcional) ─────────────────────────────────────────────
    ce_scores: dict[tuple[int, int], float] = {}
    ce_failed = False
    if req.compute_cross_encoder:
        try:
            rmodel = _ensure_rerank_model()
            for s in req.segments:
                passages = [c.text for c in req.candidates]
                if not any(passages):
                    continue
                scores = await loop.run_in_executor(
                    state.rerank_pool, rmodel.score, s.text, passages)
                for c, sc in zip(req.candidates, scores):
                    ce_scores[(s.id, c.id)] = float(sc)
        except Exception as e:  # noqa: BLE001
            # NUNCA substituir por 0: isso muda a distribuicao vista no treino.
            ce_failed = True
            log.info(f"[TRIAGE] cross-encoder indisponivel: {type(e).__name__}: {e}")

    # ── Features + inferencia ────────────────────────────────────────────────
    try:
        from memory.memory_triage_features import build_batch, feature_fingerprint
    except ImportError:  # execucao standalone fora do pacote
        from Modules.memory.memory_triage_features import (  # type: ignore
            build_batch, feature_fingerprint)

    # Trava de contrato: o artefato carrega o fingerprint das features com que
    # foi treinado. Se o builder mudou (ex.: v1 com 1552 dims -> v2 com 20) sem
    # o ONNX ser retreinado, o modelo receberia um vetor de outra dimensao e a
    # inferencia falharia por linha, no meio do turno. Degradar com motivo
    # explicito e a unica saida segura -- shadow e observabilidade, nao
    # caminho critico.
    # ── Artefato de SEGMENTO (unit='segment') ────────────────────────────────
    # Layout diferente do de par: uma linha por segmento, agregando os pares.
    # Despacha antes da trava de fingerprint de par, porque os dois builders
    # tem hashes distintos por construcao.
    if (model.meta.get("unit") or "pair") == "segment":
        return await _triage_segment(req, model, ce_scores, ce_failed, t0,
                                     seg_embs=seg_embs, cand_embs=cand_embs)

    want_fp = model.meta.get("feature_fingerprint")
    got_fp = feature_fingerprint()
    if want_fp and want_fp != got_fp:
        log.warning(
            f"[TRIAGE] artefato {model.version} treinado com features "
            f"{want_fp}, builder atual e {got_fp}: servico degradado ate "
            f"retreinar")
        return TriageResponse(
            pairs=[], model_version=model.version, feature_fingerprint=got_fp,
            degraded=True,
            reason=f"feature_mismatch:{want_fp}!={got_fp}",
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    rows, es, ec = [], [], []
    keys: list[tuple[int, int]] = []
    n_candidates = len(req.candidates)
    cosines: list[float] = []
    for si, s in enumerate(req.segments):
        for ci, c in enumerate(req.candidates):
            ce = ce_scores.get((s.id, c.id))
            # A cosine e calculada aqui e passada explicitamente: o builder a
            # usaria de row["cosine"] e renormalizaria de novo se o campo
            # estivesse ausente. Calcular uma vez mantem o custo O(n*m) em uma
            # passada e o numero identico ao do treino.
            cos = _cosine(seg_embs[si], cand_embs[ci])
            cosines.append(cos)
            rows.append({
                "cosine": cos,
                "cross_encoder_score": ce,
                "used_in_answer": 0,
                "rank": ci + 1,
                "role": s.role,
                "n_chars": len(s.text or ""),
                "has_deictic": 0,
                "segment_index": si,
                "weight": 1.0,
                # Contexto do turno: mesmo numero que o treino reconstroi a
                # partir das linhas do segmento. Sem isso a feature entra
                # sempre como ausente e o modelo ve uma distribuicao que
                # nunca viu.
                "n_candidates": n_candidates,
                "candidate_text_snapshot": c.text or "",
            })
            es.append(seg_embs[si])
            ec.append(cand_embs[ci])
            keys.append((s.id, c.id))

    X = build_batch(rows, es, ec, cosines=cosines)
    probs = await loop.run_in_executor(None, model.predict, X)

    classes = model.meta.get("pair_classes") or []
    # NUNCA inferir os nomes pelo prefixo de PAIR_CLASSES. O treino remapeia as
    # classes presentes para 0..k-1 e exporta o nome na ordem EXATA das colunas;
    # quando uma classe nao aparece no dataset (hoje CONFLICT), o sklearn
    # renumera e o prefixo nomeia as probabilidades erradas -- o modelo "parece
    # funcionar" e rotula tudo trocado. Sem metadado, a saida e degradada.
    if not classes:
        return TriageResponse(
            pairs=[], degraded=True, reason="pair_classes_missing",
            model_version=model.version,
            feature_fingerprint=model.meta.get("feature_fingerprint", ""),
        )
    if len(classes) != probs.shape[1]:
        return TriageResponse(
            pairs=[], degraded=True,
            reason=f"pair_classes_mismatch:{len(classes)}!={probs.shape[1]}",
            model_version=model.version,
            feature_fingerprint=model.meta.get("feature_fingerprint", ""),
        )

    out: list[TriagePair] = []
    for i, (sid, cid) in enumerate(keys):
        p = probs[i]
        named = {classes[j]: round(float(p[j]), 6) for j in range(len(classes))}
        best_j = int(np.argmax(p))
        out.append(TriagePair(
            segment_id=sid,
            candidate_id=cid,
            cosine=round(rows[i]["cosine"], 6),
            ce_score=rows[i]["cross_encoder_score"],
            probs=named,
            label=classes[best_j],
            confidence=round(float(p[best_j]), 6),
            # Sem cross-encoder a decisao e abstain: a feature mais forte do
            # par esta ausente e o modelo foi treinado com ela presente.
            #
            # O limiar de confianca entra AQUI tambem, nao so no run_shadow.
            # Antes, /v1/triage devolvia abstain=false com confianca 0.444 e
            # quem chamasse o endpoint direto (fora do shadow) recebia uma
            # decisao que o caminho real trataria como abstenção. Os dois
            # lados leem a MESMA env var para nao divergirem.
            abstain=bool(
                ce_failed
                or rows[i]["cross_encoder_score"] is None
                or float(p[best_j]) < TRIAGE_MIN_CONFIDENCE
            ),
        ))

    return TriageResponse(
        pairs=out,
        model_version=model.version,
        feature_fingerprint=model.meta.get("feature_fingerprint", ""),
        authority=str(model.meta.get("authority") or "none"),
        degraded=False,
        reason="cross_encoder_unavailable" if ce_failed else "",
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


# ── GET /health ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    uptime = time.time() - state.start_time
    return HealthResponse(
        status         = "ok",
        embed_model    = Path(state.embed_model.model_path).stem if state.embed_model else Path(EMBED_MODEL_PATH).stem,
        rerank_model   = Path(RERANK_MODEL_PATH).stem,
        embed_provider = state.embed_model.provider if state.embed_model else "N/A",
        rerank_provider= state.rerank_model.provider if state.rerank_model else "N/A",
        uptime_s       = round(uptime, 1),
    )


# ── GET /metrics ───────────────────────────────────────────────────────────────

@app.get("/metrics")
async def metrics():
    avg_embed  = (state.embed_latency_ms / state.embed_calls) if state.embed_calls else 0.0
    avg_rerank = (state.rerank_latency_ms / state.rerank_calls) if state.rerank_calls else 0.0
    return {
        "embed": {
            "total_calls":    state.embed_calls,
            "avg_latency_ms": round(avg_embed, 2),
        },
        "rerank": {
            "total_calls":    state.rerank_calls,
            "avg_latency_ms": round(avg_rerank, 2),
        },
        "uptime_s": round(time.time() - state.start_time, 1),
    }


# ── Entrypoint ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "onnxManager:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        log_level="info",
        workers=1,            # Single worker — models are in-process, no duplication
    )