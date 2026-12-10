# Alpha AI (AVA) — ONNX Client — Lightweight async HTTP client for the unified ONNX serving API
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
AVA ONNX Client — Lightweight async HTTP client for the unified ONNX serving API.

Provides two client classes:
  - EmbeddingClient  → calls /v1/embed
  - RerankerClient   → calls /v1/rerank and /v1/score

Uses httpx.AsyncClient with connection pooling for maximum throughput.
Thread-safe: a single client instance can be shared across the application.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] [ONNX] %(message)s")
log = logging.getLogger("ava.onnx_client")

# Default ONNX serving endpoint
# AVA_ONNX_URL permite apontar para outra instancia (teste, porta alternativa,
# segundo host). Sem isso o client sempre fala com o servico de producao e nao
# ha como exercitar o caminho novo sem reiniciar o stack inteiro.
DEFAULT_ONNX_BASE_URL = os.environ.get("AVA_ONNX_URL",
                                       "http://127.9.12.22:2002")


def _auth_headers() -> dict[str, str]:
    """Headers de auth interna (AVA_INTERNAL_TOKEN).

    O onnxManager instala o middleware de auth (install_internal_auth) e
    rejeita com 401 qualquer POST sem `Authorization: Bearer <token>`.
    Usa Modules.internal_auth quando disponível; fallback: env var direta
    (o onnx_client também roda standalone fora do pacote Modules).
    """
    try:
        from Modules.internal_auth import internal_token
        tok = internal_token()
    except Exception:
        tok = os.environ.get("AVA_INTERNAL_TOKEN", "").strip() or None
    return {"Authorization": f"Bearer {tok}"} if tok else {}


# ── Embedding Client ──────────────────────────────────────────────────────────

class EmbeddingClient:
    """
    Async client for the /v1/embed endpoint.

    Usage:
        client = EmbeddingClient()
        vecs = await client.embed(["hello world", "another text"])
        vec  = await client.embed_one("single text")
        qvec = await client.embed_query("search query")
        pvec = await client.embed_passages(["doc1 text", "doc2 text"])
    """

    def __init__(
        self,
        base_url: str = DEFAULT_ONNX_BASE_URL,
        timeout: float = 9999999.0,
        max_connections: int = 20,
    ):
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections // 2,
            ),
            headers={"Content-Type": "application/json", **_auth_headers()},
        )

    # ── Core embed ───────────────────────────────────────────────────────────

    async def embed(
        self,
        texts: list[str],
        prefix: Optional[str] = None,
        priority: int = 0,
    ) -> np.ndarray:
        """
        Generate L2-normalized embeddings for a batch of texts.

        Args:
            texts: List of input strings.
            prefix: Optional e5 prefix ('query' or 'passage').

        Returns:
            np.ndarray of shape (len(texts), 384), float32.
        """
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        payload = {"texts": texts}
        if prefix:
            payload["prefix"] = prefix
        if priority:
            # >0 = pool dedicado de recall interativo (não compete com
            # indexação/extração em background).
            payload["priority"] = int(priority)

        resp = await self._client.post("/v1/embed", json=payload)
        resp.raise_for_status()
        data = resp.json()

        return np.array(data["embeddings"], dtype=np.float32)

    # ── Convenience methods ──────────────────────────────────────────────────

    async def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text — returns 1D array of shape (384,)."""
        result = await self.embed([text])
        return result[0]

    async def embed_query(self, text: str) -> np.ndarray:
        """Embed a query with the 'query' prefix (e5 convention).

        Prioridade alta: o recall interativo de um chat ativo não deve ficar
        atrás de embeddings de indexação/extração em background.
        """
        result = await self.embed([text], prefix="query", priority=1)
        return result[0]

    async def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed passages with the 'passage' prefix (e5 convention)."""
        return await self.embed(texts, prefix="passage")

    async def embed_batch_two(self, text_a: str, text_b: str) -> tuple[np.ndarray, np.ndarray]:
        """Embed two texts in a single API call — avoids double overhead."""
        result = await self.embed([text_a, text_b])
        return result[0], result[1]

    # ── Similarity utilities ─────────────────────────────────────────────────

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors (assumes L2-normalized → dot product)."""
        return float(np.dot(a, b))

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()


# ── Reranker Client ────────────────────────────────────────────────────────────

class RerankerClient:
    """
    Async client for the /v1/rerank and /v1/score endpoints.

    Usage:
        client = RerankerClient()
        scored = await client.rerank("query text", ["passage 1", "passage 2"])
        scores = await client.score("query text", ["passage 1", "passage 2"])
    """

    def __init__(
        self,
        base_url: str = DEFAULT_ONNX_BASE_URL,
        timeout: float = 9999999.0,
        max_connections: int = 20,
    ):
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections // 2,
            ),
            headers={"Content-Type": "application/json", **_auth_headers()},
        )

    # ── Core methods ─────────────────────────────────────────────────────────

    async def score(self, query: str, passages: list[str], priority: int = 1) -> np.ndarray:
        """
        Raw cross-encoder scores for (query, passage) pairs.

        Prioridade alta por padrão: o rerank está no caminho crítico do recall
        do turno (o auto-link em background é fire-and-forget e pode esperar).
        """
        if not passages:
            return np.array([], dtype=np.float32)

        resp = await self._client.post("/v1/score", json={
            "query": query,
            "passages": passages,
            "priority": int(priority),
        })
        resp.raise_for_status()
        data = resp.json()

        return np.array(data["scores"], dtype=np.float32)

    async def rerank(
        self,
        query: str,
        candidates: list[str],
        top_k: Optional[int] = None,
    ) -> list[tuple[int, float, str]]:
        """
        Rerank candidates by relevance to query.

        Returns:
            List of (original_index, score, text), sorted descending by score.
            Truncated to top_k if specified.
        """
        if not candidates:
            return []

        resp = await self._client.post("/v1/rerank", json={
            "query": query,
            "passages": candidates,
        })
        resp.raise_for_status()
        data = resp.json()

        results = [
            (r["index"], r["score"], r["text"])
            for r in data["results"]
        ]

        if top_k is not None:
            results = results[:top_k]

        return results

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()


class TriageClient:
    """Client async do /v1/triage (rede de triagem de memoria, Fase 2).

    Uso:
        client = TriageClient()
        resp = await client.classify(segments=[...], candidates=[...])

    O endpoint devolve degraded=True quando o artefato ONNX nao esta
    carregado. Isso NAO e excecao: e o estado normal antes do primeiro treino
    e o chamador deve tratar como "sem triagem", nunca como erro do turno.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_ONNX_BASE_URL,
        timeout: float = 60.0,
        max_connections: int = 8,
    ):
        self._base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_connections // 2,
            ),
            headers={"Content-Type": "application/json", **_auth_headers()},
        )

    async def classify(
        self,
        segments: list[dict],
        candidates: list[dict],
        embeddings: Optional[list[list[float]]] = None,
        compute_cross_encoder: bool = True,
    ) -> dict:
        """Classifica todos os pares (segmento, candidato) numa passada.

        segments: [{id, text, role, embedding?}]
        candidates: [{id, text, embedding?}]

        Devolve o JSON cru do /v1/triage. Nunca levanta por degradacao --
        so por falha de transporte, que o chamador trata como best-effort.
        """
        payload = {
            "segments": segments,
            "candidates": candidates,
            "compute_cross_encoder": bool(compute_cross_encoder),
            # Triagem e background: nunca disputa pool com o recall do turno.
            "priority": 0,
        }
        if embeddings is not None:
            payload["embeddings"] = embeddings
        resp = await self._client.post("/v1/triage", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def close(self):
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()


# ── Health Check ───────────────────────────────────────────────────────────────

async def check_health(base_url: str = DEFAULT_ONNX_BASE_URL) -> dict:
    """Quick health check of the ONNX serving API."""
    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=9999999.0) as client:
        resp = await client.get("/health")
        resp.raise_for_status()
        return resp.json()