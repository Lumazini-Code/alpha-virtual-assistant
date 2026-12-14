# Alpha AI (AVA) — Orçamento de contexto com medição ancorada
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

"""
context_budget.py — Mede o prompt a partir do que o provider já reportou.

O provider devolve o consumo real de tokens em cada resposta. Recalcular o
prefixo inteiro por caracteres a cada turno infla a estimativa e dispara a
compactação antes do necessário. Este módulo guarda a última medição na
própria mensagem assistant e conta por caracteres apenas o que veio depois
dela. Um anchor só vale para o mesmo modelo: trocar de modelo muda o tokenizer
e o formato do request.
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from .compaction import estimate_tokens
from .history import message_text
from .model_limits import ModelLimit, input_window

CONTEXT_BUDGET_ENABLED = os.getenv("AVA_CONTEXT_BUDGET", "1").strip().lower() in (
    "1", "true", "yes", "on",
)
CONTEXT_RESERVE = os.getenv("AVA_CONTEXT_RESERVE", "0.15").strip()
RESERVE_SHARE = 0.15
RESERVE_MIN = 16_000


@dataclass(frozen=True)
class PromptEstimate:
    """`measured` veio do provider; `estimated` cobre só o texto posterior."""

    measured: int = 0
    estimated: int = 0
    model_ref: str = ""
    captured_at: float = 0.0

    @property
    def total(self) -> int:
        return self.measured + self.estimated

    @property
    def anchored(self) -> bool:
        return self.measured > 0


def measured_metadata(usage: Optional[dict[str, Any]], model_ref: str) -> Optional[dict[str, Any]]:
    """Extrai a medição do provider para gravar em `metadata.measured`.

    Usage aproximado pelo próprio backend (`estimated=True`) não é medição:
    ancorar nele repetiria o erro de contar o prefixo por caracteres.
    """
    if not isinstance(usage, dict) or not usage or usage.get("estimated"):
        return None
    prompt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    if prompt <= 0:
        return None
    return {
        "prompt": prompt,
        "cache_read": int(
            usage.get("prompt_tokens_cached")
            or usage.get("cached_tokens")
            or 0
        ),
        "cache_write": int(usage.get("cache_creation_input_tokens") or 0),
        "output": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "reasoning": int(usage.get("reasoning_tokens") or 0),
        "model_ref": model_ref,
    }


def _anchor_value(message: dict[str, Any], model_ref: str) -> Optional[int]:
    if message.get("role") != "assistant":
        return None
    measured = (message.get("metadata") or {}).get("measured") or {}
    if measured.get("model_ref") != model_ref:
        return None
    # O output da resposta ancorada volta no próximo prompt como mensagem
    # assistant, então entra na medição — mesmo critério de `estimatePrompt`.
    total = (
        int(measured.get("prompt") or 0)
        + int(measured.get("cache_read") or 0)
        + int(measured.get("cache_write") or 0)
        + int(measured.get("output") or 0)
        + int(measured.get("reasoning") or 0)
    )
    return total if total > 0 else None


def _message_tokens(message: dict[str, Any]) -> int:
    total = estimate_tokens(message.get("content"))
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += estimate_tokens(fn.get("name")) + estimate_tokens(fn.get("arguments"))
    return total


def _tools_tokens(tools_schema: Optional[list[dict[str, Any]]]) -> int:
    if not tools_schema:
        return 0
    try:
        return len(json.dumps(tools_schema, ensure_ascii=False, default=str)) // 4
    except Exception:
        return 0


def estimate(
    messages: list[dict[str, Any]],
    *,
    model_ref: str = "",
    system_prompt: str = "",
    tools_schema: Optional[list[dict[str, Any]]] = None,
    extra_text: str = "",
) -> PromptEstimate:
    """Conta o prompt: medição do provider + delta estimado.

    Com anchor, o system prompt e as tools já estão incluídos na medição e
    não entram de novo; o output da resposta ancorada entra na medição porque
    volta como mensagem assistant. Sem anchor, nada foi medido e tudo é
    estimado por caracteres.
    """
    anchor_index = -1
    measured = 0
    for index in range(len(messages) - 1, -1, -1):
        value = _anchor_value(messages[index], model_ref)
        if value is not None:
            anchor_index = index
            measured = value
            break

    tail = messages[anchor_index + 1:] if anchor_index >= 0 else messages
    estimated = sum(_message_tokens(message) for message in tail)
    if anchor_index < 0:
        estimated += (
            estimate_tokens(system_prompt)
            + _tools_tokens(tools_schema)
            + estimate_tokens(extra_text)
        )

    return PromptEstimate(
        measured=measured,
        estimated=estimated,
        model_ref=model_ref,
    )


def ceiling(limit: Optional[ModelLimit], buffer: str = CONTEXT_RESERVE) -> Optional[int]:
    """Tamanho máximo do request, deixando folga para a resposta.

    `None` significa janela desconhecida: sem compactação proativa. Um buffer
    inválido ou que não deixa folga cai para `max(15% da janela, 16k)`.
    """
    window = input_window(limit)
    if window <= 0:
        return None
    value = buffer.strip() or str(RESERVE_SHARE)
    try:
        reserve = (
            int(window * float(value[:-1]) / 100)
            if value.endswith("%")
            else int(float(value))
        )
    except ValueError:
        reserve = 0
    if reserve <= 0 or reserve >= window:
        reserve = max(
            int(window * RESERVE_SHARE),
            RESERVE_MIN if window >= 2 * RESERVE_MIN else 0,
        )
    return window - reserve
