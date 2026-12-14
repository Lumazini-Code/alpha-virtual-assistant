# Alpha AI (AVA) — Compactação de contexto
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import asyncio
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from .history import message_text, sanitize_for_model
from .store import SessionStore

# O resumo leva 30-60 s; começar com esta folga evita compactar no critical path.
PRECOMPUTE_LEAD = 60_000
# Cauda máxima aceita ao trocar um resumo guardado, como fração do budget.
PRECOMPUTED_TAIL_SHARE = 0.4
# Caracteres mantidos do início e do fim de um trecho cortado.
TRANSCRIPT_CLIP = 2_000
# Degraus de redução após uma rejeição de overflow: cada tentativa mira esta
# fração do tamanho da primeira requisição rejeitada, reencurtando do zero.
SHRINK_STEPS = (0.85, 0.7, 0.5, 0.35)
# Níveis do transcript, do mais completo ao mais curto.
LEVEL_FULL = 0
LEVEL_CLIPPED = 1
LEVEL_OUTPUTS_REMOVED = 2
LEVEL_USER_ONLY = 3
LEVEL_OMITTED = 4
LEVELS = (LEVEL_FULL, LEVEL_CLIPPED, LEVEL_OUTPUTS_REMOVED, LEVEL_USER_ONLY, LEVEL_OMITTED)

SUMMARY_SYSTEM_PROMPT = """You compact a conversation so another assistant can continue the work without losing context.
Return only a Markdown summary with these sections, in this order:

## Goal
## Work State
## Decisions
## Files and Artifacts
## Next Steps
## Open Questions

Rules:
- Preserve exact file paths, symbols, commands, error strings, URLs, identifiers, and numbers.
- Carry forward only user requests that remain unanswered or need action. Do not repeat resolved ones.
- Preserve consequential workflow state (uncommitted/committed/pushed/reviewed/merged).
- Do not restate repository conventions, AGENTS.md content, installed skills or environment details: the next agent receives current versions of all of them separately.
- Keep bullets terse and single-line; prefer short references over detailed restatement.
- When information is uncertain, say so briefly instead of inventing.
- Do not mention the compaction process or that context was compacted.
- Do not include a preamble or commentary outside the sections.
"""


def estimate_tokens(text: str) -> int:
    """Estimativa conservadora: ~4 caracteres por token."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _entry_text(entry: dict[str, Any]) -> str:
    message = entry.get("message") or {}
    text = message_text(message.get("content"))
    calls = message.get("tool_calls")
    if calls:
        text += "\n" + json.dumps(calls, ensure_ascii=False, default=str)
    return text


def _clip_text(value: str) -> str:
    if len(value) <= TRANSCRIPT_CLIP:
        return value
    half = TRANSCRIPT_CLIP // 2
    omitted = len(value) - TRANSCRIPT_CLIP
    return f"{value[:half]}\n[… {omitted} caracteres omitidos …]\n{value[-half:]}"


def estimate_messages(messages: list[dict[str, Any]]) -> int:
    """Tokens estimados de uma lista de mensagens (texto + tool_calls)."""
    total = 0
    for message in messages:
        total += estimate_tokens(message_text(message.get("content")))
        calls = message.get("tool_calls")
        if calls:
            total += estimate_tokens(json.dumps(calls, ensure_ascii=False, default=str))
    return total


def _clip_to(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    half = max(0, limit // 2)
    if half == 0:
        return "…"
    omitted = len(value) - limit
    return f"{value[:half]}\n[… {omitted} caracteres omitidos …]\n{value[-half:]}"


def _clip_message_text(message: dict[str, Any], limit: int) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": _clip_to(content, limit)}
    if isinstance(content, list):
        parts = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                parts.append({**part, "text": _clip_to(part["text"], limit)})
            else:
                parts.append(part)
        return {**message, "content": parts}
    return message


def shrink_messages(
    messages: list[dict[str, Any]], target_tokens: int
) -> list[dict[str, Any]]:
    """Reduz o histórico (sem a mensagem de sistema) até caber no alvo.

    Descarta as mensagens mais antigas primeiro; a troca mais recente (da
    última mensagem ``user`` em diante) nunca é descartada — se ela sozinha
    estourar o alvo, seus textos são cortados do meio para fora, da mais
    antiga para a mais nova, até caber ou atingir o piso de 250 caracteres.
    """
    result = [dict(m) for m in messages]
    if estimate_messages(result) <= target_tokens:
        return result

    def _protected_start(items: list[dict[str, Any]]) -> int:
        return max(
            (i for i, m in enumerate(items) if m.get("role") == "user"), default=0
        )

    protected = _protected_start(result)
    while protected > 0 and estimate_messages(result) > target_tokens:
        result.pop(0)
        result = sanitize_for_model(result, keep_trailing_tools=True)
        protected = _protected_start(result)
        if not result:
            break

    limit = 2_000
    while result and estimate_messages(result) > target_tokens and limit >= 250:
        result = [_clip_message_text(m, limit) for m in result]
        limit //= 2
    return result


# Rejeições "too large" têm duas causas distintas: contexto em tokens (limite
# do modelo) e payload em bytes (limite do transporte, quase sempre mídia
# inline). A segunda se resolve reenviando sem imagens; a primeira,
# compactando e encolhendo o histórico em degraus.
PAYLOAD_OVERFLOW_MARKERS = (
    "413 request",
    "error code: 413",
    "payload too large",
    "entity too large",
    "request entity too large",
)
CONTEXT_OVERFLOW_MARKERS = (
    "contexto excede",
    "context length",
    "maximum context",
    "too_large",
    "request_too_large",
    "request too large",
)


def error_kind(error: BaseException) -> Optional[str]:
    """Classifica o erro: ``payload`` (bytes), ``overflow`` (tokens) ou None."""
    text = str(error).lower()
    if any(marker in text for marker in PAYLOAD_OVERFLOW_MARKERS):
        return "payload"
    if any(marker in text for marker in CONTEXT_OVERFLOW_MARKERS):
        return "overflow"
    return None


def history_has_images(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return True
    return False


def strip_all_images(
    messages: list[dict[str, Any]], placeholder: str
) -> list[dict[str, Any]]:
    """Troca toda imagem inline por texto (reenvio 'como texto')."""
    result: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            result.append(message)
            continue
        parts = [
            {"type": "text", "text": placeholder}
            if isinstance(part, dict) and part.get("type") == "image_url"
            else part
            for part in content
        ]
        result.append({**message, "content": parts})
    return result


def _entry_renders(entry: dict[str, Any]) -> list[str]:
    """Cinco versões da entrada, do texto integral ao descarte."""
    message = entry.get("message") or {}
    role = str(message.get("role") or entry.get("type") or "message").upper()
    text = _entry_text(entry)
    if not text:
        return ["", "", "", "", ""]
    if role == "TOOL":
        return [
            f"TOOL: {text}\n\n",
            f"TOOL: {_clip_text(text)}\n\n",
            "[Tool result omitted]\n\n",
            "",
            "",
        ]
    calls = message.get("tool_calls")
    if calls and role == "ASSISTANT":
        content = message_text(message.get("content")).strip()
        serialized = json.dumps(calls, ensure_ascii=False, default=str)
        full = (
            f"ASSISTANT: {content}\n[Tool call]: {serialized}\n\n"
            if content else f"ASSISTANT: [Tool call]: {serialized}\n\n"
        )
        clipped = (
            f"ASSISTANT: {_clip_text(content)}\n[Tool call]: {_clip_text(serialized)}\n\n"
            if content else f"ASSISTANT: [Tool call]: {_clip_text(serialized)}\n\n"
        )
        removed = (
            f"ASSISTANT: {content}\n[Tool call omitted]\n\n"
            if content else "ASSISTANT: [Tool call omitted]\n\n"
        )
        user_only = f"USER: {_clip_text(content)}\n\n" if content else ""
        return [full, clipped, removed, user_only, ""]
    return [
        f"{role}: {text}\n\n",
        f"{role}: {_clip_text(text)}\n\n",
        f"{role}: {_clip_text(text)}\n\n",
        f"USER: {_clip_text(text)}\n\n" if role == "USER" else "",
        "",
    ]


@dataclass
class Settings:
    auto: bool = True
    context_tokens: int = 128_000
    buffer: float = 0.15
    keep_tokens: int = 15_000
    input_max_chars: int = 120_000
    message_max_chars: int = 4_000
    precompute: bool = True
    transcript_levels: bool = True
    shrink_steps: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        def _int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, str(default)))
            except ValueError:
                return default

        def _float(name: str, default: float) -> float:
            try:
                return float(os.getenv(name, str(default)))
            except ValueError:
                return default

        return cls(
            auto=os.getenv("AVA_COMPACTION", "1").strip().lower() in ("1", "true", "yes", "on"),
            context_tokens=_int("AVA_COMPACTION_CONTEXT_TOKENS", 128_000),
            buffer=max(0.0, min(0.9, _float("AVA_COMPACTION_BUFFER", 0.15))),
            keep_tokens=max(1_000, _int("AVA_COMPACTION_KEEP_TOKENS", 15_000)),
            input_max_chars=max(10_000, _int("AVA_COMPACTION_INPUT_MAX_CHARS", 120_000)),
            message_max_chars=max(500, _int("AVA_COMPACTION_MESSAGE_MAX_CHARS", 4_000)),
            precompute=os.getenv("AVA_COMPACTION_PRECOMPUTE", "1").strip().lower() in ("1", "true", "yes", "on"),
            transcript_levels=os.getenv("AVA_COMPACTION_TRANSCRIPT_LEVELS", "1").strip().lower() in ("1", "true", "yes", "on"),
            shrink_steps=os.getenv("AVA_CONTEXT_SHRINK_STEPS", "1").strip().lower() in ("1", "true", "yes", "on"),
        )


@dataclass
class HeldSummary:
    """Resumo escrito fora do critical path, guardado até a compactação devida."""

    first_id: Optional[str]
    keep_id: str
    tail_limit: int
    task: asyncio.Task


# Evento de compactação repassado ao cliente SSE (a UI desenha o cartão).
EventEmitter = Callable[[str, Any], Awaitable[None]]


async def _emit(on_event: Optional[EventEmitter], name: str, data: dict[str, Any]) -> None:
    if on_event is None:
        return
    try:
        await on_event(name, data)
    except Exception:
        # UI/hub indisponível nunca pode abortar a compactação em si.
        pass


class CompactionManager:
    """Decide quando compactar, resume e grava o checkpoint no store."""

    def __init__(self, store: SessionStore, settings: Optional[Settings] = None):
        self.store = store
        self.settings = settings or Settings.from_env()
        self.held: dict[str, HeldSummary] = {}

    @property
    def threshold_tokens(self) -> int:
        return int(self.settings.context_tokens * (1.0 - self.settings.buffer))

    def should_compact(self, total_tokens: int) -> bool:
        return self.settings.auto and total_tokens >= self.threshold_tokens

    def estimate_entries(self, entries: list[dict[str, Any]]) -> int:
        return sum(estimate_tokens(_entry_text(entry)) for entry in entries)

    def keep_index(self, entries: list[dict[str, Any]]) -> int:
        """Índice da primeira mensagem que fica verbatim.

        A cauda começa na mensagem mais antiga que ainda cabe no orçamento de
        ``keep_tokens`` e é ajustada para começar em um turno do usuário.
        """
        if not entries:
            return 0
        budget = self.settings.keep_tokens
        used = 0
        index = len(entries)
        for position in range(len(entries) - 1, -1, -1):
            used += estimate_tokens(_entry_text(entries[position]))
            index = position
            if used >= budget and (len(entries) - position) >= 2:
                break
        while index < len(entries) and entries[index].get("message", {}).get("role") != "user":
            index += 1
        return index

    def maybe_precompute(
        self,
        session_id: str,
        entries: list[dict[str, Any]],
        summarize: Callable[[str], Awaitable[str]],
        *,
        ceiling_tokens: Optional[int],
        total: int,
    ) -> bool:
        """Começa um resumo em background quando a janela está perto do teto.

        O transcript termina na última resposta já processada pelo provider,
        então o pedido de resumo reaproveita o prefixo em cache. O resultado
        fica guardado: trocá-lo antes da hora reescreveria esse prefixo.
        """
        if not self.settings.precompute or ceiling_tokens is None or not entries:
            return False
        if total < ceiling_tokens - min(PRECOMPUTE_LEAD, ceiling_tokens / 2):
            return False
        first_id = entries[0].get("id")
        held = self.held.get(session_id)
        if held is not None and held.first_id == first_id:
            return False
        keep_index = self.keep_index(entries)
        if keep_index <= 0:
            return False
        transcript = self._render(entries[:keep_index])
        if not transcript.strip():
            return False
        task = asyncio.create_task(
            summarize(f"{SUMMARY_SYSTEM_PROMPT}\n\n## Conversation transcript\n\n{transcript}")
        )
        self.held[session_id] = HeldSummary(
            first_id=first_id,
            keep_id=entries[keep_index]["id"],
            tail_limit=int(ceiling_tokens * PRECOMPUTED_TAIL_SHARE),
            task=task,
        )
        return True

    async def use_held(
        self,
        session_id: str,
        entries: list[dict[str, Any]],
        *,
        reason: str = "auto",
        model: Optional[str] = None,
        on_event: Optional[EventEmitter] = None,
    ) -> Optional[dict[str, Any]]:
        """Usa o resumo guardado se ele ainda descreve a conversa atual.

        O resumo já foi gerado em background: não há texto chegando agora, então
        a UI recebe apenas ``compaction_start`` e ``compaction_done`` (o cartão
        aparece com o resumo completo).
        """
        held = self.held.pop(session_id, None)
        if held is None:
            return None
        if not entries or held.first_id != entries[0].get("id"):
            held.task.cancel()
            return None
        index = next(
            (i for i, entry in enumerate(entries) if entry.get("id") == held.keep_id),
            -1,
        )
        if index < 0:
            held.task.cancel()
            return None
        tail = "\n".join(_entry_text(entry) for entry in entries[index:])
        if estimate_tokens(tail) > held.tail_limit:
            held.task.cancel()
            return None
        await _emit(on_event, "compaction_start", {"reason": reason, "summarized": index})
        try:
            summary = (await held.task or "").strip()
        except Exception:
            await _emit(on_event, "compaction_error", {"reason": reason, "error": "resumo em background falhou"})
            return None
        if not summary:
            await _emit(on_event, "compaction_error", {"reason": reason, "error": "resumo em background vazio"})
            return None
        self.store.append_compaction(
            session_id,
            text=summary,
            keep_id=held.keep_id,
            reason=reason,
            model=model,
        )
        result = {
            "text": summary,
            "keepID": held.keep_id,
            "summarized": index,
            "reason": reason,
        }
        await _emit(on_event, "compaction_done", result)
        return result

    async def compact(
        self,
        session_id: str,
        entries: list[dict[str, Any]],
        summarize: Callable[[str], Awaitable[str]],
        *,
        reason: str = "auto",
        model: Optional[str] = None,
        on_event: Optional[EventEmitter] = None,
    ) -> Optional[dict[str, Any]]:
        if not entries:
            return None
        held = await self.use_held(
            session_id, entries, reason=reason, model=model, on_event=on_event,
        )
        if held is not None:
            return held
        keep_index = self.keep_index(entries)
        if keep_index <= 0:
            return None

        transcript = self._render(entries[:keep_index])
        if not transcript.strip():
            return None

        await _emit(on_event, "compaction_start", {"reason": reason, "summarized": keep_index})
        try:
            summary = await summarize(
                f"{SUMMARY_SYSTEM_PROMPT}\n\n## Conversation transcript\n\n{transcript}"
            )
        except Exception as e:
            await _emit(on_event, "compaction_error", {"reason": reason, "error": str(e)})
            raise
        summary = (summary or "").strip()
        if not summary:
            await _emit(on_event, "compaction_error", {"reason": reason, "error": "resumo vazio"})
            return None

        keep_id = entries[keep_index]["id"]
        self.store.append_compaction(
            session_id,
            text=summary,
            keep_id=keep_id,
            reason=reason,
            model=model,
        )
        result = {
            "text": summary,
            "keepID": keep_id,
            "summarized": keep_index,
            "reason": reason,
        }
        await _emit(on_event, "compaction_done", result)
        return result

    def _render(self, entries: list[dict[str, Any]]) -> str:
        """Transcreve as mensagens que cabem, degradando as antigas primeiro.

        Cada troca passa por todos os níveis antes de qualquer uma avançar,
        para que o detalhe desapareça do passado; a troca mais recente nunca é
        omitida.
        """
        budget = self.settings.input_max_chars
        if not self.settings.transcript_levels:
            return self._render_legacy(entries, budget)

        renders = [_entry_renders(entry) for entry in entries]
        levels = [LEVEL_FULL] * len(entries)
        total = sum(len(render[LEVEL_FULL]) for render in renders)
        newest = len(entries) - 1
        for level in LEVELS[1:]:
            if total <= budget:
                break
            for index in range(len(entries)):
                if total <= budget:
                    break
                if index == newest and level in (LEVEL_USER_ONLY, LEVEL_OMITTED):
                    continue
                current = renders[index][levels[index]]
                candidate = renders[index][level]
                if candidate == current:
                    continue
                total += len(candidate) - len(current)
                levels[index] = level
        omitted = sum(1 for level in levels if level == LEVEL_OMITTED)
        note = f"[{omitted} mensagens antigas omitidas]\n\n" if omitted else ""
        return note + "".join(
            renders[index][levels[index]]
            for index in range(len(entries))
            if renders[index][levels[index]]
        )

    def _render_legacy(self, entries: list[dict[str, Any]], budget: int) -> str:
        """Caminho anterior: mantém as mensagens recentes e corta o início."""
        blocks: list[str] = []
        omitted = False
        for entry in reversed(entries):
            message = entry.get("message") or {}
            role = str(message.get("role") or entry.get("type") or "message").upper()
            text = _entry_text(entry)
            if len(text) > self.settings.message_max_chars:
                text = text[: self.settings.message_max_chars] + "\n[…truncated…]"
            block = f"{role}: {text}\n\n"
            if len(block) > budget:
                omitted = True
                break
            blocks.append(block)
            budget -= len(block)
        body = "".join(reversed(blocks))
        return ("[earlier messages omitted]\n\n" if omitted else "") + body
