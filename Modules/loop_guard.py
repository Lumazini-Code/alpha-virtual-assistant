# Alpha AI (AVA) — Guardrail de loop na geração do modelo
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detector de repetição degenerada para o stream do LLM.

Vigia os fragmentos gerados (reasoning e content) e sinaliza quando o modelo
entra em loop: a mesma unidade curta repetida várias vezes seguidas, ou uma
janela com diversidade de trigramas muito baixa (repetição com pequenas
variações, ex.: "ok, now ... ok, now ...").

O detector é puro (sem I/O, sem estado global) para ser testável isolado.
A ação (interromper o stream e re-requestar com prefill) vive no LLM.py.
"""
from __future__ import annotations

import os


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# Opt-out: AVA_LOOP_GUARD=0 desliga o guardrail.
LOOP_GUARD_ENABLED = os.getenv("AVA_LOOP_GUARD", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
# Unidade mínima (chars) e repetições consecutivas para disparar.
LOOP_GUARD_MIN_UNIT = _env_int("AVA_LOOP_GUARD_MIN_UNIT", 6)
LOOP_GUARD_MAX_UNIT = _env_int("AVA_LOOP_GUARD_MAX_UNIT", 80)
LOOP_GUARD_MIN_REPEATS = _env_int("AVA_LOOP_GUARD_MIN_REPEATS", 4)
# Janela deslizante do sinal de diversidade.
LOOP_GUARD_WINDOW = _env_int("AVA_LOOP_GUARD_WINDOW", 3000)
LOOP_GUARD_DIVERSITY_MIN_CHARS = _env_int("AVA_LOOP_GUARD_DIVERSITY_MIN_CHARS", 500)
LOOP_GUARD_DIVERSITY_THRESHOLD = _env_float("AVA_LOOP_GUARD_DIVERSITY_THRESHOLD", 0.20)
# Quantas interrupções por request antes de abortar de vez.
LOOP_GUARD_MAX_BREAKS = _env_int("AVA_LOOP_GUARD_MAX_BREAKS", 3)
# Quanto do reasoning vai como contexto no prefill de retomada.
LOOP_GUARD_CONTEXT_CHARS = _env_int("AVA_LOOP_GUARD_CONTEXT_CHARS", 1500)
LOOP_GUARD_PREFILL = os.getenv(
    "AVA_LOOP_GUARD_PREFILL", "ok, i'm looping. Let me finish this."
)
LOOP_GUARD_ABORT_NOTICE = os.getenv(
    "AVA_LOOP_GUARD_ABORT_NOTICE", "[loop detectado — geração interrompida]"
)


class LoopDetector:
    """Acumula texto e devolve True quando detecta repetição degenerada."""

    def __init__(self, min_unit: int = LOOP_GUARD_MIN_UNIT,
                 max_unit: int = LOOP_GUARD_MAX_UNIT,
                 min_repeats: int = LOOP_GUARD_MIN_REPEATS,
                 window: int = LOOP_GUARD_WINDOW,
                 diversity_min_chars: int = LOOP_GUARD_DIVERSITY_MIN_CHARS,
                 diversity_threshold: float = LOOP_GUARD_DIVERSITY_THRESHOLD):
        self.min_unit = max(1, int(min_unit))
        self.max_unit = max(self.min_unit, int(max_unit))
        self.min_repeats = max(2, int(min_repeats))
        self.window = max(1, int(window))
        self.diversity_min_chars = max(1, int(diversity_min_chars))
        self.diversity_threshold = float(diversity_threshold)
        self._buf = ""
        self.last_reason = ""

    def reset(self) -> None:
        self._buf = ""
        self.last_reason = ""

    def feed(self, piece: str) -> bool:
        if not piece:
            return False
        self._buf = (self._buf + piece)[-self.window:]
        if self._check_repetition():
            self.last_reason = "repetition"
            return True
        if self._check_diversity():
            self.last_reason = "diversity"
            return True
        return False

    def _check_repetition(self) -> bool:
        """A mesma unidade repetida min_repeats vezes no fim do buffer."""
        tail = self._buf
        for unit_len in range(self.min_unit, self.max_unit + 1):
            span = unit_len * self.min_repeats
            if len(tail) < span:
                break
            seg = tail[-span:]
            unit = seg[:unit_len]
            if not any(ch.isalnum() for ch in unit):
                continue
            if seg == unit * self.min_repeats:
                return True
        return False

    def _check_diversity(self) -> bool:
        """Diversidade de trigramas baixa na janela (repetição com variação)."""
        if len(self._buf) < self.diversity_min_chars:
            return False
        norm = " ".join(self._buf.lower().split())
        if len(norm) < self.diversity_min_chars:
            return False
        trigrams = [norm[i:i + 3] for i in range(len(norm) - 2)]
        if not trigrams:
            return False
        ratio = len(set(trigrams)) / len(trigrams)
        return ratio < self.diversity_threshold
