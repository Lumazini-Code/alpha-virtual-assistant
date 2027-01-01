# Alpha AI (AVA) — Janela de contexto dos modelos (models.dev)
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

"""
model_limits.py — Resolve a janela real do modelo para a compactação.

O catálogo `Manager/assets/model_limits.json` é gerado do models.dev por
`scripts/build_model_limits.py`. Nada é buscado em rede em runtime. Um modelo
sem limite conhecido devolve `None`: nesse caso a compactação automática não
tem janela de referência e só a recuperação de overflow atua.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

_CATALOG_PATH = Path(__file__).resolve().parents[2] / "Manager" / "assets" / "model_limits.json"
_catalog: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class ModelLimit:
    context: int = 0
    input: int = 0
    output: int = 0


def input_window(limit: Optional[ModelLimit]) -> int:
    """O contexto também abriga a resposta; um `input` maior não é utilizável."""
    if limit is None:
        return 0
    if limit.input and limit.context:
        return min(limit.input, limit.context)
    return limit.input or limit.context


def _catalog_limits() -> dict[str, Any]:
    global _catalog
    if _catalog is None:
        try:
            _catalog = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            _catalog = {}
    return _catalog


def _lookup(model: str, provider: str) -> Optional[dict[str, Any]]:
    catalog = _catalog_limits()
    base = model.split(":", 1)[0].strip()
    keys = [f"{provider}/{base}"] if provider else []
    keys.append(base)
    for key in keys:
        entry = catalog.get(key)
        if entry:
            return entry
    # `deepseek/deepseek-v4.1-flash-1017:floor` vive no catálogo como
    # `openrouter/deepseek/deepseek-v4.1-flash-1017`.
    suffix = "/" + base
    matches = [key for key in catalog if key.endswith(suffix)]
    if matches:
        matches.sort(key=lambda key: (not key.startswith("openrouter/"), len(key)))
        return catalog[matches[0]]
    # Variante datada: o provedor publica `...-flash-1214` enquanto o catálogo
    # só conhece `...-flash` (ou `...-flash-1017`). Sem isso o modelo ativo
    # ficava sem janela e a compactação proativa nunca disparava.
    stripped = _strip_date_suffix(base)
    if stripped and stripped != base:
        return _lookup(stripped, provider)
    return None


def _strip_date_suffix(name: str) -> str:
    """Remove um sufixo de data/versão numérico do id do modelo.

    `deepseek/deepseek-v4.1-flash-1214` -> `deepseek/deepseek-v4.1-flash`.
    Só remove quando o que sobra ainda tem um nome (não vira vazio).
    """
    match = re.match(r"^(.*)-\d{4,8}$", name)
    if not match:
        return name
    head = match.group(1)
    return head if head and not head.endswith("-") else name


def resolve(model: str, provider: str = "") -> Optional[ModelLimit]:
    """Janela do modelo: override explícito, catálogo, depois `None`."""
    raw_context = os.getenv("AVA_MODEL_CONTEXT_TOKENS", "").strip()
    raw_input = os.getenv("AVA_MODEL_INPUT_TOKENS", "").strip()
    if raw_context or raw_input:
        return ModelLimit(
            context=int(raw_context) if raw_context else 0,
            input=int(raw_input) if raw_input else 0,
            output=0,
        )
    if not model:
        return None
    entry = _lookup(model, provider)
    if not entry:
        return None
    return ModelLimit(
        context=int(entry.get("context") or 0),
        input=int(entry.get("input") or 0),
        output=int(entry.get("output") or 0),
    )
