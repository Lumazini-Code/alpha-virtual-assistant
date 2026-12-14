# Alpha AI (AVA) — Session store (fundação durável)
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session store durável do AVA.

Este pacote implementa um log de eventos e um store de sessões/mensagens
inspirado no OpenCode. Ele ainda não substitui o ST memory como fonte de
leitura; o orchestrator grava nos dois (dual-write) enquanto a migração é
validada.
"""

from .db import SessionDatabase, default_db_path
from .compaction import (
    SHRINK_STEPS,
    CompactionManager,
    Settings as CompactionSettings,
    error_kind,
    estimate_messages,
    estimate_tokens,
    history_has_images,
    shrink_messages,
    strip_all_images,
)
from .context_budget import (
    CONTEXT_BUDGET_ENABLED,
    CONTEXT_RESERVE,
    PromptEstimate,
    ceiling,
    estimate,
    measured_metadata,
)
from .context import (
    MODE_CONVERSATIONAL,
    MODE_EXECUTION,
    build_recall_turns,
    build_working_context,
    normalize_mode,
    split_turns,
)
from .events import Event
from .history import (
    History,
    SessionHistory,
    last_user_window,
    message_text,
    sanitize_for_model,
)
from .ids import new_message_id, new_part_id, new_session_id, now
from .jobs import JobStore, new_job_id
from .model_limits import ModelLimit, input_window, resolve
from .projector import Projector
from .runner import (
    CONTINUE_AFTER_OUTPUT_LIMIT,
    MAX_OUTPUT_CONTINUATIONS,
    Outcome,
    OutcomeKind,
    OutputLimitTracker,
    completed,
    finish_reason,
    interrupted,
    is_output_limit,
    output_limit,
    retry,
)
from .store import SessionStore
from .task_state import (
    clean_list,
    format_task_state,
    get_task_state,
    merge_task_state,
    set_task_state,
)

__all__ = [
    "CONTINUE_AFTER_OUTPUT_LIMIT",
    "CONTEXT_BUDGET_ENABLED",
    "CONTEXT_RESERVE",
    "MAX_OUTPUT_CONTINUATIONS",
    "SHRINK_STEPS",
    "CompactionManager",
    "CompactionSettings",
    "Event",
    "History",
    "JobStore",
    "ModelLimit",
    "Outcome",
    "OutcomeKind",
    "OutputLimitTracker",
    "Projector",
    "PromptEstimate",
    "SessionDatabase",
    "SessionHistory",
    "SessionStore",
    "completed",
    "default_db_path",
    "estimate",
    "estimate_messages",
    "estimate_tokens",
    "error_kind",
    "history_has_images",
    "measured_metadata",
    "shrink_messages",
    "strip_all_images",
    "finish_reason",
    "interrupted",
    "is_output_limit",
    "last_user_window",
    "message_text",
    "new_message_id",
    "new_part_id",
    "new_session_id",
    "new_job_id",
    "now",
    "output_limit",
    "resolve",
    "retry",
    "sanitize_for_model",
    "MODE_CONVERSATIONAL",
    "MODE_EXECUTION",
    "build_recall_turns",
    "ceiling",
    "clean_list",
    "build_working_context",
    "input_window",
    "normalize_mode",
    "split_turns",
    "format_task_state",
    "get_task_state",
    "merge_task_state",
    "set_task_state",
]
