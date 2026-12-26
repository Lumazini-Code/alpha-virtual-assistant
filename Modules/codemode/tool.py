# Alpha AI (AVA) — Tool `execute` do Code Mode
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from typing import Any, Awaitable, Callable, Optional

from ..tools.registry import ToolResult, ToolSnapshot, ToolSpec
from .catalog import Catalog
from .runtime import CodeModeRuntime

# Callback opcional após CADA tool executada dentro do Code Mode. O orchestrator
# usa isso para detectar resultados que precisam virar evento de UI (ex.:
# artifact_preview) mesmo quando a chamada MCP acontece dentro de `execute`.
ToolResultHook = Callable[[str, ToolResult], Awaitable[None]]

DESCRIPTION = """Run JavaScript in a confined Code Mode runtime to compose MCP tool calls.
MCP tools are listed in the Code Mode catalog in the system prompt; call them through the
`tools` object and await the result, e.g. `return await tools["server__tool"]({...})`.
The dotted alias `tools.server.tool(...)` also works. If a tool is not listed, use
`search("what you need")` to find its exact path. Return a value; the returned value is the
tool result. No imports, filesystem, network, timers, or `process` are available.

`timeout_ms` is REQUIRED and must be chosen by you to cover the whole script runtime,
including any long tool calls it makes (there is no default timeout). For example, if the
script calls a tool with a 10-minute timeout, set `timeout_ms` above that (e.g. 660000)."""


def _resolve(name: str, snapshot: ToolSnapshot) -> Optional[str]:
    if name in snapshot.specs:
        return name
    if "." in name:
        alias = name.replace(".", "__", 1)
        if alias in snapshot.specs:
            return alias
    return None


def make_execute_spec(
    snapshot: ToolSnapshot,
    runtime: CodeModeRuntime,
    catalog: Catalog,
    *,
    timeout_ms: Optional[int] = None,
    max_tool_calls: int = 0,
    max_output_chars: int = 200_000,
    on_tool_result: Optional[ToolResultHook] = None,
    default_cwd: Optional[str] = None,
    cwd_tools: Optional[set[str]] = None,
    on_nested_call: Optional[Callable[[str, dict[str, Any]], None]] = None,
    on_nested_done: Optional[Callable[[str, bool, Any], None]] = None,
) -> ToolSpec:
    async def execute(args: dict[str, Any], context: Any) -> ToolResult:
        code = str(args.get("code") or "")
        if not code.strip():
            return ToolResult(content="ERROR: `code` is empty", is_error=True)
        raw_timeout = args.get("timeout_ms")
        if raw_timeout is None and timeout_ms is not None:
            raw_timeout = timeout_ms
        try:
            run_timeout_ms = int(raw_timeout)
        except (TypeError, ValueError):
            run_timeout_ms = 0
        if run_timeout_ms <= 0:
            return ToolResult(
                content="ERROR: `timeout_ms` é obrigatório e deve ser um inteiro > 0 (escolha o tempo total da execução).",
                is_error=True,
            )

        async def call_tool(name: str, payload: dict[str, Any]) -> ToolResult:
            resolved = _resolve(name, snapshot)
            if resolved is None:
                return ToolResult(
                    content=(
                        f'ERROR: tool "{name}" is not in the Code Mode catalog. '
                        'Use search("what you need") to find the exact path.'
                    ),
                    is_error=True,
                )
            if resolved == "execute":
                return ToolResult(content="ERROR: execute cannot call itself", is_error=True)
            if (default_cwd and cwd_tools and resolved in cwd_tools
                    and isinstance(payload, dict) and not payload.get("cwd")):
                payload = {**payload, "cwd": default_cwd}
            result = await snapshot.execute(resolved, payload, context)
            if on_tool_result is not None:
                try:
                    await on_tool_result(resolved, result)
                except Exception:
                    # Observabilidade nunca pode derrubar a tool chamada pelo modelo.
                    pass
            return result

        result = await runtime.run(
            code,
            call_tool,
            catalog.as_list(),
            timeout_ms=run_timeout_ms,
            max_tool_calls=max_tool_calls,
            max_output_chars=max_output_chars,
            on_call=on_nested_call,
            on_call_done=on_nested_done,
        )
        metadata = {"toolCalls": result.tool_calls}
        if result.error:
            return ToolResult(content=f"ERROR: {result.error}", metadata=metadata, is_error=True)
        output = result.output
        if result.logs:
            output = (output + "\n\n[console]\n" + "\n".join(result.logs[-50:])).strip()
        return ToolResult(output=output, metadata=metadata)

    return ToolSpec(
        name="execute",
        description=DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "JavaScript to run. Use `return` for the final value.",
                },
                "timeout_ms": {
                    "type": "integer",
                    "description": "Required timeout in milliseconds for the whole execution, including nested tool calls. Choose based on the tools you call.",
                },
            },
            "required": ["code", "timeout_ms"],
        },
        execute=execute,
        parallel_safe=False,
        codemode=False,
        source="native",
    )
