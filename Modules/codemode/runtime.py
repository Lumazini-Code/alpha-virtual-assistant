# Alpha AI (AVA) — Runtime do Code Mode (Node subprocess)
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

ToolCaller = Callable[[str, dict[str, Any]], Awaitable[Any]]


@dataclass
class CodeModeResult:
    output: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class _Worker:
    """Um processo Node do worker, reutilizável entre execuções."""

    process: asyncio.subprocess.Process
    write_lock: asyncio.Lock
    stderr_lines: list[str]
    stderr_task: asyncio.Task[Any]
    idle_since: float = 0.0


class CodeModeRuntime:
    """Executa JavaScript em um processo Node isolado.

    O processo não recebe `require`, `process`, `fs`, `fetch` ou timers. Cada
    chamada de tool é um round-trip JSON pelo stdin/stdout; o Python executa a
    tool pelo registry e devolve o resultado.

    O processo Node é REUTILIZADO entre chamadas de `execute` (pool de
    workers): o spawn custa ~100 ms e era pago a cada chamada. O worker zera
    o próprio estado a cada execução; um run que termina por timeout ou erro
    de protocolo descarta o processo em vez de devolvê-lo ao pool.
    """

    def __init__(
        self,
        node: Optional[str] = None,
        worker: Optional[str | Path] = None,
        max_idle: int = 2,
        idle_ttl_s: float = 300.0,
    ):
        self.node = node or os.getenv("AVA_NODE_BIN") or shutil.which("node") or shutil.which("nodejs")
        self.worker = Path(worker) if worker else Path(__file__).resolve().parent / "worker.js"
        self.available = bool(self.node and self.worker.is_file())
        self.max_idle = max(0, int(max_idle))
        self.idle_ttl_s = max(1.0, float(idle_ttl_s))
        self._idle: list[_Worker] = []
        self._pool_lock = asyncio.Lock()
        self._reaper: Optional[asyncio.Task[Any]] = None

    # ── Pool de processos ───────────────────────────────────────────────────

    async def _spawn(self) -> _Worker:
        process = await asyncio.create_subprocess_exec(
            self.node,
            str(self.worker),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
        )
        stderr_lines: list[str] = []

        async def drain_stderr() -> None:
            # Drena continuamente: o pipe de stderr enche e trava o worker se
            # ninguém lê. Vive enquanto o processo viver (não por execução).
            if process.stderr is None:
                return
            while True:
                line = await process.stderr.readline()
                if not line:
                    break
                stderr_lines.append(line.decode("utf-8", errors="replace").rstrip())

        stderr_task = asyncio.create_task(drain_stderr())
        return _Worker(process, asyncio.Lock(), stderr_lines, stderr_task)

    async def _acquire(self) -> _Worker:
        async with self._pool_lock:
            while self._idle:
                worker = self._idle.pop()
                if worker.process.returncode is None:
                    return worker
                await self._discard(worker)
        return await self._spawn()

    async def _release(self, worker: _Worker) -> None:
        if worker.process.returncode is not None:
            await self._discard(worker)
            return
        async with self._pool_lock:
            if len(self._idle) < self.max_idle:
                worker.idle_since = time.monotonic()
                self._idle.append(worker)
                self._ensure_reaper()
                return
        await self._discard(worker)

    async def _discard(self, worker: _Worker) -> None:
        try:
            if worker.process.returncode is None:
                worker.process.kill()
            await asyncio.wait_for(worker.process.wait(), timeout=2.0)
        except Exception:
            pass
        worker.stderr_task.cancel()
        await asyncio.gather(worker.stderr_task, return_exceptions=True)

    def _ensure_reaper(self) -> None:
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.create_task(self._reap_loop())

    async def _reap_loop(self) -> None:
        """Descarta workers ociosos depois do TTL (não deixa Node parado)."""
        try:
            while True:
                await asyncio.sleep(min(30.0, self.idle_ttl_s))
                now = time.monotonic()
                async with self._pool_lock:
                    keep: list[_Worker] = []
                    expired: list[_Worker] = []
                    for worker in self._idle:
                        if now - worker.idle_since >= self.idle_ttl_s:
                            expired.append(worker)
                        else:
                            keep.append(worker)
                    self._idle = keep
                for worker in expired:
                    await self._discard(worker)
                if not self._idle:
                    return
        except asyncio.CancelledError:
            return

    async def close(self) -> None:
        """Encerra todos os workers ociosos (shutdown do orchestrator)."""
        if self._reaper is not None:
            self._reaper.cancel()
            await asyncio.gather(self._reaper, return_exceptions=True)
            self._reaper = None
        async with self._pool_lock:
            idle, self._idle = self._idle, []
        for worker in idle:
            await self._discard(worker)

    # ── Execução ────────────────────────────────────────────────────────────

    async def run(
        self,
        code: str,
        execute_tool: ToolCaller,
        catalog: list[dict[str, Any]],
        *,
        timeout_ms: int = 30_000,
        max_tool_calls: int = 0,
        max_output_chars: int = 200_000,
        on_call: Optional[Callable[[str, dict[str, Any]], None]] = None,
        on_call_done: Optional[Callable[[str, bool, Any], None]] = None,
    ) -> CodeModeResult:
        if not self.available:
            return CodeModeResult(error="Code Mode runtime is unavailable (node/worker.js not found)")

        try:
            worker = await self._acquire()
        except Exception as error:
            return CodeModeResult(error=f"failed to start Code Mode runtime: {type(error).__name__}: {error}")

        process = worker.process
        write_lock = worker.write_lock
        stderr_lines = worker.stderr_lines
        stderr_lines.clear()
        tasks: set[asyncio.Task[Any]] = set()
        reusable = False

        async def write(message: dict[str, Any]) -> None:
            if process.stdin is None:
                return
            payload = json.dumps(message, ensure_ascii=False, default=str) + "\n"
            async with write_lock:
                try:
                    process.stdin.write(payload.encode("utf-8"))
                    await process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        async def handle_call(message: dict[str, Any]) -> None:
            call_id = message.get("id")
            name = str(message.get("name") or "")
            payload = message.get("input")
            payload = payload if isinstance(payload, dict) else {}
            # Notifica o chamador ANTES de executar: a UI mostra a tool em voo
            # com o nome real, não um único "execute" opaco.
            if on_call is not None:
                try:
                    _maybe = on_call(name, payload)
                    if inspect.isawaitable(_maybe):
                        await _maybe
                except Exception:
                    pass
            try:
                result = await execute_tool(name, payload)
                if getattr(result, "is_error", False):
                    await write({
                        "type": "tool_result",
                        "id": call_id,
                        "error": getattr(result, "content", None) or "tool failed",
                    })
                else:
                    value = getattr(result, "output", None)
                    if value is None:
                        value = getattr(result, "content", None)
                    await write({"type": "tool_result", "id": call_id, "result": value})
                if on_call_done is not None:
                    try:
                        _maybe = on_call_done(
                            name, not getattr(result, "is_error", False),
                            getattr(result, "output", None))
                        if inspect.isawaitable(_maybe):
                            await _maybe
                    except Exception:
                        pass
            except Exception as error:
                await write({
                    "type": "tool_result",
                    "id": call_id,
                    "error": f"{type(error).__name__}: {error}",
                })

        await write({
            "code": code,
            "catalog": catalog,
            "limits": {
                "timeoutMs": timeout_ms,
                "maxToolCalls": max_tool_calls,
            },
        })

        result = CodeModeResult()
        deadline = asyncio.get_running_loop().time() + timeout_ms / 1000.0
        try:
            while True:
                if process.stdout is None:
                    result.error = "Code Mode runtime has no stdout"
                    break
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    result.error = f"Code Mode timed out after {timeout_ms} ms"
                    break
                line = await asyncio.wait_for(process.stdout.readline(), timeout=remaining)
                if not line:
                    break
                try:
                    message = json.loads(line.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                kind = message.get("type")
                if kind == "tool_call":
                    task = asyncio.create_task(handle_call(message))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
                elif kind == "final":
                    result.output = str(message.get("output") or "")
                    result.tool_calls = message.get("toolCalls") or []
                    result.logs = message.get("logs") or []
                    reusable = True
                    break
                elif kind == "error":
                    result.error = str(message.get("error") or "Code Mode failed")
                    result.tool_calls = message.get("toolCalls") or []
                    result.logs = message.get("logs") or []
                    reusable = True
                    break
        except asyncio.TimeoutError:
            result.error = f"Code Mode timed out after {timeout_ms} ms"
        except Exception as error:
            result.error = f"Code Mode runtime failed: {type(error).__name__}: {error}"
        finally:
            for task in list(tasks):
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            # Só devolve ao pool quando o protocolo terminou limpo: um timeout
            # deixa o script ainda rodando no vm e o processo não é confiável.
            if reusable and process.returncode is None:
                await self._release(worker)
            else:
                await self._discard(worker)

        if result.error and stderr_lines:
            result.error = result.error + "\n" + "\n".join(stderr_lines[-20:])
        if len(result.output) > max_output_chars:
            result.output = result.output[:max_output_chars] + "\n[…output truncated…]"
        return result
