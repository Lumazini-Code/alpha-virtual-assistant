# Alpha AI (AVA) — Gate de execução para sessões móveis
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gate de tools para turnos originados do celular.

O token de dispositivo autentica o aparelho, mas não libera execução no host.
Toda tool de execução/escrita e toda tool MCP exigem um grant assinado por
HMAC (emitido pelo Manager depois de biometria ou senha do host). O grant é
por (device, sessão, instância do app) e expira.

O gate vive no ponto único de execução do loop (_run_one), antes do despacho
para o snapshot/registry — cobre nativo e MCP sem depender de cada handler.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Optional

# Tools de host que só leem: não exigem grant.
_HOST_READ_TOOLS = {
    "host_read_file",
    "host_list_dir",
    "host_glob",
    "host_grep",
    "view_image",
}

# Tools de host que executam ou escrevem: exigem grant.
_HOST_EXEC_TOOLS = {
    "host_shell",
    "host_shell_kill",
    "host_write_file",
    "host_edit",
}

# Tools do celular: leem telemetria do próprio aparelho e mandam notificação
# para ele. Não executam nada no host, então não exigem grant de shell.
_DEVICE_TOOLS = {
    "phone_location",
    "phone_battery",
    "phone_notifications",
    "phone_notify",
}

GRANT_TTL_S = 900.0
CHALLENGE_TTL_S = 120.0


def _b64url_decode(value: str) -> bytes:
    pad = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + pad)


def _grant_key() -> Optional[bytes]:
    key = os.environ.get("AVA_DEVICE_GRANT_KEY", "").strip()
    if key:
        return key.encode("utf-8")
    env_path = Path(__file__).resolve().parent.parent / "Modules" / ".env"
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith("AVA_DEVICE_GRANT_KEY="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value.encode("utf-8")
    except OSError:
        pass
    return None


def verify_grant(token: str) -> Optional[dict[str, Any]]:
    """Valida HMAC e expiração. Devolve as claims ou None."""
    token = (token or "").strip()
    if "." not in token:
        return None
    payload_b64, sig_b64 = token.split(".", 1)
    key = _grant_key()
    if not key:
        return None
    expected = hmac.new(key, payload_b64.encode("ascii"), hashlib.sha256).digest()
    try:
        supplied = _b64url_decode(sig_b64)
    except Exception:
        return None
    if not hmac.compare_digest(expected, supplied):
        return None
    try:
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(claims, dict):
        return None
    if float(claims.get("exp") or 0) < time.time():
        return None
    return claims


def tool_requires_grant(tool_name: str, kind: str) -> bool:
    """Categoria da tool: leitura pura de host passa; o resto exige grant."""
    name = (tool_name or "").strip()
    if kind == "mcp":
        return True
    if name in _HOST_READ_TOOLS or name in _DEVICE_TOOLS:
        return False
    if name in _HOST_EXEC_TOOLS:
        return True
    # Qualquer outra tool nativa que não seja leitura pura de host: nega por
    # padrão (o default é exigir grant, não liberar).
    return True


class PendingGrants:
    """Challenges aguardando o grant do Manager (por challenge_id)."""

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        self._grants: dict[str, str] = {}

    def create(self) -> str:
        challenge_id = uuid.uuid4().hex
        self._events[challenge_id] = asyncio.Event()
        return challenge_id

    def resolve(self, challenge_id: str, grant: str) -> bool:
        event = self._events.get(challenge_id)
        if event is None:
            return False
        self._grants[challenge_id] = grant
        event.set()
        return True

    async def wait(self, challenge_id: str, timeout: float = CHALLENGE_TTL_S) -> Optional[str]:
        event = self._events.get(challenge_id)
        if event is None:
            return None
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self._events.pop(challenge_id, None)
        return self._grants.pop(challenge_id, None)

    def discard(self, challenge_id: str) -> None:
        self._events.pop(challenge_id, None)
        self._grants.pop(challenge_id, None)


PENDING_GRANTS = PendingGrants()

# Grant válido por (device, sessão, instância) — evita pedir desbloqueio a
# cada tool call dentro do mesmo chat. Expira junto com o próprio grant.
_SESSION_GRANTS: dict[tuple[str, str, str], str] = {}


def remember_grant(device_id: str, session_id: str, app_instance_id: str, grant: str) -> None:
    _SESSION_GRANTS[(device_id, session_id, app_instance_id)] = grant


def cached_grant(device_id: str, session_id: str, app_instance_id: str) -> Optional[str]:
    key = (device_id, session_id, app_instance_id)
    grant = _SESSION_GRANTS.get(key)
    if not grant:
        return None
    claims = verify_grant(grant)
    if not claims or not grant_matches(
        claims,
        device_id=device_id,
        session_id=session_id,
        app_instance_id=app_instance_id,
    ):
        _SESSION_GRANTS.pop(key, None)
        return None
    return grant


def grant_matches(
    claims: dict[str, Any],
    *,
    device_id: str,
    session_id: str,
    app_instance_id: str,
) -> bool:
    return (
        str(claims.get("device_id") or "") == device_id
        and str(claims.get("session_id") or "") == session_id
        and str(claims.get("app_instance_id") or "") == app_instance_id
    )
