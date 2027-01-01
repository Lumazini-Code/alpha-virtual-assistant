# Alpha AI (AVA) — Store de telemetria do celular
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Telemetria do aparelho em memória, com TTL.

Nada aqui vira memória de longo prazo: localização expira em 15 min, bateria
em 5 min, notificações em 30 min. O store vive só na RAM do orchestrator —
reiniciar perde o que estava lá (o aparelho reenvia na próxima leitura).
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

LOCATION_TTL_S = 900.0     # 15 min
BATTERY_TTL_S = 300.0      # 5 min
NOTIFICATIONS_TTL_S = 1800.0  # 30 min


class DeviceStore:
    """Última telemetria por device_id, com expiração por tipo."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._waiters: dict[str, list[asyncio.Event]] = {}

    async def put(self, device_id: str, kind: str, payload: dict[str, Any]) -> None:
        dev = (device_id or "").strip() or "unknown"
        async with self._lock:
            entry = self._data.setdefault(dev, {})
            entry[kind] = {"data": payload, "ts": time.time()}
            waiters = list(self._waiters.get(f"{dev}:{kind}") or [])
        for ev in waiters:
            ev.set()

    async def get(self, device_id: str, kind: str, ttl: float) -> Optional[dict[str, Any]]:
        dev = (device_id or "").strip() or "unknown"
        async with self._lock:
            entry = (self._data.get(dev) or {}).get(kind)
        if not entry:
            return None
        age = time.time() - float(entry.get("ts") or 0)
        if age > ttl:
            return None
        return {"data": entry.get("data") or {}, "age_s": round(age, 1)}

    async def wait_for(self, device_id: str, kind: str, timeout: float) -> Optional[dict[str, Any]]:
        """Espera a telemetria chegar (o aparelho responde ao pedido do stream)."""
        dev = (device_id or "").strip() or "unknown"
        key = f"{dev}:{kind}"
        ev = asyncio.Event()
        async with self._lock:
            self._waiters.setdefault(key, []).append(ev)
        try:
            await asyncio.wait_for(ev.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            async with self._lock:
                lst = self._waiters.get(key) or []
                if ev in lst:
                    lst.remove(ev)
        return await self.get(device_id, kind, ttl=60.0)

    async def devices(self) -> list[str]:
        async with self._lock:
            return list(self._data.keys())

    async def snapshot(self, device_id: str) -> dict[str, Any]:
        dev = (device_id or "").strip() or "unknown"
        async with self._lock:
            entry = dict(self._data.get(dev) or {})
        out: dict[str, Any] = {}
        for kind, item in entry.items():
            out[kind] = {
                "data": item.get("data"),
                "age_s": round(time.time() - float(item.get("ts") or 0), 1),
            }
        return out


DEVICE_STORE = DeviceStore()
