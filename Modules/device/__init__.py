# Alpha AI (AVA) — Módulo de dispositivo móvel
# Copyright (C) 2026  Felipe lumazini
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Telemetria e comandos do celular (APK Android).

O aparelho empurra telemetria (localização, bateria, notificações) para
POST /device/telemetry; as tools nativas phone_* leem esse store e, quando o
dado está velho, pedem ao aparelho pelo stream SSE (/device/stream).
"""
from .store import DeviceStore, DEVICE_STORE, LOCATION_TTL_S

__all__ = ["DeviceStore", "DEVICE_STORE", "LOCATION_TTL_S"]
