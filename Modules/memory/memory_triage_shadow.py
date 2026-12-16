"""Shadow mode da triagem (Fase 2, secao 8).

A rede NAO tem autoridade de escrita nesta fase. Este modulo roda em paralelo
ao extrator, grava o que a rede teria decidido em memory_triage_sample.shadow_pred
e nao toca em nada mais. O ground truth continua sendo o LLM + o pipeline de
escrita.

Regra que nao pode ser quebrada: qualquer falha aqui e silenciosa. Shadow e
observabilidade, nao caminho critico -- se o onnxManager estiver fora, o turno
segue exatamente como antes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("ava.memory_triage_shadow")

SHADOW_ENABLED = os.getenv("AVA_MEMORY_TRIAGE_SHADOW", "1") != "0"
# Abaixo disto a rede nao "decide" nada: registra a probabilidade e marca
# abstencao. O limiar e por confianca maxima, nao por classe -- um UPDATE com
# 0.4 nao pode virar decisao so porque e o argmax.
SHADOW_MIN_CONFIDENCE = float(
    os.getenv("AVA_MEMORY_TRIAGE_SHADOW_MIN_CONF", "0.55"))


def _db_for(scope: Optional[str]) -> Optional[str]:
    """Caminho do ava_memory.db do escopo, ou None se nao existir."""
    base = os.getenv("AVA_MEMORY_DB_DIR", "") or str(
        Path(os.getenv("AVA_INSTALL_DIR", str(Path.home() / ".local" / "opt" / "alpha-ai")))
        / "Modules" / "memory" / "db")
    if not os.path.isdir(base):
        return None
    if scope:
        p = os.path.join(base, scope, "ava_memory.db")
        if os.path.isfile(p):
            return p
    p = os.path.join(base, "ava_memory.db")
    return p if os.path.isfile(p) else None


def _segments_payload(segments: list[dict]) -> list[dict]:
    out = []
    for i, s in enumerate(segments):
        text = (s.get("text") or "").strip()
        if not text:
            continue
        out.append({
            "id": int(s.get("index", i)),
            "text": text,
            "role": s.get("role") or "user",
        })
    return out


def _candidates_payload(candidates: list[dict]) -> list[dict]:
    out = []
    for c in candidates:
        cid = c.get("id")
        if not isinstance(cid, int):
            continue
        out.append({
            "id": cid,
            "text": (c.get("text") or "").strip(),
        })
    return out


def _write_shadow(db_path: str, turn_id: str, pairs: list[dict],
                  model_version: str) -> int:
    """Grava shadow_pred nas linhas do turno. Devolve quantas linhas mudaram.

    A chave e (turn_id, segment_hash, candidate_id, teacher_variant) -- a mesma
    do upsert da Fase 1. Aqui casamos por (turn_id, candidate_id) e usamos o
    indice do segmento para desambiguar quando o mesmo candidato aparece em
    mais de um segmento.
    """
    if not pairs:
        return 0
    conn = sqlite3.connect(db_path, timeout=15)
    try:
        rows = conn.execute(
            "select sample_id, segment_index, candidate_id "
            "from memory_triage_sample where turn_id = ?", (turn_id,)
        ).fetchall()
        if not rows:
            return 0
        # (segment_index, candidate_id) -> sample_id
        index: dict[tuple[int, int], int] = {}
        for sid, seg_i, cand_id in rows:
            index[(int(seg_i or 0), int(cand_id))] = int(sid)

        updates = []
        for p in pairs:
            key = (int(p["segment_id"]), int(p["candidate_id"]))
            sid = index.get(key)
            if sid is None:
                continue
            payload = {
                "label": p.get("label"),
                "confidence": p.get("confidence"),
                "abstain": bool(p.get("abstain")),
                "probs": p.get("probs") or {},
                "model_version": model_version,
                "ts": time.time(),
            }
            updates.append((json.dumps(payload, sort_keys=True), sid))
        if not updates:
            return 0
        conn.executemany(
            "update memory_triage_sample set shadow_pred = ? where sample_id = ?",
            updates,
        )
        conn.commit()
        return len(updates)
    finally:
        conn.close()


async def run_shadow(turn_id: str, scope: Optional[str],
                     segments: list[dict], candidates: list[dict],
                     onnx_url: str = "", token: str = "") -> dict:
    """Roda a rede em shadow e grava shadow_pred. Nunca levanta.

    Devolve um resumo para log/metrica: {ran, pairs, written, reason}.
    """
    if not SHADOW_ENABLED:
        return {"ran": False, "reason": "disabled"}
    if not turn_id or not segments or not candidates:
        return {"ran": False, "reason": "no_input"}

    segs = _segments_payload(segments)
    cands = _candidates_payload(candidates)
    if not segs or not cands:
        return {"ran": False, "reason": "no_input"}

    try:
        from onnx_client import TriageClient
    except ImportError:
        try:
            from Modules.onnx_client import TriageClient  # type: ignore
        except ImportError:
            return {"ran": False, "reason": "no_client"}

    client = None
    try:
        kwargs = {"base_url": onnx_url} if onnx_url else {}
        client = TriageClient(**kwargs)
        resp = await client.classify(segs, cands)
    except Exception as e:  # noqa: BLE001
        log.info(f"[TRIAGE-SHADOW] classify falhou (ignorado): "
                 f"{type(e).__name__}: {e}")
        return {"ran": False, "reason": f"{type(e).__name__}"}
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:  # noqa: BLE001
                pass

    if resp.get("degraded"):
        return {"ran": False, "reason": resp.get("reason") or "degraded"}

    # Autoridade declarada no artefato. "none" = a rede so observa: grava
    # shadow_pred e NADA mais. O campo existe para que a promocao seja uma
    # decisao explicita no artefato, nao um efeito colateral de o modelo
    # estar carregado. Se um dia virar "veto", o unico efeito permitido e
    # marcar abstencao -- nunca escrever memoria.
    authority = str(resp.get("authority") or "none").strip().lower()
    if authority not in ("none", "veto"):
        log.info(f"[TRIAGE-SHADOW] autoridade desconhecida "
                 f"({authority!r}); tratando como none")

    pairs = resp.get("pairs") or []
    # Aplica o limiar: confianca baixa vira abstencao explicita.
    for p in pairs:
        if float(p.get("confidence") or 0.0) < SHADOW_MIN_CONFIDENCE:
            p["abstain"] = True

    # Artefato de SEGMENTO: a decisao e por segmento, nao por par. Grava a
    # mesma decisao em todas as linhas daquele segmento (a chave de escrita e
    # (turn_id, segment_index, candidate_id), e o segmento tem N candidatos).
    # Sem isso, um artefato de segmento rodaria e nao gravaria nada -- o
    # shadow ficaria cego justamente para o modelo novo.
    if (resp.get("unit") or "pair") == "segment":
        seg_decisions = resp.get("segments") or []
        if not seg_decisions:
            return {"ran": True, "pairs": 0, "written": 0,
                    "reason": "no_segment_decisions"}
        pairs = []
        for d in seg_decisions:
            for c in cands:
                pairs.append({
                    "segment_id": d.get("segment_id"),
                    "candidate_id": c["id"],
                    "label": d.get("label"),
                    "confidence": d.get("confidence"),
                    "abstain": bool(d.get("abstain")),
                    "probs": d.get("probs") or {},
                })

    db_path = _db_for(scope)
    if not db_path:
        return {"ran": True, "pairs": len(pairs), "written": 0,
                "reason": "no_db"}

    try:
        written = await asyncio.get_event_loop().run_in_executor(
            None, _write_shadow, db_path, turn_id, pairs,
            resp.get("model_version") or "")
    except Exception as e:  # noqa: BLE001
        log.info(f"[TRIAGE-SHADOW] escrita falhou (ignorado): "
                 f"{type(e).__name__}: {e}")
        return {"ran": True, "pairs": len(pairs), "written": 0,
                "reason": "write_failed"}

    log.info(f"[TRIAGE-SHADOW] turn={turn_id} autoridade={authority} "
             f"pares={len(pairs)} "
             f"gravados={written} modelo={resp.get('model_version')}")
    return {"ran": True, "pairs": len(pairs), "written": written, "reason": ""}


def shadow_summary(scope: Optional[str] = None) -> dict:
    """Concordancia teacher x rede, por classe. Alimenta /triage/stats."""
    db_path = _db_for(scope)
    if not db_path:
        return {"available": False, "reason": "no_db"}
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        # shadow_pred e NOT NULL DEFAULT '' no schema da Fase 1: "sem shadow"
        # e string vazia, nao NULL. Filtrar por IS NOT NULL devolveria todas
        # as linhas e a concordancia sairia zerada.
        rows = conn.execute(
            "select applied_label, shadow_pred from memory_triage_sample "
            "where shadow_pred is not null and shadow_pred != ''"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return {"available": False, "reason": "no_shadow_rows"}

    matrix: dict[str, dict[str, int]] = {}
    abstain = 0
    agree = 0
    for applied, raw in rows:
        try:
            pred = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if pred.get("abstain"):
            abstain += 1
            continue
        teacher = (applied or "unlabeled").upper()
        net = (pred.get("label") or "").upper()
        matrix.setdefault(teacher, {})
        matrix[teacher][net] = matrix[teacher].get(net, 0) + 1
        if teacher == net:
            agree += 1
    total = len(rows)
    return {
        "available": True,
        "rows": total,
        "abstain": abstain,
        "agreement": round(agree / total, 4) if total else 0.0,
        "matrix": matrix,
    }


__all__ = ["run_shadow", "shadow_summary", "SHADOW_ENABLED",
           "SHADOW_MIN_CONFIDENCE"]
