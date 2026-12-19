"""Serviço do segment memory no processo da API de memória (Estágio 4).

Roda dentro de `memory_api.py` (onde `memory_state.state` e o banco LT vivem),
aplicando o funil de escrita de verdade e criando a espinha no grafo real.
O orchestrator chama `POST /segment/process_turn`.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("segment_memory.service")

REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    from Modules.memory.memory_config import (
        EDGE_PART_OF, EDGE_CONTAINS, EDGE_TEMPORAL, EDGE_CONTEXT_OF,
        EDGE_EXPLICIT_LINK_WEIGHT,
    )
except ImportError:  # pragma: no cover
    EDGE_PART_OF = "part_of"
    EDGE_CONTAINS = "contains"
    EDGE_TEMPORAL = "temporal_precedence"
    EDGE_CONTEXT_OF = "context_of"
    EDGE_EXPLICIT_LINK_WEIGHT = 0.8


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


def _stage() -> int:
    return _env_int("AVA_SEGMENT_MEMORY_STAGE", 4)


def _control_rate() -> float:
    return _env_float("AVA_SEGMENT_MEMORY_CONTROL_RATE", 0.10)


def _model_dir() -> Path:
    raw = os.getenv("AVA_SEGMENT_MEMORY_MODEL_DIR", "")
    if raw:
        return Path(raw)
    return REPO_ROOT / "Modules" / "segment_memory" / "models"


# Import helpers com fallback (processo da memória roda com cwd Modules/memory)
def _import_ops():
    # No processo da API de memória os módulos são carregados como top-level
    # (`memory_state`, `memory_ops_memory`). Importar `Modules.memory.*` aqui
    # criava uma SEGUNDA cópia do `state` (não inicializada, scope=None) e
    # fazia todo /segment/process_turn cair no backup LLM. Preferir o mesmo
    # módulo já carregado pelo processo; `Modules.memory.*` fica só como
    # fallback para testes/pacote.
    try:
        import memory_ops_memory as ops  # type: ignore
        import memory_state as ms  # type: ignore
        return ops, ms
    except ImportError:  # pragma: no cover
        from Modules.memory import memory_ops_memory as ops  # type: ignore
        from Modules.memory import memory_state as ms  # type: ignore
        return ops, ms


_API = None


def get_api():
    """Instância única do SegmentMemoryAPI no processo da memória."""
    global _API
    if _API is None:
        ops, ms = _import_ops()
        from Modules.segment_memory.api import SegmentMemoryAPI

        _API = SegmentMemoryAPI(
            db=ms.state.lt_db,
            stage=_stage(),
            control_rate=_control_rate(),
            model_dir=_model_dir(),
            every_samples=_env_int("AVA_IMPORTANCE_RETRAIN_EVERY_SAMPLES", 100),
            every_hours=_env_float("AVA_IMPORTANCE_RETRAIN_EVERY_HOURS", 24.0),
        )
        try:
            ops.set_segment_api(_API)
        except Exception:
            pass
    return _API


def reset_api() -> None:
    """Limpa o singleton (usado por testes)."""
    global _API
    _API = None


async def apply_turn_writes(
    *,
    db,
    api,
    result,
    turn_id: str,
    session_id: str = "",
    provenance: Optional[dict] = None,
    write_fn: Optional[Callable] = None,
) -> dict:
    """Aplica decisões do `SegmentResult` no banco (escrita real + espinha).

    Separado de `process_turn` para ser testável com um `MemoryDB` temporário
    e um `write_fn` stub (evita depender de `memory_state.state`).
    """
    stage = int(api.writer.stage)
    prof = dict(provenance or {})
    prof.setdefault("turn_id", turn_id)
    prof.setdefault("session_id", session_id)
    prof.setdefault("extractor_version", "sat-3l-sm-v1")

    if stage <= 1:
        decisions = []
        for seg, wd in zip(result.segments, result.write_decisions):
            d = dict(wd)
            d["ordinal"] = seg.get("ordinal")
            d["executed"] = False
            d["memory_id"] = None
            decisions.append(d)
        return {
            "stage": stage,
            "parent_atom_id": result.parent_atom_id,
            "n_segments": len(result.segments),
            "decisions": decisions,
            "written": [],
            "edges_created": 0,
        }

    decisions_out: list[dict] = []
    written: list[dict] = []
    edges_created = 0
    now = time.time()
    prev_mem: Optional[int] = None

    for seg, wd in zip(result.segments, result.write_decisions):
        ordinal = seg.get("ordinal")
        action = wd.get("action")
        reason = wd.get("reason")
        control = bool(wd.get("control_cohort"))
        score = wd.get("score")
        out = {
            "segment_id": wd.get("segment_id"),
            "ordinal": ordinal,
            "action": action,
            "reason": reason,
            "score": score,
            "control_cohort": control,
            "executed": False,
            "memory_id": None,
        }

        # Veto (ou override da coorte de controle) é sempre logado
        if action == "skip" and reason == "veto":
            try:
                db.veto_decision_add(
                    turn_id, session_id, seg.get("hash", ""),
                    (seg.get("text") or "")[:2000], score, "importance_veto",
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("veto_decision_add falhou: %s", exc)
            decisions_out.append(out)
            continue
        if control:
            try:
                db.veto_decision_add(
                    turn_id, session_id, seg.get("hash", ""),
                    (seg.get("text") or "")[:2000], score, "veto_control_override",
                )
            except Exception:
                pass

        if action == "skip":
            decisions_out.append(out)
            continue

        # Estágios 2/3: só a coorte de controle grava de verdade
        if 2 <= stage <= 3 and not control:
            out["reason"] = "shadow"
            decisions_out.append(out)
            continue

        text = (seg.get("text") or "").strip()
        if len(text) < 10:
            out["reason"] = "too_short"
            decisions_out.append(out)
            continue

        source = "segment:control" if (control and stage >= 4) else prof.get("source", "segment:extractor")
        context_parent_id = prev_mem if seg.get("has_deictic") else None

        if write_fn is not None:
            stored, w_reason, mem_id = await write_fn(seg, {**prof, "source": source}, context_parent_id)
        else:
            ops, _ = _import_ops()
            try:
                stored, w_reason, mem_id, candidate = await ops._store_long_term_text(
                    text,
                    source=source,
                    confidence=float(prof.get("confidence", 0.9)),
                    forgettable=bool(prof.get("forgettable", True)),
                    ttl_days=prof.get("ttl_days"),
                    action="create",
                    allow_near=False,
                    turn_id=turn_id,
                    session_id=session_id,
                    extractor_version=prof.get("extractor_version", "sat-3l-sm-v1"),
                    segment_ordinal=ordinal,
                    context_parent_id=context_parent_id,
                )
                if (not stored) and isinstance(w_reason, str) and w_reason.startswith("possible_update:") and candidate and stage >= 4:
                    stored, w_reason, mem_id, _ = await ops._store_long_term_text(
                        text,
                        source=source,
                        confidence=float(prof.get("confidence", 0.9)),
                        forgettable=bool(prof.get("forgettable", True)),
                        ttl_days=prof.get("ttl_days"),
                        action="update",
                        memory_id=int(candidate["id"]),
                        allow_near=True,
                        turn_id=turn_id,
                        session_id=session_id,
                        extractor_version=prof.get("extractor_version", "sat-3l-sm-v1"),
                        segment_ordinal=ordinal,
                        context_parent_id=context_parent_id,
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning("escrita LT do segmento falhou: %s: %s", type(exc).__name__, exc)
                stored, w_reason, mem_id = False, f"error:{type(exc).__name__}", None

        out["reason"] = w_reason
        out["executed"] = bool(stored)
        out["memory_id"] = mem_id
        decisions_out.append(out)

        if stored and mem_id is not None and w_reason in ("ok", "updated"):
            written.append({
                "ordinal": ordinal,
                "memory_id": int(mem_id),
                "reason": w_reason,
                "control_cohort": control,
                "source": source,
            })
            # Espinha real no grafo (somente para átomos novos; update
            # reaproveita o átomo existente e seus vínculos).
            if w_reason == "ok":
                try:
                    parent_id = result.parent_atom_id
                    db.upsert_edge(int(mem_id), parent_id, 0.0, now,
                                   edge_type=EDGE_PART_OF, initial_weight=1.0)
                    db.upsert_edge(parent_id, int(mem_id), 0.0, now,
                                   edge_type=EDGE_CONTAINS, initial_weight=1.0)
                    edges_created += 2
                    if prev_mem is not None and prev_mem != int(mem_id):
                        db.upsert_edge(prev_mem, int(mem_id), 0.0, now,
                                       edge_type=EDGE_TEMPORAL, initial_weight=1.0)
                        edges_created += 1
                        if seg.get("has_deictic"):
                            db.upsert_edge(int(mem_id), prev_mem, 0.0, now,
                                           edge_type=EDGE_CONTEXT_OF,
                                           initial_weight=EDGE_EXPLICIT_LINK_WEIGHT)
                            edges_created += 1
                    prev_mem = int(mem_id)
                except Exception as exc:  # noqa: BLE001
                    log.warning("arestas da espinha falharam: %s", exc)

    return {
        "stage": stage,
        "parent_atom_id": result.parent_atom_id,
        "n_segments": len(result.segments),
        "decisions": decisions_out,
        "written": written,
        "edges_created": edges_created,
    }


async def process_turn(
    *,
    user_input: str,
    assistant_response: str,
    turn_id: str,
    session_id: str = "",
    scope: Optional[str] = None,
    provenance: Optional[dict] = None,
    write_fn: Optional[Callable] = None,
) -> dict:
    """Segmenta o turno, aplica o funil e grava os segmentos aprovados."""
    api = get_api()
    prov = dict(provenance or {})
    prov.setdefault("turn_id", turn_id)
    prov.setdefault("session_id", session_id)
    prov.setdefault("extractor_version", "sat-3l-sm-v1")

    result = api.process_turn(
        user_input=user_input,
        assistant_response=assistant_response,
        turn_id=turn_id,
        session_id=session_id,
        provenance=prov,
    )

    _, ms = _import_ops()
    await ms.ensure_all_scopes()
    async with ms.scoped_scope(scope):
        return await apply_turn_writes(
            db=ms.state.lt_db,
            api=api,
            result=result,
            turn_id=turn_id,
            session_id=session_id,
            provenance=prov,
            write_fn=write_fn,
        )


def apply_usage(
    db,
    api,
    *,
    turn_id: str,
    session_id: str = "",
    query: str = "",
    items: Optional[list[dict]] = None,
) -> dict:
    """Aplica registro de uso verificado (testável com MemoryDB temporário).

    Atualiza `atom_usage`, contadores em `memories` e o buffer de treino do
    modelo de importância (uma amostra por impressão verificada).
    """
    now = time.time()
    recorded = 0
    for idx, item in enumerate(items or []):
        try:
            mid = int(item.get("memory_id") or item.get("id"))
        except (TypeError, ValueError):
            continue
        arow = db.get_by_id(mid)
        if arow is None:
            continue
        src = arow["source"] or ""
        if not src.startswith("segment:") or src == "segment:turn":
            continue
        role = str(item.get("role") or "unknown")
        used = 1 if int(item.get("used_in_answer") or 0) == 1 else 0
        try:
            db.atom_usage_add(
                mid, turn_id=turn_id, query=(query or "")[:500],
                score=item.get("score"), match_type=str(item.get("match_type") or ""),
                role=role, used_in_answer=used, rank=idx,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("atom_usage_add falhou: %s", exc)
        try:
            with db._lock:
                db._conn.execute(
                    "UPDATE memories SET surfaced_count = surfaced_count + 1, "
                    "used_count = used_count + ?, last_recalled_at = ? WHERE id = ?",
                    (used, now, mid),
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("contador de uso falhou: %s", exc)

        if role in ("used", "surfaced"):
            try:
                seg_row = None
                if arow["insert_turn_id"] and arow["segment_ordinal"] is not None:
                    seg_row = db._conn.execute(
                        "SELECT * FROM segment_shadow WHERE turn_id = ? AND ordinal = ?",
                        (arow["insert_turn_id"], int(arow["segment_ordinal"])),
                    ).fetchone()
                segment = {
                    "text": arow["text"],
                    "ordinal": arow["segment_ordinal"] if arow["segment_ordinal"] is not None else 0,
                    "role": seg_row["role"] if seg_row else "user",
                    "has_deictic": seg_row["has_deictic"] if seg_row else 0,
                    "antecedent_found": 1 if (seg_row and seg_row["antecedent_id"]) else 0,
                }
                atom_row = {
                    "id": mid,
                    "created_at": arow["created_at"],
                    "impression_count": int(arow["impression_count"] or 0),
                }
                api.collect_usage_sample(
                    memory_id=mid, turn_id=turn_id, session_id=session_id,
                    scope="", segment=segment, atom_row=atom_row,
                    used_in_answer=used, rank=idx, provenance=None,
                )
                recorded += 1
            except Exception as exc:  # noqa: BLE001
                log.warning("coleta de amostra falhou: %s", exc)
    return {"recorded": recorded, "items": len(items or []), "turn_id": turn_id}


async def record_usage(
    *,
    turn_id: str,
    session_id: str = "",
    query: str = "",
    items: Optional[list[dict]] = None,
) -> dict:
    """Registra uso verificado dos segmentos recuperados neste turno."""
    api = get_api()
    _, ms = _import_ops()
    return apply_usage(
        ms.state.lt_db, api,
        turn_id=turn_id, session_id=session_id, query=query, items=items,
    )
