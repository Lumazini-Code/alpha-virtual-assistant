#!/usr/bin/env python3
"""Auditoria do contrato entre o log de triagem, o session store e as acoes.

O log guarda uma linha por par (segmento, candidato) e o extrator de producao
recebe ate 24 candidatos por turno. Este script verifica se o que foi gravado
permite reconstruir a sequencia vista pelo modelo, se os rotulos cabem em
ADD/MERGE/DISCARD, se os alvos do ponteiro estao entre os candidatos e se o
gold cobre as classes. Roda apenas com a biblioteca padrao.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import sqlite3
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

MAX_TEXT_CHARS = 600
PAIR_LABELS = frozenset({"ADD", "NOOP", "UPDATE", "CONFLICT", "MERGE", "DISCARD"})
ACTION_LABELS = ("ADD", "MERGE", "DISCARD")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _install_root() -> Path:
    env = os.getenv("AVA_INSTALL_DIR", "")
    if env:
        return Path(env)
    return Path.home() / ".local" / "opt" / "alpha-ai"


def _unique(paths: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        real = str(Path(p).resolve())
        if real not in seen:
            seen.add(real)
            out.append(p)
    return out


def find_memory_dbs(explicit: str = "") -> list[str]:
    if explicit:
        p = Path(explicit)
        if p.is_dir():
            return _unique(sorted(p.rglob("ava_memory.db")))
        return [explicit] if p.is_file() else []
    roots: list[Path] = []
    env = os.getenv("AVA_MEMORY_DB_DIR", "")
    if env:
        roots.append(Path(env))
    roots.extend([
        _install_root() / "Modules" / "memory" / "db",
        Path("/app/Modules/memory/db"),
        _repo_root() / "Modules" / "memory" / "db",
    ])
    for root in roots:
        if not root.is_dir():
            continue
        found = [str(p) for p in root.rglob("ava_memory.db")]
        if found:
            return _unique(found)
    return []


def find_session_db(explicit: str = "") -> str:
    candidates = [
        explicit,
        os.getenv("AVA_SESSION_DB_PATH", ""),
        str(_install_root() / "Modules" / "session" / "db" / "ava_sessions.db"),
        "/app/Modules/session/db/ava_sessions.db",
        str(_repo_root() / "Modules" / "session" / "db" / "ava_sessions.db"),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return ""


def _sha1(text: str) -> str:
    return hashlib.sha1((text or "").strip().lower().encode("utf-8", "replace")).hexdigest()


def _targets(raw: Any) -> list[int]:
    if not raw:
        return []
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    return [int(x) for x in value if isinstance(x, int) or str(x).isdigit()]


def _message_texts(data: Any) -> list[str]:
    try:
        payload = json.loads(data) if isinstance(data, str) else data
    except (TypeError, ValueError):
        return []
    content = payload.get("content") if isinstance(payload, dict) else None
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [p.get("text", "") if isinstance(p, dict) else str(p)
                for p in content]
    return []


def load(memory_dbs: list[str], session_db: str) -> dict:
    rows: list[dict] = []
    turns: dict[tuple[str, str], dict] = {}
    gold: dict[tuple[str, int], str] = {}

    for db in memory_dbs:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            tables = {r[0] for r in con.execute(
                "select name from sqlite_master where type='table'")}
            if "memory_triage_sample" not in tables:
                continue
            dbkey = str(Path(db).resolve())
            for r in con.execute(
                "select sample_id, turn_id, session_id, segment_text, "
                "segment_hash, candidate_id, proposed_targets, applied_label, "
                "gate_label, origin from memory_triage_sample"
            ):
                rows.append({
                    "_db": dbkey,
                    "sample_id": int(r["sample_id"]),
                    "turn_id": r["turn_id"],
                    "session_id": r["session_id"],
                    "segment_text": r["segment_text"] or "",
                    "segment_hash": r["segment_hash"] or "",
                    "candidate_id": (int(r["candidate_id"])
                                     if r["candidate_id"] is not None else None),
                    "targets": _targets(r["proposed_targets"]),
                    "applied_label": (r["applied_label"] or "").strip().upper(),
                    "gate_label": (r["gate_label"] or "").strip().upper(),
                    "origin": r["origin"] or "live",
                })
            for r in con.execute(
                "select turn_id, session_id, n_candidates, user_hash, "
                "assistant_hash from memory_triage_turn"
            ):
                turns[(dbkey, r["turn_id"])] = {
                    "session_id": r["session_id"] or "",
                    "n_candidates": r["n_candidates"],
                    "user_hash": r["user_hash"] or "",
                    "assistant_hash": r["assistant_hash"] or "",
                }
            if "memory_triage_gold" in tables:
                for r in con.execute(
                    "select sample_id, reviewed_label from memory_triage_gold"
                ):
                    if r["reviewed_label"]:
                        gold[(dbkey, int(r["sample_id"]))] = r["reviewed_label"]
        finally:
            con.close()

    messages: dict[str, list[dict]] = {}
    if session_db and Path(session_db).is_file():
        con = sqlite3.connect(f"file:{session_db}?mode=ro", uri=True)
        try:
            for session_id, created, data in con.execute(
                "select session_id, time_created, data from session_message "
                "where type in ('user','assistant')"
            ):
                for text in _message_texts(data):
                    digest = _sha1(text)
                    messages.setdefault(digest, []).append({
                        "session_id": session_id,
                        "time": created,
                        "text": text.lower(),
                    })
        finally:
            con.close()
    return {"rows": rows, "turns": turns, "gold": gold, "messages": messages}


def _candidate_index(rows: list[dict]) -> dict[tuple[str, str], set[int]]:
    index: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
    for r in rows:
        if r["candidate_id"] is not None:
            index[(r["_db"], r["turn_id"])].add(r["candidate_id"])
    return index


def _map_action(label: str, has_target: bool) -> Optional[str]:
    if label == "ADD":
        return "ADD"
    if label == "DISCARD":
        return "DISCARD"
    if label in ("UPDATE", "MERGE"):
        return "MERGE"
    if label == "NOOP":
        return "MERGE" if has_target else "DISCARD"
    return None


def check_sequence(data: dict) -> dict:
    """O turno so e reconstruivel se todos os candidatos vistos estao no log."""
    cand = _candidate_index(data["rows"])
    declared: list[int] = []
    logged: list[int] = []
    gaps: list[tuple[tuple[str, str], int, int]] = []
    for key, turn in data["turns"].items():
        n = turn["n_candidates"]
        if n is None or n <= 0:
            continue
        have = len(cand.get(key, ()))
        declared.append(int(n))
        logged.append(have)
        if n > have:
            gaps.append((key, int(n), have))
    gaps.sort(key=lambda x: x[1] - x[2], reverse=True)
    status = "FAIL" if gaps else "PASS"
    return {
        "check": "sequencia_de_producao",
        "status": status,
        "detail": (
            f"turnos com candidatos faltando: {len(gaps)}/{len(declared)}; "
            f"n_candidates mediana {statistics.median(declared) if declared else 0}, "
            f"gravados mediana {statistics.median(logged) if logged else 0}"
        ),
        "example": (
            f"{gaps[0][0][1]} declarou {gaps[0][1]} e gravou {gaps[0][2]}"
            if gaps else ""
        ),
        "next": "gravar candidates_json com todos os candidatos do turno",
    }


def check_segments(data: dict) -> dict:
    """Hash do segmento e integridade do texto grave; origem vem do session store."""
    bad_hash: list[dict] = []
    clipped: list[str] = []
    by_turn: dict[tuple[str, str], dict[str, str]] = collections.defaultdict(dict)
    for r in data["rows"]:
        key = (r["_db"], r["turn_id"])
        text = r["segment_text"]
        if _sha1(text) != r["segment_hash"]:
            bad_hash.append({"turn": key, "chars": len(text.strip()),
                             "origin": r["origin"]})
        if len(text.strip()) >= MAX_TEXT_CHARS:
            clipped.append(r["segment_hash"])
        by_turn[key][r["segment_hash"]] = text

    unmatched: list[tuple[str, str]] = []
    not_found: list[tuple[str, str]] = []
    messages = data["messages"]
    for key, turn in data["turns"].items():
        user = messages.get(turn["user_hash"], [])
        assistant = messages.get(turn["assistant_hash"], [])
        if not user and not assistant:
            unmatched.append(key)
            continue
        corpus = " ".join(m["text"] for m in user + assistant)
        for seg_hash, text in by_turn.get(key, {}).items():
            if text.strip().lower() not in corpus:
                not_found.append((key, seg_hash))

    by_truncation = sum(1 for x in bad_hash if x["chars"] >= MAX_TEXT_CHARS)
    by_variant = sum(1 for x in bad_hash if x["origin"] == "synthetic")
    other_hash = len(bad_hash) - by_truncation - by_variant
    if by_truncation or other_hash:
        status = "FAIL"
    elif clipped or unmatched or not_found or by_variant:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "check": "segmentos_e_texto",
        "status": status,
        "detail": (
            f"hash invalido {len(bad_hash)} "
            f"(corte={by_truncation}, sintetico={by_variant}, outro={other_hash}); "
            f"textos em {MAX_TEXT_CHARS} chars {len(clipped)} linhas "
            f"({len(set(clipped))} hashes); "
            f"turnos sem mensagem no session store {len(unmatched)}; "
            f"segmentos nao localizados {len(not_found)}"
        ),
        "next": (
            "reconstruir texto pelo session store e desligar o corte de caracteres"
            if (clipped or not_found) else ""
        ),
    }


def check_labels(data: dict) -> dict:
    """Rotulos precisam caber nas tres acoes apos o mapeamento."""
    by_seg: dict[tuple[str, str, str], dict] = collections.defaultdict(
        lambda: {"labels": [], "has_target": False}
    )
    for r in data["rows"]:
        seg = by_seg[(r["_db"], r["turn_id"], r["segment_hash"])]
        if r["applied_label"] in PAIR_LABELS:
            seg["labels"].append(r["applied_label"])
        elif r["gate_label"] in PAIR_LABELS:
            seg["labels"].append(r["gate_label"])
        if r["targets"]:
            seg["has_target"] = True

    counts: collections.Counter = collections.Counter()
    unknown: list[tuple[str, str]] = []
    target_segments = 0
    for key, seg in by_seg.items():
        if seg["has_target"]:
            target_segments += 1
        if not seg["labels"]:
            continue
        label = collections.Counter(seg["labels"]).most_common(1)[0][0]
        action = _map_action(label, seg["has_target"])
        if action is None:
            unknown.append((key, label))
        else:
            counts[action] += 1

    status = "FAIL" if unknown else "PASS"
    return {
        "check": "espaco_de_acoes",
        "status": status,
        "detail": (
            "segmentos: " + ", ".join(f"{a}={counts[a]}" for a in ACTION_LABELS)
            + f"; com alvo={target_segments}; rotulos nao mapeados={len(unknown)}"
        ),
        "next": "revisar o mapeamento UPDATE/NOOP -> MERGE" if unknown else "",
    }


def check_pointers(data: dict) -> dict:
    """Todo alvo anotado precisa estar entre os candidatos do mesmo turno."""
    cand = _candidate_index(data["rows"])
    total = 0
    missing: list[tuple[tuple[str, str], int]] = []
    for r in data["rows"]:
        available = cand.get((r["_db"], r["turn_id"]), set())
        for tid in r["targets"]:
            total += 1
            if tid not in available:
                missing.append(((r["_db"], r["turn_id"]), tid))
    status = "FAIL" if missing else "PASS"
    return {
        "check": "alvos_do_ponteiro",
        "status": status,
        "detail": f"pares com alvo {total}; alvos fora dos candidatos {len(missing)}",
        "next": "gravar o conjunto completo de candidatos" if missing else "",
    }


def check_gold(data: dict) -> dict:
    """Gold sem MERGE e concentrado em poucas sessoes nao calibra a v1."""
    sample_seg: dict[tuple[str, int], tuple[str, str, str]] = {}
    seg_targets: dict[tuple[str, str, str], bool] = collections.defaultdict(bool)
    for r in data["rows"]:
        key = (r["_db"], r["turn_id"], r["segment_hash"])
        sample_seg[(r["_db"], r["sample_id"])] = key
        seg_targets[key] = seg_targets[key] or bool(r["targets"])

    labels: collections.Counter = collections.Counter()
    segments: set[tuple[str, str, str]] = set()
    sessions: set[tuple[str, str]] = set()
    for sample_key, raw in data["gold"].items():
        seg = sample_seg.get(sample_key)
        if seg is None:
            continue
        action = _map_action((raw or "").strip().upper(), seg_targets[seg])
        if action is None:
            continue
        labels[action] += 1
        segments.add(seg)
        turn = data["turns"].get((seg[0], seg[1]))
        if turn:
            sessions.add((seg[0], turn["session_id"]))

    status = "FAIL" if not labels["MERGE"] else (
        "WARN" if len(sessions) < 15 else "PASS"
    )
    return {
        "check": "gold",
        "status": status,
        "detail": (
            "gold: " + ", ".join(f"{a}={labels[a]}" for a in ACTION_LABELS)
            + f"; segmentos={len(segments)}; sessoes={len(sessions)}"
        ),
        "next": (
            "revisar MERGE no gold e espalhar a revisao entre sessoes"
            if status != "PASS" else ""
        ),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--memory-db-dir", default="",
                    help="diretorio ou arquivo dos bancos de memoria")
    ap.add_argument("--session-db", default="",
                    help="caminho do ava_sessions.db")
    ap.add_argument("--json", default="",
                    help="escreve o relatorio tambem em JSON")
    args = ap.parse_args(argv)

    dbs = find_memory_dbs(args.memory_db_dir)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2
    session_db = find_session_db(args.session_db)
    print(f"Bancos de memoria: {len(dbs)}")
    print(f"Session store: {session_db or 'ausente'}")

    data = load(dbs, session_db)
    print(f"Linhas: {len(data['rows'])}; turnos: {len(data['turns'])}; "
          f"gold: {len(data['gold'])}")

    checks = [
        check_sequence(data),
        check_segments(data),
        check_labels(data),
        check_pointers(data),
        check_gold(data),
    ]
    print()
    for item in checks:
        print(f"[{item['status']:4}] {item['check']}: {item['detail']}")
        if item.get("example"):
            print(f"       ex: {item['example']}")
        if item.get("next"):
            print(f"       -> {item['next']}")

    if args.json:
        Path(args.json).write_text(
            json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nJSON: {args.json}")

    failed = [c for c in checks if c["status"] == "FAIL"]
    print(f"\n{len(failed)} verificacao(oes) bloqueante(s).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
