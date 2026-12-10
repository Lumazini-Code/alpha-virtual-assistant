#!/usr/bin/env python3
# Alpha AI (AVA) - Backfill de cobertura da triagem de memoria
# Copyright (C) 2026  Felipe Lumazini
"""Recupera segmentos que o professor nao rotulou, sem rotulagem humana.

O problema que isto resolve, medido em 2026-12-10 nos 4 bancos da instalacao:

    3624 linhas, das quais 2091 (57,7%) com teacher_emitted=0
    motivo: budget (1489) e policy (602)
    -> 374 de 637 segmentos (58,7%) sem NENHUM rotulo em nenhuma variante

O treino so aprende com os ~41% restantes, e a cabeca B nunca ve as classes
raras o suficiente para sair do baseline.

A extracao "relaxed" (probe="relaxed") existe justamente para isto: mantem
TODAS as regras de politica e so amplia o orcamento (20 fatos / 4000 tokens em
vez de 8 / 1500), e NUNCA grava memoria. Era o que faltava para re-extrair os
turnos suprimidos.

PONTO CRITICO DE DESENHO. probe="relaxed" grava com
teacher_variant="relaxed", que NAO colide com a linha "base" vazia: a chave
UNIQUE e (turn_id, segment_hash, candidate_id, teacher_variant). Rodar o
replay antigo, portanto, ACRESCENTA linhas e deixa as vazias intactas -- o
dataset cresce mas o treino continua sem elas. Este script grava com
teacher_variant="base" (via --variant) e o MESMO turn_id da linha vazia, para
o upsert PREENCHER a linha existente em vez de duplicar.

O turn_id e o elo. O turno original foi logado com execution_id, que nao e
persistido no session store. Por isso o casamento e por
(session_id, texto do usuario): o replay reconstroi o turno do store e o
script procura a linha vazia daquele session_id cujo segment_text aparece no
turno. Sem casamento, a linha NAO e tocada e o turno cai em "sem_alvo".

Uso:
    python scripts/triage_backfill_coverage.py --dry-run
    python scripts/triage_backfill_coverage.py --limit 10
    python scripts/triage_backfill_coverage.py --all
    python scripts/triage_backfill_coverage.py --all --variant relaxed

Idempotente no sentido util: so considera linhas ainda vazias, e depois de
preenchidas elas saem do alvo.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Modules"))

import httpx  # noqa: E402

LLM_URL = os.getenv("AVA_LLM_URL", "http://127.9.12.22:4003")


def _headers() -> dict:
    tok = os.getenv("AVA_INTERNAL_TOKEN", "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def find_dbs(explicit: Optional[str]) -> list[str]:
    """Bancos a processar.

    AVA_MEMORY_DB_DIR, quando definido, e a UNICA raiz consultada. Sem isso o
    script varre tambem a pasta do repositorio e, se ela tiver bancos (o que
    acontece quando o codigo e copiado para um workspace), as mesmas linhas
    aparecem duas vezes e o plano dobra.
    """
    if explicit:
        return [explicit]
    env = os.environ.get("AVA_MEMORY_DB_DIR", "").strip()
    roots = [env] if env else [
        "/app/Modules/memory/db",
        str(ROOT / "Modules" / "memory" / "db"),
    ]
    out, seen = [], set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            if "ava_memory.db" in files:
                p = os.path.join(dirpath, "ava_memory.db")
                real = os.path.realpath(p)
                if real not in seen:
                    seen.add(real)
                    out.append(p)
    return sorted(out)


def norm(text: str) -> str:
    """Normaliza para casar segmento com turno sem depender de acento."""
    t = (text or "").strip().lower()
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t)


def empty_segments(db_path: str) -> list[dict]:
    """Linhas do banco sem rotulo de par (alvo do backfill)."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tabs = {r[0] for r in conn.execute(
            "select name from sqlite_master where type='table'")}
        if "memory_triage_sample" not in tabs:
            return []
        return [dict(r) for r in conn.execute(
            "select sample_id, turn_id, session_id, scope, segment_index, "
            "segment_text, segment_hash, teacher_emitted, applied_label, "
            "teacher_variant from memory_triage_sample "
            "where (teacher_emitted = 0 or applied_label = 'unlabeled') "
            "and segment_text is not null and segment_text != ''")]
    finally:
        conn.close()


def sessions_to_cover(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        sid = (r.get("session_id") or "").strip()
        if sid:
            out.setdefault(sid, []).append(r)
    return out


def _turn_payloads(store, sid: str, min_chars: int) -> list[dict]:
    """Reconstroi os turnos da sessao a partir do session store.

    Importa de Modules.session, nao de "session": dentro do container o pacote
    top-level "session" resolve para /app/Modules/session so se /app/Modules
    estiver no sys.path, e quando o script roda de /tmp/t ele pega a copia sem
    o banco. O import absoluto falhava em silencio (entries() vazio -> 40
    turnos em vez de 133).
    """
    try:
        from Modules.session.context import message_text, split_turns
    except ImportError:
        from session import message_text, split_turns  # type: ignore

    try:
        entries = store.entries(sid)
    except Exception:
        return []
    turns = split_turns([e["message"] for e in entries])
    out: list[dict] = []
    for i, turn in enumerate(turns):
        user = ""
        for m in turn:
            if m.get("role") == "user":
                text = message_text(m.get("content")).strip()
                if text:
                    user = text
                    break
        answer = ""
        for m in turn:
            if m.get("role") != "assistant" or m.get("tool_calls"):
                continue
            c = message_text(m.get("content")).strip()
            if c:
                answer = c
        if not user or len(user) < min_chars:
            continue
        out.append({"index": i, "user": user, "answer": answer})
    return out


def match_turn(payload: dict, targets: list[dict]) -> list[dict]:
    """Linhas vazias cujo segment_text aparece no turno reconstruido."""
    haystack = norm(payload["user"] + "\n" + payload.get("answer", ""))
    hits = []
    for t in targets:
        seg = norm(t.get("segment_text") or "")
        if len(seg) >= 20 and seg in haystack:
            hits.append(t)
    return hits


async def send(client: httpx.AsyncClient, payload: dict) -> tuple[bool, str]:
    try:
        r = await client.post("/memories/extract", json=payload)
        if r.status_code == 200:
            return True, ""
        return False, f"HTTP {r.status_code}: {r.text[:160]}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="um ava_memory.db especifico")
    ap.add_argument("--limit", type=int, default=0,
                    help="numero maximo de TURNOS a re-extrair (0 = sem limite)")
    ap.add_argument("--all", action="store_true", help="alias de --limit 0")
    ap.add_argument("--dry-run", action="store_true", help="so mostra o que faria")
    ap.add_argument("--variant", default="base",
                    help="teacher_variant de gravacao: base preenche a linha "
                         "vazia, relaxed cria linha nova")
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--llm", default=LLM_URL)
    args = ap.parse_args(argv)

    dbs = find_dbs(args.db)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2

    rows: list[dict] = []
    for p in dbs:
        got = empty_segments(p)
        for r in got:
            r["_db"] = os.path.realpath(p)
        rows.extend(got)
        label = os.path.basename(os.path.dirname(p)) or "geral"
        print(f"  {label:14s} {len(got):5d} linha(s) vazia(s)")

    if not rows:
        print("Nada a fazer: nenhuma linha vazia.")
        return 0

    by_session = sessions_to_cover(rows)
    print(f"\n{len(rows)} linha(s) vazia(s) em {len(by_session)} sessao(oes)")

    # Modules.session e o caminho que existe com PYTHONPATH apontando para a
    # raiz; "session" so resolve quando /app/Modules esta no path. Tentar os
    # dois evita depender de como o script foi invocado.
    store = None
    try:
        from Modules.session.store import SessionStore
        store = SessionStore()
    except Exception as e:  # noqa: BLE001
        try:
            from session import SessionStore  # type: ignore
            store = SessionStore()
        except Exception as e2:  # noqa: BLE001
            print(f"ABORTADO: session store indisponivel "
                  f"({type(e).__name__}: {e} / {type(e2).__name__}: {e2})",
                  file=sys.stderr)
            return 1

    # Agrupa os alvos por (session_id, scope). O scope e obrigatorio: o log
    # de triagem grava em _db_for(scope) e, sem ele, cai no escopo ATIVO do
    # processo — que num replay e o raiz/geral. As linhas vazias vivem nos
    # bancos de projeto (alpha_ai, borealis_ii, lumazini_tech), entao um
    # replay sem scope cria linhas novas no banco errado e deixa as vazias
    # intactas. O scope do alvo e o do turn original, nao o do banco.
    by_scope: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        sid = (r.get("session_id") or "").strip()
        sc = (r.get("scope") or "").strip()
        if sid:
            by_scope.setdefault((sid, sc), []).append(r)

    plan: list[dict] = []
    sem_alvo = 0
    for (sid, sc), targets in by_scope.items():
        payloads = _turn_payloads(store, sid, args.min_chars)
        if not payloads:
            sem_alvo += len(targets)
            continue
        for pl in payloads:
            hits = match_turn(pl, targets)
            if not hits:
                continue
            # O upsert casa por (turn_id, segment_hash, candidate_id,
            # teacher_variant): uma extracao so pode preencher as linhas do
            # turn_id que ela envia. Hits de turn_ids diferentes exigem
            # extracoes diferentes, mesmo que o texto coincida.
            by_turn: dict[str, list[dict]] = {}
            for h in hits:
                by_turn.setdefault((h.get("turn_id") or "").strip(), []).append(h)
            for tid, group in by_turn.items():
                if not tid:
                    sem_alvo += len(group)
                    continue
                plan.append({
                    "session_id": sid,
                    "scope": sc,
                    "turn_index": pl["index"],
                    "turn_id": tid,
                    "user_input": pl["user"],
                    "assistant_response": pl["answer"],
                    "targets": group,
                })

    if args.limit and args.limit > 0:
        plan = plan[:args.limit]

    cobertos = sum(len(p["targets"]) for p in plan)
    print(f"turnos casados: {len(plan)} | linhas que serao cobertas: {cobertos}")
    print(f"linhas sem turno correspondente no store: {sem_alvo}")
    if not plan:
        print("\nNada casou. O turno pode ter sido compactado ou a sessao "
              "nao esta no store.")
        return 0

    if args.dry_run:
        for p in plan[:8]:
            print(f"\n  sessao {p['session_id'][:24]} turno #{p['turn_index']}")
            print(f"    alvos: {len(p['targets'])} segmento(s)")
            print(f"    user: {p['user_input'][:110]}")
        print("\n[dry-run] nada enviado.")
        return 0

    async def run() -> tuple[int, int]:
        ok = fail = 0
        headers = _headers()
        async with httpx.AsyncClient(
                base_url=args.llm.rstrip("/"), headers=headers,
                timeout=httpx.Timeout(180.0, connect=10.0)) as c:
            for i, p in enumerate(plan, 1):
                payload = {
                    "user_input": p["user_input"],
                    "assistant_response": p["assistant_response"],
                    "session_id": p["session_id"],
                    # Escopo do turno ORIGINAL: o log grava em _db_for(scope).
                    # Sem isto o replay escreve no escopo ativo (raiz/geral) e
                    # as linhas vazias dos bancos de projeto nunca sao tocadas.
                    "scope": p["scope"],
                    # Probe relaxado: amplia o orcamento, nunca grava memoria.
                    "probe": "relaxed",
                    # O MESMO turn_id da linha vazia + variant "base" fazem o
                    # upsert PREENCHER em vez de criar linha nova.
                    "turn_id": p["turn_id"],
                    "teacher_variant": args.variant,
                    # Turno reprocessado em lote nunca e "live": o split do
                    # dataset e por sessao, entao o replay precisa ser
                    # separavel do trafego real.
                    "origin": "replay",
                    "propensity": 1.0,
                }
                sent, err = await send(c, payload)
                if sent:
                    ok += 1
                else:
                    fail += 1
                    print(f"  falha {p['session_id'][:16]}#{p['turn_index']}: {err}",
                          file=sys.stderr)
                if i % 10 == 0:
                    print(f"  {i}/{len(plan)} ...", flush=True)
                await asyncio.sleep(0)
        return ok, fail

    t0 = time.time()
    ok, fail = asyncio.run(run())
    print(f"\nre-extraidos: {ok} turno(s), {fail} falha(s) em {time.time()-t0:.0f}s")
    print("Confira com: python scripts/triage_dataset_audit.py")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
