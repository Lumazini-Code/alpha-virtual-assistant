#!/usr/bin/env python3
# Alpha AI (AVA) — Revisão humana do gold set de triagem
# Copyright (C) 2026  Felipe Lumazini
"""Revisão humana do gold set (`memory_triage_gold`).

O gold set é a ÚNICA fonte válida para calibrar a Fase 2 — ele não pode ser
preenchido automaticamente com `applied_label` do teacher. Este CLI lista os
candidatos estratificados (agregando todos os escopos), mostra o contexto de
cada amostra e grava a revisão via `POST /triage/gold` no DB do escopo dono.

Uso:
    python scripts/triage_gold_review.py stats
    python scripts/triage_gold_review.py list --limit 20
    python scripts/triage_gold_review.py review --group --groups 10 --reviewer "$USER"
    python scripts/triage_gold_review.py review --queue fila.jsonl --groups 30 --reviewer "$USER"
    python scripts/triage_gold_review.py review --limit 20 --reviewer "$USER"
    python scripts/triage_gold_review.py write --sample-id 123 \\
        --owner-scope general --label ADD --reviewer "$USER"

Rótulos (uma escolha por comparação):
    ADD      o fato é novo em relação a este candidato
    MERGE    o fato se liga a este candidato (duplica, atualiza, unifica
             ou conflita — a unificação é decidida depois, pelo LLM)
    DISCARD  o segmento é lixo e deve ser descartado por inteiro
             (pede confirmação; vale para todas as linhas do grupo)

Variáveis:
    MEMORY_API_URL      base do memory API (default http://127.9.12.22:3000)
    AVA_INTERNAL_TOKEN  token interno (Bearer), quando exigido
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Optional

import httpx

LABELS = {
    "a": "ADD",
    "u": "UPDATE",
    "n": "NOOP",
    "d": "DISCARD",
    "k": "KEEP",
    "m": "MERGE",
    "c": "CONFLICT",
}
LABEL_NAMES = {v for v in LABELS.values()}


def _load_env_file() -> None:
    """Carrega Modules/.env (repo ou instalacao) sem sobrescrever o ambiente.

    O token interno vive no .env do stack; exigir que o revisor exporte a
    variavel na mao fazia o CLI morrer com 401 na primeira chamada.
    """
    if os.getenv("AVA_INTERNAL_TOKEN", "").strip():
        return
    here = Path(__file__).resolve().parent.parent
    candidates = [
        os.getenv("AVA_ENV_FILE", ""),
        str(here / "Modules" / ".env"),
        os.path.join(os.getenv("AVA_INSTALL_DIR",
                               os.path.expanduser("~/.local/opt/alpha-ai")),
                     "Modules", ".env"),
    ]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                if key and key not in os.environ:
                    os.environ[key] = value.strip().strip('"').strip("'")
        except OSError:
            continue
        if os.getenv("AVA_INTERNAL_TOKEN", "").strip():
            return


def _headers() -> dict:
    _load_env_file()
    token = os.getenv("AVA_INTERNAL_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _client(base: str) -> httpx.Client:
    return httpx.Client(
        base_url=base.rstrip("/"),
        headers=_headers(),
        timeout=httpx.Timeout(60.0, connect=10.0),
    )


def _get(client: httpx.Client, path: str, params: Optional[dict] = None) -> dict:
    r = client.get(path, params=params or {})
    if r.status_code != 200:
        raise RuntimeError(f"GET {path} → HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def _post(client: httpx.Client, path: str, payload: dict) -> dict:
    r = client.post(path, json=payload)
    if r.status_code != 200:
        raise RuntimeError(f"POST {path} → HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def _print_stats(client: httpx.Client) -> None:
    s = _get(client, "/triage/stats")
    readiness = s.get("readiness") or {}
    print(
        "Dataset: "
        f"{readiness.get('labelled', 0)}/{readiness.get('target', 0)} rótulos efetivos "
        f"({readiness.get('progress', 0):.1%}) · "
        f"{readiness.get('labelled_raw', 0)} linhas rotuladas · "
        f"{s.get('samples_total', 0)} amostras · {s.get('turns_total', 0)} turnos"
    )
    print(
        f"Gold: {s.get('gold_total', 0)}/{s.get('gold_target', 0)} revisões · "
        f"candidatos disponíveis: {s.get('gold_candidates_total', 0)}"
    )
    if readiness.get("segments_target"):
        print(
            f"Plano v1: segmentos {readiness.get('segments', 0)}/{readiness.get('segments_target', 0)} · "
            f"DISCARD {readiness.get('discard_segments', 0)}/{readiness.get('discard_target', 0)} · "
            f"MERGE {readiness.get('merge_segments', 0)}/{readiness.get('merge_target', 0)} · "
            f"gold {readiness.get('gold_segments', 0)}/{readiness.get('gold_target_segments', 0)} segmentos · "
            f"progresso {float(readiness.get('progress_v1') or 0):.1%}"
        )
    if readiness.get("ready"):
        print("Status: dataset pronto para treinar a Fase 2.")
    else:
        print(
            f"Status: faltam {readiness.get('missing', 0)} rótulos efetivos "
            f"para o alvo de {readiness.get('target', 0)}."
        )


def _candidate_lines(index: int, total: int, c: dict) -> list[str]:
    owner = c.get("owner_scope") or c.get("scope") or "-"
    role = c.get("role") or "?"
    origin = c.get("origin") or "?"
    n_chars = c.get("n_chars") or len(c.get("segment_text") or "")
    emitted = "emitido" if int(c.get("teacher_emitted") or 0) else "suprimido"
    proposed = c.get("proposed_label") or "-"
    applied = c.get("applied_label") or "-"
    gate = c.get("gate_label") or "-"
    text = (c.get("segment_text") or "").strip()
    candidate = (c.get("candidate_text_snapshot") or "").strip()
    wrapped = textwrap.wrap(text, width=78) or [""]
    lines = [
        "",
        f"[{index}/{total}] sample #{c.get('sample_id')} · escopo: {owner} · "
        f"{role} · {origin} · {n_chars} chars",
        f"  professor: {proposed} ({emitted}) · aplicado: {applied} · gate: {gate}",
    ]
    if candidate:
        lines.append(f"  candidato: {candidate[:160]}")
    lines.append("  segmento:")
    lines.extend(f"    {ln}" for ln in wrapped)
    return lines


def _prompt_label(prefix: str = "") -> str:
    """Uma unica escolha: ADD (novo) / MERGE (ligado) / DISCARD (lixo)."""
    prompt = (
        f"{prefix} [A]DD/MERGE = relação com o candidato · "
        "[D]ISCARD = descartar o SEGMENTO, s=pular, q=sair: "
    )
    while True:
        raw = input(prompt).strip().lower()
        if raw in ("q", "quit", "sair"):
            return "QUIT"
        if raw in ("s", "skip", "pular", ""):
            return "SKIP"
        if raw in ("a", "add"):
            return "ADD"
        if raw in ("m", "merge"):
            return "MERGE"
        if raw in ("d", "discard"):
            return "DISCARD"
        print("  escolha inválida: use A (ADD), M (MERGE) ou D (DISCARD).")


def _review(client: httpx.Client, scope: Optional[str], limit: int,
            reviewer: str, notes_enabled: bool) -> None:
    data = _get(client, "/triage/gold/candidates",
                {"limit": limit, **({"scope": scope} if scope else {})})
    candidates = data.get("samples") or []
    if not candidates:
        print("Nenhum candidato pendente. O gold está completo para esse filtro.")
        return

    reviewed = 0
    skipped = 0
    for i, c in enumerate(candidates, start=1):
        for line in _candidate_lines(i, len(candidates), c):
            print(line)
        label = _prompt_label()
        if label == "QUIT":
            print("Encerrando.")
            break
        if label == "SKIP":
            skipped += 1
            continue
        notes = ""
        if notes_enabled:
            notes = input("  notas (Enter para pular): ").strip()
        owner = c.get("owner_scope") or c.get("scope") or scope or ""
        payload = {
            "sample_id": int(c["sample_id"]),
            "reviewed_label": label,
            "reviewed_by": reviewer,
            "notes": notes,
            "scope": owner,
        }
        try:
            res = _post(client, "/triage/gold", payload)
        except Exception as e:
            print(f"  falha ao gravar: {e}")
            continue
        if res.get("stored"):
            reviewed += 1
            print(f"  ✓ {label} gravado no escopo '{owner}'.")
        else:
            reason = res.get("reason") or "?"
            print(f"  ignorado ({reason}).")

    print(f"\nRevisão: {reviewed} gravada(s), {skipped} pulada(s).")
    _print_stats(client)


def _group_key(c: dict) -> tuple:
    return (
        c.get("turn_id"),
        c.get("segment_index"),
        c.get("segment_hash"),
        c.get("role"),
    )


def _group_candidates(candidates: list[dict]) -> list[list[dict]]:
    """Agrupa linhas de par que compartilham o mesmo segmento/turno."""
    groups: list[list[dict]] = []
    index: dict[tuple, list[dict]] = {}
    for c in candidates:
        key = _group_key(c)
        group = index.get(key)
        if group is None:
            group = []
            index[key] = group
            groups.append(group)
        group.append(c)
    return groups


def _collapse_candidates(rows: list[dict]) -> list[dict]:
    """Colapsa variantes do MESMO candidato em uma única entrada de revisão.

    Um mesmo par (segmento, candidato) aparece várias vezes quando o turno
    rodou variants de probe (`segment_probe`, `contrastive_no_cue`,
    `contrastive_cue`). Não são memórias diferentes: é o mesmo candidato sob
    prompts diferentes, e o rótulo deve ser o mesmo em todas as variantes.
    """
    entries: list[dict] = []
    index: dict[tuple, dict] = {}
    for c in rows:
        key = (
            c.get("candidate_id"),
            (c.get("candidate_text_snapshot") or "").strip(),
        )
        entry = index.get(key)
        if entry is None:
            entry = {"rows": [], "variants": []}
            index[key] = entry
            entries.append(entry)
        entry["rows"].append(c)
        variant = c.get("teacher_variant") or "base"
        if variant not in entry["variants"]:
            entry["variants"].append(variant)
    return entries


def _write_group(client: httpx.Client, rows: list[dict],
                 labels: dict[int, str], reviewer: str, notes: str) -> int:
    written = 0
    for c in rows:
        sid = int(c["sample_id"])
        label = labels[sid]
        owner = c.get("owner_scope") or c.get("scope") or ""
        payload = {
            "sample_id": sid,
            "reviewed_label": label,
            "reviewed_by": reviewer,
            "notes": notes,
            "scope": owner,
        }
        try:
            res = _post(client, "/triage/gold", payload)
        except Exception as e:
            print(f"  falha ao gravar #{sid}: {e}")
            continue
        if res.get("stored"):
            written += 1
            print(f"  ✓ #{sid} {label} ({owner})")
        else:
            print(f"  ignorado #{sid} ({res.get('reason') or '?'})")
    return written


def _prompt_comparison(index: int, total: int) -> str:
    """Uma escolha por comparacao: ADD (novo) / MERGE (ligado) / DISCARD."""
    return _prompt_label(f"[{index}/{total}]")


def _queue_key(item: dict) -> tuple:
    return (item.get("turn_id"), item.get("segment_hash"))


def _load_queue(path: str) -> tuple[list[tuple], dict[tuple, dict]]:
    """Ordem e contexto da fila (build_gold_queue.py), por (turno, hash)."""
    order: list[tuple] = []
    items: dict[tuple, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = _queue_key(item)
            if key[0] is None or key[1] is None or key in items:
                continue
            items[key] = item
            order.append(key)
    return order, items


def _review_groups(client: httpx.Client, scope: Optional[str], groups_n: int,
                   reviewer: str, notes_enabled: bool,
                   orphans_only: bool = False, queue_path: str = "") -> None:
    """Revisão agrupada por segmento, uma escolha por comparação.

    Semântica do gold por par (gravada no servidor):
      * ADD     = fato novo em relação a este candidato;
      * MERGE   = o fato se liga a este candidato (duplica, atualiza,
                  unifica ou conflita — a unificação é decidida depois);
      * DISCARD = segmento lixo; vale para o grupo inteiro (confirmação).

    Variantes de probe do MESMO candidato (`segment_probe`,
    `contrastive_no_cue`, `contrastive_cue`) são colapsadas em uma única
    entrada; a escolha vale para todas as variantes.
    """
    queue_order: list[tuple] = []
    queue_items: dict[tuple, dict] = {}
    if queue_path:
        queue_order, queue_items = _load_queue(queue_path)
        if not queue_order:
            print(f"Fila vazia ou inválida: {queue_path}")
            return
    # No servidor, limit conta segmentos e cada um volta com todas as
    # linhas de par; a folga x2 cobre segmentos que o CLI separa por turno.
    fetch = 5000 if queue_path else min(5000, max(groups_n * 2, 40))
    params = {"limit": fetch, **({"scope": scope} if scope else {})}
    if orphans_only:
        params["orphans_only"] = "true"
    data = _get(client, "/triage/gold/candidates", params)
    candidates = data.get("samples") or []
    groups = _group_candidates(candidates)
    if queue_path:
        by_key = {_queue_key(g[0]): g for g in groups}
        ordered = [by_key[k] for k in queue_order if k in by_key]
        missing = len(queue_order) - len(ordered)
        print(f"Fila: {len(queue_order)} segmento(s), {len(ordered)} disponível(is) "
              f"({missing} já revisado(s) ou fora do filtro do servidor).")
        groups = ordered[:groups_n]
    else:
        groups = groups[:groups_n]
    if not groups:
        print("Nenhum candidato pendente. O gold está completo para esse filtro.")
        return

    print(
        "Modo agrupado: um segmento por vez, uma escolha por comparação.\n"
        "  ADD = fato novo · MERGE = ligado a este candidato "
        "(duplica/atualiza/unifica/conflita)\n"
        "  DISCARD = segmento lixo (vale para o grupo inteiro; pede confirmação)\n"
        "  variantes do mesmo candidato aparecem juntas (1 entrada)\n"
        "  s = pular grupo · q = sair\n"
    )
    total_written = 0
    total_skipped = 0
    for gi, rows in enumerate(groups, start=1):
        first = rows[0]
        entries = _collapse_candidates(rows)
        owner = first.get("owner_scope") or first.get("scope") or "-"
        emitted = sum(1 for c in rows if int(c.get("teacher_emitted") or 0))
        print(f"\n=== Grupo {gi}/{len(groups)} · {owner} · "
              f"{first.get('role') or '?'} · {first.get('origin') or '?'} · "
              f"{len(entries)} candidato(s) · {len(rows)} par(es) · "
              f"{emitted} emitido(s) ===")
        qitem = queue_items.get(_queue_key(first))
        if qitem:
            print(f"  fila: prioridade {qitem.get('priority')} ({qitem.get('reason')}) · "
                  f"ação atual: {qitem.get('current_action') or '-'} · "
                  f"concordância: {qitem.get('vote_agreement')} · "
                  f"votos: {qitem.get('n_votes')}")
        text = (first.get("segment_text") or "").strip()
        for line in textwrap.wrap(text, width=78) or [""]:
            print(f"  {line}")
        print("  candidatos:")
        for j, entry in enumerate(entries, start=1):
            c = entry["rows"][0]
            cos = c.get("cosine")
            cos_s = f"{float(cos):.3f}" if cos is not None else "-"
            cand = (c.get("candidate_text_snapshot") or "").strip()
            variants = ", ".join(entry["variants"])
            labels = sorted({(x.get("applied_label") or "-") for x in entry["rows"]})
            print(f"    [{j}] cos={cos_s} · professor={c.get('proposed_label') or '-'} "
                  f"· aplicado={'/'.join(labels)} · variantes: {variants}")
            print(f"        {cand[:150]}")

        def _finish(written_labels: dict[int, str]) -> None:
            notes = input("  notas (Enter para pular): ").strip() if notes_enabled else ""
            total_written_local = _write_group(client, rows, written_labels, reviewer, notes)
            nonlocal total_written
            total_written += total_written_local

        labels: dict[int, str] = {}
        discarded = False
        quit_group = False
        skipped_group = False
        for j, entry in enumerate(entries, start=1):
            while True:
                choice = _prompt_comparison(j, len(entries))
                if choice == "QUIT":
                    quit_group = True
                    break
                if choice == "SKIP":
                    skipped_group = True
                    break
                if choice == "DISCARD":
                    confirm = input(
                        "  descartar o SEGMENTO inteiro? [s/n]: ").strip().lower()
                    if confirm in ("s", "sim", "y", "yes"):
                        discarded = True
                        break
                    continue
                for c in entry["rows"]:
                    labels[int(c["sample_id"])] = choice
                break
            if quit_group or skipped_group or discarded:
                break

        if quit_group:
            print("Encerrando.")
            print(f"\nRevisão agrupada: {total_written} gravada(s), "
                  f"{total_skipped} grupo(s) pulado(s).")
            _print_stats(client)
            return
        if skipped_group:
            total_skipped += 1
            continue
        if discarded:
            _finish({int(c["sample_id"]): "DISCARD" for c in rows})
        else:
            _finish(labels)

    print(f"\nRevisão agrupada: {total_written} gravada(s), "
          f"{total_skipped} grupo(s) pulado(s).")
    _print_stats(client)


def _list(client: httpx.Client, scope: Optional[str], limit: int,
          orphans_only: bool = False) -> None:
    params = {"limit": limit, **({"scope": scope} if scope else {})}
    if orphans_only:
        params["orphans_only"] = "true"
    data = _get(client, "/triage/gold/candidates", params)
    candidates = data.get("samples") or []
    if not candidates:
        print("Nenhum candidato pendente.")
        return
    print(json.dumps(candidates, ensure_ascii=False, indent=2))
    print(f"\n{len(candidates)} candidato(s)" +
          (" (há mais no servidor)" if data.get("has_more") else ""))


def _write_one(client: httpx.Client, sample_id: int, owner_scope: str,
               label: str, reviewer: str, notes: str) -> None:
    payload = {
        "sample_id": int(sample_id),
        "reviewed_label": label.upper(),
        "reviewed_by": reviewer,
        "notes": notes,
        "scope": owner_scope,
    }
    res = _post(client, "/triage/gold", payload)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mem_default = os.getenv("MEMORY_API_URL", "http://127.9.12.22:3000")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--memory", default=mem_default,
                        help="base do memory API (default %s)" % mem_default)

    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("stats", parents=[common], help="progresso do dataset/gold")

    p_list = sub.add_parser("list", parents=[common],
                            help="lista candidatos em JSON (sem revisar)")
    p_list.add_argument("--limit", type=int, default=20)
    p_list.add_argument("--scope", default=None,
                        help="limita a um escopo (default: todos)")
    p_list.add_argument("--orphans", action="store_true",
                        help="só segmentos sem rótulo nenhum (nem teacher, nem gold)")

    p_rev = sub.add_parser("review", parents=[common],
                           help="revisão interativa do gold set")
    p_rev.add_argument("--limit", type=int, default=20,
                       help="nº de linhas de par no modo por amostra")
    p_rev.add_argument("--scope", default=None,
                       help="limita a um escopo (default: todos)")
    p_rev.add_argument("--reviewer", default=os.getenv("USER", ""),
                       help="nome de quem revisou")
    p_rev.add_argument("--no-notes", action="store_true",
                       help="não pergunta notas")
    p_rev.add_argument("--group", action="store_true",
                       help="revisão agrupada por segmento (recomendado)")
    p_rev.add_argument("--groups", type=int, default=10,
                       help="nº de segmentos no modo agrupado")
    p_rev.add_argument("--orphans", action="store_true",
                       help="só segmentos sem rótulo nenhum (nem teacher, nem gold)")
    p_rev.add_argument("--queue", default="",
                       help="arquivo JSONL da fila priorizada (build_gold_queue.py); "
                            "implica modo agrupado, na ordem da fila")

    p_write = sub.add_parser("write", parents=[common],
                             help="grava uma revisão única (não interativo)")
    p_write.add_argument("--sample-id", type=int, required=True)
    p_write.add_argument("--owner-scope", required=True,
                         help="escopo dono (campo owner_scope do candidato)")
    p_write.add_argument("--label", required=True,
                         choices=sorted(LABEL_NAMES))
    p_write.add_argument("--reviewer", default=os.getenv("USER", ""))
    p_write.add_argument("--notes", default="")

    args = ap.parse_args()
    if not args.cmd:
        ap.print_help()
        return 2

    with _client(args.memory) as client:
        if args.cmd == "stats":
            _print_stats(client)
        elif args.cmd == "list":
            _list(client, args.scope, args.limit,
                  orphans_only=getattr(args, "orphans", False))
        elif args.cmd == "review":
            _print_stats(client)
            if args.group or getattr(args, "queue", ""):
                _review_groups(client, args.scope, args.groups, args.reviewer,
                               notes_enabled=not args.no_notes,
                               orphans_only=getattr(args, "orphans", False),
                               queue_path=getattr(args, "queue", "") or "")
            else:
                _review(client, args.scope, args.limit, args.reviewer,
                        notes_enabled=not args.no_notes)
        elif args.cmd == "write":
            _write_one(client, args.sample_id, args.owner_scope,
                       args.label, args.reviewer, args.notes)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrompido.")
        raise SystemExit(130)
