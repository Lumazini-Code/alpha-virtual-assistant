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
    python scripts/triage_gold_review.py review --limit 20 --reviewer "$USER"
    python scripts/triage_gold_review.py write --sample-id 123 \\
        --owner-scope general --label ADD --reviewer "$USER"

Rótulos (modo agrupado):
    KEEP     o segmento merece ser guardado
    DISCARD  o segmento não merece ser guardado (chit-chat/ruído)
    alvos    podem ser vários, cada um com seu rótulo:
             1 2 3       → pergunta UPDATE/NOOP/MERGE/CONFLICT de cada um
             1:n,2:m     → NOOP no 1, MERGE no 2
             a:m         → todos os candidatos com MERGE
             n/vazio     → nenhum alvo (ADD em todos)
    candidatos NÃO escolhidos recebem ADD (fato novo em relação a eles)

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
TARGET_ACTIONS = {
    "u": "UPDATE",
    "n": "NOOP",
    "m": "MERGE",
    "c": "CONFLICT",
}


def _headers() -> dict:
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


def _prompt_label() -> str:
    prompt = (
        "Rótulo [A]DD/[U]PDATE/[N]OOP/[D]ISCARD/[K]EEP/[M]ERGE/[C]ONFLICT, "
        "s=skip, q=sair: "
    )
    while True:
        raw = input(prompt).strip().lower()
        if raw in ("q", "quit", "sair"):
            return "QUIT"
        if raw in ("s", "skip", "pular", ""):
            return "SKIP"
        if raw in LABELS:
            return LABELS[raw]
        if raw.upper() in LABEL_NAMES:
            return raw.upper()
        print("  rótulo inválido.")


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


_TARGET_ACTIONS = {
    "u": "UPDATE", "update": "UPDATE",
    "n": "NOOP", "noop": "NOOP",
    "m": "MERGE", "merge": "MERGE",
    "c": "CONFLICT", "conflict": "CONFLICT",
}


def _parse_target_action(raw: str) -> Optional[str]:
    return _TARGET_ACTIONS.get((raw or "").strip().lower())


def _prompt_target_action(index: Optional[int] = None) -> str:
    where = f" no alvo [{index}]" if index is not None else ""
    while True:
        raw = input(
            f"  Ação{where} [U]PDATE/[N]OOP/[M]ERGE/[C]ONFLICT (Enter=UPDATE): "
        ).strip().lower()
        if raw == "":
            return "UPDATE"
        action = _parse_target_action(raw)
        if action:
            return action
        print("  ação inválida.")


def _prompt_targets(n: int):
    """Escolhe VÁRIOS candidatos alvo, cada um com seu rótulo.

    Aceita `1 2 3` (pergunta a ação de cada um), `1:n,2:m,3:c` (rótulos
    inline), `a:m` (todos os candidatos com MERGE) ou `n`/vazio (nenhum alvo
    → ADD em todos). Candidatos não escolhidos recebem ADD.
    """
    while True:
        raw = input(
            "  Alvos (ex: 1 2 3 | 1:n,2:m | a:m | n=nenhum | q=sair): "
        ).strip().lower()
        if raw in ("q", "quit", "sair"):
            return -1
        if raw in ("", "n", "none", "nenhum", "0"):
            return []

        selections: dict[int, Optional[str]] = {}
        bad = False
        for tok in [t for t in re.split(r"[\s,]+", raw) if t]:
            idx_part, sep, label_part = tok.partition(":")
            if idx_part in ("a", "all", "todos", "*"):
                indexes = list(range(1, n + 1))
            elif idx_part.isdigit() and 1 <= int(idx_part) <= n:
                indexes = [int(idx_part)]
            else:
                print(f"  índice inválido: {tok}")
                bad = True
                break
            label: Optional[str] = None
            if sep and label_part:
                label = _parse_target_action(label_part)
                if label is None:
                    print(f"  rótulo inválido: {label_part}")
                    bad = True
                    break
            for i in indexes:
                selections[i] = label
        if bad:
            continue

        for i in sorted(selections):
            if selections[i] is None:
                selections[i] = _prompt_target_action(i)
        return sorted(selections.items())


def _review_groups(client: httpx.Client, scope: Optional[str], groups_n: int,
                   reviewer: str, notes_enabled: bool,
                   orphans_only: bool = False) -> None:
    """Revisão agrupada por segmento.

    Semântica do gold por par:
      * KEEP  = o segmento merece ser guardado;
      * DISCARD = o segmento não merece ser guardado (chit-chat/ruído);
      * candidato alvo recebe UPDATE/NOOP/MERGE/CONFLICT;
      * os demais candidatos recebem ADD (o segmento é fato novo em relação
        àquele candidato — NÃO é DISCARD).

    Variantes de probe do MESMO candidato (`segment_probe`,
    `contrastive_no_cue`, `contrastive_cue`) são colapsadas em uma única
    entrada; o rótulo escolhido vale para todas as variantes.
    """
    fetch = min(5000, max(groups_n * 10, 40))
    params = {"limit": fetch, **({"scope": scope} if scope else {})}
    if orphans_only:
        params["orphans_only"] = "true"
    data = _get(client, "/triage/gold/candidates", params)
    candidates = data.get("samples") or []
    groups = _group_candidates(candidates)[:groups_n]
    if not groups:
        print("Nenhum candidato pendente. O gold está completo para esse filtro.")
        return

    print(
        "Modo agrupado: um segmento por vez.\n"
        "  KEEP = guardar o segmento · DISCARD = descartar o segmento\n"
        "  alvos = 1 2 3 | 1:n,2:m | a:m (todos) · não escolhidos = ADD\n"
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

        while True:
            raw = input("  Segmento [K]eep/[D]iscard, s=skip, q=sair: ").strip().lower()
            if raw in ("q", "quit", "sair"):
                print("Encerrando.")
                print(f"\nRevisão agrupada: {total_written} gravada(s), "
                      f"{total_skipped} grupo(s) pulado(s).")
                _print_stats(client)
                return
            if raw in ("s", "skip", "pular", ""):
                total_skipped += 1
                break
            if raw in ("d", "discard"):
                notes = input("  notas (Enter para pular): ").strip() if notes_enabled else ""
                labels = {int(c["sample_id"]): "DISCARD" for c in rows}
                total_written += _write_group(client, rows, labels, reviewer, notes)
                break
            if raw not in ("k", "keep"):
                print("  escolha inválida.")
                continue

            targets = _prompt_targets(len(entries))
            if targets == -1:
                print("Encerrando.")
                print(f"\nRevisão agrupada: {total_written} gravada(s), "
                      f"{total_skipped} grupo(s) pulado(s).")
                _print_stats(client)
                return
            notes = input("  notas (Enter para pular): ").strip() if notes_enabled else ""
            target_map = dict(targets)          # índice do candidato → ação
            labels: dict[int, str] = {}
            for j, entry in enumerate(entries, start=1):
                label = target_map.get(j, "ADD")
                for c in entry["rows"]:
                    labels[int(c["sample_id"])] = label
            total_written += _write_group(client, rows, labels, reviewer, notes)
            break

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
            if args.group:
                _review_groups(client, args.scope, args.groups, args.reviewer,
                               notes_enabled=not args.no_notes,
                               orphans_only=getattr(args, "orphans", False))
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
