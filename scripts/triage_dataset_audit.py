#!/usr/bin/env python3
"""Auditoria do dataset de triagem: serve para treinar ou precisa reprocessar?

Responde, com numeros medidos no banco e nao com opiniao, tres perguntas:

1. COBERTURA -- cada feature do spec tem valores suficientes para o modelo
   aprender alguma coisa? Feature 100% nula e feature morta: ou o pipeline
   nunca a preencheu, ou o dado nao existe.
2. INTEGRIDADE -- os rotulos sao consistentes? O mesmo segmento aparece com
   rotulos contraditorios? Ha vazamento entre treino e avaliacao?
3. VOLUME -- ha exemplos suficientes por classe, e o split por sessao e
   viavel (nenhuma sessao domina o dataset)?

Uso:
    python scripts/triage_dataset_audit.py
    python scripts/triage_dataset_audit.py --json
    python scripts/triage_dataset_audit.py --db /caminho/ava_memory.db

Sai com codigo 0 se o dataset serve, 1 se precisa de backfill/reprocessamento.
Nunca escreve no banco.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from typing import Any, Optional

# Features do spec da Fase 2 (secao 3) que precisam estar preenchidas para o
# modelo ter sinal. O valor e o minimo aceitavel de preenchimento (0..1).
REQUIRED_FEATURES: dict[str, float] = {
    "cosine": 0.90,
    "cross_encoder_score": 0.50,
    "used_in_answer": 0.05,
    "rank": 0.30,
    "candidate_text_snapshot": 0.90,
    "frame_label": 0.30,
    "fragment_index": 0.20,
    "slot_entity": 0.20,
    "slot_value": 0.10,
    "rendered_text": 0.20,
}

# Colunas que a Fase 2 escreve e que devem estar vazias ANTES dela rodar.
SHADOW_COLUMNS = ("shadow_pred",)

# Colunas em que 0 e um valor medido, nao ausencia.
_ZERO_IS_VALID = frozenset({
    "used_in_answer", "has_deictic", "weight", "fragment_index",
})

MIN_ROWS = 500
MIN_LABELED = 300
MIN_GOLD = 100
MAX_SESSION_SHARE = 0.40   # nenhuma sessao pode dominar o split por grupo
MAX_CONFLICT_RATE = 0.15   # fracao de segmentos com rotulos contraditorios


def _find_dbs(explicit: Optional[str]) -> list[str]:
    if explicit:
        return [explicit]
    # Ordem: env -> instalacao em uso -> container -> repo. O banco do repo e
    # um artefato velho e root-owned; auditar ele em vez do banco vivo dava
    # "0% de cobertura" e abortava o treino por um problema que nao existe.
    roots = [
        os.environ.get("AVA_MEMORY_DB_DIR", ""),
        os.path.join(os.environ.get("AVA_INSTALL_DIR",
                                    os.path.expanduser("~/.local/opt/alpha-ai")),
                     "Modules", "memory", "db"),
        "/app/Modules/memory/db",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "Modules", "memory", "db"),
    ]
    found: list[str] = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        found.extend(glob.glob(os.path.join(root, "**", "ava_memory.db"),
                               recursive=True))
    # dedup preservando ordem
    seen: set[str] = set()
    out = []
    for p in found:
        real = os.path.realpath(p)
        if real in seen:
            continue
        seen.add(real)
        out.append(p)
    return sorted(out)


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "select 1 from sqlite_master where type='table' and name=?", (name,)
    ).fetchone()
    return row is not None


def _load(db_path: str) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        if not _has_table(conn, "memory_triage_sample"):
            return []
        scope = os.path.basename(os.path.dirname(db_path)) or "general"
        rows = []
        for r in conn.execute("select * from memory_triage_sample"):
            d = dict(r)
            # Caminho REAL: e a mesma chave que _load_gold usa, e o basename
            # sozinho nao identifica (ava_memory.db do escopo geral e da raiz
            # tem o mesmo nome em pastas diferentes).
            d["_db"] = os.path.realpath(db_path)
            d["_scope_db"] = scope
            rows.append(d)
        return rows
    finally:
        conn.close()


def _load_gold(db_path: str) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        if not _has_table(conn, "memory_triage_gold"):
            return []
        # "_db" acompanha cada gold para casar com a linha do MESMO banco: o
        # sample_id e local ao escopo e colide entre escopos.
        real = os.path.realpath(db_path)
        return [{**dict(r), "_db": real}
                for r in conn.execute("select * from memory_triage_gold")]
    finally:
        conn.close()


def _filled(rows: list[dict], col: str) -> float:
    if not rows:
        return 0.0
    n = 0
    for r in rows:
        v = r.get(col)
        if v is None or v == "":
            continue
        if isinstance(v, (int, float)) and v == 0:
            # 0 e valor legitimo nestas colunas; nas demais numericas 0
            # costuma ser ausencia disfarcada (rank e 1-based, scores sao
            # sigmoid em (0,1), entao 0 exato significa "nao medido").
            if col not in _ZERO_IS_VALID:
                continue
        n += 1
    return n / len(rows)


def audit(db_paths: list[str]) -> dict[str, Any]:
    rows: list[dict] = []
    gold: list[dict] = []
    per_db: dict[str, int] = {}
    for p in db_paths:
        got = _load(p)
        per_db[p] = len(got)
        rows.extend(got)
        gold.extend(_load_gold(p))

    report: dict[str, Any] = {
        "databases": per_db,
        "rows_total": len(rows),
        "problems": [],
        "warnings": [],
        "verdict": "unknown",
    }

    if not rows:
        report["verdict"] = "empty"
        report["problems"].append(
            "Nenhuma linha em memory_triage_sample: nada para auditar."
        )
        return report

    # ── 1. Cobertura de features ─────────────────────────────────────────────
    coverage = {col: round(_filled(rows, col), 4) for col in REQUIRED_FEATURES}
    report["feature_coverage"] = coverage
    dead = []
    for col, minimum in REQUIRED_FEATURES.items():
        got = coverage[col]
        if got < minimum:
            dead.append({"feature": col, "filled": got, "required": minimum})
    report["dead_features"] = dead
    for item in dead:
        report["problems"].append(
            f"feature '{item['feature']}' preenchida em "
            f"{item['filled']:.1%} das linhas (minimo {item['required']:.0%})"
        )

    # ── 2. Rotulos ───────────────────────────────────────────────────────────
    applied = Counter((r.get("applied_label") or "unlabeled") for r in rows)
    report["applied_labels"] = dict(applied.most_common())
    labeled = [r for r in rows
               if (r.get("applied_label") or "") not in ("", "unlabeled")]
    report["rows_labeled"] = len(labeled)
    report["rows_unlabeled"] = len(rows) - len(labeled)

    if len(labeled) < MIN_LABELED:
        report["problems"].append(
            f"apenas {len(labeled)} linhas rotuladas (minimo {MIN_LABELED})"
        )

    # Consistencia: mesmo segmento com rotulos contraditorios.
    seg_labels: dict[str, set[str]] = defaultdict(set)
    for r in labeled:
        seg_labels[r.get("segment_hash") or ""].add(
            (r.get("applied_label") or "").upper()
        )
    conflicts = {h: sorted(v) for h, v in seg_labels.items() if len(v) > 1}
    report["segments_distinct"] = len({r.get("segment_hash") for r in rows})
    report["segments_labeled"] = len(seg_labels)
    report["segments_conflicting"] = len(conflicts)
    conflict_rate = (len(conflicts) / len(seg_labels)) if seg_labels else 0.0
    report["conflict_rate"] = round(conflict_rate, 4)
    if conflict_rate > MAX_CONFLICT_RATE:
        report["warnings"].append(
            f"{len(conflicts)} segmentos ({conflict_rate:.1%}) tem rotulos "
            f"contraditorios -- o mesmo texto foi ADD num turno e DISCARD em "
            f"outro. Nao e necessariamente erro: o contexto do candidato muda. "
            f"Mas o split precisa ser por segmento, nao por linha."
        )

    # ── 3. Volume por classe (cabeca B) ──────────────────────────────────────
    pair_classes = ("ADD", "NOOP", "UPDATE", "CONFLICT", "MERGE", "DISCARD")
    per_class = {c: applied.get(c, 0) for c in pair_classes}
    report["pair_class_counts"] = per_class
    rare = [c for c, n in per_class.items() if 0 < n < 20]
    absent = [c for c, n in per_class.items() if n == 0]
    if absent:
        report["warnings"].append(
            f"classes sem nenhum exemplo: {', '.join(absent)} -- a cabeca B "
            f"nao pode prever o que nunca viu; essas classes devem cair em "
            f"abstencao por regra, nao por aprendizado."
        )
    if rare:
        report["warnings"].append(
            f"classes com menos de 20 exemplos: {', '.join(rare)} -- "
            f"metricas por classe terao variancia alta."
        )

    # ── 4. Vazamento e duplicacao ────────────────────────────────────────────
    by_origin = Counter(r.get("origin") or "live" for r in rows)
    report["origins"] = dict(by_origin.most_common())

    pair_keys: dict[tuple, set[str]] = defaultdict(set)
    for r in rows:
        pair_keys[(r.get("segment_hash"), r.get("candidate_id"))].add(
            r.get("origin") or "live"
        )
    dup_live_replay = sum(
        1 for v in pair_keys.values() if "live" in v and "replay" in v
    )
    report["pairs_total"] = len(pair_keys)
    report["pairs_live_and_replay"] = dup_live_replay
    if dup_live_replay:
        report["warnings"].append(
            f"{dup_live_replay} pares (segmento, candidato) existem como 'live' "
            f"e 'replay' -- deduplicar antes do treino, senao o mesmo exemplo "
            f"entra duas vezes e o split vaza."
        )

    # ── 5. Viabilidade do split por sessao ───────────────────────────────────
    per_session = Counter(r.get("session_id") or "" for r in rows)
    report["sessions"] = len(per_session)
    report["turns"] = len({r.get("turn_id") for r in rows})
    if per_session:
        top_sid, top_n = per_session.most_common(1)[0]
        share = top_n / len(rows)
        report["largest_session_share"] = round(share, 4)
        if share > MAX_SESSION_SHARE:
            report["warnings"].append(
                f"a maior sessao concentra {share:.1%} das linhas "
                f"({top_n}/{len(rows)}). Um split group-by-session coloca "
                f"quase tudo de um lado: o conjunto de avaliacao fica "
                f"irrelevante. Colete mais sessoes antes de confiar no numero."
            )
        small = sum(1 for n in per_session.values() if n < 20)
        if small:
            report["warnings"].append(
                f"{small} de {len(per_session)} sessoes tem menos de 20 linhas."
            )

    # ── 6. Gold ──────────────────────────────────────────────────────────────
    # A resolucao do gold e por (banco, sample_id), nao por sample_id solto:
    # cada escopo tem a propria sequencia de AUTOINCREMENT e 61 ids colidem
    # entre borealis_ii e lumazini_tech. `_load` marca a origem de cada linha
    # em "_db"; `_load_gold` faz o mesmo nos golds.
    sample_keys = {(r.get("_db"), r.get("sample_id")) for r in rows}
    resolvable = [g for g in gold
                  if (g.get("_db"), g.get("sample_id")) in sample_keys]
    report["gold_total"] = len(gold)
    report["gold_resolvable"] = len(resolvable)
    report["gold_labels"] = dict(
        Counter(g.get("reviewed_label") for g in resolvable).most_common()
    )
    if len(resolvable) < MIN_GOLD:
        report["problems"].append(
            f"gold set com {len(resolvable)} exemplos resolviveis "
            f"(minimo {MIN_GOLD}) -- calibracao Platt e ajuste de temperatura "
            f"nao tem base estatistica."
        )

    # ── 7. Colunas de shadow (devem estar vazias antes da Fase 2) ────────────
    # shadow_pred e NOT NULL DEFAULT '': "sem shadow" e string vazia.
    shadow_filled = {c: round(_filled(rows, c), 4) for c in SHADOW_COLUMNS}
    report["shadow_columns"] = shadow_filled
    if shadow_filled.get("shadow_pred", 0) > 0:
        report["warnings"].append(
            f"shadow_pred preenchido em {shadow_filled['shadow_pred']:.1%} das "
            f"linhas -- a Fase 2 ja rodou neste banco. Comparar com "
            f"/triage/shadow antes de treinar de novo."
        )

    # ── Veredito ─────────────────────────────────────────────────────────────
    if report["problems"]:
        report["verdict"] = "needs_backfill"
    elif report["warnings"]:
        report["verdict"] = "usable_with_caveats"
    else:
        report["verdict"] = "usable"

    return report


def _print_human(rep: dict[str, Any]) -> None:
    print("=" * 72)
    print("AUDITORIA DO DATASET DE TRIAGEM")
    print("=" * 72)
    print(f"bancos: {len(rep['databases'])}  linhas: {rep['rows_total']}  "
          f"rotuladas: {rep.get('rows_labeled', 0)}  "
          f"gold: {rep.get('gold_resolvable', 0)}")
    print()

    cov = rep.get("feature_coverage") or {}
    if cov:
        print("Cobertura de features (preenchimento):")
        for col, val in cov.items():
            need = REQUIRED_FEATURES.get(col, 0)
            mark = "OK " if val >= need else "!! "
            print(f"  {mark}{col:26s} {val:6.1%}   (min {need:.0%})")
        print()

    if rep.get("applied_labels"):
        print("Rotulos aplicados:")
        for k, v in rep["applied_labels"].items():
            print(f"  {k:12s} {v:6d}")
        print()

    if rep.get("origins"):
        print("Origem das linhas:")
        for k, v in rep["origins"].items():
            print(f"  {k:16s} {v:6d}")
        print()

    print(f"segmentos distintos: {rep.get('segments_distinct')}  "
          f"com rotulo: {rep.get('segments_labeled')}  "
          f"conflitantes: {rep.get('segments_conflicting')}")
    print(f"sessoes: {rep.get('sessions')}  turnos: {rep.get('turns')}  "
          f"maior sessao: {rep.get('largest_session_share', 0):.1%}")
    print()

    if rep.get("problems"):
        print("PROBLEMAS (exigem backfill/reprocessamento):")
        for p in rep["problems"]:
            print(f"  - {p}")
        print()
    if rep.get("warnings"):
        print("AVISOS (usavel, mas com ressalvas):")
        for w in rep["warnings"]:
            print(f"  - {w}")
        print()

    verdict = rep.get("verdict")
    msg = {
        "usable": "O banco SERVE para treinar a Fase 2 como esta.",
        "usable_with_caveats": "O banco SERVE, com as ressalvas acima.",
        "needs_backfill": "O banco NAO serve como esta: precisa de backfill.",
        "empty": "Nao ha dados de triagem para auditar.",
        "unknown": "Veredito indeterminado.",
    }.get(verdict, verdict)
    print(f"VEREDITO: {msg}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="caminho de um ava_memory.db especifico")
    ap.add_argument("--json", action="store_true", help="saida JSON")
    args = ap.parse_args(argv)

    dbs = _find_dbs(args.db)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2

    rep = audit(dbs)
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    else:
        _print_human(rep)

    return 0 if rep.get("verdict") in ("usable", "usable_with_caveats") else 1


if __name__ == "__main__":
    raise SystemExit(main())
