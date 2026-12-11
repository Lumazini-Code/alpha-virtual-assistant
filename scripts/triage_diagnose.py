#!/usr/bin/env python3
"""Diagnostico do dataset de triagem: onde esta (e onde nao esta) o sinal.

Responde, com numeros, as perguntas que decidem a Fase 3:

  1. O rotulo e do segmento ou do par? (pureza dos segmentos)
  2. Alguma feature separa ADD de "ja existe"? (AUC por feature)
  3. O estagio 1 (ADD vs DISCARD) tem sinal fora da amostra?
  4. O estagio 2 (ADD vs UPDATE/NOOP/MERGE) tem sinal?

Tudo em CV group-by-session: o mesmo segmento aparece em varios turnos da mesma
sessao, entao split por linha decora o texto e a metrica vira ficcao.

Uso:
    docker exec -e PYTHONPATH=/app ava python /app/scripts/triage_diagnose.py
    python scripts/triage_diagnose.py --db /caminho/ava_memory.db --folds 5

Nao treina artefato, nao escreve no banco. Somente leitura.
"""
from __future__ import annotations

import argparse
import collections
import glob
import os
import sys
from typing import Any, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))  # raiz do repo, para Modules.*
sys.path.insert(0, _HERE)                   # irmaos em scripts/, para train_*

from Modules.memory import memory_triage_features as F  # noqa: E402
import train_memory_triage as T  # noqa: E402


def _auc(x, y) -> float:
    """AUC de ranking, com empates tratados por rank medio."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if len(set(y.tolist())) < 2:
        return float("nan")
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    ties: dict[float, list[int]] = collections.defaultdict(list)
    for i, v in enumerate(x):
        ties[v].append(i)
    for idxs in ties.values():
        if len(idxs) > 1:
            m = float(np.mean([ranks[i] for i in idxs]))
            for i in idxs:
                ranks[i] = m
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _segment_key(row: dict) -> tuple:
    """Chave do segmento: banco + turno + hash do texto.

    O mesmo texto pode reaparecer em outro turno enfrentando outro conjunto de
    candidatos; agrupar so por hash misturaria os dois mundos.
    """
    return (row.get("_gold_key", (None, 0))[0], row.get("turn_id"),
            row.get("segment_hash"))


def _load(db: Optional[str]) -> tuple[list[dict], dict]:
    dbs = T._find_dbs(db)
    if not dbs:
        raise SystemExit("Nenhum ava_memory.db encontrado.")
    rows, gold = T.load_rows(dbs)
    T._fill_n_candidates(rows)
    return rows, gold


def _labeled(rows: list[dict]) -> list[dict]:
    return [r for r in rows
            if (r.get("applied_label") or "").strip().upper() in F.PAIR_CLASSES]


def report_purity(lab: list[dict]) -> list[dict]:
    """1. O rotulo e do segmento ou do par?"""
    segs: dict[tuple, list[str]] = collections.defaultdict(list)
    for r in lab:
        segs[_segment_key(r)].append((r["applied_label"] or "").upper())
    pure = sum(1 for v in segs.values() if len(set(v)) == 1)
    n = len(segs)
    print("\n== 1. Unidade do rotulo ==")
    print(f"  pares rotulados: {len(lab)}")
    print(f"  segmentos:       {n}")
    print(f"  pares/segmento:  {len(lab) / n:.2f}" if n else "  sem segmentos")
    if n:
        print(f"  segmentos puros: {pure}/{n} ({100 * pure / n:.1f}%)")
    by_seg = collections.Counter()
    for v in segs.values():
        by_seg[collections.Counter(v).most_common(1)[0][0]] += 1
    by_pair = collections.Counter((r["applied_label"] or "").upper() for r in lab)
    print("  distribuicao por segmento:", dict(by_seg.most_common()))
    print("  distribuicao por par:     ", dict(by_pair.most_common()))
    return [{"key": k, "labels": v} for k, v in segs.items()]


def report_features(lab: list[dict]) -> None:
    """2. Alguma feature separa ADD de 'ja existe'?"""
    print("\n== 2. AUC por feature (nivel do par) ==")
    labels = [(r["applied_label"] or "").upper() for r in lab]
    X = np.vstack([F.scalar_block(r) for r in lab])
    print(f"  {'feature':22s} {'AUC(ADD)':>9s} {'AUC(DISCARD)':>13s}")
    for j, name in enumerate(F.SCALAR_NAMES):
        col = X[:, j]
        if len(set(col.tolist())) < 2:
            print(f"  {name:22s} {'CONSTANTE':>9s}")
            continue
        a_add = _auc(col, [1 if l == "ADD" else 0 for l in labels])
        a_dis = _auc(col, [1 if l == "DISCARD" else 0 for l in labels])
        print(f"  {name:22s} {a_add:9.3f} {a_dis:13.3f}")

    print("\n  cosine media por classe:")
    for cls in ("ADD", "UPDATE", "NOOP", "MERGE", "DISCARD"):
        vals = [float(r.get("cosine") or 0) for r, l in zip(lab, labels)
                if l == cls]
        if vals:
            print(f"    {cls:8s} {np.mean(vals):.3f}  (n={len(vals)})")


def _segment_matrix(seg_infos: list[dict], lab: list[dict]) -> list[dict]:
    """Uma linha por segmento: features agregadas (max + mean) dos seus pares."""
    by_key: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in lab:
        by_key[_segment_key(r)].append(r)
    out = []
    for info in seg_infos:
        members = by_key.get(info["key"]) or []
        if not members:
            continue
        maj = collections.Counter(info["labels"]).most_common(1)[0][0]
        X = np.vstack([F.scalar_block(m) for m in members])
        out.append({
            "maj": maj,
            "feat": np.concatenate([X.max(axis=0), X.mean(axis=0)]),
            "sid": members[0].get("session_id"),
        })
    return out


def _cv_stage(seg_rows: list[dict], keep: set[str], pos: str, name: str,
              folds: int) -> None:
    """CV group-by-session de um estagio binario."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    sub = [s for s in seg_rows if s["maj"] in keep]
    if not sub:
        print(f"\n== {name}: sem dados ==")
        return
    dist = collections.Counter(s["maj"] for s in sub)
    print(f"\n== {name} == n={len(sub)} {dict(dist.most_common())}")
    sids = sorted({s["sid"] for s in seg_rows if s["sid"] is not None})
    aucs, f1s, accs = [], [], []
    for fold in range(folds):
        rng = np.random.RandomState(13 + fold * 17)
        shuffled = list(sids)
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * 0.75)
        tr_s = set(shuffled[:cut])
        a = [s for s in sub if s["sid"] in tr_s]
        b = [s for s in sub if s["sid"] not in tr_s]
        if not a or not b:
            continue
        ya = np.array([1 if s["maj"] == pos else 0 for s in a])
        yb = np.array([1 if s["maj"] == pos else 0 for s in b])
        if len(set(ya.tolist())) < 2 or len(set(yb.tolist())) < 2:
            continue
        Xa = np.vstack([s["feat"] for s in a])
        Xb = np.vstack([s["feat"] for s in b])
        sc = StandardScaler().fit(Xa)
        m = LogisticRegression(C=0.05, max_iter=2000,
                               class_weight="balanced").fit(sc.transform(Xa), ya)
        p = m.predict_proba(sc.transform(Xb))[:, 1]
        pred = (p >= 0.5).astype(int)
        aucs.append(_auc(p, yb))
        tp = int(((pred == 1) & (yb == 1)).sum())
        fp = int(((pred == 1) & (yb == 0)).sum())
        fn = int(((pred == 0) & (yb == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        accs.append(float((pred == yb).mean()))
    if not aucs:
        print("  nenhum fold valido (classe unica em treino ou teste)")
        return
    print(f"  AUC {np.mean(aucs):.3f} +- {np.std(aucs):.3f}   "
          f"F1 {np.mean(f1s):.3f}   acc {np.mean(accs):.3f}   "
          f"(folds={len(aucs)})")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="um ava_memory.db especifico")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args(argv)

    rows, gold = _load(args.db)
    lab = _labeled(rows)
    print(f"bancos carregados: {len(T._find_dbs(args.db))}")
    print(f"linhas: {len(rows)}   gold: {len(gold)}   pares rotulados: {len(lab)}")
    if not lab:
        print("Nada rotulado; rode o backfill antes.", file=sys.stderr)
        return 1

    seg_infos = report_purity(lab)
    report_features(lab)

    seg_rows = _segment_matrix(seg_infos, lab)
    _cv_stage(seg_rows, {"ADD", "DISCARD"}, "ADD",
              "3. ESTAGIO 1: ADD vs DISCARD", args.folds)
    _cv_stage(seg_rows, {"ADD", "UPDATE", "NOOP", "MERGE"}, "ADD",
              "4. ESTAGIO 2: ADD vs UPDATE/NOOP/MERGE", args.folds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
