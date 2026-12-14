#!/usr/bin/env python3
"""Curva de aprendizado da fatia v1 com o encoder real (cache).

Para cada fracao dos dados (subsample de SESSOES do treino, nunca do teste),
roda a CV group-by-session e mede acc/custo/ponteiro. Ajusta lei de
potencia custo-vs-n e extrapola o n de segmentos rotulados para atingir
o custo-alvo (baseline "sempre ADD" x 0,95). Exploratorio: a extrapolacao
depende da faixa medida.

Uso:
    .venv-triage/bin/python -u scripts/learning_curve_triage.py
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "Modules"))
sys.path.insert(0, str(_ROOT / "Modules" / "memory"))


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_memory_triage_v1", _HERE / "train_memory_triage_v1.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="Modules/memory/models/triage_episodes.jsonl")
    ap.add_argument("--cache-dir", default="Modules/memory/models/encoder_cache")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--fractions", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--seeds", default="13,29")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--bucket-window", type=int, default=64)
    ap.add_argument("--out", default="Modules/memory/models/triage_learning_curve.json")
    args = ap.parse_args(argv)

    T = _load_train_module()
    from memory_triage_cache import encode_episode_cached, read_manifest
    from memory_triage_seq import audit_counts, split_grouped

    t0 = time.time()
    fractions = [float(x) for x in args.fractions.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    episodes = T.load_episodes(args.data)
    usable = [e for e in episodes if e["segments"] and e["candidates"]]
    manifest = read_manifest(args.cache_dir)
    version = manifest.get("encoder_version") or ""
    dim = int(manifest.get("dim") or 0)
    if not version or not dim:
        raise SystemExit("Cache sem manifest: rode o precompute antes.")
    encoded = {id(e): encode_episode_cached(e, args.cache_dir, version,
                                            max_tokens=args.max_tokens,
                                            dim_fallback=dim)
               for e in usable}
    for e in usable:
        enc = encoded[id(e)]
        for si, src in enumerate(enc.get("label_sources") or []):
            if src not in ("hard", "gold") and enc["action_labels"][si] >= 0:
                enc["action_labels"][si] = -1
                enc["action_weights"][si] = 0.0
    print(f"Episodios uteis: {len(usable)} | encoder {version}", flush=True)
    print(json.dumps(audit_counts(episodes), ensure_ascii=False), flush=True)

    train_args = argparse.Namespace(
        encoder="cached", encoder_dim=dim, vocab=8192, d_model=128, blocks=2,
        heads=4, dropout=args.dropout, lr=args.lr, batch=16,
        epochs=args.epochs, ptr_weight=1.0, bucket_window=args.bucket_window,
        early_stop=True, patience=5,
    )

    runs: list[dict] = []
    for seed in seeds:
        folds = split_grouped(episodes, seed=seed, n_folds=args.folds)
        fold_of = {id(ep): f for ep, f in zip(episodes, folds)}
        for fi, frac in enumerate(fractions):
            for fold in range(args.folds):
                test_eps = [e for e in usable if fold_of[id(e)] == fold]
                train_all = [e for e in usable if fold_of[id(e)] != fold]
                by_session: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
                for e in train_all:
                    by_session[(e.get("db") or "", e.get("session_id") or "")].append(e)
                keys = sorted(by_session)
                rng = random.Random(seed * 10000 + fold * 100 + int(frac * 100))
                rng.shuffle(keys)
                keep_n = max(1, math.ceil(frac * len(keys)))
                keep = set(keys[:keep_n]) if frac < 1.0 else set(keys)
                train_eps = [e for k in keys if k in keep for e in by_session[k]]
                n_lab = sum(1 for e in train_eps for s in e["segments"] if s.get("action"))

                model = T._train_fold(
                    train_eps, [encoded[id(e)] for e in train_eps], train_args,
                    seed=seed * 1000 + fold * 101 + fi * 7)
                rep = T._eval_fold(
                    model, test_eps, [encoded[id(e)] for e in test_eps],
                    [encoded[id(e)] for e in train_eps], encoder="cached")
                run = {
                    "seed": seed, "fold": fold, "fraction": frac,
                    "n_train_episodes": len(train_eps),
                    "n_train_sessions": len(keep),
                    "n_train_labeled_segments": n_lab,
                    "acc": rep["acc_argmax"], "cost_thr": rep["cost_thr"],
                    "cost_baseline": rep["cost_baseline_always_add"],
                    "add_lost_thr": rep["add_lost_rate_thr"],
                    "ptr_hit1": rep["pointer"]["hit1"],
                    "ptr_recall5": rep["pointer"]["recall5"],
                    "cos_hit1": rep["pointer"]["cosine_hit1"],
                    "n_eval": rep["n_eval"],
                }
                runs.append(run)
                print(f"[seed {seed} frac {frac} fold {fold}] "
                      f"n={n_lab} acc={run['acc']} custo={run['cost_thr']} "
                      f"(base {run['cost_baseline']}) ptr1={run['ptr_hit1']} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)

    by_frac: dict[float, list[dict]] = collections.defaultdict(list)
    for r in runs:
        by_frac[r["fraction"]].append(r)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    curve = []
    for frac in fractions:
        rs = by_frac.get(frac, [])
        curve.append({
            "fraction": frac,
            "n_labeled_mean": _mean([float(r["n_train_labeled_segments"]) for r in rs]),
            "acc_mean": _mean([r["acc"] for r in rs]),
            "cost_mean": _mean([r["cost_thr"] for r in rs]),
            "cost_baseline_mean": _mean([r["cost_baseline"] for r in rs]),
            "add_lost_mean": _mean([r["add_lost_thr"] for r in rs]),
            "ptr_hit1_mean": _mean([r["ptr_hit1"] for r in rs]),
            "ptr_recall5_mean": _mean([r["ptr_recall5"] for r in rs]),
            "runs": len(rs),
        })

    extrapolation: dict = {"target": None}
    pts = [(c["n_labeled_mean"], c["cost_mean"]) for c in curve
           if c["n_labeled_mean"] > 0 and c["cost_mean"] > 0]
    if len(pts) >= 3:
        target = round(_mean([c["cost_baseline_mean"] for c in curve]) * 0.95, 4)
        xs = np.log([p[0] for p in pts]); ys = np.log([p[1] for p in pts])
        slope, intercept = np.polyfit(xs, ys, 1)
        if slope < -1e-9:
            n_needed = float(math.exp((math.log(target) - intercept) / slope))
        else:
            n_needed = float("inf")
        extrapolation = {
            "method": "log-log linear (lei de potencia)",
            "slope": round(float(slope), 4),
            "target_cost": target,
            "n_labeled_needed": (round(n_needed) if math.isfinite(n_needed) else None),
            "note": "exploratorio: depende da faixa medida e da config unica",
        }

    full = {
        "config": vars(args),
        "encoder_version": version,
        "runs": runs,
        "curve": curve,
        "extrapolation": extrapolation,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nCurva:")
    for c in curve:
        print(f"  frac={c['fraction']} n~{c['n_labeled_mean']:.0f} "
              f"acc={c['acc_mean']} custo={c['cost_mean']} "
              f"(base {c['cost_baseline_mean']}) ptrR5={c['ptr_recall5_mean']}")
    print(f"Extrapolacao: {json.dumps(extrapolation, ensure_ascii=False)}")
    print(f"Relatorio: {out} ({full['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
