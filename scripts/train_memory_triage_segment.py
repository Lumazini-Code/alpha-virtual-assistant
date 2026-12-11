#!/usr/bin/env python3
"""Treino da cabeca de SEGMENTO da triagem de memoria (Fase 2, v3).

Por que existe: medido em 2026-12-11 sobre os 4 bancos de producao (7786
linhas, 3212 pares rotulados, 543 segmentos), 72,8% dos segmentos tem o MESMO
rotulo em todos os candidatos. Treinar por par ensina o modelo a ignorar o
candidato -- a informacao que a tarefa pede -- e infla o desbalanceamento.
A unidade de decisao passa a ser o SEGMENTO.

Dois estagios, porque as features sustentam so um deles:

  estagio 1 -- "este segmento vira memoria?" (ADD vs DISCARD)
      AUC 0,848 +- 0,088 no nivel do segmento (par: 0,714). Com os rotulos
      fracos do gate (gate_label, peso 0,6) sobe para 0,904 +- 0,046.
      E o unico estagio com sinal -> e o que este script treina e exporta.

  estagio 2 -- "e novo ou atualiza o que?" (ADD vs UPDATE/NOOP/MERGE)
      AUC 0,564 +- 0,074 no nivel do segmento. Acima do acaso, longe de
      autoridade. A camada deterministica que o documento propunha (top-1 por
      cosine) NAO funciona: medido, max(cosine) por segmento tem AUC 0,475
      para ADD vs nao-ADD, e as medias por classe sao ADD 0,833 / UPDATE 0,859
      / MERGE 0,885 -- o "ja existe" tem cosine MAIOR, entao o limiar
      inverteria a decisao. Nao treinar e nao fingir: o artefato declara
      stage2.trained=false e o caminho e abstencao (LLM).

Custo assimetrico: perder um ADD (memoria do usuario perdida) vale
COST_FALSE_NEGATIVE vezes gravar uma duplicata. O limiar de decisao sai disso,
nao do macro-F1 -- macro-F1 trata os dois erros como iguais, e nao sao.

Uso:
    python scripts/train_memory_triage_segment.py --dry-run
    python scripts/train_memory_triage_segment.py --out Modules/memory/models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from Modules.memory import memory_triage_features as F  # noqa: E402
import train_memory_triage as T  # noqa: E402

MODEL_VERSION = "triage_seg_v1"
MIN_SEGMENTS = 120
MIN_PER_CLASS = 15

# Custo relativo dos dois erros do estagio 1. Perder um ADD significa que a
# memoria do usuario nunca e gravada -- nao ha como recuperar depois. Gravar
# uma duplicata custa uma linha redundante que o dedup ainda pode pegar.
COST_FALSE_NEGATIVE = 5.0   # ADD real classificado como DISCARD
COST_FALSE_POSITIVE = 1.0   # DISCARD real classificado como ADD

# Peso dos rotulos fracos do gate cross-encoder. O gate e barato e roda em
# segmentos que o teacher suprimiu; ele nao e ground truth, entao entra com
# peso menor em vez de virar rotulo duro.
GATE_WEAK_WEIGHT = 0.6


def _segment_key(row: dict) -> tuple:
    """Chave do segmento: banco + turno + hash do texto.

    Igual a do diagnostico e a do _fill_n_candidates. Agrupar so por
    segment_hash misturaria o mesmo texto reaparecendo em outro turno, onde ele
    enfrentou outro conjunto de candidatos.
    """
    return (row.get("_gold_key", (None, 0))[0], row.get("turn_id"),
            row.get("segment_hash"))


def build_segments(rows: list[dict], *, use_gate_labels: bool = True
                   ) -> list[dict]:
    """Agrupa as linhas em segmentos e resolve o rotulo de cada um.

    Precedencia do rotulo:
      1. rotulo de par (gold ou applied_label) -> peso 1.0
      2. gate_label do gate cross-encoder       -> peso GATE_WEAK_WEIGHT
      3. nada                                   -> segmento fora do treino

    O gate_label e o unico sinal que existe nos segmentos que o teacher
    suprimiu (medido: 590 de 601 segmentos sem rotulo tem gate_label). Usa-lo
    como rotulo fraco e o que leva o estagio 1 de AUC 0,848 para 0,904.
    """
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_key[_segment_key(r)].append(r)

    out: list[dict] = []
    for key, members in by_key.items():
        labels = [(m.get("_label") or "").strip().upper() for m in members]
        hard = [l for l in labels if l in F.PAIR_CLASSES]
        if hard:
            label = Counter(hard).most_common(1)[0][0]
            weight = 1.0
            source = "label"
        elif use_gate_labels:
            gate = [(m.get("gate_label") or "").strip().upper()
                    for m in members]
            gate = [g for g in gate if g in F.PAIR_CLASSES]
            if not gate:
                continue
            label = Counter(gate).most_common(1)[0][0]
            weight = GATE_WEAK_WEIGHT
            source = "gate"
        else:
            continue
        out.append({
            "key": key,
            "rows": members,
            "label": label,
            "weight": weight,
            "label_source": source,
            "session_id": members[0].get("session_id"),
            "purity": F.segment_purity(labels),
        })
    return out


def _stage1_target(seg: dict) -> Optional[int]:
    """0 = DISCARD, 1 = ADD. None quando o segmento nao e do estagio 1."""
    label = seg["label"]
    if label == "ADD":
        return 1
    if label == "DISCARD":
        return 0
    return None


def _cost_threshold(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Limiar que minimiza o custo esperado assimetrico.

    probs: P(ADD). y: 1 = ADD real. Varre os limiares candidatos e devolve
    (limiar, custo_medio). O otimo teorico de Bayes e
    c_fp / (c_fp + c_fn) = 1/6 ~ 0.167; a varredura confirma no dado real em
    vez de assumir a formula.
    """
    best_t, best_cost = 0.5, float("inf")
    for t in np.linspace(0.02, 0.98, 97):
        pred = (probs >= t).astype(int)
        fn = int(np.sum((y == 1) & (pred == 0)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        cost = (COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp) / len(y)
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost


def _report(y: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    """Metricas do estagio 1 no holdout, com o limiar de custo aplicado."""
    pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": int(len(y)),
        "threshold": round(float(threshold), 4),
        "acc": round(float(np.mean(pred == y)), 4),
        "precision_add": round(prec, 4),
        "recall_add": round(rec, 4),
        "f1_add": round(f1, 4),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        # O numero que importa: quantos ADD reais o modelo deixa escapar.
        "add_lost_rate": round(fn / max(1, tp + fn), 4),
        "false_add_rate": round(fp / max(1, tn + fp), 4),
    }


def _auc(probs: np.ndarray, y: np.ndarray) -> float:
    """AUC de ranking com empates por rank medio."""
    if len(set(y.tolist())) < 2:
        return float("nan")
    order = np.argsort(probs, kind="mergesort")
    ranks = np.empty(len(probs), dtype=float)
    ranks[order] = np.arange(1, len(probs) + 1)
    ties: dict[float, list[int]] = defaultdict(list)
    for i, v in enumerate(probs):
        ties[float(v)].append(i)
    for idxs in ties.values():
        if len(idxs) > 1:
            m = float(np.mean([ranks[i] for i in idxs]))
            for i in idxs:
                ranks[i] = m
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _cv_stage1(segs: list[dict], X: np.ndarray, y: np.ndarray,
               w: np.ndarray, n_folds: int = 5) -> dict:
    """CV group-by-session do estagio 1. A media e o numero que vale."""
    sids = sorted({s["session_id"] for s in segs if s["session_id"] is not None})
    aucs, lost, accs = [], [], []
    for i in range(n_folds):
        rng = np.random.RandomState(13 + i * 17)
        shuffled = list(sids)
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * 0.75)
        tr_s = set(shuffled[:cut])
        tr = [j for j, s in enumerate(segs) if s["session_id"] in tr_s]
        te = [j for j, s in enumerate(segs) if s["session_id"] not in tr_s]
        if len(tr) < 40 or len(te) < 15:
            continue
        y_tr, y_te = y[tr], y[te]
        if len(set(y_tr.tolist())) < 2 or len(set(y_te.tolist())) < 2:
            continue
        scaler, models = T._fit_head(X[tr], y_tr, w[tr], 2, 13 + i * 17)
        model = models.get("logreg_C0.05") or models.get("logreg_C1.0")
        if model is None:
            continue
        p_tr = T._proba(model, scaler, X[tr])[:, 1]
        p_te = T._proba(model, scaler, X[te])[:, 1]
        t, _ = _cost_threshold(p_tr, y_tr)
        rep = _report(y_te, p_te, t)
        aucs.append(_auc(p_te, y_te))
        lost.append(rep["add_lost_rate"])
        accs.append(rep["acc"])
    if not aucs:
        return {"folds": 0}
    return {
        "folds": len(aucs),
        "auc_mean": round(float(np.mean(aucs)), 4),
        "auc_std": round(float(np.std(aucs)), 4),
        "add_lost_rate_mean": round(float(np.mean(lost)), 4),
        "acc_mean": round(float(np.mean(accs)), 4),
        "auc_by_fold": [round(v, 4) for v in aucs],
    }


def _authority_verdict(segs: list[dict], X: np.ndarray, y: np.ndarray,
                       w: np.ndarray, n_folds: int = 5) -> dict:
    """O modelo bate o baseline sob o custo ASSIMETRICO, fora da amostra?

    AUC mede ranking; a decisao de escrita depende de um limiar e de quanto
    custa cada erro. Medido em 2026-12-11: com DISCARD em ~6% dos segmentos,
    o limiar que maximiza o custo esperado a 5x e ~0.01 -- ou seja, 'nunca
    descarte', que e exatamente o baseline. AUC 0,90 com custo igual ao
    baseline significa que o sinal existe mas nao ha onde usa-lo.

    Devolve o veredito que o artefato carrega. O campo 'authority' e o que a
    Fase 3 deve ler antes de dar poder de escrita a rede.
    """
    sids = sorted({s['session_id'] for s in segs if s['session_id'] is not None})
    costs_model, costs_base, aucs = [], [], []
    for i in range(n_folds):
        rng = np.random.RandomState(13 + i * 17)
        shuffled = list(sids)
        rng.shuffle(shuffled)
        cut = int(len(shuffled) * 0.75)
        tr_s = set(shuffled[:cut])
        tr = [j for j, s in enumerate(segs) if s['session_id'] in tr_s]
        te = [j for j, s in enumerate(segs) if s['session_id'] not in tr_s]
        if len(tr) < 40 or len(te) < 15:
            continue
        if len(set(y[tr].tolist())) < 2 or len(set(y[te].tolist())) < 2:
            continue
        scaler, models = T._fit_head(X[tr], y[tr], w[tr], 2, 13 + i * 17)
        model = models.get('logreg_C0.02') or models.get('logreg_C1.0')
        if model is None:
            continue
        p_tr = T._proba(model, scaler, X[tr])[:, 1]
        p_te = T._proba(model, scaler, X[te])[:, 1]
        t, _ = _cost_threshold(p_tr, y[tr])
        pred = (p_te >= t).astype(int)
        fn = int(np.sum((y[te] == 1) & (pred == 0)))
        fp = int(np.sum((y[te] == 0) & (pred == 1)))
        costs_model.append((COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp)
                           / len(te))
        # Baseline 'sempre ADD': nenhum ADD perdido, todo DISCARD vira falso ADD.
        costs_base.append(COST_FALSE_POSITIVE * int(np.sum(y[te] == 0)) / len(te))
        aucs.append(_auc(p_te, y[te]))
    if not costs_model:
        return {'authority': 'unknown', 'folds': 0}
    won = sum(1 for a, b in zip(costs_model, costs_base) if a < b)
    mean_model = float(np.mean(costs_model))
    mean_base = float(np.mean(costs_base))
    # Margem minima para nao chamar ruido de ganho: 5% de custo relativo.
    if won >= 4 and mean_model < mean_base * 0.95:
        authority = 'stage1'
    elif won >= 3:
        authority = 'stage1_marginal'
    else:
        authority = 'none'
    return {
        'authority': authority,
        'folds': len(costs_model),
        'folds_won': won,
        'cost_model': round(mean_model, 4),
        'cost_baseline': round(mean_base, 4),
        'cost_model_std': round(float(np.std(costs_model)), 4),
        'cost_baseline_std': round(float(np.std(costs_base)), 4),
        'auc_mean': round(float(np.mean(aucs)), 4),
        'auc_std': round(float(np.std(aucs)), 4),
        'discard_rate': round(float(1.0 - y.mean()), 4),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="um ava_memory.db especifico")
    ap.add_argument("--out", default="Modules/memory/models")
    ap.add_argument("--dry-run", action="store_true",
                    help="so monta os segmentos e mede, nao treina")
    ap.add_argument("--no-gate-labels", action="store_true",
                    help="ignora gate_label como rotulo fraco")
    args = ap.parse_args(argv)

    dbs = T._find_dbs(args.db)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2

    print(f"Carregando {len(dbs)} banco(s)...")
    rows, gold = T.load_rows(dbs)
    print(f"  {len(rows)} linhas, {len(gold)} gold")
    T._fill_n_candidates(rows)
    rows = T.dedupe(rows, gold)
    for r in rows:
        key = r.get("_gold_key")
        r["_label"] = (gold.get(key) if key in gold
                       else (r.get("applied_label") or "").strip().upper())

    segs = build_segments(rows, use_gate_labels=not args.no_gate_labels)
    print(f"  {len(segs)} segmentos "
          f"({dict(Counter(s['label_source'] for s in segs).most_common())})")

    s1 = [s for s in segs if _stage1_target(s) is not None]
    y = np.asarray([_stage1_target(s) for s in s1], dtype=np.int64)
    w = np.asarray([s["weight"] for s in s1], dtype=np.float32)
    print(f"  estagio 1: {len(s1)} segmentos "
          f"({dict(Counter(s['label'] for s in s1).most_common())})")

    if len(s1) < MIN_SEGMENTS:
        print(f"\nABORTADO: {len(s1)} segmentos < minimo {MIN_SEGMENTS}.",
              file=sys.stderr)
        return 1
    for cls in ("ADD", "DISCARD"):
        n = sum(1 for s in s1 if s["label"] == cls)
        if n < MIN_PER_CLASS:
            print(f"\nABORTADO: classe {cls} tem {n} segmentos "
                  f"(< {MIN_PER_CLASS}).", file=sys.stderr)
            return 1

    X = F.build_segment_batch([s["rows"] for s in s1])
    print(f"  X={X.shape}  (SEGMENT_INPUT_DIM={F.SEGMENT_INPUT_DIM})")

    if args.dry_run:
        cv = _cv_stage1(s1, X, y, w)
        print(f"  CV por sessao: AUC {cv.get('auc_mean')} +- {cv.get('auc_std')}"
              f"  ADD perdido {cv.get('add_lost_rate_mean')}")
        print("\n[dry-run] nada foi treinado.")
        return 0

    # ── Split group-by-session ───────────────────────────────────────────────
    tr, te = T.split_grouped(s1)
    print(f"  split: treino={len(tr)} teste={len(te)} (group-by-session)")
    if len(set(y[tr].tolist())) < 2:
        print("ABORTADO: o treino ficou com uma classe so.", file=sys.stderr)
        return 1

    # ── Escolha do modelo e calibracao em dobras internas ────────────────────
    # O holdout e tocado uma vez, so para medir. Escolher o modelo pelo numero
    # que o avalia e vazamento (foi o erro da v1).
    sel_idx, val_idx = T.split_grouped([s1[i] for i in tr], seed=29,
                                       test_frac=0.2)
    sel_idx = [tr[i] for i in sel_idx]
    val_idx = [tr[i] for i in val_idx]
    print(f"  selecao: ajuste={len(sel_idx)} validacao={len(val_idx)}")

    scaler_sel, models_sel = T._fit_head(X[sel_idx], y[sel_idx], w[sel_idx],
                                         2, 31)
    best_name, best_cost = None, float("inf")
    for name, m in models_sel.items():
        p = T._proba(m, scaler_sel, X[val_idx])[:, 1]
        if len(set(p.round(6).tolist())) < 2:
            continue  # colapsou: previu uma classe so
        _, cost = _cost_threshold(p, y[val_idx])
        if cost < best_cost:
            best_name, best_cost = name, cost
    if best_name is None:
        print("ABORTADO: nenhum candidato nao colapsou na validacao.",
              file=sys.stderr)
        return 1
    print(f"  modelo escolhido: {best_name} (custo val={best_cost:.4f})")

    scaler, models = T._fit_head(X[tr], y[tr], w[tr], 2, 31)
    model = models[best_name]

    # Temperatura calibrada na validacao interna, nunca no treino inteiro.
    scaler_val, models_val = T._fit_head(X[sel_idx], y[sel_idx], w[sel_idx],
                                         2, 31)
    model_val = models_val[best_name]
    temp = T.fit_temperature(model_val, scaler_val, X[val_idx], y[val_idx], 2)
    print(f"  temperatura T={temp:.3f}")

    # ── Limiar de custo, medido na validacao interna ─────────────────────────
    p_val = T._softmax(T._proba(model_val, scaler_val, X[val_idx]), temp)[:, 1]
    threshold, _ = _cost_threshold(p_val, y[val_idx])
    print(f"  limiar de custo: {threshold:.3f} "
          f"(perder ADD vale {COST_FALSE_NEGATIVE:g}x gravar duplicata)")

    # ── Avaliacao no holdout ─────────────────────────────────────────────────
    p_te = T._softmax(T._proba(model, scaler, X[te]), temp)[:, 1]
    rep = _report(y[te], p_te, threshold)
    auc_te = _auc(p_te, y[te])
    # Baseline honesto: "sempre ADD" com o mesmo limiar de custo.
    base_pred = np.ones_like(y[te])
    base_rep = _report(y[te], base_pred.astype(float), 0.5)
    print(f"  holdout: AUC {auc_te:.3f}  acc {rep['acc']:.3f}  "
          f"ADD perdido {rep['add_lost_rate']:.1%}  "
          f"falso ADD {rep['false_add_rate']:.1%}")
    print(f"  baseline 'sempre ADD': acc {base_rep['acc']:.3f}  "
          f"ADD perdido {base_rep['add_lost_rate']:.1%}")

    cv = _cv_stage1(s1, X, y, w)
    print(f"  CV por sessao: AUC {cv.get('auc_mean')} +- {cv.get('auc_std')}  "
          f"ADD perdido {cv.get('add_lost_rate_mean')}")

    # ── Veredito de autoridade (o numero que decide a Fase 3) ────────────────
    # AUC alto nao basta. O que importa e o CUSTO ASSIMETRICO contra o baseline
    # "sempre ADD": com DISCARD em ~6% dos segmentos, qualquer limiar que pegue
    # DISCARD tambem perde ADD, e a 5x isso nunca compensa. Medir e declarar,
    # em vez de exportar um modelo que "parece funcionar".
    verdict = _authority_verdict(s1, X, y, w)
    print(f"  autoridade: {verdict['authority']} "
          f"(custo modelo {verdict['cost_model']:.4f} vs baseline "
          f"{verdict['cost_baseline']:.4f}, ganha em "
          f"{verdict['folds_won']}/{verdict['folds']} folds)")

    # ── Exportacao ───────────────────────────────────────────────────────────
    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, f"{MODEL_VERSION}.onnx")
    T.export_mlp_onnx(model, scaler, F.SEGMENT_INPUT_DIM, 2, onnx_path,
                      temperature=temp)
    diff = T.parity_check(model, scaler, X[te], onnx_path, 2,
                          temperature=temp)
    print(f"  paridade sklearn x ONNX: max|diff|={diff:.2e} OK")

    meta = {
        "model_version": MODEL_VERSION,
        # Unidade de decisao. O servico usa isto para saber se monta features
        # de par ou de segmento -- os dois layouts nao sao intercambiaveis.
        "unit": "segment",
        "feature_version": F.SEGMENT_FEATURE_VERSION,
        "feature_fingerprint": F.segment_fingerprint(),
        "input_dim": F.SEGMENT_INPUT_DIM,
        "classes": list(F.SEGMENT_STAGE1_CLASSES),
        "head": best_name,
        "temperature": round(temp, 4),
        # Limiar de decisao P(ADD) >= threshold. Sai do custo assimetrico, nao
        # do macro-F1: perder um ADD vale COST_FALSE_NEGATIVE vezes gravar
        # uma duplicata.
        "threshold": round(float(threshold), 4),
        "cost_false_negative": COST_FALSE_NEGATIVE,
        "cost_false_positive": COST_FALSE_POSITIVE,
        "gate_weak_weight": GATE_WEAK_WEIGHT,
        "holdout": {**rep, "auc": round(auc_te, 4)},
        "baseline_always_add": base_rep,
        "cv_by_session": cv,
        # Veredito de autoridade sob custo assimetrico. 'none' significa que a
        # rede nao tem o que fazer que o 'sempre ADD' nao faca melhor -- a
        # Fase 3 NAO deve dar poder de escrita a ela.
        "authority": verdict,
        "n_segments": len(s1),
        "n_train": len(tr),
        "n_test": len(te),
        "label_counts": dict(Counter(s["label"] for s in s1).most_common()),
        "label_source_counts": dict(
            Counter(s["label_source"] for s in s1).most_common()),
        # Estagio 2 NAO treinado: medido AUC 0,564 +- 0,074 no nivel do
        # segmento, e a camada deterministica por cosine tem AUC 0,475 (o "ja
        # existe" tem cosine MAIOR que o novo, entao o limiar inverteria a
        # decisao). O caminho e abstencao -> LLM.
        "stage2": {
            "trained": False,
            "reason": "auc_at_chance_and_cosine_inverted",
            "measured_auc_segment": 0.564,
            "measured_auc_cosine": 0.475,
            "fallback": "abstain_to_llm",
        },
        "dataset_hash": hashlib.sha1(json.dumps(
            sorted(f"{s['key'][1]}:{s['key'][2]}" for s in s1)
        ).encode()).hexdigest()[:16],
        "trained_at": time.time(),
        "parity_max_diff": diff,
        "notes": "shadow mode: a rede nao tem autoridade de escrita",
    }
    meta_path = os.path.join(args.out, f"{MODEL_VERSION}.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"\nArtefato: {onnx_path}")
    print(f"Metadados: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
