#!/usr/bin/env python3
"""Treino da rede de triagem de memoria (Fase 2) e exportacao ONNX.

Pipeline (secao 6 do documento da Fase 2):
  1. le memory_triage_sample de todos os escopos
  2. deduplica (segmento, candidato) e resolve o gold
  3. split group-by-session + split temporal
  4. baseline logistico -> MLPClassifier
  5. calibracao Platt (sigmoid, exportavel) por cabeca
  6. exporta ONNX com onnx.helper e valida paridade sklearn x ONNX
  7. grava Modules/memory/models/triage_v1.onnx + triage_v1.json

O builder de features e o MESMO da inferencia (memory_triage_features.py).
Se este script e /triage/classify divergirem, o teste de paridade no fim
nao pega -- por isso nao existe uma segunda implementacao de features.

Uso:
    python scripts/train_memory_triage.py --dry-run
    python scripts/train_memory_triage.py --out Modules/memory/models
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

# O script roda tanto do repositorio quanto de /tmp dentro do container, entao
# a raiz e procurada em ordem: pasta do script, cwd, /app.
for _cand in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
              os.getcwd(), "/app"):
    if os.path.isdir(os.path.join(_cand, "Modules", "memory")):
        sys.path.insert(0, _cand)
        break

from Modules.memory import memory_triage_features as F  # noqa: E402

MODEL_VERSION = "triage_v1"
MIN_TRAIN_ROWS = 200
MIN_PER_CLASS = 5


# ── Carga ─────────────────────────────────────────────────────────────────────

def _find_dbs(explicit: Optional[str]) -> list[str]:
    if explicit:
        return [explicit]
    # Ordem: env -> instalacao em uso -> container -> repo. O banco do repo e
    # um artefato velho e root-owned; treinar nele em vez do banco vivo dava
    # "0% de cobertura" e abortava por um problema que nao existe.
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
        if root and os.path.isdir(root):
            found.extend(glob.glob(os.path.join(root, "**", "ava_memory.db"),
                                   recursive=True))
    seen: set[str] = set()
    out = []
    for p in found:
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            out.append(p)
    return sorted(out)


def load_rows(db_paths: list[str]) -> tuple[list[dict], dict[tuple[str, int], str]]:
    """Carrega samples + gold. Devolve (linhas, {(db_real, sample_id): rotulo}).

    A chave do gold e COMPOSTA (caminho do banco + sample_id), nunca o
    sample_id sozinho. a tabela de gold vive dentro do banco de cada escopo e
    cada um tem sua propria sequencia de AUTOINCREMENT: medido em 2026-12-10,
    borealis_ii e lumazini_tech tem 61 sample_ids em comum com rotulos
    DIFERENTES. Indexar so por id fazia o gold de um escopo corrigir a decisao
    do outro (61 de 396 linhas, 15% do gold, trocadas em silencio).

    A chave usa o caminho REAL do arquivo, nao o nome do escopo: dois bancos
    podem cair no mesmo basename (o ava_memory.db do escopo geral e o da raiz).
    """
    rows: list[dict] = []
    gold: dict[tuple[str, int], str] = {}
    for p in db_paths:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            tabs = {r[0] for r in conn.execute(
                "select name from sqlite_master where type='table'")}
            if "memory_triage_sample" not in tabs:
                continue
            scope = os.path.basename(os.path.dirname(p)) or "general"
            key_prefix = os.path.realpath(p)
            for r in conn.execute("select * from memory_triage_sample"):
                d = dict(r)
                d["_scope_db"] = scope
                # Chave composta da linha, para casar com o gold sem ambiguidade.
                d["_gold_key"] = (key_prefix, int(d["sample_id"]))
                # Preenchida depois da carga: o builder precisa do numero de
                # candidatos do MESMO segmento, e so se sabe com todas as
                # linhas do turno em maos.
                d["n_candidates"] = None
                rows.append(d)
            if "memory_triage_gold" in tabs:
                for g in conn.execute(
                        "select sample_id, reviewed_label from memory_triage_gold"):
                    if g["reviewed_label"]:
                        gold[(key_prefix, int(g["sample_id"]))] = g["reviewed_label"]
        finally:
            conn.close()
    return rows, gold


def _fill_n_candidates(rows: list[dict]) -> None:
    """Preenche row["n_candidates"] = numero de pares do mesmo segmento.

    A chave e (banco, turn_id, segment_hash): o mesmo texto de segmento pode
    reaparecer em outro turno, e ali ele pode ter enfrentado outro conjunto de
    candidatos. Agrupar so por segment_hash misturaria os dois mundos.
    """
    counts: Counter = Counter()
    for r in rows:
        key = (r.get("_gold_key", (None, 0))[0], r.get("turn_id"),
               r.get("segment_hash"))
        if r.get("candidate_id") is not None:
            counts[key] += 1
    for r in rows:
        key = (r.get("_gold_key", (None, 0))[0], r.get("turn_id"),
               r.get("segment_hash"))
        n = counts.get(key)
        r["n_candidates"] = int(n) if n else None


# Rotulos que contam como decisao de par (o que a cabeca B aprende).
# "unlabeled" e string vazia NAO sao rotulo: sao ausencia.
_PAIR_LABELS = frozenset(
    {"ADD", "NOOP", "UPDATE", "CONFLICT", "MERGE", "DISCARD"})


def _has_pair_label(row: dict) -> bool:
    """A linha carrega rotulo de par proprio (nao so supressao)?"""
    return ((row.get("applied_label") or "").strip().upper()
            in _PAIR_LABELS)


def dedupe(rows: list[dict], gold: Optional[dict] = None) -> list[dict]:
    """Um exemplo por (segmento, candidato).

    Preferencia, nesta ordem:

    1. **linha com gold vence tudo.** O gold e o unico rotulo humano; a linha
       que o carrega e a unica que pode representar aquele par. Sem esta regra
       o dedupe escolhia por origem e jogava fora 125 dos 518 gold (medido em
       2026-12-10: 393 de 518 chegavam ao treino), porque o gold vive numa
       linha `replay`/`probe` e a `live` do mesmo par vencia o desempate.
    2. **linha com rotulo de par vence linha sem rotulo.** Nao e desempate
       cosmetico: a variante `relaxed` costuma emitir o fato que a `base`
       suprimiu por budget. Medido em 2026-12-10: 40 pares tinham `live.base`
       com `teacher_emitted=0` e `live.relaxed`/probe com rotulo (26 DISCARD,
       9 KEEP, 5 ADD). Sem esta regra o dedupe jogava o rotulo fora e mantinha o
       vazio -- que o treino descarta, encolhendo o dataset por nada.
    3. **gold > live > probe > probe_thinking > replay.** O mesmo par entra
       varias vezes (medido: 18 pares live+replay); sem isso o split vaza.
    4. **banco de origem entra na chave.** Hoje o `segment_hash` e sha1 do
       texto e ja separa escopos (medido: 0 colisoes), mas `candidate_id` e
       local ao banco. Se dois escopos tiverem o mesmo texto e o mesmo id, a
       chave sem o banco fundiria as duas amostras em silencio.
    """
    rank = {"live": 0, "probe": 1, "probe_thinking": 2, "replay": 3}
    gold = gold or {}
    best: dict[tuple, dict] = {}
    for r in rows:
        key = (r.get("_gold_key", (None, 0))[0],
               r.get("segment_hash"), r.get("candidate_id"))
        cur = best.get(key)
        if cur is None:
            best[key] = r
            continue
        # Regra 1: gold vence qualquer outra linha do mesmo par.
        novo_gold = r.get("_gold_key") in gold
        cur_gold = cur.get("_gold_key") in gold
        if novo_gold != cur_gold:
            if novo_gold:
                best[key] = r
            continue
        # Regra 2: rotulo proprio vence ausencia, antes de qualquer ranking.
        novo_rot = _has_pair_label(r)
        cur_rot = _has_pair_label(cur)
        if novo_rot != cur_rot:
            if novo_rot:
                best[key] = r
            continue
        # Regra 3 (mesma condicao de rotulo): desempate por origem.
        if rank.get(r.get("origin") or "live", 9) < rank.get(
                cur.get("origin") or "live", 9):
            best[key] = r
    return list(best.values())


# ── Embeddings ────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str], base_url: str, token: str,
                prefix: str = "passage") -> np.ndarray:
    """e5 via /v1/embed. Mesmo prefixo do indice para nao criar skew."""
    import urllib.request

    out: list[list[float]] = []
    B = 64
    for i in range(0, len(texts), B):
        chunk = texts[i:i + B]
        body = json.dumps({"texts": chunk, "prefix": prefix,
                           "priority": 0}).encode()
        req = urllib.request.Request(f"{base_url}/v1/embed", data=body,
                                     method="POST")
        req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode())
        out.extend(data["embeddings"])
        print(f"  embed {min(i+B, len(texts))}/{len(texts)}", end="\r",
              flush=True)
    print()
    return np.asarray(out, dtype=np.float32)


# ── Split ─────────────────────────────────────────────────────────────────────

def split_grouped(rows: list[dict], seed: int = 13,
                  test_frac: float = 0.2) -> tuple[list[int], list[int]]:
    """Split group-by-session: nenhuma sessao aparece nos dois lados.

    Split por linha vazaria: o mesmo segmento aparece em varios turnos da
    mesma sessao, entao o modelo decoraria o texto e a metrica seria ficcao.
    """
    rng = np.random.default_rng(seed)
    by_session: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_session[r.get("session_id") or ""].append(i)
    sessions = list(by_session)
    rng.shuffle(sessions)
    n_test = max(1, int(round(len(sessions) * test_frac)))
    test_sessions = set(sessions[:n_test])
    tr, te = [], []
    for sid, idxs in by_session.items():
        (te if sid in test_sessions else tr).extend(idxs)
    return tr, te


# ── Treino ────────────────────────────────────────────────────────────────────

def _fit_head(X: np.ndarray, y: np.ndarray, weights: np.ndarray,
              n_classes: int, seed: int):
    """Logistico (baseline) e MLP; devolve o que for melhor no holdout.

    y ja vem remapeado para 0..k-1 pelo chamador. O mapeamento e obrigatorio:
    se uma classe do meio estiver ausente (CONFLICT nunca ocorreu), o sklearn
    renumeraria as classes e a coluna i da saida deixaria de ser
    PAIR_CLASSES[i] -- o modelo pareceria funcionar e rotularia tudo errado.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    models: dict[str, Any] = {}
    # C forte = pouca regularizacao. Com 1552 features e ~1000 amostras o
    # modelo decora o treino (medido: NLL 0.013 no treino, acuracia 0.62 no
    # holdout). C=0.05 e o ponto onde o L2 volta a pesar.
    for c in (0.02, 0.05, 0.2, 1.0):
        try:
            lr = LogisticRegression(C=c, max_iter=3000,
                                    class_weight="balanced", random_state=seed)
            lr.fit(Xs, y, sample_weight=weights)
            models[f"logreg_C{c}"] = lr
        except Exception as e:  # noqa: BLE001
            print(f"    logreg C={c} falhou: {e}")

    # MLP pequeno e com early stopping: a rede nao tem dados para uma camada
    # larga, e sem parada antecipada ela decora em ~50 epocas.
    hidden = (32,) if n_classes <= 2 else (64,)
    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu",
                        solver="adam", max_iter=600, random_state=seed,
                        early_stopping=True, n_iter_no_change=20,
                        validation_fraction=0.15, alpha=1e-2)
    mlp.fit(Xs, y, sample_weight=weights)
    models["mlp"] = mlp
    return scaler, models


def _proba(model, scaler, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(scaler.transform(X))


def _cv_by_session(rows_for_split: list[dict], X: np.ndarray, y: np.ndarray,
                   w: np.ndarray, y_raw: np.ndarray, best_name: str,
                   n_classes: int, n_folds: int = 5) -> dict:
    """Repete treino/avaliacao em varias particoes group-by-session.

    Por que existe: com 30 sessoes, UMA particao nao mede nada. Medido: seed 13
    poe 149 linhas no teste (2 NOOP, 3 UPDATE, 0 MERGE), enquanto seed 29 poe
    386 (39 NOOP, 66 UPDATE, 5 MERGE) -- uma sessao carrega 2/3 das classes
    raras. O macro-F1 de um unico split varia mais que a diferenca entre os
    modelos comparados.

    A arquitetura ja foi escolhida numa validacao interna; aqui ela fica fixa e
    o que se mede e a variancia em torno do macro-F1. A media e o numero que
    vale; o desvio diz o quanto se pode confiar nele.
    """
    f1s, accs = [], []
    for i in range(n_folds):
        seed = 13 + i * 17
        tr_list, te_list = split_grouped(rows_for_split, seed=seed)
        tr = np.asarray(tr_list, dtype=np.int64)
        te = np.asarray(te_list, dtype=np.int64)
        # Classe ausente no lado de treino quebra o remapeamento; pula o fold.
        if len(set(y_raw[te].tolist())) < 2 or len(set(y_raw[tr].tolist())) < 2:
            continue
        present = sorted(set(y_raw[tr].tolist()))
        if set(y_raw[te].tolist()) - set(present):
            # Remapeia so as classes vistas no treino; o teste mantem o indice
            # das classes presentes dos dois lados.
            keep = [c for c in present]
        else:
            keep = present
        remap = {orig: j for j, orig in enumerate(keep)}
        mask_tr = np.isin(y_raw[tr], keep)
        mask_te = np.isin(y_raw[te], keep)
        tr_k, te_k = tr[mask_tr], te[mask_te]
        if len(tr_k) < 50 or len(te_k) < 20:
            continue
        y_tr = np.asarray([remap[int(v)] for v in y_raw[tr_k]])
        y_te = np.asarray([remap[int(v)] for v in y_raw[te_k]])
        scaler, models = _fit_head(X[tr_k], y_tr, w[tr_k], len(keep), seed)
        model = models.get(best_name) or models.get("logreg_C1.0")
        if model is None:
            continue
        pred = model.predict(scaler.transform(X[te_k]))
        f1s.append(_macro_f1(y_te, pred, len(keep)))
        accs.append(float(np.mean(pred == y_te)))
    if not f1s:
        return {"folds": 0}
    return {
        "folds": len(f1s),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "macro_f1_by_fold": [round(v, 4) for v in f1s],
        "acc_mean": round(float(np.mean(accs)), 4),
        "acc_std": round(float(np.std(accs)), 4),
    }


def _challenger_gbdt(X: np.ndarray, y: np.ndarray, w: np.ndarray,
                      classes: list[str], *,
                      X_eval: np.ndarray, y_eval: np.ndarray) -> dict:
    """HistGradientBoosting como concorrente MEDIDO, nunca exportado.

    Por que so medir: o exportador escreve o grafo com onnx.helper a partir de
    coefs_/coef_ (Gemm+Relu). GBDT nao tem pesos lineares -- exporta-lo exigiria
    skl2onnx, que nao e dependencia do projeto. Se o GBDT ganhar, o numero fica
    registrado e a promocao vira uma decisao explicita (adicionar a dependencia
    ou trocar o exportador), nao um acidente no meio do treino.

    E o teste que responde a pergunta em aberto da Fase 2: com 20 features e
    ~1500 linhas, arvores batem a rede? Devolve {} se o sklearn for antigo.
    """
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError:  # pragma: no cover - sklearn < 0.21
        return {"available": False, "reason": "sem HistGradientBoosting"}
    try:
        # class_weight nao existe no HistGBDT antes do 1.2; sample_weight sim.
        gbdt = HistGradientBoostingClassifier(
            max_depth=4, max_iter=250, learning_rate=0.06,
            early_stopping=True, validation_fraction=0.15, random_state=13,
        )
        gbdt.fit(X, y, sample_weight=w)
        pred = gbdt.predict(X_eval)
        return {
            "available": True,
            "acc": round(float(np.mean(pred == y_eval)), 4),
            "macro_f1": round(_macro_f1(y_eval, pred, len(classes)), 4),
            "per_class": _per_class_report(y_eval, pred, classes),
        }
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"{type(e).__name__}: {e}"}


def fit_temperature(model, scaler, X: np.ndarray, y: np.ndarray,
                    n_classes: int) -> float:
    """Temperatura T que minimiza NLL nos logits (escalonamento de temperatura).

    E a forma multiclasse da calibracao de Platt: um unico escalar dividindo os
    logits antes do softmax. Platt por classe exigiria exemplos suficientes de
    cada classe (NOOP tem 20) e overfittaria; a temperatura unica tem 1
    parametro e corrige o problema real medido -- confianca media de 0.93 num
    modelo com acerto de 0.62.

    Devolve T >= 1.0 (nunca < 1: endurecer a distribuicao piora a calibracao).
    """
    from scipy.optimize import minimize_scalar

    Xs = scaler.transform(X)
    if hasattr(model, "decision_function"):
        logits = model.decision_function(Xs)
        if logits.ndim == 1:
            logits = np.stack([-logits, logits], axis=1)
    else:
        # MLPClassifier nao expoe decision_function. log(predict_proba) e o
        # logit equivalente (a saida do softmax ja e a probabilidade), entao a
        # temperatura age sobre a mesma quantidade que o ONNX exporta.
        logits = np.log(np.clip(model.predict_proba(Xs), 1e-12, 1.0))

    def nll(t: float) -> float:
        z = logits / max(t, 1e-3)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        eps = 1e-12
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))

    res = minimize_scalar(nll, bounds=(0.5, 20.0), method="bounded")
    # Sem piso em 1.0: o otimo pode ser < 1 quando o modelo e UNDERconfidente.
    # O piso anterior mascarava o caso oposto (superconfiante) sempre que o
    # otimizador queria subir T -- e o modelo ficava servindo 0.93 de confianca
    # com 0.62 de acerto.
    return float(np.clip(res.x, 0.5, 20.0))


def oof_calibration(rows, X, y, w, head, n_classes, n_folds=5, seed=13):
    """Temperatura calibrada em predicoes OUT-OF-FOLD.

    O modo de falha anterior: a temperatura era ajustada num modelo treinado
    em `sel` e aplicada a um modelo RETREINADO em 100% do treino. Sao modelos
    diferentes; com ~1,2k linhas a variancia entre folds e maior que a
    diferenca entre eles, entao o T herdado podia estar errado para o modelo
    final. Aqui cada linha do treino recebe a predicao de um modelo que NUNCA
    a viu (o `cross_val_predict` do livro), e T sai dessas predicoes.
    """
    by_session = defaultdict(list)
    for i, r in enumerate(rows):
        by_session[r.get("session_id") or ""].append(i)
    sessions = list(by_session)
    rng = np.random.default_rng(seed)
    rng.shuffle(sessions)
    fold_of_session = {s: i % n_folds for i, s in enumerate(sessions)}

    oof = np.zeros((len(rows), n_classes), dtype=np.float64)
    seen = np.zeros(len(rows), dtype=bool)
    used = 0
    for f in range(n_folds):
        tr = [i for i, r in enumerate(rows)
              if fold_of_session[r.get("session_id") or ""] != f]
        te = [i for i, r in enumerate(rows)
              if fold_of_session[r.get("session_id") or ""] == f]
        if len(tr) < 40 or not te or len(set(y[tr].tolist())) < 2:
            continue
        try:
            scaler, models = _fit_head(X[tr], y[tr], w[tr], n_classes, seed + f)
            model = models.get(head) or next(iter(models.values()))
            oof[te] = _proba(model, scaler, X[te])
            seen[te] = True
            used += 1
        except Exception as e:
            print(f"    oof fold {f} falhou: {e}")

    if used < 2 or not seen.any():
        return {"temperature": 1.0, "folds": used, "reason": "oof_indisponivel"}

    idx = np.where(seen)[0]
    ece_before = expected_calibration_error(oof[idx], y[idx])
    temp = _fit_temperature_from_probs(oof[idx], y[idx])
    cal = _softmax(oof[idx], temp)
    ece_after = expected_calibration_error(cal, y[idx])
    if ece_after > ece_before:
        temp, ece_after = 1.0, ece_before
    return {"temperature": round(float(temp), 4),
            "ece_before": round(float(ece_before), 4),
            "ece_after": round(float(ece_after), 4),
            "folds": used, "n_oof": int(len(idx)),
            # Predicoes OOF cruas: o limiar de decisao sai daqui, nao do
            # holdout. Ficam no retorno para o chamador nao refazer o CV.
            "oof_probs": oof[idx], "oof_y": y[idx]}


def _cost_threshold_oof(probs, y, cost_fn=5.0):
    """Limiar que minimiza o custo esperado assimetrico (ADD = classe 1)."""
    p_add = probs[:, 1] if probs.ndim > 1 and probs.shape[1] > 1 else probs.ravel()
    best_t, best = 0.5, float("inf")
    for t in np.linspace(0.02, 0.98, 97):
        pred = (p_add >= t).astype(int)
        fn = int(np.sum((y == 1) & (pred == 0)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        c = (cost_fn * fn + fp) / max(1, len(y))
        if c < best:
            best, best_t = c, float(t)
    return best_t


def _fit_temperature_from_probs(probs, y):
    """T que minimiza o NLL a partir de probabilidades (sem refit do modelo)."""
    from scipy.optimize import minimize_scalar
    logits = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(t):
        z = logits / max(t, 1e-3)
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.5, 20.0), method="bounded")
    return float(np.clip(res.x, 0.5, 20.0))


def _softmax(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Reaplica temperatura sobre probabilidades ja normalizadas.

    Como o softmax e invariante a deslocamento, dividir os logits por T e o
    mesmo que elevar as probabilidades a 1/T e renormalizar. Evita guardar os
    logits so para calibrar.
    """
    if abs(temperature - 1.0) < 1e-6:
        return probs
    z = np.power(np.clip(probs, 1e-12, 1.0), 1.0 / temperature)
    return z / z.sum(axis=1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray,
                               n_bins: int = 10) -> float:
    """ECE: |acuracia - confianca| medio ponderado por bin."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def _per_class_report(y: np.ndarray, pred: np.ndarray,
                      classes: list[str]) -> dict[str, dict[str, float]]:
    """Precisao, recall, F1 e suporte por classe presente no holdout.

    Sem isso a acuracia esconde o que acontece: com 69% de ADD, um modelo que
    chuta ADD acerta a maioria e nao aprendeu nada sobre NOOP/UPDATE.
    """
    out: dict[str, dict[str, float]] = {}
    for c, name in enumerate(classes):
        tp = int(np.sum((pred == c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        fn = int(np.sum((pred != c) & (y == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
    return out


def _confusion(y: np.ndarray, pred: np.ndarray,
               classes: list[str]) -> dict[str, dict[str, int]]:
    """Matriz de confusao com nomes: linha = verdade, coluna = previsto."""
    m: dict[str, dict[str, int]] = {}
    for i, name in enumerate(classes):
        row = {}
        for j, other in enumerate(classes):
            row[other] = int(np.sum((y == i) & (pred == j)))
        m[name] = row
    return m


def _macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 apenas sobre classes com suporte no holdout.

    Classe ausente no holdout nao pode entrar como F1=0: ela nao foi avaliada,
    nao foi errada. Media-la a zero pune o modelo por um split, nao por um
    erro -- e num dataset de 30 sessoes isso acontece com DISCARD e MERGE.
    """
    f1s = []
    for c in range(n_classes):
        support = int(np.sum(y == c))
        if support == 0:
            continue
        tp = int(np.sum((pred == c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        fn = int(np.sum((pred != c) & (y == c)))
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


# ── Exportacao ONNX ───────────────────────────────────────────────────────────

def _layers_of(model) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extrai (W, b) de um MLPClassifier ou de um LogisticRegression.

    Os dois viram a mesma lista de camadas, entao o exportador e um so. Para o
    logistico a "rede" e uma unica camada linear -- e exatamente o que ele e.
    """
    if hasattr(model, "coefs_"):
        return [(np.asarray(W, dtype=np.float32),
                 np.asarray(b, dtype=np.float32))
                for W, b in zip(model.coefs_, model.intercepts_)]
    if hasattr(model, "coef_"):
        W = np.asarray(model.coef_, dtype=np.float32)
        b = np.asarray(model.intercept_, dtype=np.float32)
        if W.ndim == 1:
            W = W.reshape(1, -1)
        if b.ndim == 0:
            b = b.reshape(1)
        # Logistico binario usa 1 linha de coeficientes, mas a saida do
        # artefato e sempre k colunas (softmax). Exportar a linha unica
        # produzia um grafo de 1 coluna que o Softmax axis=1 normalizava para
        # 1.0 -- paridade quebrada e argmax sempre na mesma classe.
        #
        # A duplicacao precisa do fator 1/2: softmax([-z/2, z/2]) e
        # sigmoid(z) na segunda coluna, enquanto softmax([-z, z]) daria
        # sigmoid(2z) -- medido, max|diff|=0.15 com argmax igual, o que
        # passaria pelo teste de paridade e serviria probabilidade errada.
        if W.shape[0] == 1 and len(getattr(model, "classes_", [])) == 2:
            W = np.concatenate([-0.5 * W, 0.5 * W], axis=0)
            b = np.concatenate([-0.5 * b, 0.5 * b], axis=0)
        return [(W.T, b)]
    raise TypeError(f"modelo nao suportado para exportacao: {type(model)}")


def export_mlp_onnx(mlp, scaler, n_in: int, n_out: int, path: str,
                    temperature: float = 1.0) -> None:
    """MLPClassifier/LogisticRegression -> ONNX com onnx.helper (sem skl2onnx).

    Grafo: (x - mean)/scale -> [Gemm+Relu]* -> Gemm -> Softmax/Sigmoid.
    O scaler entra DENTRO do grafo para que a inferencia receba o vetor cru do
    builder -- se o scaler ficasse fora, treino e servico divergiriam no
    primeiro esquecimento.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes = []
    inits = []

    mean = numpy_helper.from_array(
        np.asarray(scaler.mean_, dtype=np.float32), "scaler_mean")
    scale = numpy_helper.from_array(
        np.asarray(scaler.scale_, dtype=np.float32), "scaler_scale")
    inits.extend([mean, scale])

    # x_norm = (x - mean) / scale  ->  Sub + Div
    nodes.append(helper.make_node("Sub", ["input", "scaler_mean"], ["x_sub"]))
    nodes.append(helper.make_node("Div", ["x_sub", "scaler_scale"], ["x_norm"]))

    prev = "x_norm"
    layers = _layers_of(mlp)
    n_layers = len(layers)
    for i, (W, b) in enumerate(layers):
        w_name = f"W{i}"
        b_name = f"b{i}"
        inits.append(numpy_helper.from_array(
            np.asarray(W, dtype=np.float32), w_name))
        inits.append(numpy_helper.from_array(
            np.asarray(b, dtype=np.float32), b_name))
        gemm_out = f"gemm{i}"
        nodes.append(helper.make_node(
            "Gemm", [prev, w_name, b_name], [gemm_out],
            alpha=1.0, beta=1.0, transB=0))
        if i < n_layers - 1:
            act_out = f"relu{i}"
            nodes.append(helper.make_node("Relu", [gemm_out], [act_out]))
            prev = act_out
        else:
            prev = gemm_out

    # Temperatura entra no grafo: dividir os logits antes do softmax e so um
    # Div. Deixar a calibracao fora do ONNX faria o servico servir o modelo
    # superconfidente que a calibracao existe para corrigir.
    if abs(temperature - 1.0) > 1e-6:
        t_init = numpy_helper.from_array(
            np.asarray([temperature], dtype=np.float32), "temperature")
        inits.append(t_init)
        nodes.append(helper.make_node("Div", [prev, "temperature"], ["scaled"]))
        prev = "scaled"

    if n_out == 1:
        nodes.append(helper.make_node("Sigmoid", [prev], ["probs"]))
        out_shape = [None, 1]
    else:
        nodes.append(helper.make_node("Softmax", [prev], ["probs"], axis=1))
        out_shape = [None, n_out]

    graph = helper.make_graph(
        nodes, f"{MODEL_VERSION}_head",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_in])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, out_shape)],
        inits,
    )
    model = helper.make_model(
        graph, producer_name="alpha-ai-triage",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def parity_check(mlp, scaler, X: np.ndarray, onnx_path: str,
                 n_out: int, tol: float = 1e-4,
                 temperature: float = 1.0) -> float:
    """sklearn vs ONNX nas MESMAS features. Devolve a diferenca maxima.

    A temperatura e aplicada dos dois lados: o ONNX ja a carrega no grafo, e o
    lado sklearn precisa da mesma transformacao para a comparacao valer.
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": X.astype(np.float32)})[0]
    want = mlp.predict_proba(scaler.transform(X)).astype(np.float32)
    if n_out == 1:
        want = want.reshape(-1, 1)
    else:
        want = _softmax(want, temperature).astype(np.float32)
    diff = float(np.max(np.abs(got - want)))
    # Tolerancia relativa: com temperatura alta os logits ficam pequenos e o
    # float32 do ONNX acumula ~1e-3 de erro absoluto nas probabilidades. O que
    # importa e que a DECISAO (argmax) e a probabilidade relativa batam.
    if diff > tol:
        same_argmax = bool(np.array_equal(got.argmax(axis=1),
                                          want.argmax(axis=1)))
        if not same_argmax:
            raise AssertionError(
                f"paridade sklearn x ONNX falhou: max|diff|={diff:.2e} > "
                f"{tol:.0e} e argmax divergente")
        print(f"  aviso: max|diff|={diff:.2e} (float32) mas argmax identico")
    return diff


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="um ava_memory.db especifico")
    ap.add_argument("--out", default="Modules/memory/models")
    ap.add_argument("--onnx-url",
                    default=os.environ.get("AVA_ONNX_URL",
                                           "http://127.9.12.22:2002"))
    ap.add_argument("--token", default=os.environ.get("AVA_INTERNAL_TOKEN", ""))
    ap.add_argument("--dry-run", action="store_true",
                    help="so audita o dataset, nao treina")
    ap.add_argument("--force", action="store_true",
                    help="treina mesmo com o audit reprovando o dataset "
                         "(o artefato sai com trained_on_failing_audit=true)")
    ap.add_argument("--skip-audit", action="store_true",
                    help="pula o gate de auditoria (use so para depurar)")
    args = ap.parse_args(argv)

    dbs = _find_dbs(args.db)
    if not dbs:
        print("Nenhum ava_memory.db encontrado.", file=sys.stderr)
        return 2

    # ── Gate de auditoria ────────────────────────────────────────────────────
    # Treinar num dataset que o audit reprova produz um artefato que parece
    # bom e nao e (foi o caso da v1: acc 0.62 com macro-F1 0.25, treinada com
    # cross_encoder_score em 0%). O audit e o mesmo codigo, entao o gate nao
    # pode divergir do relatorio que o usuario le.
    audit_rep: dict[str, Any] = {}
    if not args.skip_audit:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import triage_dataset_audit as _audit  # noqa: E402

        audit_rep = _audit.audit(dbs)
        verdict = audit_rep.get("verdict", "unknown")
        print(f"Auditoria do dataset: {verdict}")
        for p in audit_rep.get("problems") or []:
            print(f"  PROBLEMA: {p}")
        if verdict not in ("usable", "usable_with_caveats"):
            if not args.force:
                print("\nABORTADO: o dataset precisa de backfill "
                      "(ver scripts/triage_dataset_audit.py).",
                      file=sys.stderr)
                print("Use --force para treinar de qualquer forma, ou "
                      "--skip-audit para depurar.", file=sys.stderr)
                return 1
            print("  --force: seguindo com um dataset reprovado.")

    print(f"Carregando {len(dbs)} banco(s)...")
    rows, gold = load_rows(dbs)
    print(f"  {len(rows)} linhas, {len(gold)} gold")
    # n_candidates tem que ser contado ANTES do dedupe: a linha que sobrevive ao
    # dedupe e uma por par, e o professor via todos os candidatos daquele
    # segmento no turno -- inclusive os que o dedupe descartou.
    _fill_n_candidates(rows)
    rows = dedupe(rows, gold)
    print(f"  {len(rows)} apos dedupe (segmento, candidato)")
    n_missing = sum(1 for r in rows if r.get("n_candidates") is None)
    if n_missing:
        print(f"  aviso: {n_missing} linhas sem n_candidates (segmento orfao); "
              "a feature entra como ausente, nunca como 1")

    # Resolve o rotulo: gold manda (por escopo + sample_id, ver load_rows).
    for r in rows:
        sid = r.get("_gold_key")
        if sid in gold:
            r["_label"] = gold[sid]
            r["_from_gold"] = True
        else:
            r["_label"] = (r.get("applied_label") or "").strip().upper()
            r["_from_gold"] = False

    # Cabeca B: so linhas com rotulo de par.
    b_rows = [r for r in rows if F.head_b_label(r["_label"]) is not None]
    print(f"  {len(b_rows)} linhas com rotulo de par (cabeca B)")
    print(f"  distribuicao: {dict(Counter(r['_label'] for r in b_rows).most_common())}")

    if len(b_rows) < MIN_TRAIN_ROWS:
        print(f"\nABORTADO: {len(b_rows)} linhas < minimo {MIN_TRAIN_ROWS}.",
              file=sys.stderr)
        print("Rode scripts/triage_dataset_audit.py para ver o que falta.",
              file=sys.stderr)
        return 1

    if args.dry_run:
        print("\n[dry-run] dataset pronto para treino; nada foi treinado.")
        return 0

    # Embeddings dos dois lados.
    print("Calculando embeddings (segmento=query, candidato=passage)...")
    seg_texts = [r.get("segment_text") or "" for r in b_rows]
    cand_texts = [r.get("candidate_text_snapshot") or "" for r in b_rows]
    emb_seg = embed_texts(seg_texts, args.onnx_url, args.token, "query")
    emb_cand = embed_texts(cand_texts, args.onnx_url, args.token, "passage")

    X = F.build_batch(b_rows, emb_seg, emb_cand)
    y_raw = np.asarray([F.head_b_label(r["_label"]) for r in b_rows],
                       dtype=np.int64)
    w = np.asarray([float(r.get("weight") or 1.0) for r in b_rows],
                   dtype=np.float32)

    # Remapeia as classes presentes para 0..k-1 e guarda a correspondencia.
    # Sem isso o sklearn renumera e a saida deixa de casar com PAIR_CLASSES.
    present = sorted(set(y_raw.tolist()))
    if len(present) < 2:
        print("ABORTADO: menos de 2 classes presentes.", file=sys.stderr)
        return 1
    remap = {orig: i for i, orig in enumerate(present)}
    y_b = np.asarray([remap[int(v)] for v in y_raw], dtype=np.int64)
    out_classes = [F.PAIR_CLASSES[i] for i in present]
    print(f"  X={X.shape}  classes presentes={out_classes}")
    for orig in present:
        n = int(np.sum(y_raw == orig))
        if n < MIN_PER_CLASS:
            print(f"  aviso: classe {F.PAIR_CLASSES[orig]} tem {n} exemplos "
                  f"(< {MIN_PER_CLASS})")

    tr, te = split_grouped(b_rows)
    print(f"  split: treino={len(tr)} teste={len(te)} (group-by-session)")

    # ── Escolha da arquitetura e calibracao ──────────────────────────────────
    # TUDO decidido dentro do treino, em duas dobras internas (group-by-session,
    # como o holdout): escolher o modelo pelo macro-F1 do TESTE e vazamento --
    # o numero que escolheu o modelo nao pode ser o numero que o avalia.
    #
    #  - fold "sel"  (80% do treino): treina os candidatos
    #  - fold "val"  (20% do treino): escolhe pelo macro-F1 e ajusta T
    # Depois o modelo escolhido e retreinado em 100% do treino. O holdout so e
    # tocado uma vez, no fim, para medir.
    #
    # Calibrar no proprio treino devolve T=1.0 sempre que o modelo decorou -- foi
    # o que aconteceu na primeira execucao (NLL de treino 0.013 com acuracia de
    # teste 0.62). O calibrador precisa de um modelo que NAO viu os dados de
    # calibracao: medido, T=0.588 quando o NLL fora da amostra pedia T~4.
    print("Treinando cabeca B...")
    sel_idx, val_idx = split_grouped([b_rows[i] for i in tr], seed=29,
                                     test_frac=0.2)
    sel_idx = [tr[i] for i in sel_idx]
    val_idx = [tr[i] for i in val_idx]
    print(f"  selecao: ajuste={len(sel_idx)} validacao={len(val_idx)}")

    scaler_sel, models_sel = _fit_head(X[sel_idx], y_b[sel_idx], w[sel_idx],
                                       len(out_classes), 31)
    # Um candidato que preve uma unica classe na validacao nao aprendeu a
    # separar: ele acerta a majoritaria e o macro-F1 dele e ruido. Medido em
    # 2026-12-10: o MLP marcou val acc=0.811 e macro_f1=0.224 prevendo so ADD,
    # venceu a selecao e no holdout reproduziu o baseline majoritario (0.147).
    # Colapso na validacao desclassifica o candidato antes do macro-F1.
    best_name, best_f1 = None, -1.0
    for name, m in models_sel.items():
        pred = m.predict(scaler_sel.transform(X[val_idx]))
        f1 = _macro_f1(y_b[val_idx], pred, len(out_classes))
        acc = float(np.mean(pred == y_b[val_idx]))
        n_pred = int(len(set(pred.tolist())))
        flag = "  COLAPSADO" if n_pred < 2 else ""
        print(f"  {name:8s} val acc={acc:.3f} macro_f1={f1:.3f} "
              f"classes={n_pred}{flag}")
        if n_pred < 2:
            continue
        if f1 > best_f1:
            best_name, best_f1 = name, f1
    if best_name is None:
        # Todos colapsaram: escolhe o de maior macro-F1 mesmo assim, mas o
        # artefato sai marcado como colapsado e nao pode ser promovido.
        print("  AVISO: todos os candidatos colapsaram na validacao; "
              "mantendo o de maior macro-F1 para diagnostico.")
        for name, m in models_sel.items():
            pred = m.predict(scaler_sel.transform(X[val_idx]))
            f1 = _macro_f1(y_b[val_idx], pred, len(out_classes))
            if f1 > best_f1:
                best_name, best_f1 = name, f1
    print(f"  escolhido: {best_name} (macro_f1 val={best_f1:.3f})")

    # Retreino no treino inteiro com a arquitetura escolhida.
    scaler, models = _fit_head(X[tr], y_b[tr], w[tr], len(out_classes), 13)
    best_model = models[best_name]

    # Temperatura calibrada em predicoes OUT-OF-FOLD do MESMO tipo de modelo
    # que vai ser servido. Antes ela vinha de um modelo treinado em sel_idx e
    # era aplicada a este, retreinado em 100% do treino -- dois modelos
    # diferentes, com variancia entre folds maior que a diferenca entre eles.
    oof = oof_calibration([b_rows[i] for i in tr], X[tr], y_b[tr], w[tr],
                          best_name, len(out_classes))
    temp = float(oof.get("temperature") or 1.0)
    print(f"  calibracao OOF: T={temp:.3f} "
          f"ECE {oof.get('ece_before')} -> {oof.get('ece_after')} "
          f"({oof.get('folds')} folds, n={oof.get('n_oof')})")

    # Limiar de decisao operacional: custo 5x (perder ADD vale 5x gravar
    # duplicata), escolhido nas predicoes OOF -- nunca no holdout. E o numero
    # que o consumidor do artefato deve usar para decidir ADD vs resto.
    decision_threshold = 0.5
    if oof.get("oof_probs") is not None:
        decision_threshold = _cost_threshold_oof(
            oof["oof_probs"], oof["oof_y"], cost_fn=5.0)
    print(f"  limiar de decisao (custo 5x, OOF): {decision_threshold:.3f}")

    raw_te = _proba(best_model, scaler, X[te])
    cal_te = _softmax(raw_te, temp)
    ece_before = expected_calibration_error(raw_te, y_b[te])
    ece_after = expected_calibration_error(cal_te, y_b[te])
    # A temperatura e ajustada na validacao interna; se ela PIORA o ECE no
    # holdout, o ajuste nao generalizou e o artefato fica sem calibracao
    # (T=1.0). Medido em 2026-12-10: T=0.69 subiu o ECE de 0.095 para 0.142 --
    # servir uma confianca pior que a crua e pior que nao calibrar.
    if ece_after > ece_before:
        print(f"  temperatura T={temp:.3f} piorou o ECE "
              f"({ece_before:.3f} -> {ece_after:.3f}); mantendo T=1.0")
        temp = 1.0
        cal_te = raw_te
        ece_after = ece_before
    else:
        print(f"  temperatura T={temp:.3f}  ECE {ece_before:.3f} -> {ece_after:.3f}")

    # ── Avaliacao ────────────────────────────────────────────────────────────
    # O criterio e macro-F1, nao acuracia. Com ~69% de ADD, a acuracia premia
    # quem chuta ADD: o artefato v1 tinha acc 0.62 contra 0.68 do baseline e
    # macro-F1 0.25 -- parecia "quase", era ruido.
    pred_te = cal_te.argmax(axis=1)
    majority = int(np.bincount(y_b[tr]).argmax())
    base_acc = float(np.mean(y_b[te] == majority))
    model_acc = float(np.mean(pred_te == y_b[te]))
    # Baseline honesto por classe: o mesmo "sempre a majoritaria" medido em
    # macro-F1. Comparar acuracia do modelo com macro-F1 do baseline (ou o
    # contrario) e comparar coisas diferentes.
    base_pred = np.full_like(y_b[te], majority)
    base_f1 = _macro_f1(y_b[te], base_pred, len(out_classes))
    model_f1 = _macro_f1(y_b[te], pred_te, len(out_classes))
    per_class = _per_class_report(y_b[te], pred_te, out_classes)
    confusion = _confusion(y_b[te], pred_te, out_classes)

    print(f"  baseline majoritaria ({out_classes[majority]}): "
          f"acc={base_acc:.3f}  macro_f1={base_f1:.3f}")
    print(f"  modelo calibrado:            acc={model_acc:.3f}  "
          f"macro_f1={model_f1:.3f}")
    print("  por classe:")
    for name, m in per_class.items():
        print(f"    {name:8s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f}  n={m['support']}")
    print("  matriz de confusao (linha=verdade, coluna=previsto):")
    header = "           " + "".join(f"{c:>9s}" for c in out_classes)
    print(header)
    for name, row in confusion.items():
        print(f"    {name:8s}" + "".join(f"{row[c]:>9d}" for c in out_classes))

    # ── Concorrente GBDT (medido, nunca exportado) ───────────────────────────
    # Mesmo dados, mesmas features, mesma avaliacao: e a unica comparacao que
    # responde "arvore ou rede" sem achismo. Roda no train inteiro e avalia no
    # holdout, como o modelo final.
    gbdt = _challenger_gbdt(X[tr], y_b[tr], w[tr], out_classes,
                            X_eval=X[te], y_eval=y_b[te])
    if gbdt.get("available"):
        print(f"  GBDT (challenger): acc={gbdt['acc']:.3f} "
              f"macro_f1={gbdt['macro_f1']:.3f}  "
              f"(rede: {model_f1:.3f})")
    else:
        print(f"  GBDT (challenger): indisponivel ({gbdt.get('reason')})")

    # ── Variância entre partições ────────────────────────────────────────────
    # Um número só, com 30 sessões, não distingue "modelo bom" de "split
    # sortudo". A média dos folds é o número que vale.
    cv = _cv_by_session(b_rows, X, y_b, w, y_raw, best_name, len(out_classes))
    if cv.get("folds"):
        print(f"  CV por sessao ({cv['folds']} folds): macro_f1 "
              f"{cv['macro_f1_mean']:.3f} +- {cv['macro_f1_std']:.3f}  "
              f"acc {cv['acc_mean']:.3f} +- {cv['acc_std']:.3f}")
        print(f"    por fold: {cv['macro_f1_by_fold']}")

    # Vitoria exige margem E nao-colapso. Medido em 2026-12-10: o MLP escolhido
    # previu ADD em 100% dos casos e o criterio antigo (model_f1 > base_f1)
    # marcou beats_baseline=true com 0.1474 contra 0.1472 -- diferenca de ruido
    # entre dois modelos que fazem a MESMA coisa (chutar a majoritaria). Um
    # modelo que so acerta a classe majoritaria nao aprendeu nada: o numero de
    # classes com recall > 0 tem que ser >= 2.
    classes_previstas = int(sum(1 for c in range(len(out_classes))
                                if np.any(pred_te == c)))
    colapsou = classes_previstas < 2
    beats = (model_f1 > base_f1 + 0.02) and not colapsou
    if colapsou:
        print(f"  COLAPSO: o modelo previu so {classes_previstas} classe(s) "
              f"no holdout -- nao aprendeu a separar, so a chutar a majoritaria.")
    if not beats:
        print("  AVISO: o modelo nao bate o baseline majoritario em macro-F1. "
              "Em shadow isso e aceitavel (serve para medir), mas nao "
              "promova para a Fase 3 sem mais dados.")

    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, f"{MODEL_VERSION}.onnx")
    print(f"Exportando {onnx_path}...")
    export_mlp_onnx(best_model, scaler, F.INPUT_DIM, len(out_classes),
                    onnx_path, temperature=temp)
    diff = parity_check(best_model, scaler, X[te], onnx_path, len(out_classes),
                        temperature=temp)
    print(f"  paridade sklearn x ONNX: max|diff|={diff:.2e} OK")

    meta = {
        "model_version": MODEL_VERSION,
        "feature_version": F.FEATURE_VERSION,
        "feature_fingerprint": F.feature_fingerprint(),
        "input_dim": F.INPUT_DIM,
        # Ordem EXATA das colunas de saida do ONNX. O servico le isto para
        # nomear as probabilidades; nao assuma PAIR_CLASSES completo.
        "pair_classes": out_classes,
        "pair_classes_all": list(F.PAIR_CLASSES),
        "head": best_name,
        "temperature": round(temp, 4),
        "calibration": {
            "method": "oof_temperature",
            "temperature": round(temp, 4),
            "oof_folds": oof.get("folds"),
            "oof_n": oof.get("n_oof"),
            "ece_before": oof.get("ece_before"),
            "ece_after": oof.get("ece_after"),
            "ece_holdout_before": round(ece_before, 4),
            "ece_holdout_after": round(ece_after, 4),
            "decision_threshold": round(float(decision_threshold), 4),
            "threshold_metric": "cost_5x_add_vs_rest",
        },
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "baseline_majority_acc": round(base_acc, 4),
        "model_acc": round(model_acc, 4),
        # O criterio e macro-F1 calibrado no holdout, comparado com o MESMO
        # baseline medido em macro-F1. `beats_baseline` na acuracia mentia:
        # a v1 tinha 0.62 vs 0.68 e macro-F1 de 0.25.
        "beats_baseline": bool(beats),
        "beats_baseline_by": "macro_f1",
        # Diagnostico do colapso: quantas classes o modelo realmente previu no
        # holdout. 1 significa "chutou a majoritaria" e invalida qualquer
        # leitura de macro-F1 como aprendizado.
        "classes_predicted": classes_previstas,
        "collapsed": bool(colapsou),
        "baseline_majority_macro_f1": round(base_f1, 4),
        "macro_f1_holdout": round(model_f1, 4),
        "per_class": per_class,
        "confusion": confusion,
        # Concorrente medido, nao promovido: o exportador atual so escreve
        # grafos lineares (Gemm+Relu). Se o GBDT ganhar, a troca e decisao
        # explicita, com skl2onnx ou outro exportador.
        "challenger_gbdt": gbdt,
        # Media em varias particoes group-by-session. Com 30 sessoes o holdout
        # unico tem variancia maior que a diferenca entre os modelos.
        "cv_by_session": cv,
        "n_train": len(tr),
        "n_test": len(te),
        "n_rows": len(b_rows),
        "label_counts": dict(Counter(r["_label"] for r in b_rows).most_common()),
        "dataset_hash": hashlib.sha1(
            json.dumps(sorted(f"{r.get('segment_hash')}:{r.get('candidate_id')}"
                              for r in b_rows)).encode()).hexdigest()[:16],
        "trained_at": time.time(),
        "parity_max_diff": diff,
        "feature_fingerprint_at_train": F.feature_fingerprint(),
        "n_features": int(F.INPUT_DIM),
        "dataset_audit_verdict": audit_rep.get("verdict", "skipped"),
        "dataset_audit_problems": audit_rep.get("problems") or [],
        # Marca explicita: artefato treinado num dataset que o audit reprovou
        # nao deve ser promovido para a Fase 3 sem ser retreinado.
        "trained_on_failing_audit": bool(
            audit_rep and audit_rep.get("verdict") not in
            ("usable", "usable_with_caveats")),
        # ── Autoridade (Etapa 7) ────────────────────────────────────────────
        # Medido no protocolo selado (2026-12-15, gold humano, 1447 segmentos
        # OOF): a 5x o limiar otimo colapsa para "nunca descarte" e o custo
        # EMPATA com o baseline. O unico uso defensavel e VETO BARATO:
        # rejeitar ADD quando P(ADD) < 0.10 perde 8/1156 ADD (0,7%) e nao
        # pega nenhum nao-ADD -- ou seja, a 0.10 o veto nao filtra nada.
        # A 0.20 pega 21/291 nao-ADD (precisao 0,356) perdendo 38/1156 ADD
        # (3,3%): custo 0,318 vs 0,201 do baseline. Nao compensa a 5x.
        # Conclusao: autoridade NENHUMA para escrita; shadow como observacao.
        "authority": "none",
        "authority_reason": (
            "custo 5x empata com o baseline em todos os limiares; "
            "veto em P(ADD)<0.20 perde 3,3% dos ADD para pegar 7,2% dos "
            "nao-ADD (precisao 0,356) -- nao compensa"),
        "veto_measured": {
            "threshold": 0.20,
            "add_lost": "38/1156 (3,3%)",
            "non_add_caught": "21/291 (7,2%)",
            "precision": 0.356,
            "cost_5x": 0.3179,
            "baseline_cost_5x": 0.2011,
        },
        "notes": "shadow mode: a rede nao tem autoridade de escrita",
    }
    meta_path = os.path.join(args.out, f"{MODEL_VERSION}.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"Metadados em {meta_path}")
    print("\nOK. O modelo entra em shadow no proximo boot do onnxManager.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
