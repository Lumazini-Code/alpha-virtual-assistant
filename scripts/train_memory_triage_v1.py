#!/usr/bin/env python3
"""Treino da fatia v1 (encoder barato) + CV group-by-session.

Valida a estrutura completa do plano sem o LFM2.5-Encoder-350M: tokens
hasheados, 2 blocos, cabeca de acao (3 logits) e cabeca de ponteiro.
Metricas por fold: matriz de confusao, ADD perdido sob custo assimetrico
(5x), limiar calibrado no treino do fold, e ponteiro (P@1/R@5) contra o
baseline de cosine. A avaliacao usa so rotulos duros/gold; o gate entra
no treino com peso 0,6.

Uso:
    .venv-triage/bin/python scripts/train_memory_triage_v1.py --epochs 30
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_ROOT / "Modules"))
sys.path.insert(0, str(_ROOT / "Modules" / "memory"))

from memory_triage_seq import (  # noqa: E402
    ACTION_CLASSES, audit_counts, build_episodes, encode_episode,
    find_memory_dbs, find_session_db, sequence_fingerprint, split_grouped,
)
from memory_triage_cache import encode_episode_cached, read_manifest  # noqa: E402
from memory_triage_model import (  # noqa: E402
    TriageSeqModel, collate, collate_cached, predict, triage_loss,
)

COST_FN = 5.0
EVAL_SOURCES = {"hard", "gold"}


def load_episodes(data_path: str) -> list[dict]:
    if data_path:
        path = Path(data_path)
        if path.is_file():
            return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    dbs = find_memory_dbs()
    if not dbs:
        raise SystemExit("Nenhum ava_memory.db encontrado.")
    return build_episodes(dbs, find_session_db())


def _class_weights(labels: list[int]) -> torch.Tensor:
    counts = collections.Counter(labels)
    total = sum(counts.values()) or 1
    weights = []
    for i in range(len(ACTION_CLASSES)):
        freq = counts.get(i, 0) / total
        weights.append(1.0 / math.sqrt(freq) if freq > 0 else 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def _episode_len(e: dict) -> int:
    if "token_ids" in e:
        return len(e["token_ids"])
    return sum(int(a.shape[0]) for a in e.get("embs") or [])


def _make_batches(encoded: list[dict], order: list[int], batch_size: int,
                  bucket_window: int, rng: random.Random) -> list[list[dict]]:
    """Lotes embaralhados; com bucketing, ordena por comprimento em janelas.

    Batch aleatorio carrega ~52% de padding (medido); ordenar por
    comprimento dentro de janelas derruba para ~8% sem mudar o modelo nem
    a ordem media dos lotes (a ordem dos batches e reshuffleada).
    bucket_window=0 desliga.
    """
    idx = list(order)
    if bucket_window and bucket_window > 0:
        grouped: list[int] = []
        for i in range(0, len(idx), bucket_window):
            window = idx[i:i + bucket_window]
            window.sort(key=lambda j: _episode_len(encoded[j]))
            grouped.extend(window)
        idx = grouped
    batches = [[encoded[j] for j in idx[i:i + batch_size]]
               for i in range(0, len(idx), batch_size)]
    if bucket_window:
        rng.shuffle(batches)
    return batches


def _train_fold(train_eps: list[dict], encoded_tr: list[dict], args, seed: int) -> TriageSeqModel:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    use_es = bool(getattr(args, "early_stop", True)) and len(encoded_tr) >= 20
    val_idx: list[int] = []
    if use_es:
        # Validacao interna por sessao: 1 de 10 folds (~10%) nunca treina os
        # pesos; serve para parada antecipada e para calibrar o limiar fora
        # da amostra (o limiar in-sample era o modo de falha das fatias).
        inner = split_grouped(train_eps, seed=seed, n_folds=10)
        val_idx = [i for i, f in enumerate(inner) if f == 0]
        if not val_idx or len(val_idx) >= len(encoded_tr):
            use_es = False
            val_idx = []
    train_idx = [i for i in range(len(encoded_tr)) if i not in set(val_idx)]
    binary = bool(getattr(args, "binary_action", False))
    labels: list[int] = []
    for i in train_idx:
        for l in encoded_tr[i]["action_labels"]:
            if l >= 0:
                labels.append(0 if (binary and l == 2) else l)
    class_weights = _class_weights(labels)
    model = TriageSeqModel(
        vocab_size=args.vocab, d_model=args.d_model, n_blocks=args.blocks,
        n_heads=args.heads, dropout=args.dropout,
        encoder_dim=args.encoder_dim or None)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    patience = int(getattr(args, "patience", 5) or 5)
    best_loss, best_state, bad = float("inf"), None, 0
    bucket_window = int(getattr(args, "bucket_window", 0) or 0)

    encoded_train = [encoded_tr[i] for i in train_idx]
    for epoch in range(args.epochs):
        model.train()
        rng = random.Random(seed * 1000 + epoch)
        order = list(range(len(encoded_train)))
        rng.shuffle(order)
        batches = _make_batches(encoded_train, order, args.batch, bucket_window, rng)
        total = 0.0
        for chunk in batches:
            batch = collate_cached(chunk) if args.encoder == "cached" else collate(chunk)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            losses = triage_loss(out, batch, class_weights=class_weights,
                                 ptr_weight=args.ptr_weight, binary_action=binary)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(losses["loss"].detach())

        val_msg = ""
        if use_es:
            model.eval()
            val_total, val_n = 0.0, 0
            with torch.no_grad():
                val_enc = [encoded_tr[i] for i in val_idx]
                for i in range(0, len(val_enc), args.batch):
                    chunk = val_enc[i:i + args.batch]
                    batch = collate_cached(chunk) if args.encoder == "cached" else collate(chunk)
                    out = model(batch)
                    val_total += float(triage_loss(
                        out, batch, class_weights=class_weights,
                        ptr_weight=args.ptr_weight,
                        binary_action=binary)["loss"].detach())
                    val_n += 1
            val_loss = val_total / max(1, val_n)
            val_msg = f" val={val_loss:.4f}"
            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    epoch {epoch + 1}/{args.epochs} "
                  f"loss={total / max(1, len(batches)):.4f}{val_msg}", flush=True)

    if use_es and best_state is not None:
        model.load_state_dict(best_state)
        model.val_encoded = [encoded_tr[i] for i in val_idx]
        print(f"    parada/restauracao: melhor val={best_loss:.4f}", flush=True)
    else:
        model.val_encoded = None
    return model


def _cost_threshold(p_add: list[float], is_add: list[int]) -> float:
    best_t, best_cost = 0.5, float("inf")
    for k in range(2, 99):
        t = k / 100.0
        fn = sum(1 for p, y in zip(p_add, is_add) if y == 1 and p < t)
        fp = sum(1 for p, y in zip(p_add, is_add) if y == 0 and p >= t)
        cost = (COST_FN * fn + fp) / max(1, len(is_add))
        if cost < best_cost:
            best_t, best_cost = t, cost
    return best_t


def _bin_probs(probs) -> float:
    denom = float(probs[0]) + float(probs[1])
    return float(probs[0]) / denom if denom > 0 else 0.5


def _eval_fold(model: TriageSeqModel, episodes: list[dict], encoded: list[dict],
               train_encoded: list[dict], encoder: str = "hash",
               binary_action: bool = False, pointer: str = "learned") -> dict:
    preds = predict(model, encoded, encoder=encoder)
    # Limiar calibrado FORA da amostra quando ha validacao interna
    # (model.val_encoded); senao, nas predicoes do treino (legado).
    cal_encoded = getattr(model, "val_encoded", None) or train_encoded
    cal_preds = predict(model, cal_encoded, encoder=encoder)

    add_idx = ACTION_CLASSES.index("ADD")
    merge_idx = ACTION_CLASSES.index("MERGE")
    disc_idx = ACTION_CLASSES.index("DISCARD")
    threshold = 0.5
    ptr_threshold = 0.5

    def _cal_rows():
        for e, p in zip(cal_encoded, cal_preds):
            sources = e.get("label_sources") or []
            for si, lab in enumerate(e["action_labels"]):
                if lab < 0:
                    continue
                if sources and si < len(sources) and sources[si] not in EVAL_SOURCES:
                    continue
                yield e, p, si, lab

    if binary_action:
        def _decide(p, si, thr_ptr: float, thr_add: float) -> int:
            ptr = p["ptr_probs"][si]
            if ptr and max(ptr) >= thr_ptr:
                return merge_idx
            return add_idx if _bin_probs(p["action_probs"][si]) >= thr_add else disc_idx

        # Varredura conjunta dos dois limiares minimizando o custo 5x no
        # conjunto de calibracao (limiar do ponteiro por F1-por-par colapsa:
        # probs difusas do ponteiro marcavam quase tudo como MERGE).
        cal_rows = []
        for e, p, si, lab in _cal_rows():
            # Confianca de MERGE vem da cabeca de ACAO, nao do max do ponteiro:
            # com softmax sobre candidatos, max(ptr) e ~1/C e nao significa
            # "este segmento funde". O ponteiro so escolhe QUAL candidato.
            cal_rows.append((lab, _bin_probs(p["action_probs"][si]),
                             float(p["action_probs"][si][merge_idx])))
        best_cost = float("inf")
        for thr_ptr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
            for k in range(2, 99, 2):
                t = k / 100.0
                fn = fp = 0
                for lab, pa, mp in cal_rows:
                    pred = merge_idx if mp >= thr_ptr else (add_idx if pa >= t else disc_idx)
                    if lab == add_idx and pred != add_idx:
                        fn += 1
                    elif lab != add_idx and pred == add_idx:
                        fp += 1
                cost = (COST_FN * fn + fp) / max(1, len(cal_rows))
                if cost < best_cost:
                    best_cost, ptr_threshold, threshold = cost, thr_ptr, t
    else:
        tr_p: list[float] = []
        tr_y: list[int] = []
        for e, p, si, lab in _cal_rows():
            tr_p.append(p["action_probs"][si][0])
            tr_y.append(1 if lab == 0 else 0)
        threshold = _cost_threshold(tr_p, tr_y)

    confusion = [[0] * 3 for _ in range(3)]
    corr = 0
    n_eval = 0
    fn_arg = fp_arg = 0
    fn_thr = fp_thr = 0
    base_correct = 0
    ptr_hit1 = ptr_r5 = 0.0
    ptr_mrr = cos_mrr = 0.0
    ptr_n = 0
    cos_hit1 = cos_r5 = 0.0

    for ep, e, p in zip(episodes, encoded, preds):
        for si, seg in enumerate(ep["segments"]):
            lab_name = seg.get("action")
            if lab_name not in ACTION_CLASSES or seg.get("label_source") not in EVAL_SOURCES:
                continue
            true = ACTION_CLASSES.index(lab_name)
            probs = p["action_probs"][si]
            if binary_action:
                pred = _decide(p, si, ptr_threshold, threshold)
                pred_arg = _decide(p, si, 0.5, 0.5)
            else:
                pred = max(range(3), key=lambda i: probs[i])
                pred_arg = pred
            confusion[true][pred] += 1
            n_eval += 1
            corr += int(pred_arg == true)
            is_add = true == add_idx
            if is_add and pred_arg != add_idx:
                fn_arg += 1
            if not is_add and pred_arg == add_idx:
                fp_arg += 1
            if binary_action:
                if is_add and pred != add_idx:
                    fn_thr += 1
                if not is_add and pred == add_idx:
                    fp_thr += 1
            else:
                if is_add and probs[add_idx] < threshold:
                    fn_thr += 1
                if not is_add and probs[add_idx] >= threshold:
                    fp_thr += 1
            base_correct += int(is_add)
            if lab_name == "MERGE" and seg.get("pointer_targets"):
                targets = set(seg["pointer_targets"])
                # Mede SEMPRE os dois rankings (aprendido e cosine), mesmo
                # quando o artefato declara cosine: e a comparacao que
                # justifica a escolha.
                ptr = p["ptr_probs"][si]
                if ptr:
                    top1 = max(range(len(ptr)), key=lambda i: ptr[i])
                    top5 = sorted(range(len(ptr)), key=lambda i: -ptr[i])[:5]
                    ptr_hit1 += int(top1 in targets)
                    ptr_r5 += len(set(top5) & targets) / len(targets)
                    # MRR: 1/posicao do primeiro alvo no ranking previsto.
                    rank_ptr = next((i + 1 for i, ci in enumerate(
                        sorted(range(len(ptr)), key=lambda i: -ptr[i]))
                        if ci in targets), None)
                    if rank_ptr:
                        ptr_mrr += 1.0 / rank_ptr
                    scores = e["candidate_scores"][:len(ptr)]
                    clean = [(s if s is not None else -2.0) for s in scores]
                    ctop1 = max(range(len(clean)), key=lambda i: clean[i])
                    ctop5 = sorted(range(len(clean)), key=lambda i: -clean[i])[:5]
                    cos_hit1 += int(ctop1 in targets)
                    cos_r5 += len(set(ctop5) & targets) / len(targets)
                    rank_cos = next((i + 1 for i, ci in enumerate(
                        sorted(range(len(clean)), key=lambda i: -clean[i]))
                        if ci in targets), None)
                    if rank_cos:
                        cos_mrr += 1.0 / rank_cos
                    ptr_n += 1

    n_add = sum(confusion[add_idx])
    cost_arg = (COST_FN * fn_arg + fp_arg) / max(1, n_eval)
    cost_thr = (COST_FN * fn_thr + fp_thr) / max(1, n_eval)
    cost_base = (n_eval - base_correct) / max(1, n_eval)  # sempre ADD: FP = nao-ADD
    return {
        "n_eval": n_eval,
        "acc_argmax": round(corr / n_eval, 4) if n_eval else 0.0,
        "acc_baseline_always_add": round(base_correct / n_eval, 4) if n_eval else 0.0,
        "confusion_true_rows": {
            ACTION_CLASSES[i]: dict(zip(ACTION_CLASSES, confusion[i])) for i in range(3)
        },
        "threshold": threshold,
        "decision_rule": "binary_pointer" if binary_action else "argmax",
        "ptr_threshold": ptr_threshold if binary_action else None,
        "add_lost_rate_argmax": round(fn_arg / n_add, 4) if n_add else 0.0,
        "false_add_rate_argmax": round(fp_arg / max(1, n_eval - n_add), 4),
        "add_lost_rate_thr": round(fn_thr / n_add, 4) if n_add else 0.0,
        "cost_argmax": round(cost_arg, 4),
        "cost_thr": round(cost_thr, 4),
        "cost_baseline_always_add": round(cost_base, 4),
        "pointer": {
            "n_merge": ptr_n,
            "hit1": round(ptr_hit1 / ptr_n, 4) if ptr_n else 0.0,
            "recall5": round(ptr_r5 / ptr_n, 4) if ptr_n else 0.0,
            "mrr": round(ptr_mrr / ptr_n, 4) if ptr_n else 0.0,
            "cosine_hit1": round(cos_hit1 / ptr_n, 4) if ptr_n else 0.0,
            "cosine_recall5": round(cos_r5 / ptr_n, 4) if ptr_n else 0.0,
            "cosine_mrr": round(cos_mrr / ptr_n, 4) if ptr_n else 0.0,
        },
    }


def _mean_std(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {"mean": round(mean, 4), "std": round(math.sqrt(var), 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="",
                    help="JSONL exportado (padrao: montar dos bancos)")
    ap.add_argument("--encoder", choices=("hash", "cached"), default="hash",
                    help="hash = fatia barata; cached = LFM precomputado")
    ap.add_argument("--cache-dir",
                    default=os.getenv("AVA_TRIAGE_CACHE_DIR",
                                      "Modules/memory/models/encoder_cache"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bucket-window", type=int, default=64,
                    help="janela do batching por comprimento (0 = aleatorio puro)")
    ap.add_argument("--threads", type=int, default=0,
                    help="threads do torch (0 = padrao da maquina)")
    ap.add_argument("--only-fold", type=int, default=-1,
                    help="roda so este fold (diagnostico rapido)")
    ap.add_argument("--train-sources", default="hard,gold",
                    help="fontes de rotulo que entram no treino (virgula)")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="desliga parada antecipada por validacao interna")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--binary-action", action="store_true",
                    help="acao binaria ADD/DISCARD; MERGE decidido pelo ponteiro")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--ptr-weight", type=float, default=1.0)
    # Ranking de candidatos. Medido em 2026-12-15 com perda softmax CE sobre
    # candidatos (a BCE por candidato anterior era pior ainda): Hit@1 0,238 vs
    # 0,342 da cosine, MRR 0,471 vs 0,510. O ponteiro aprendido so ganha em
    # recall@5 (0,698 vs 0,652), o que nao paga a complexidade. Default cosine;
    # 'learned' fica para experimento.
    ap.add_argument("--pointer", choices=("cosine", "learned"), default="cosine")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="Modules/memory/models/triage_v1_slice_report.json")
    ap.add_argument("--save-model", default="",
                    help="salva o modelo do ultimo fold (.pt)")
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.threads and args.threads > 0:
        torch.set_num_threads(args.threads)
    episodes = load_episodes(args.data)
    usable = [e for e in episodes if e["segments"] and e["candidates"]]
    print(f"Episodios: {len(episodes)} (com candidatos: {len(usable)})")
    audit = audit_counts(episodes)
    print(json.dumps(audit, indent=2, ensure_ascii=False))

    folds = split_grouped(episodes, seed=args.seed, n_folds=args.folds)
    fold_of = {id(ep): f for ep, f in zip(episodes, folds)}

    encoder_version = ""
    args.encoder_dim = 0
    if args.encoder == "cached":
        manifest = read_manifest(args.cache_dir)
        encoder_version = manifest.get("encoder_version") or ""
        args.encoder_dim = int(manifest.get("dim") or 0)
        if not encoder_version or not args.encoder_dim:
            raise SystemExit(
                f"Cache sem manifest valido em {args.cache_dir}: "
                "rode scripts/precompute_triage_embeddings.py antes.")
        encoded_all = {}
        n_missing = 0
        for ep in usable:
            enc = encode_episode_cached(ep, args.cache_dir, encoder_version,
                                        max_tokens=args.max_tokens,
                                        dim_fallback=args.encoder_dim)
            n_missing += enc["n_missing"]
            encoded_all[id(ep)] = enc
        print(f"Encoder cached: {encoder_version} dim={args.encoder_dim} "
              f"textos sem cache={n_missing}")
    else:
        encoded_all = {id(ep): encode_episode(ep, args.vocab, args.max_tokens)
                       for ep in usable}

    # Fontes fora do treino viram label -1 (ignoradas na perda): o gate e
    # rotulo fraco de outro processo decisorio e enviesa para ADD.
    args.early_stop = not args.no_early_stop
    train_sources = {s.strip() for s in args.train_sources.split(",") if s.strip()}
    n_filtered = 0
    for ep in usable:
        enc = encoded_all[id(ep)]
        sources = enc.get("label_sources") or []
        for si, src in enumerate(sources):
            if src not in train_sources and enc["action_labels"][si] >= 0:
                enc["action_labels"][si] = -1
                enc["action_weights"][si] = 0.0
                n_filtered += 1
    # Ranking de candidatos: cosine por padrao. Com --pointer cosine o
    # ponteiro aprendido nao e treinado (ptr_weight=0) e o ranking reportado
    # e o da cosine -- que venceu Hit@1 e MRR no protocolo selado.
    if args.pointer == "cosine":
        args.ptr_weight = 0.0
    print(f"Fontes de treino: {sorted(train_sources)} "
          f"(segmentos filtrados: {n_filtered}); "
          f"parada antecipada: {args.early_stop} (patience={args.patience}); "
          f"ranking={args.pointer}",
          flush=True)

    fold_reports = []
    last_model = None
    fold_ids = [args.only_fold] if args.only_fold >= 0 else list(range(args.folds))
    for fold in fold_ids:
        test_eps = [e for e in usable if fold_of[id(e)] == fold]
        train_eps = [e for e in usable if fold_of[id(e)] != fold]
        if not test_eps or not train_eps:
            print(f"fold {fold}: vazio, pulando")
            continue
        print(f"\nfold {fold}: treino={len(train_eps)} teste={len(test_eps)}")
        model = _train_fold(train_eps, [encoded_all[id(e)] for e in train_eps],
                            args, seed=args.seed + fold * 101)
        last_model = model
        report = _eval_fold(model, test_eps,
                            [encoded_all[id(e)] for e in test_eps],
                            [encoded_all[id(e)] for e in train_eps],
                            encoder=args.encoder,
                            binary_action=bool(args.binary_action))
        report["fold"] = fold
        fold_reports.append(report)
        print(f"  acc={report['acc_argmax']} (base={report['acc_baseline_always_add']}) "
              f"custo thr={report['cost_thr']} base={report['cost_baseline_always_add']} "
              f"ptrHit1={report['pointer']['hit1']} cosHit1={report['pointer']['cosine_hit1']}")

    won = sum(1 for r in fold_reports if r["cost_thr"] < r["cost_baseline_always_add"])
    aggregate = {
        "acc_argmax": _mean_std([r["acc_argmax"] for r in fold_reports]),
        "cost_thr": _mean_std([r["cost_thr"] for r in fold_reports]),
        "cost_baseline_always_add": _mean_std([r["cost_baseline_always_add"] for r in fold_reports]),
        "add_lost_rate_thr": _mean_std([r["add_lost_rate_thr"] for r in fold_reports]),
        "pointer_choice": args.pointer,
        "pointer_hit1": _mean_std([r["pointer"]["hit1"] for r in fold_reports]),
        "pointer_recall5": _mean_std([r["pointer"]["recall5"] for r in fold_reports]),
        "pointer_mrr": _mean_std([r["pointer"]["mrr"] for r in fold_reports]),
        "pointer_cosine_hit1": _mean_std([r["pointer"]["cosine_hit1"] for r in fold_reports]),
        "pointer_cosine_recall5": _mean_std([r["pointer"]["cosine_recall5"] for r in fold_reports]),
        "pointer_cosine_mrr": _mean_std([r["pointer"]["cosine_mrr"] for r in fold_reports]),
        "folds_won_vs_always_add": won,
        "folds": len(fold_reports),
    }
    verdict = "stage1" if won >= 4 else ("weak" if won >= 3 else "none")
    full = {
        "config": vars(args),
        "encoder_version": encoder_version or None,
        "audit": audit,
        "sequence_fingerprint": sequence_fingerprint(args.vocab, args.max_tokens),
        "folds": fold_reports,
        "aggregate": aggregate,
        "authority": verdict,
        "elapsed_s": round(time.time() - t0, 1),
        "notes": "fatia com encoder barato; historico com sequence_reduced=1; "
                 "avaliacao so em rotulos duros/gold",
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRelatorio: {out_path}")
    print(f"Agregado: {json.dumps(aggregate, ensure_ascii=False)}")
    print(f"Autoridade (fatia): {verdict}")

    if args.save_model and last_model is not None:
        torch.save({"state_dict": last_model.state_dict(), "config": vars(args)},
                   args.save_model)
        print(f"Modelo (ultimo fold): {args.save_model}")
    return 0 if fold_reports else 1


if __name__ == "__main__":
    raise SystemExit(main())
