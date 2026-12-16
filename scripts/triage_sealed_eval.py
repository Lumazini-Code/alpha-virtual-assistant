#!/usr/bin/env python3
"""Protocolo selado da triagem (Etapa 3). Compara sempre-ADD, cosine,
logistica por segmento, MLP por par e rede sequencial sob o mesmo protocolo:
holdout selado por manifesto (~20% das sessoes), CV agrupado repetido no
restante (grupo = sessao + segment_hash), limiar dentro do fold de treino,
metricas por classe (confusao, P/R/F1, curva PR, custo 1x/2x/5x).

Uso: --seal | --cv | --final (toca o holdout uma vez)
"""
from __future__ import annotations
import argparse, collections, hashlib, json, os, random, sys, time
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT); sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "Modules", "memory"))
from Modules.memory import memory_triage_features as F
from Modules.memory import memory_triage_seq as SEQ
import train_memory_triage_segment as SEG
MANIFEST_PATH = os.path.join(_ROOT, "Modules", "memory", "models", "triage_sealed_holdout.json")
REPORT_PATH = os.path.join(_ROOT, "Modules", "memory", "models", "triage_sealed_eval_report.json")
COSTS = (1.0, 2.0, 5.0)

def _group_folds(keys, hashes, seed, n_folds, episodes=None):
    """Delega ao split do modulo quando ha episodios (estratifica a classe
    rara). A implementacao local abaixo fica so como fallback para quando o
    chamador passa apenas chaves/hashes."""
    if episodes is not None:
        return SEQ.split_grouped(episodes, seed=seed, n_folds=n_folds)
    n = len(keys); parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    by_s = {}; by_h = {}
    for i in range(n):
        if keys[i] in by_s: union(i, by_s[keys[i]])
        else: by_s[keys[i]] = i
        h = hashes[i]
        if h:
            if h in by_h: union(i, by_h[h])
            else: by_h[h] = i
    groups = collections.defaultdict(list)
    for i in range(n): groups[find(i)].append(i)
    gk = list(groups); rng = random.Random(seed); rng.shuffle(gk)
    gk.sort(key=lambda k: -len(groups[k]))
    fold_of = [0]*n; sizes = [0]*n_folds
    for k in gk:
        f = min(range(n_folds), key=lambda j: sizes[j])
        for i in groups[k]: fold_of[i] = f
        sizes[f] += len(groups[k])
    return fold_of

def _pr_ap(y, p):
    if len(set(y.tolist())) < 2 or y.sum() == 0: return float("nan")
    order = np.argsort(-p, kind="mergesort"); ys = y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1-ys)
    prec = tp/np.maximum(tp+fp, 1); rec = tp/max(1.0, float(y.sum()))
    ap = 0.0; prev = 0.0
    for pr, rc in zip(prec.tolist(), rec.tolist()):
        ap += pr*(rc-prev); prev = rc
    return float(ap)

def _costs(y, pred):
    fn = int(np.sum((y==1)&(pred==0))); fp = int(np.sum((y==0)&(pred==1)))
    out = {f"cost_{c:g}x": round((c*fn+fp)/max(1,len(y)),4) for c in COSTS}
    out["add_lost_rate"] = round(fn/max(1,int(y.sum())),4); return out

def _report_binary(y, p, thr):
    pred = (p>=thr).astype(int)
    tp=int(np.sum((y==1)&(pred==1))); tn=int(np.sum((y==0)&(pred==0)))
    fp=int(np.sum((y==0)&(pred==1))); fn=int(np.sum((y==1)&(pred==0)))
    prec=tp/(tp+fp) if tp+fp else 0.0; rec=tp/(tp+fn) if tp+fn else 0.0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0.0
    pd_=tn/(tn+fn) if tn+fn else 0.0; rd=tn/(tn+fp) if tn+fp else 0.0
    fd=2*pd_*rd/(pd_+rd) if pd_+rd else 0.0
    rep={"n":int(len(y)),"threshold":round(float(thr),4),
      "confusion":{"tp":tp,"tn":tn,"fp":fp,"fn":fn},
      "precision_add":round(prec,4),"recall_add":round(rec,4),"f1_add":round(f1,4),
      "precision_discard":round(pd_,4),"recall_discard":round(rd,4),"f1_discard":round(fd,4),
      "ap_add":round(_pr_ap(y,p),4),
      "auc_add":round(SEG._auc(p,y),4) if len(set(y.tolist()))>1 else None}
    rep.update(_costs(y,pred)); return rep

def _agg(reps, keys):
    out={}
    for k in keys:
        vals=[float(r[k]) for r in reps if r.get(k) is not None and not (isinstance(r.get(k),float) and np.isnan(r.get(k)))]
        if vals: out[k]={"mean":round(float(np.mean(vals)),4),"std":round(float(np.std(vals)),4),"n_folds":len(vals)}
    return out

def _cost_threshold(p,y,fn_cost):
    best_t,best=0.5,float("inf")
    for t in np.linspace(0.02,0.98,97):
        pred=(p>=t).astype(int)
        fn=int(np.sum((y==1)&(pred==0))); fp=int(np.sum((y==0)&(pred==1)))
        c=(fn_cost*fn+fp)/max(1,len(y))
        if c<best: best,best_t=c,float(t)
    return best_t

def _load_episodes():
    dbs=SEQ.find_memory_dbs()
    if not dbs: raise SystemExit("Nenhum ava_memory.db encontrado.")
    eps=SEQ.build_episodes(dbs, SEQ.find_session_db())
    return eps, SEQ.audit_counts(eps)

def _dataset_hash(eps):
    h=hashlib.sha1()
    for ep in eps:
        h.update((ep.get("episode_id") or "").encode())
        for s in ep.get("segments") or []:
            h.update((s.get("hash") or "").encode()); h.update((s.get("action") or "").encode())
    return h.hexdigest()[:16]

def _segment_rows(eps):
    out=[]
    for ep in eps:
        for s in ep.get("segments") or []:
            if not s.get("action") or s.get("excluded_reason"): continue
            out.append({"db":ep.get("db") or "","session_id":ep.get("session_id") or "",
              "hash":s.get("hash") or "","action":s["action"],
              "weight":float(s.get("weight") or 0.0),
              "candidates":ep.get("candidates") or [],"segment":s})
    return out

def _seal(eps,frac=0.2,seed=13):
    keys=sorted({(ep.get("db") or "",ep.get("session_id") or "") for ep in eps})
    rng=random.Random(seed); sh=list(keys); rng.shuffle(sh)
    hold=sorted(sh[:max(1,int(round(len(keys)*frac)))])
    m={"dataset_hash":_dataset_hash(eps),"seed":seed,"frac":frac,
       "holdout_sessions":[list(k) for k in hold],"n_sessions_total":len(keys),
       "sealed_at":time.time(),
       "note":"Holdout selado Etapa 3: nao usar em decisao de modelo/limiar. --final toca uma vez."}
    Path(MANIFEST_PATH).parent.mkdir(parents=True,exist_ok=True)
    Path(MANIFEST_PATH).write_text(json.dumps(m,indent=2,ensure_ascii=False),encoding="utf-8")
    return m

def _load_manifest(eps):
    if not Path(MANIFEST_PATH).is_file(): raise SystemExit(f"Manifesto ausente: {MANIFEST_PATH} (rode --seal).")
    m=json.loads(Path(MANIFEST_PATH).read_text(encoding="utf-8"))
    cur=_dataset_hash(eps)
    if cur!=m.get("dataset_hash"): raise SystemExit(f"Selo quebrado: {cur} != {m.get('dataset_hash')}. Re-sele.")
    return m

def _has_sklearn():
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        return False

def _fit_logreg(Xtr,ytr,wtr,seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc=StandardScaler().fit(Xtr)
    lr=LogisticRegression(C=0.05,max_iter=3000,class_weight="balanced",random_state=seed)
    lr.fit(sc.transform(Xtr),ytr,sample_weight=wtr); return sc,lr

def _fit_mlp(Xtr,ytr,wtr,seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    sc=StandardScaler().fit(Xtr)
    mlp=MLPClassifier(hidden_layer_sizes=(32,),activation="relu",solver="adam",
        max_iter=600,random_state=seed,early_stopping=True,n_iter_no_change=20,
        validation_fraction=0.15,alpha=1e-2)
    mlp.fit(sc.transform(Xtr),ytr,sample_weight=wtr); return sc,mlp

def _proba2(model,scaler,X):
    p=model.predict_proba(scaler.transform(X)); cl=list(model.classes_)
    return p[:,cl.index(1)] if 1 in cl else np.zeros(len(X))

def _cosine_scores(segs):
    out=[]
    for r in segs:
        sc=[float(c.get("score") or 0.0) for c in r["candidates"] if c.get("score") is not None]
        out.append(max(sc) if sc else 0.0)
    return np.asarray(out,dtype=np.float64)

def _segment_X(segs):
    rows=[]
    for r in segs:
        s=r["segment"]; cands=r["candidates"]
        top=max(cands,key=lambda c: float(c.get("score") or 0.0)) if cands else {}
        rows.append({"cosine":float(top.get("score") or 0.0),"cross_encoder_score":None,
          "used_in_answer":int(top.get("used_in_answer") or 0),"rank":top.get("rank"),
          "candidate_created_at":top.get("created_at"),"created_at":s.get("created_at"),
          "role":s.get("role") or "user","n_chars":len(s.get("text") or ""),
          "has_deictic":0,"segment_index":s.get("index") or 0,"attempt_index":0,
          "n_candidates":len(cands) or None,"candidate_text_snapshot":top.get("text") or ""})
    return np.vstack([F.scalar_block(r) for r in rows]).astype(np.float32)

def _eval_binary(segs,folds,models,seed):
    y=np.asarray([1 if r["action"]=="ADD" else 0 for r in segs])
    w=np.asarray([r["weight"] for r in segs],dtype=np.float32)
    X=_segment_X(segs) if ("logreg" in models or "mlp" in models) else None
    cos=_cosine_scores(segs)
    reps={m:[] for m in models}
    for f in sorted(set(folds)):
        tr=np.asarray([i for i,x in enumerate(folds) if x!=f])
        te=np.asarray([i for i,x in enumerate(folds) if x==f])
        if len(tr)<40 or len(te)<15 or len(set(y[tr].tolist()))<2: continue
        if "always_add" in reps: reps["always_add"].append(_report_binary(y[te],np.ones(len(te)),0.5))
        if "cosine" in reps:
            thr=_cost_threshold(cos[tr],y[tr],5.0)
            reps["cosine"].append(_report_binary(y[te],cos[te],thr))
        if X is not None and len(set(y[te].tolist()))>1:
            for name,fit in (("logreg",_fit_logreg),("mlp",_fit_mlp)):
                if name not in reps: continue
                try:
                    sc,model=fit(X[tr],y[tr],w[tr],seed+f)
                    thr=_cost_threshold(_proba2(model,sc,X[tr]),y[tr],5.0)
                    reps[name].append(_report_binary(y[te],_proba2(model,sc,X[te]),thr))
                except Exception as e:
                    print(f"  [{name} fold {f}] falhou: {e}",flush=True)
    return reps

def _eval_sequential(eps,folds_ep,seed,epochs):
    try:
        import torch  # noqa: F401
    except Exception:
        print("  [sequencial] torch ausente; pulado.",flush=True); return []
    import train_memory_triage_v1 as V1
    class A: pass
    a=A(); a.vocab,a.max_tokens=8192,96; a.d_model,a.blocks,a.heads=128,2,4
    a.dropout,a.lr,a.batch=0.1,1e-3,16; a.epochs,a.patience=epochs,5
    a.encoder,a.cache_dir,a.encoder_dim="hash","",0
    a.bucket_window,a.ptr_weight=64,1.0; a.binary_action,a.early_stop=False,True
    usable=[e for e in eps if e["segments"] and e["candidates"]]
    enc={id(ep):SEQ.encode_episode(ep,a.vocab,a.max_tokens) for ep in usable}
    reps=[]
    for f in sorted(set(folds_ep)):
        tr=[e for e,x in zip(usable,folds_ep) if x!=f]
        te=[e for e,x in zip(usable,folds_ep) if x==f]
        if len(tr)<10 or not te: continue
        try:
            model=V1._train_fold(tr,[enc[id(e)] for e in tr],a,seed+f)
            r=V1._eval_fold(model,te,[enc[id(e)] for e in te],[enc[id(e)] for e in tr],encoder="hash",binary_action=False)
            reps.append({"acc":r.get("acc"),"cost_5x":r.get("cost_thr"),
                         "add_lost_rate":r.get("add_lost_rate_thr"),
                         "pointer_hit1":(r.get("pointer") or {}).get("hit1")})
        except Exception as e:
            print(f"  [sequencial fold {f}] falhou: {e}",flush=True)
    return reps

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seal",action="store_true")
    ap.add_argument("--cv",action="store_true")
    ap.add_argument("--final",action="store_true")
    ap.add_argument("--models",default="always_add,cosine,logreg,mlp,sequential")
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--folds",type=int,default=5)
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--seed",type=int,default=13)
    ap.add_argument("--out",default=REPORT_PATH)
    args=ap.parse_args(argv)
    models=[m.strip() for m in args.models.split(",") if m.strip()]
    if not _has_sklearn():
        for m in ("logreg","mlp"):
            if m in models: print(f"aviso: sklearn ausente; {m} pulado.",flush=True); models.remove(m)
    eps,audit=_load_episodes()
    print(f"Episodios: {len(eps)} auditoria: {json.dumps(audit,ensure_ascii=False)}",flush=True)
    if args.seal:
        m=_seal(eps,seed=args.seed)
        print(f"Selo: {MANIFEST_PATH} ({len(m['holdout_sessions'])}/{m['n_sessions_total']} sessoes hash={m['dataset_hash']})",flush=True)
        return 0
    manifest=_load_manifest(eps)
    hold={tuple(k) for k in manifest["holdout_sessions"]}
    dev=[e for e in eps if ((e.get("db") or ""),(e.get("session_id") or "")) not in hold]
    hold_eps=[e for e in eps if ((e.get("db") or ""),(e.get("session_id") or "")) in hold]
    print(f"Dev: {len(dev)} | Holdout: {len(hold_eps)}",flush=True)
    report={"dataset_hash":manifest["dataset_hash"],"audit":audit,
      "dev_episodes":len(dev),"holdout_episodes":len(hold_eps),
      "models":models,"repeats":args.repeats,"folds":args.folds,"generated_at":time.time()}
    if args.cv:
        segs=_segment_rows(dev)
        keys=[(r["db"],r["session_id"]) for r in segs]; hashes=[r["hash"] for r in segs]
        all_reps={m:[] for m in models}
        for ri in range(args.repeats):
            folds=_group_folds(keys,hashes,seed=args.seed+ri*101,n_folds=args.folds,
                               episodes=dev)
            reps=_eval_binary(segs,folds,[m for m in models if m!="sequential"],args.seed+ri*101)
            for m,rs in reps.items(): all_reps[m].extend(rs)
            if "sequential" in models:
                ek=[(e.get("db") or "",e.get("session_id") or "") for e in dev]
                eh=[((e.get("segments") or [{}])[0].get("hash") or "") if e.get("segments") else "" for e in dev]
                fe=_group_folds(ek,eh,seed=args.seed+ri*101,n_folds=args.folds,
                                episodes=dev)
                all_reps["sequential"].extend(_eval_sequential(dev,fe,args.seed+ri*101,args.epochs))
            print(f"  repeat {ri+1}/{args.repeats} ok",flush=True)
        kk=["acc","f1_add","f1_discard","ap_add","auc_add","cost_1x","cost_2x","cost_5x","add_lost_rate","precision_add","recall_add"]
        report["cv"]={m:_agg(rs,kk) for m,rs in all_reps.items()}
        report["cv_folds"]={m:len(rs) for m,rs in all_reps.items()}
    if args.final:
        segs=_segment_rows(hold_eps)
        y=np.asarray([1 if r["action"]=="ADD" else 0 for r in segs])
        final={}
        if "always_add" in models: final["always_add"]=_report_binary(y,np.ones(len(y)),0.5)
        if "cosine" in models: final["cosine"]=_report_binary(y,_cosine_scores(segs),0.5)
        if ("logreg" in models or "mlp" in models) and len(segs)>=40:
            ds=_segment_rows(dev)
            yd=np.asarray([1 if r["action"]=="ADD" else 0 for r in ds])
            wd=np.asarray([r["weight"] for r in ds],dtype=np.float32)
            Xd=_segment_X(ds); Xh=_segment_X(segs)
            for name,fit in (("logreg",_fit_logreg),("mlp",_fit_mlp)):
                if name not in models: continue
                try:
                    sc,model=fit(Xd,yd,wd,args.seed)
                    thr=_cost_threshold(_proba2(model,sc,Xd),yd,5.0)
                    final[name]=_report_binary(y,_proba2(model,sc,Xh),thr)
                except Exception as e: final[name]={"error":str(e)}
        final["n_segments"]=len(segs)
        final["label_counts"]=dict(collections.Counter(r["action"] for r in segs))
        report["final_holdout"]=final
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"Relatorio: {args.out}",flush=True)
    print(json.dumps(report.get("cv") or report.get("final_holdout"),indent=2,ensure_ascii=False)[:4000],flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())

