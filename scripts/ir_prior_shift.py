"""Leave one site out, fit a source-calibrated classifier, and infer its target prior by EM."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from diag_common import ClassStats, load_train_gt
from evaluate import match,to_poly


def logits(p):
    return logit(np.clip(p,1e-7,1-1e-7))


def fit_prior(source_x,source_y,target_x):
    calibration=LogisticRegression(C=10,max_iter=200).fit(source_x,source_y)
    l=calibration.decision_function(target_x)
    source_prior=float(source_y.mean())
    adjusted=source_prior
    for _ in range(500):
        posterior=expit(l+logits(adjusted)-logits(source_prior))
        now=float(posterior.mean())
        if abs(now-adjusted)<1e-8:
            break
        adjusted=now
    return expit(l),expit(l+logits(adjusted)-logits(source_prior)),adjusted


def expected_f1(p):
    # Choose a tied-score boundary maximizing 2 E[TP] / (number called + E[Y]).
    order=np.argsort(-p,kind="stable")
    ranked=p[order]
    ratios=2*np.cumsum(ranked)/(np.arange(1,len(ranked)+1)+ranked.sum())
    ratios[:-1][ranked[1:]==ranked[:-1]]=-1
    result=np.zeros(len(p),dtype=bool)
    if ratios.max()>0:
        result[order[:int(ratios.argmax())+1]]=True
    return result


def read(path,gt):
    frames=json.loads(path.read_bytes())["frames"]
    observations=[]
    for f,obs in frames.items():
        ids=[i for i,o in enumerate(obs) if o["scores"]]
        xy=[to_poly(obs[i]["points"]) for i in ids]
        defects=[to_poly(o["points"]) for o in gt[f] if o["label"]=="hotspot"]
        pos={ids[j] for i,j in match(defects,xy)}
        for i in ids:
            s=obs[i]["scores"]
            x=[logits((s[f"tiny{seed}"]+s[f"small{seed}"])/2) for seed in range(3)]
            observations.append((f,obs[i],i in pos,x))
    return observations,sorted(frames)


def summarize(rows,keys,gt,mask):
    picked=defaultdict(list)
    for (f,o,y,x),b in zip(rows,mask,strict=True):
        if b:
            picked[f].append(o)
    stats=ClassStats()
    for f in keys:
        stats.add([o for o in gt[f] if o["label"]=="hotspot"],picked[f])
    result=stats.row()
    return {k:result[k] for k in ("gt","pred","tp","fp","fn","R","P","F1_TIoU")}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for k in ("scores","train","out"):
        a.add_argument("--"+k,type=Path,required=True)
    args=a.parse_args()
    gt=load_train_gt("IR",root=args.train)
    sites={s:read(args.scores/(s+".json"),gt) for s in ("G01","G02","G03","G04")}
    allstats={}
    for site,(rows,keys) in sites.items():
        other=[r for g,(rs,ks) in sites.items() if g!=site for r in rs]
        ys=np.asarray([y for f,o,y,x in other])
        xs=np.asarray([x for f,o,y,x in other])
        target=np.asarray([x for f,o,y,x in rows])
        allstats[site]=[]
        for j in range(3):
            raw,p,prior=fit_prior(xs[:,[j]],ys,target[:,[j]])
            allstats[site].append({"target_prior":prior,
                                   "source_cal":summarize(rows,keys,gt,expected_f1(raw)),
                                   "em":summarize(rows,keys,gt,expected_f1(p))})
        print(site,allstats[site],flush=True)
    pooled={}
    for variant in ("source_cal","em"):
        values=[]
        for seed in range(3):
            groups=[allstats[site][seed][variant] for site in sites]
            r=sum(g["R"]*g["gt"] for g in groups)/sum(g["gt"] for g in groups)
            p=sum(g["P"]*g["pred"] for g in groups)/max(1,sum(g["pred"] for g in groups))
            values.append(2*r*p/max(r+p,1e-12))
        pooled[variant]={"per_seed":values,"mean":float(np.mean(values)),"std":float(np.std(values,ddof=1))}
    print("pooled",pooled,flush=True)
    allstats["pooled"]=pooled
    with args.out.open("x") as f:
        json.dump(allstats,f,indent=2)


if __name__=="__main__":
    main()
