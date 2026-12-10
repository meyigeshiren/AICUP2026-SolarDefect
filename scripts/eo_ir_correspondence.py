"""Held-out EO↔IR odds boosting only after per-frame cross-camera registration.

Scores come from final-epoch site-held-out classifiers on annotated panel shapes.
Cross-sensor feature matches come from the images. Class-blind outline agreement
is an optimistic geometry quality check. Each frame without a certified map
keeps its original probabilities in both arms.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import average_precision_score


def inputs(image, width):
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(image)
    scale = min(1., width / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(2.,(8,8)).apply(small), scale


def registration(eo_path, ir_path):
    eo, es = inputs(eo_path, 960)
    ir, ts = inputs(ir_path, 640)
    sift = cv2.SIFT_create(1400)
    kp, desc = sift.detectAndCompute(eo, None)
    if desc is None or len(kp) < 12:
        return None
    candidates = []
    for gray in (ir, 255-ir):
        tk, td = sift.detectAndCompute(gray, None)
        if td is None or len(tk)<12:
            continue
        bf = cv2.BFMatcher()
        ab = {p.queryIdx:p.trainIdx for pair in bf.knnMatch(desc,td,k=2)
              if len(pair)==2 for p,q in [pair] if p.distance<.79*q.distance}
        ba = {p.queryIdx:p.trainIdx for pair in bf.knnMatch(td,desc,k=2)
              if len(pair)==2 for p,q in [pair] if p.distance<.79*q.distance}
        accepted = [(a,b) for a,b in ab.items() if ba.get(b)==a]
        if len(accepted)<10:
            continue
        x = np.float32([kp[a].pt for a,b in accepted])
        y = np.float32([tk[b].pt for a,b in accepted])
        # A UAV EO/IR sensor pair has a fixed orientation and near-isotropic scale.
        aff, mask = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=3,
                                                maxIters=4000,confidence=.999)
        if aff is None:
            continue
        inliers = mask.ravel().astype(bool)
        n = int(inliers.sum())
        if n < 8 or n < .45*len(x):
            continue
        if cv2.contourArea(cv2.convexHull(y[inliers])) < .025*ir.size:
            continue
        if abs(np.rad2deg(np.arctan2(aff[1,0],aff[0,0]))) > 12:
            continue
        h = np.diag([1/ts,1/ts,1]) @ np.vstack([aff,[0,0,1]]) @ np.diag([es,es,1])
        candidates.append((n,h))
    return max(candidates,key=lambda v:v[0]) if candidates else None


def polygon(obj):
    p = np.float32(obj["points"])
    if len(p)==2:
        (x,y),(u,v) = p
        p = np.float32([[x,y],[u,y],[u,v],[x,v]])
    return cv2.convexHull(p)


def corresponds(eo, ir, h, w=640, height=512):
    polys = [polygon(o) for o in ir]
    areas = [cv2.contourArea(q) for q in polys]
    mapped = [cv2.perspectiveTransform(polygon(o),h) for o in eo]
    overlap = np.zeros((len(eo),len(ir)), np.float32)
    interior = 0
    for i,p in enumerate(mapped):
        xy = p[:,0,:]
        if np.any(xy < 0) or np.any(xy > [w-1,height-1]):
            continue
        area = cv2.contourArea(p)
        if area < 1:
            continue
        interior += 1
        for j,q in enumerate(polys):
            u = cv2.intersectConvexConvex(p,q)[0]
            if u>0 and areas[j]>0:
                overlap[i,j] = u/(area+areas[j]-u)
    if not len(eo) or not len(ir):
        return []
    matches = []
    for i in range(len(eo)):
        j = int(overlap[i].argmax())
        v = overlap[i,j]
        if v < .55 or overlap[:,j].argmax()!=i:
            continue
        if np.sum(overlap[i] > v-.12)>1 or np.sum(overlap[:,j] > v-.12)>1:
            continue
        matches.append((i,j,float(v)))
    return matches if len(matches)>=4 and len(matches)>=.60*interior else []


def layout_registration(eo,ir):
    """Identify a unique camera mapping from class-blind outlines; abstain on translated grid aliases."""
    if min(len(eo),len(ir))<4:
        return []
    def boxes(obs):
        bounds=[cv2.boundingRect(polygon(o)) for o in obs]
        xywh=np.asarray(bounds,float)
        return xywh[:,:2]+xywh[:,2:]/2, xywh[:,2:]
    ec,es=boxes(eo)
    ic,isz=boxes(ir)
    fits={}
    for i in range(len(eo)):
        for j in range(len(ir)):
            scale=isz[j]/es[i]
            if np.any(scale<.15) or np.any(scale>2) or max(scale)/min(scale)>1.4:
                continue
            offset=ic[j]-ec[i]*scale
            center=ec*scale+offset
            extent=es*scale
            low=np.maximum((center-extent/2)[:,None],ic-isz/2)
            high=np.minimum((center+extent/2)[:,None],ic+isz/2)
            inter=np.maximum(0,high-low).prod(axis=2)
            iou=inter/(extent.prod(1)[:,None]+isz.prod(1)-inter)
            best=iou.argmax(1)
            valid=(iou[np.arange(len(eo)),best]>=.55)&(iou.argmax(0)[best]==np.arange(len(eo)))
            ids=np.flatnonzero(valid)
            if len(ids)<4:
                continue
            links=frozenset(zip(map(int,ids),map(int,best[ids])))
            quality=float(iou[ids,best[ids]].sum())
            if quality>fits.get(links,(-1,None))[0]:
                fits[links]=(quality,np.array([[scale[0],0,offset[0]],[0,scale[1],offset[1]],[0,0,1.]]))
    if not fits:
        return []
    choices=sorted(fits,key=lambda key:fits[key][0],reverse=True)
    first=choices[0]
    best,h=fits[first]
    if any(len(k&first)<.6*len(first) and fits[k][0]>best-.90 for k in choices[1:]):
        return []
    return corresponds(eo,ir,h)


def fold_probs(path, site):
    z = np.load(path)
    if set(z["groups"])!={site}:
        raise ValueError(f"Unexpected held-out group in {path}")
    out = defaultdict(list)
    for frame,prob,y in zip(z["frames"],z["probabilities"],z["labels"],strict=True):
        out[str(frame)].append((float(prob[1:].sum()),int(y>0)))
    return out


def statistics(rows, k):
    p = np.asarray([r[k] for r in rows])
    y = np.asarray([r[2] for r in rows], dtype=bool)
    pred = p>=.5
    tp, fp = int(sum(y & pred)),int(sum(~y & pred))
    return {"n":len(y),"positive":int(y.sum()),"tp":tp,"fp":fp,
            "f1_at_05":2*tp/max(1,int(y.sum())+tp+fp),
            "ap":float(average_precision_score(y,p)) if y.any() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train",type=Path,required=True)
    ap.add_argument("--runs",type=Path,required=True)
    ap.add_argument("--sites",nargs="+",default=["G01","G04"])
    ap.add_argument("--registration",choices=["features","layout"],default="features")
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    report = {}
    for site in args.sites:
        ep = args.runs/f"eo_verifier_20261129/base/{site}/EO_val_latest.npz"
        ip = args.runs/f"pseudo_tracks_20261128/fix1/mmd_w0.01_pseudo/{site}/IR_val_latest.npz"
        eo,ir = fold_probs(ep,site),fold_probs(ip,site)
        if set(eo)!=set(ir):
            raise ValueError(f"EO/IR frames differ in {site}")
        eco,ico=[max(1e-8,float(np.quantile([p for rows in mod.values() for p,y in rows],.98)))
                 for mod in (eo,ir)]
        frames = strong = n_links = count_coboth = 0
        by_mod = {"EO":[],"IR":[]}
        for f in sorted(eo):
            gt = {}
            for mod in by_mod:
                labels=json.loads((args.train/mod/"label"/(f+".json")).read_bytes())["shapes"]
                unrolled = (eo if mod=="EO" else ir)[f]
                if [int(o["label"]!="solar_panel") for o in labels] != [y for p,y in unrolled]:
                    raise ValueError(f"Score/GT identity mismatch {mod}/{f}")
                gt[mod] = labels
            reg = None
            if args.registration=="layout":
                links=layout_registration(gt["EO"],gt["IR"])
            else:
                reg = registration(args.train/"EO/image"/(f+".jpg"),args.train/"IR/image"/(f+".jpg"))
                links = corresponds(gt["EO"],gt["IR"],reg[1]) if reg else []
            frames += bool(reg)
            strong += bool(links)
            n_links += len(links)
            e = np.array([p for p,_ in eo[f]])
            t = np.array([p for p,_ in ir[f]])
            en,tn = e.copy(),t.copy()
            eq,tq = e.copy(),t.copy()
            for i,j,v in links:
                if t[j]>=.9:
                    en[i]=2*e[i]/(1+e[i])
                if e[i]>=.9:
                    tn[j]=2*t[j]/(1+t[j])
                if t[j]>=ico:
                    eq[i]=2*e[i]/(1+e[i])
                if e[i]>=eco:
                    tq[j]=2*t[j]/(1+t[j])
                count_coboth += int(eo[f][i][1] and ir[f][j][1])
            for mod,original,boost,rank,ys in (("EO",e,en,eq,eo[f]),("IR",t,tn,tq,ir[f])):
                by_mod[mod].extend((a,b,y,c) for a,b,c,(_,y) in zip(original,boost,rank,ys,strict=True))
        report[site] = {"frames":len(eo),"feature_certified":frames,"outline_certified":strong,"links":n_links,
                        "paired_both_positive":count_coboth,
                        "registration":args.registration,"rank_cutoffs":[eco,ico],
                        "metrics":{m:{stage:statistics(rs,i) for i,stage in ((0,"base"),(1,"boost"),(3,"rank_boost"))}
                                   for m,rs in by_mod.items()},
                        "score_input_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ep,ip)}}
        print(site, json.dumps(report[site]),flush=True)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
