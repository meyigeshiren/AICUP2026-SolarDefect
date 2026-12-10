"""Prepare held-out EO panels, test view support, and emit automatic EO pseudo labels or a candidate."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from evaluate import iou, match, tiou_image, to_poly
from rootcause import categorize


class Union:
    def __init__(self):
        self.parents={}

    def root(self,x):
        while self.parents.setdefault(x,x)!=x:
            self.parents[x]=self.parents[self.parents[x]]
            x=self.parents[x]
        return x

    def join(self,a,b):
        self.parents[self.root(a)]=self.root(b)

    def groups(self):
        result=defaultdict(list)
        for x in self.parents:
            result[self.root(x)].append(x)
        return list(result.values())


def tracks(frames,pairs):
    polys={f:[to_poly(o["points"]) for o in obs] for f,obs in frames.items()}
    pnodes,image_groups=Union(),Union()
    bounds=to_poly([[-3,-3],[1923,-3],[1923,1083],[-3,1083]])
    for v in pairs:
        a,b=v["a"],v["b"]
        if a==b or a not in polys or b not in polys or not v.get("H_eo"):
            continue
        image_groups.join(a,b)
        proj=[]
        for q in polys[a]:
            if q is None:
                proj.append(None)
                continue
            xy=np.float32(q.exterior.coords[:-1]).reshape(-1,1,2)
            mapped=to_poly(cv2.perspectiveTransform(xy,np.asarray(v["H_eo"],float))[:,0].tolist())
            proj.append(mapped if mapped is not None and bounds.covers(mapped) else None)
        for i,j in match(proj,polys[b]):
            pnodes.join((a,i),(b,j))
    valid=[nodes for nodes in pnodes.groups() if len({f for f,i in nodes})==len(nodes)]
    return valid,{f:image_groups.root(f) for f in frames}


def peer_scores(nodes,prob):
    peer={}
    for group in nodes:
        for node in group:
            others=[prob[n] for n in group if n!=node and n in prob]
            if others:
                peer[node]=(min(others),max(others))
    return peer


def crack_evidence(frames, path, floor):
    evidence={}
    if not path:
        return evidence
    external={Path(k).name:obs for k,obs in load(path).items() if "/EO/" in k}
    if not set(frames)<=set(external):
        raise ValueError("EO evidence source omits base frames")
    for f,objs in frames.items():
        cracks=[o for o in external[f] if o["label"]=="crack" and o.get("score",1.)>=floor]
        src=[to_poly(o["points"]) for o in objs]
        dst=[to_poly(o["points"]) for o in cracks]
        for i,j in match(src,dst):
            if iou(src[i],dst[j])[0]>=.65:
                evidence[(f,i)]=cracks[j].get("score")
    return evidence


def decisions(frames,prob,peer,threshold=.99,view=True,remove=True,proposals=None,native=None):
    out={}
    for f,objs in frames.items():
        for i,o in enumerate(objs):
            node=(f,i)
            incumbent=o["label"]=="crack"
            lo,hi=peer.get(node,(None,None))
            p=prob.get(node)
            call=incumbent
            if p is not None and not incumbent:
                call=p>=threshold or (view and hi is not None and p>=threshold-.10 and hi>=threshold-.10)
                if proposals is not None:
                    call=call and node in proposals
            if p is not None and incumbent and remove and view and lo is not None:
                # V70 doesn't carry native confidence; missing detector scores cannot prove a weak incumbent.
                confidence=o.get("score") if native is None else native.get(node)
                call=not (p<=.1 and hi<=.1 and confidence is not None and confidence<.8)
            out[node]=call
    return out


def polygon_counts(frames,truth,flags,subset):
    total=Counter()
    causes=Counter()
    for f in subset:
        gt=[o for o in truth[f] if o["label"]=="crack"]
        preds=[o for i,o in enumerate(frames[f]) if flags[(f,i)]]
        gp=[to_poly(o["points"]) for o in gt]
        pp=[to_poly(o["points"]) for o in preds]
        r,s=tiou_image(gp,pp)
        found=match(gp,pp)
        total.update({"gt":len(gt),"pred":len(preds),"tp":len(found),"r":r,"s":s})
        causes.update(categorize("crack",gt[i]["reason"]) for i,j in found)
    r,p=total["r"]/max(total["gt"],1),total["s"]/max(total["pred"],1)
    return {"gt":total["gt"],"tp":total["tp"],"fp":total["pred"]-total["tp"],"tiou":2*r*p/max(1e-12,r+p),
            "tp_by_cause":dict(causes)}


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    base=load(args.base)
    if args.action=="prepare":
        from diag_oof_audit import eo_union
        groups={r["frame_id"]:r["group"] for r in csv.DictReader(args.groups.open(encoding="utf-8-sig"))}
        kept={k:v for k,v in base.items() if "/EO/" in k and groups[Path(k).stem]==args.site}
        return eo_union(kept,load(args.extra),.5,.85)
    frames={Path(k).name:objs for k,objs in base.items() if "/EO/" in k}
    scores=load(args.scores)
    if not frames or set(frames)!=set(scores["frames"]):
        raise ValueError("EO base and classifier frame sets differ")
    truth=None
    if args.action=="evaluate":
        truth={f:load(args.train/"EO/label"/(Path(f).stem+".json"))["shapes"] for f in frames}
    if scores["source_sha256"] is None:
        if args.action!="evaluate":
            raise ValueError("Only the held-out diagnostic may transfer scores from annotated shapes")
        prob={}
        for f,obs in frames.items():
            if set(map(int,scores["frames"][f])) != set(range(len(truth[f]))):
                raise ValueError(f"Incomplete annotation scores for {f}")
            for i,j in match([to_poly(o["points"]) for o in truth[f]],[to_poly(o["points"]) for o in obs]):
                prob[(f,j)]=scores["frames"][f][str(i)]
    else:
        if scores["source_sha256"]!=sha(args.base):
            raise ValueError("Classifier outputs came from different source polygons")
        prob={(f,int(i)):p for f,rows in scores["frames"].items() for i,p in rows.items()}
    groups,scenes=tracks(frames,load(args.pairs))
    peer=peer_scores(groups,prob)
    proposals=crack_evidence(frames,args.proposals,args.proposal_floor) if args.proposals else None
    native=crack_evidence(frames,args.native_scores,0.) if args.native_scores else None
    if args.action=="pseudo":
        if any(not f.startswith("test_") for f in frames):
            raise ValueError("Pseudo labels must belong to unlabeled test frames")
        rows=[]
        for (f,i),(low,high) in sorted(peer.items()):
            if (f,i) not in prob:
                continue
            p=prob[(f,i)]
            if min(low,p)>=.98 or max(high,p)<=.02:
                rows.append({"frame":f,"index":i,"points":frames[f][i]["points"],"positive":int(p>=.98)})
        return {"source_split":"unlabeled_test","base_sha256":sha(args.base),"score_sha256":sha(args.scores),
                "pairs_sha256":sha(args.pairs),"counts":dict(Counter(r["positive"] for r in rows)),"rows":rows}
    if args.action=="apply":
        caller=decisions(frames,prob,peer,args.threshold,proposals=proposals,native=native)
        reason=args.reason
        if not reason:
            if args.matrix is None:
                raise ValueError("A hedge sentence or the existing sentence matrix is required")
            matrix=load(args.matrix)["matrix"]
            reason=max(sorted(matrix),key=lambda s:min(matrix[s][c] for c in ("C_struct","C_surface","C_impact")))
        for (f,i),call in caller.items():
            o=frames[f][i]
            if call and o["label"]=="solar_panel":
                o.update(label="crack",reason=reason)
            elif not call and o["label"]=="crack":
                o.update(label="solar_panel")
                o.pop("reason",None)
        return base
    baseline={(f,i):o["label"]=="crack" for f,obs in frames.items() for i,o in enumerate(obs)}
    outcomes={"baseline":polygon_counts(frames,truth,baseline,frames)}
    if proposals is not None:
        flagged={node:node in proposals for node in baseline}
        outcomes["proposal_only_on_same_shapes"]=polygon_counts(frames,truth,flagged,frames)
        union={node:old or flagged[node] for node,old in baseline.items()}
        outcomes["baseline_union_proposals"]=polygon_counts(frames,truth,union,frames)
        raw={Path(k).name:v for k,v in load(args.proposals).items() if "/EO/" in k}
        raw_flags={(f,i):o["label"]=="crack" and o.get("score",1.)>=args.proposal_floor
                   for f in frames for i,o in enumerate(raw[f])}
        outcomes["raw_proposals_own_shapes"]=polygon_counts(raw,truth,raw_flags,frames)
    alternatives={}
    keys=sorted(frames)
    for cut in (.80,.90,.95,.99,.995):
        for title,view,remove in (("single",False,False),("multi",True,False),("multi_demote",True,True)):
            flag=decisions(frames,prob,peer,cut,view,remove,proposals,native)
            outcomes[f"{title}_{cut}"]=polygon_counts(frames,truth,flag,keys)
            if title=="multi_demote":
                alternatives[cut]=flag
    clusters=[scenes[f] for f in keys]
    if len(set(clusters))>=3:
        retained={}
        choices=[]
        for train_idx,test_idx in GroupKFold(3).split(keys,groups=clusters):
            fit=[keys[i] for i in train_idx]
            cutoff=max(alternatives,key=lambda t:(polygon_counts(frames,truth,alternatives[t],fit)["tiou"],t))
            choices.append(cutoff)
            wanted={keys[i] for i in test_idx}
            retained.update({n:v for n,v in alternatives[cutoff].items() if n[0] in wanted})
        outcomes["three_scene_folds"]=dict(polygon_counts(frames,truth,retained,keys),cutoffs=choices)
    return {"score_geometry":"detector" if scores["source_sha256"] else "transferred_gt",
            "score_sha256":sha(args.scores),"base_sha256":sha(args.base),"pairs_sha256":sha(args.pairs),
            "proposal_count":len(proposals) if proposals is not None else None,
            "proposal_sha256":sha(args.proposals) if args.proposals else None,
            "native_score_sha256":sha(args.native_scores) if args.native_scores else None,
            "physical_tracks":len(groups),"scored":len(prob),"panels":sum(map(len,frames.values())),
            "scenes":len(set(clusters)),"metrics":outcomes}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","evaluate","pseudo","apply"])
    for name in ("base","out","pairs","scores","train","groups","extra","matrix","proposals","native-scores"):
        p.add_argument("--"+name,type=Path,required=name in ("base","out"))
    p.add_argument("--reason")
    p.add_argument("--site",default="G01")
    p.add_argument("--threshold",type=float,default=.99)
    p.add_argument("--proposal-floor",type=float,default=.7,help="Only for optional archived EO crack-score support")
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    required=(args.groups,args.extra) if args.action=="prepare" else (args.pairs,args.scores)
    if not all(required) or args.action=="evaluate" and not args.train:
        p.error("prepare requires groups and extra, evaluation requires train, all scored modes require pairs and scores")
    obj=run(args)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False)
    if args.action=="evaluate":
        print(json.dumps(obj,allow_nan=False),flush=True)
    else:
        print(args.out,sha(args.out),flush=True)


if __name__=="__main__":
    main()
