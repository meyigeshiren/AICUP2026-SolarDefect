"""Cross-fit soft pseudo-targets from every scored IR panel and compare with sparse hard targets."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from check_ir_consistency_test import BASE, SMALL, TINY
from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_camera_colormap import PALETTE_MODELS
from eval_ir_consistency import PRIMARY, SEEDS, registered_tracks, route, verified_inputs
from eval_ir_crossphoto_teacher import balanced_source, cross_site_photos, crossfit, evaluate_labeled, fit_head, photo_partition
from eval_ir_detected_cutpoints import top_count
from eval_ir_field_border import V77_SHA
from expand_ir_photo_pairs import merged_pairs
from hotspot_cutpoints import otsu_cut
from ir_method_outputs import polygon_key, write_methods
from ir_neighbor_evidence import PINNED, encode, load_encoder, reference_rows
from score_ir_detector_crops import digest


def dense_scores(source, labels, weights, query, teacher_probability, halves):
    """A soft target p contributes p positive and 1-p negative cross-entropy weights."""
    prob = np.asarray(teacher_probability, dtype=float)
    if prob.shape != halves.shape or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Invalid teacher probabilities")
    result = np.empty(len(query))
    details = []
    for half in (0,1):
        fit_ids = np.flatnonzero(halves == half)
        x,y,w = [source],[labels],[weights]
        mass = int(labels.sum())
        for target, fraction in ((False,1-prob[fit_ids]),(True,prob[fit_ids])):
            active = fraction > 0
            if not active.any():
                continue
            x.append(query[fit_ids[active]])
            y.append(np.full(int(active.sum()),target))
            w.append(fraction[active] * (mass/fraction[active].sum()))
        held = halves != half
        if not len(fit_ids) or not held.any():
            raise ValueError("Both photo halves must be nonempty")
        result[held] = fit_head(np.concatenate(x), np.concatenate(y), np.concatenate(w)).decision_function(query[held])
        details.append({"trained_on":len(fit_ids),"held_out":int(held.sum()),"soft_positive_mass":float(prob[fit_ids].sum())})
    return result,details


def variants(source,y,weight,query,source_scores,teacher,prob,tracks,halves):
    sparse, reports = crossfit(source,y,weight,query,teacher,tracks,halves,source_scores)
    scores = {"sparse_hard":sparse}
    info = {"sparse_hard":reports}
    # One module appearing in several photos contributes the mean thermal probability across its observations.
    shared = prob.copy()
    for ids in tracks:
        if len(set(halves[ids])) != 1:
            raise ValueError("Registered module crosses held-out photo halves")
        shared[ids] = prob[ids].mean()
    for name,targets in (("all_hard",teacher.astype(float)),("all_soft",prob),("all_soft_photos",shared)):
        scores[name],info[name] = dense_scores(source,y,weight,query,targets,halves)
    return scores,info


def masks(teacher,scores):
    result={"teacher":teacher}
    for name,values in scores.items():
        result[name+"_count"] = top_count(values,int(teacher.sum()))
        result[name+"_otsu"] = values >= otsu_cut(values)
    return result


def fold(a,site,truth,groups,old,extra,model,bank,bank_rows):
    gt = {k:v for k,v in truth.items() if groups[frame_id(k)] == site}
    rows,arrays,tracks0,info = verified_inputs(a,site,gt,old)
    frames = json.loads((a.scores/(site+".json")).read_bytes())["frames"]
    tracks,_ = registered_tracks(frames,rows,extra)
    halves,n = photo_partition(frames,rows,extra)
    touched,overlap = cross_site_photos(site,groups,extra)
    ids = [i for i,r in enumerate(bank_rows) if r[3]!=site and Path(r[0]).name not in overlap]
    source = bank[ids]
    y,w = balanced_source([bank_rows[i] for i in ids])
    query = encode(model,rows,a.train/"IR/image",a.batch).numpy()
    baseline = fit_head(source,y,w).decision_function(query)
    adapted,single,mixed,switches,_ = route(*arrays,tracks0)
    by_seed, all_masks = {},[]
    for seed in SEEDS:
        switched = switches[seed][PRIMARY]
        teacher = mixed[seed] if switched else single[seed]
        prob = np.sqrt(arrays[0][seed].mean(1)*adapted[seed]) if switched else adapted[seed]
        scores,usage = variants(source,y,w,query,baseline,teacher,prob,tracks,halves)
        calls = masks(teacher,scores)
        by_seed[seed] = {"methods":evaluate_labeled(gt,rows,calls),"pseudo":usage}
        all_masks.append(calls)
    voted={k:np.sum([m[k] for m in all_masks],axis=0)>=2 for k in all_masks[0]}
    summary=evaluate_labeled(gt,rows,voted)
    print(site,{k:(v["tp"],v["fp"]) for k,v in summary.items()},flush=True)
    result={"frames":len(frames),"rows":len(rows),"photo_halves":n,"source_defects":int(y.sum()),
            "source_sha256":info["sha256"],"seeds":by_seed,"majority":summary}
    if touched:
        isolated={k:v for k,v in gt.items() if Path(k).name not in touched}
        valid=np.asarray([k in isolated for k,_,_ in rows])
        result["outside_known_overlap"]=evaluate_labeled(isolated,[r for r,u in zip(rows,valid) if u],
                                                         {k:m[valid] for k,m in voted.items()})
    return result


def test_all(a,extra,model,bank,bank_rows):
    if digest(a.reference)!=V77_SHA:
        raise ValueError("Expected V77 panel identities")
    views,anchor,cl=[json.loads(p.read_bytes()) for p in (a.views,a.reference,a.clusters)]
    frames=dict(sorted(views["frames"].items()))
    rows,old,prob,colors,site_ids=[],[],[],[],[]
    for k,obs in frames.items():
        refs={polygon_key(o["points"]):o for o in anchor[k]}
        for i,o in enumerate(obs):
            if not o["scores"]:
                continue
            old.append(refs[polygon_key(o["points"])]["label"]=="hotspot")
            colors.append(cl["palette"][Path(k).name])
            site_ids.append(cl["assign"]["IR"][k])
            prob.append(np.mean([o["scores"][m] for m in PALETTE_MODELS]))
            rows.append((k,i,o))
    teacher,prob,colors,site_ids=map(np.asarray,(old,prob,colors,site_ids))
    if not np.array_equal(top_count(prob[colors],int(teacher[colors].sum())), teacher[colors]):
        raise ValueError("Original palette probabilities disagree with V77")
    # On gray frames, use the incumbent's own seed-specific switch before averaging its soft targets.
    for site in np.unique(site_ids[~colors]):
        ids=np.flatnonzero((site_ids==site)&~colors)
        part=[rows[i] for i in ids]
        local_frames={k:frames[k] for k,_,_ in part}
        registered,_=registered_tracks(local_frames,part,json.loads(a.pairs.read_bytes()))
        arms=[np.float32([[o["views"][m] for _,_,o in part] for m in members]) for members in (BASE,TINY,SMALL)]
        adap,single,mixed,switches,_=route(*arms,registered)
        chosen=[mixed[s] if switches[s][PRIMARY] else single[s] for s in SEEDS]
        if not np.array_equal(teacher[ids],np.sum(chosen,axis=0)>=2):
            raise ValueError("Original grayscale route differs")
        prob[ids]=np.mean([np.sqrt(arms[0][s].mean(1)*adap[s]) if switches[s][PRIMARY] else adap[s]
                           for s in SEEDS],axis=0)
    tracks,_=registered_tracks(frames,rows,extra)
    halves,n=photo_partition(frames,rows,extra)
    y,w=balanced_source(bank_rows)
    query=encode(model,rows,a.images,a.batch).numpy()
    baseline=fit_head(bank,y,w).decision_function(query)
    scores,usage=variants(bank,y,w,query,baseline,teacher,prob,tracks,halves)
    reports={}
    a.banks.mkdir(parents=True,exist_ok=True)
    for name,mask in (("gray",~colors),("palette",colors)):
        ids=np.flatnonzero(mask)
        local=masks(teacher[ids],{m:s[ids] for m,s in scores.items()})
        write_methods(a.banks/(name+"_soft.methods.json"),a.reference,[rows[i] for i in ids],teacher[ids],local)
        reports[name]={m:int(v.sum()) for m,v in local.items()}
    return {"frames":len(frames),"rows":len(rows),"photo_halves":n,"training_usage":usage,"counts":reports}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    cli=p.add_subparsers(dest="mode",required=True)
    for mode,extra in (("folds",("prior","scores","runs")),("test",("reference","views","clusters","images","banks"))):
        sub=cli.add_parser(mode)
        for n in ("train","groups","weights","pairs","extra-pairs","out",*extra):
            sub.add_argument("--"+n,type=Path,required=True)
        sub.add_argument("--batch",type=int,default=32)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.seeds=SEEDS
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    groups=load_groups(a.groups)
    truth=load_train_gt("IR",root=a.train)
    bank_rows=reference_rows(truth,groups)
    model=load_encoder(a.weights)
    bank=encode(model,bank_rows,a.train/"IR/image",a.batch).numpy()
    registrations=merged_pairs(a.pairs,a.extra_pairs,"train" if a.mode=="folds" else "test")
    result={"sources":{k:digest(v) for k,v in vars(a).items() if isinstance(v,Path) and v.is_file()},
            "encoder":PINNED}
    if a.mode=="folds":
        old=json.loads(a.pairs.read_bytes())
        result["sites"]={site:fold(a,site,truth,groups,old,registrations,model,bank,bank_rows) for site in HOT_SITES}
    else:
        result["test"]=test_all(a,registrations,model,bank,bank_rows)
    with a.out.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=1,allow_nan=False)


if __name__=="__main__":
    main()
