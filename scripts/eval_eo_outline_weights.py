"""Evaluate EO outline interpolation and observable image-level routing on held-out sites."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from diag_common import frame_id, load_groups
from evaluate import tiou_image, to_poly
from score_ir_detector_crops import digest
from select_eo_edge_geometry import vertices

WEIGHTS = (0., .25, .5, .75, 1.)
CLASSES = ("solar_panel", "crack")


def interpolate(old, new, w):
    if w == 0 or old == new:
        return old
    if w == 1:
        return new
    a,b = vertices(old),vertices(new)
    if a.shape != (4,2) or b.shape != (4,2):
        return old
    aligned = min((np.roll(q,k,axis=0) for q in (b,b[::-1]) for k in range(4)),
                  key=lambda q:np.sum((a-q)**2))
    result = (1-w)*a + w*aligned
    return result.round(3).tolist() if cv2.isContourConvex(result) and cv2.contourArea(result)>1 else old


def frame_features(objects):
    sides = [min(cv2.minAreaRect(vertices(o["points"]))[1]) for o in objects]
    return {"density":len(objects), "short_side":float(np.median(sides)) if sides else 0.}


def summarize(parts):
    ng,npred,r,s = np.sum(parts, axis=0) if parts else (0,0,0.,0.)
    rc,pc = (r/ng if ng else 0.),(s/npred if npred else 0.)
    return {"gt":int(ng), "pred":int(npred), "F1_TIoU":float(2*rc*pc/(rc+pc)) if rc+pc else 0.}


def learn(keys, records, features, feature):
    def best(subset):
        def rank(w):
            rows = [records[key][w]["solar_panel"] for key in subset]
            return summarize(rows)["F1_TIoU"], -abs(w-.5)
        return max(WEIGHTS, key=rank)
    global_weight = best(keys)
    if feature == "global":
        return {"low":global_weight, "high":global_weight, "threshold":0}
    threshold = float(np.median([features[k][feature] for k in keys]))
    low = [k for k in keys if features[k][feature] <= threshold]
    high = [k for k in keys if features[k][feature] > threshold]
    return {"threshold":threshold, "low":best(low) if low else global_weight,
            "high":best(high) if high else global_weight}


def pick(feature, rule, values):
    return rule["high"] if feature != "global" and values[feature] > rule["threshold"] else rule["low"]


def apply_to_test(base, tta, incumbent, rules, feature, normal_only):
    result = {}
    if base.keys() != tta.keys():
        raise ValueError("The outline sources cover different frames")
    for key, rows in incumbent.items():
        if "/EO/" not in key:
            continue
        weight = pick(feature, rules[feature], frame_features(base[key]))
        result[key] = []
        for original, augmented, anchored in zip(base[key], tta[key], rows, strict=True):
            old, new = original["points"], augmented["points"]
            if original["label"] != augmented["label"] or original["label"] != anchored["label"]:
                raise ValueError(f"EO labels differ in {key}")
            if interpolate(old, new, .5) != anchored["points"]:
                raise ValueError(f"The incumbent outline differs from the validated midpoint in {key}")
            selected = anchored
            if weight != .5 and (not normal_only or anchored["label"] == "solar_panel"):
                selected = dict(anchored, points=interpolate(old, new, weight))
            result[key].append(selected)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base","tta","gt","groups","out","incumbent","learned"):
        parser.add_argument("--"+name, required=name in ("base", "tta", "out"), type=Path)
    parser.add_argument("--apply-rule", choices=("global","density","short_side"))
    parser.add_argument("--normal-only", action="store_true")
    a = parser.parse_args()
    base,tta = [json.loads(p.read_bytes()) for p in (a.base,a.tta)]
    if a.apply_rule:
        if not a.incumbent or not a.learned:
            parser.error("Applying a rule requires the scored incumbent and a learned rule report")
        anchor = json.loads(a.incumbent.read_bytes())
        rules = json.loads(a.learned.read_bytes())["deployment_rules"]
        data = apply_to_test(base, tta, anchor, rules, a.apply_rule, a.normal_only)
        with a.out.open("x", encoding="utf8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        return
    if not a.gt or not a.groups:
        parser.error("Evaluation requires ground truth and site groups")
    gt = json.loads(a.gt.read_bytes())
    if base.keys() != tta.keys() or base.keys() != gt.keys():
        raise ValueError("The three inputs do not cover the same photos")
    groups = load_groups(a.groups)
    sites = {k:groups[frame_id(k)] for k in gt}
    records,features = {},{}
    for k, objects in base.items():
        aligned = list(zip(objects, tta[k], strict=True))
        if any(o["label"] != n["label"] for o,n in aligned):
            raise ValueError("Only geometry can change in the EO comparison")
        truth = {c:[to_poly(o["points"]) for o in gt[k] if o["label"]==c] for c in CLASSES}
        features[k] = frame_features(objects)
        records[k] = {}
        for w in WEIGHTS:
            term = {}
            for c in CLASSES:
                polys = [to_poly(interpolate(o["points"], n["points"], w)) for o,n in aligned if o["label"]==c]
                r,s = tiou_image(truth[c],polys) if truth[c] and polys else (0.,0.)
                term[c] = [len(truth[c]),len(polys),r,s]
            records[k][w] = term
    rules,results = {},{}
    for name in ("global","density","short_side"):
        rules[name] = {g:learn([k for k in base if sites[k] != g], records, features, name)
                       for g in sorted(set(sites.values()))}
    for setting in (*WEIGHTS,*rules):
        selected = {k:setting if isinstance(setting,float) else pick(setting,rules[setting][sites[k]],features[k])
                    for k in base}
        subsets = {"ALL":list(base), **{g:[k for k in base if sites[k]==g] for g in sorted(set(sites.values()))}}
        results[str(setting)] = {g:{c:summarize([records[k][selected[k]][c] for k in keys]) for c in CLASSES}
                                 for g,keys in subsets.items()}
    result = {"sha256":{n:digest(getattr(a,n)) for n in ("base","tta","gt","groups")},
              "images":len(base),"leave_site_out_weights":rules,"metrics":results,
              "deployment_rules":{n:learn(list(base), records, features, n) for n in rules}}
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
    print({k:v["ALL"] for k,v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
