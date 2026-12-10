"""Separate same-photo duplicate hotspot calls from localization failures on real detector polygons."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from shapely.strtree import STRtree

from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, cause_of
from eval_ir_consistency import PRIMARY, SEEDS, route, score_calls, verified_inputs
from eval_ir_field_border import V77_SHA
from evaluate import iou, match, to_poly
from rootcause import categorize
from score_ir_detector_crops import digest


def overlap(a, b):
    ratio, intersection = iou(a, b)
    return ratio, intersection / min(a.area, b.area) if a is not None and b is not None else 0.


def suppress(items, probability, rule):
    if rule not in {"iou50", "contained80"} or len(items) != len(probability):
        raise ValueError("Expected one priority per polygon and a known overlap rule")
    polygons = [to_poly(o["points"]) for o in items]
    selected = []
    order = sorted(range(len(items)), key=lambda i: (-probability[i], i))
    for i in order:
        for j in selected:
            major, contained = overlap(polygons[i], polygons[j])
            if (major >= .5 if rule == "iou50" else contained >= .8):
                break
        else:
            selected.append(i)
    return set(selected)


def false_detail(truth, calls):
    reasons = []
    for k, gt in truth.items():
        hot_gt = [(i, o) for i, o in enumerate(gt) if o["label"] == "hotspot"]
        ids, objects = zip(*calls[k]) if calls[k] else ([], [])
        gt_polys = [to_poly(o["points"]) for _, o in hot_gt]
        polys = [to_poly(o["points"]) for o in objects]
        matches = match(gt_polys, polys)
        used_gt, used_p = {g for g, _ in matches}, {p for _, p in matches}
        for j, poly in enumerate(polys):
            if j in used_p:
                continue
            best = max(range(len(gt_polys)), key=lambda i: iou(poly, gt_polys[i])[0], default=None)
            intersections = [overlap(poly, other) for i, other in enumerate(polys) if i != j]
            reasons.append({"frame": k, "proposal": ids[j], "other_hot_calls_in_frame": len(polys)-1,
                "max_other_hot_iou": max((r[0] for r in intersections), default=0.),
                "max_other_hot_containment": max((r[1] for r in intersections), default=0.),
                "best_hot_gt_iou": iou(poly, gt_polys[best])[0] if best is not None else 0.,
                "best_gt_already_has_another_accepted_call": best in used_gt if best is not None and iou(poly, gt_polys[best])[0] > 0 else False,
                "best_hot_gt_id": hot_gt[best][0] if best is not None else None,
                "best_hot_gt_cause": cause_of(hot_gt[best][1]) if best is not None else None})
    return reasons


def test_intersections(payload, clusters):
    summary = defaultdict(Counter)
    flagged = []
    for k, objects in payload.items():
        mod = "IR" if "/IR/" in k else "EO"
        subset = ("palette" if clusters["palette"][Path(k).name] else "gray") if mod == "IR" else "EO"
        counts = summary[subset]
        counts["frames"] += 1
        polys = [to_poly(o["points"]) for o in objects]
        tree = STRtree(polys)
        for i, a in enumerate(polys):
            if a is None:
                continue
            for j in tree.query(a):
                if j <= i:
                    continue
                b = polys[j]
                labels = sorted((objects[i]["label"], objects[j]["label"]))
                major, contained = overlap(a, b)
                for rule, passed in (("iou50", major >= .5), ("contained80", contained >= .8)):
                    if passed:
                        counts[rule + "_" + "_".join(labels)] += 1
                if contained >= .8 and any(label != "solar_panel" for label in labels):
                    flagged.append({"frame": k, "indices": [i, int(j)], "labels": labels, "iou": major,
                        "containment": contained, "causes": [categorize(o["label"], o.get("reason") or "")
                            for o in (objects[i], objects[j]) if o["label"] != "solar_panel"]})
    return {"counts": dict(summary), "contained_pairs_involving_anomalies": flagged}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "prior", "runs", "groups", "train-root", "pairs", "v77", "clusters", "baseline", "out"):
        p.add_argument("--"+k, required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new report path")
    a.seeds = SEEDS
    groups = load_groups(a.groups)
    truth_all = load_train_gt("IR", root=a.train_root)
    pairs = json.loads(a.pairs.read_bytes())
    baseline = json.loads(a.baseline.read_bytes())
    if digest(a.v77) != V77_SHA:
        raise ValueError("Expected the officially scored V77")
    sites = {}
    for site in HOT_SITES:
        truth = {k:v for k, v in truth_all.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, info = verified_inputs(a, site, truth, pairs)
        adapted, self_only, mixed, switches, _ = route(*arrays, tracks)
        mask = np.sum([mixed[s] if switches[s][PRIMARY] else self_only[s] for s in SEEDS], axis=0) >= 2
        prob = np.mean([np.sqrt(arrays[0][s].mean(1) * adapted[s]) if switches[s][PRIMARY] else adapted[s] for s in SEEDS], axis=0)
        current, hits = score_calls(truth, rows, mask)
        if current.row()["F1_TIoU"] != baseline["sites"][site]["results"]["majority"]["incumbent"]["F1_TIoU"]:
            raise ValueError("Different incumbent")
        calls = defaultdict(list)
        order = defaultdict(list)
        for i in np.flatnonzero(mask):
            k, j, o = rows[i]
            calls[k].append((j, o))
            order[k].append(i)
        detail = false_detail(truth, calls)
        if len(detail) != current.row()["fp"]:
            raise ValueError("False-call attribution differs from official matching")
        result = {}
        for rule in ("iou50", "contained80"):
            kept = mask.copy()
            for k, idx in order.items():
                local = suppress([rows[i][2] for i in idx], prob[idx], rule)
                for j, i in enumerate(idx):
                    kept[i] = j in local
            metric, new_hits = score_calls(truth, rows, kept)
            result[rule] = dict(metric.row(), gained=sorted(new_hits-hits), lost=sorted(hits-new_hits))
        sites[site] = {"baseline": current.row(), "score_sha256": info["sha256"], "false_calls": detail, "rules": result}
        print(site, "false", len(detail), {k:(v["tp"], v["fp"]) for k,v in result.items()}, flush=True)
    measured = test_intersections(json.loads(a.v77.read_bytes()), json.loads(a.clusters.read_bytes()))
    report = {"sources": {k:digest(getattr(a,k)) for k in ("groups","pairs","v77","clusters","baseline")},
              "sites": sites, "deployment": measured}
    with a.out.open("x",encoding="utf8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)
    print("V77", measured["counts"], flush=True)


if __name__ == "__main__":
    main()
