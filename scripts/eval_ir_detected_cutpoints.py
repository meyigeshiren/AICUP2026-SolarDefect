"""Evaluate hotspot count rules on GPU-scored detector crops from four held-out sites."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from diag_common import ClassStats, frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, cause_of, f1_threshold
from eval_ir_site_otsu import otsu_calls
from evaluate import iou, match, to_poly


def top_count(probability, count):
    keep = np.zeros(len(probability), dtype=bool)
    keep[np.argsort(-probability, kind="stable")[:count]] = True
    return keep


def selections(adapted, base, true_count, cap, registered):
    if not len(adapted):
        raise ValueError("Cannot evaluate a site without a single scored detector crop")
    calls = otsu_calls(adapted)
    masks = {
        "fixed_050": adapted >= 0.5,
        "gray_rate": top_count(adapted, round(len(adapted) * 143 / 11791)),
        "prob_otsu": calls,
        "base_intersection": calls & otsu_calls(base),
        "geometric_mean_otsu": otsu_calls(np.sqrt(adapted * base)),
    }
    if true_count is not None:
        masks["oracle_count"] = top_count(adapted, true_count)
    if registered:
        from hotspot_cutpoints import METHODS, logit, site_count
        logits = logit(adapted)
        for method in METHODS:
            for guard in (False, True):
                count, _ = site_count(logits, method, cap, guard)
                masks[method + ("+guard" if guard else "")] = top_count(adapted, count)
    return masks


def selected_crop_errors(ground_truth, picked):
    tp_base, fp_base, missed = [], [], []
    false_ids = []
    false_sources = Counter()
    normal_with_alerts = normal_frames = 0
    for key, annotations in ground_truth.items():
        shape_ids = [i for i, obj in enumerate(annotations) if obj["label"] == "hotspot"]
        predictions = picked[key]
        if not shape_ids:
            normal_frames += 1
            normal_with_alerts += bool(predictions)
        if not predictions and not shape_ids:
            continue
        gt_polys = [to_poly(obj["points"]) for obj in annotations]
        pred_polys = [to_poly(obj["points"]) for obj in predictions]
        pairs = match([gt_polys[i] for i in shape_ids], pred_polys)
        hit_gt = {shape_ids[i] for i, _ in pairs}
        hit_pred = {j for _, j in pairs}
        missed.extend((key, i, cause_of(annotations[i])) for i in shape_ids if i not in hit_gt)
        for j, obj in enumerate(predictions):
            if j in hit_pred:
                tp_base.append(obj["scores"]["base"])
                continue
            fp_base.append(obj["scores"]["base"])
            overlaps = [iou(pred_polys[j], p)[0] for p in gt_polys]
            best = int(np.argmax(overlaps)) if overlaps else None
            source = annotations[best]["label"] if best is not None and overlaps[best] >= 0.5 else "unmatched"
            false_sources[source] += 1
            false_ids.append((key, obj["detector_index"]))
    return {
        "base_median_on_tp": float(np.median(tp_base)) if tp_base else None,
        "base_median_on_fp": float(np.median(fp_base)) if fp_base else None,
        "normal_frames": normal_frames,
        "normal_frames_with_alerts": normal_with_alerts,
        "false_positives_by_best_annotation": dict(false_sources),
        "false_positive_proposals": false_ids,
        "missed_hotspots": missed,
    }


def read_site(site, args, gt):
    path = args.scores / f"{site}.json"
    data = json.loads(path.read_bytes())
    fold = args.runs / "ir_folds_base_20261124" / f"base_{site}"
    manifest = json.loads((fold / "data/split_manifest.json").read_bytes())
    if manifest["val_groups"] != [site] or site in manifest["train_groups"] or manifest["evaluation_is_training_data"]:
        raise ValueError(f"Invalid detector split for {site}")
    with (fold / "validation_raw.json").open("rb") as stream:
        raw_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if data["raw_sha256"] != raw_hash or data["held_out"] != site or data["expand_px"] != 0.5:
        raise ValueError(f"Scored geometry does not match the held-out fold for {site}")
    names = set(data["models"])
    expected = {"base"} | {f"{kind}{seed}" for seed in args.seeds for kind in ("tiny", "small")}
    if not expected <= names or any(site in m["train_groups"] for m in data["models"].values()):
        raise ValueError(f"Missing models or overlapping labeled training groups for {site}")
    frames = data.pop("frames")
    if set(frames) != set(gt):
        raise ValueError(f"Missing or unexpected validation frames for {site}")
    raw = json.loads((fold / "validation_raw.json").read_bytes())
    if {key for key in raw if "/IR/" in key} != set(frames):
        raise ValueError(f"Raw and scored IR frames differ for {site}")
    rows = []
    for key, objects in frames.items():
        if len(objects) != len(raw[key]):
            raise ValueError(f"Detector proposal count differs for {key}")
        for index, obj in enumerate(objects):
            if obj["scores"]:
                if set(obj["scores"]) != names:
                    raise ValueError(f"Partial model output for {key}[{index}]")
                if not all(0 <= p <= 1 for p in obj["scores"].values()):
                    raise ValueError(f"Invalid model probability for {key}[{index}]")
                obj["detector_index"] = index
                rows.append((key, index, obj))
            elif len(obj["points"]) >= 3 and cv2.contourArea(np.float32(obj["points"])) > 1:
                raise ValueError(f"Scores missing on a valid detector crop in {key}[{index}]")
    data.update(frames=len(frames), proposals=sum(map(len, frames.values())), scored=len(rows))
    return rows, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="one score_ir_detector_crops output per site")
    parser.add_argument("--runs", type=Path, required=True, help="original fold detector artifacts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--registered", action="store_true", help="also replay the Phase 2A logit rules")
    parser.add_argument("--calibration-runs", type=Path, help="Phase 2A validation NPZ root for replaying the xsite baseline")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.out.exists():
        parser.error("Use distinct seeds and a new output path")
    groups = load_groups()
    truth = load_train_gt("IR")
    gt = {g: {k: v for k, v in truth.items() if groups[frame_id(k)] == g} for g in HOT_SITES}
    counts = {g: sum(o["label"] == "hotspot" for objs in gt[g].values() for o in objs) for g in HOT_SITES}
    rates = {g: counts[g] / sum(map(len, gt[g].values())) for g in HOT_SITES}
    inputs, rows = {}, {}
    for g in HOT_SITES:
        rows[g], inputs[g] = read_site(g, args, gt[g])
    details, diagnostic, thresholds = {}, {"prob_otsu": {}, "otsu": {}}, {}
    for seed in args.seeds:
        results, totals = defaultdict(dict), defaultdict(ClassStats)
        for method in diagnostic:
            diagnostic[method][seed] = {}
        if args.calibration_runs:
            from hotspot_cutpoints import seed_scores
            oof = seed_scores(args.calibration_runs, seed)
            thresholds[seed] = {}
        for g in HOT_SITES:
            objects = rows[g]
            adapted = np.array([(o["scores"][f"tiny{seed}"] + o["scores"][f"small{seed}"]) / 2 for _, _, o in objects])
            base = np.array([o["scores"]["base"] for _, _, o in objects])
            cap = round(len(objects) * np.median([rate for site, rate in rates.items() if site != g]))
            hot_gt = {k: [o for o in v if o["label"] == "hotspot"] for k, v in gt[g].items()}
            masks = selections(adapted, base, counts[g], cap, args.registered)
            if args.calibration_runs:
                others = [oof[s] for s in HOT_SITES if s != g]
                threshold = f1_threshold(np.concatenate([p for _, p, _ in others]),
                                         np.concatenate([y for _, _, y in others]))
                thresholds[seed][g] = threshold
                masks["xsite"] = adapted >= threshold
            for method, mask in masks.items():
                picked = defaultdict(list)
                for i in np.flatnonzero(mask):
                    key, _, obj = objects[i]
                    picked[key].append(obj)
                stats = ClassStats()
                for key, anomalies in hot_gt.items():
                    stats.add(anomalies, picked[key], cause_of)
                results[method][g] = stats.row()
                totals[method].merge(stats)
                if method in diagnostic:
                    diagnostic[method][seed][g] = selected_crop_errors(gt[g], picked)
        for method, total in totals.items():
            results[method]["ALL"] = total.row()
        details[seed] = results
    summary = {}
    for method in details[args.seeds[0]]:
        summary[method] = {}
        for site in [*HOT_SITES, "ALL"]:
            reps = [details[s][method][site] for s in args.seeds]
            f1 = [r["F1_TIoU"] for r in reps]
            summary[method][site] = {"mean": float(np.mean(f1)),
                                     "std": float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
                                     "pred": [r["pred"] for r in reps]}
    report = {"seeds": args.seeds, "true_counts": counts, "inputs": inputs, "xsite_thresholds": thresholds,
              "summary": summary, "detail": details, "otsu_diagnostics": diagnostic}
    serialized = json.dumps(report, indent=1, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    for method, sites in summary.items():
        print(method, {g: round(row["mean"], 4) for g, row in sites.items()})


if __name__ == "__main__":
    main()
