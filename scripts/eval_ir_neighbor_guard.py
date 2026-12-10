"""Replay three frozen-neighbor vetoes on the exact site-held-out gray detector decisions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from diag_common import ClassStats, frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, cause_of
from eval_ir_consistency import PRIMARY, SEEDS, route, score_calls, verified_inputs
from evaluate import iou, match, to_poly
from ir_neighbor_evidence import PINNED, row_digest
from score_ir_detector_crops import digest


def veto(current, switched, margin, threshold, tracks):
    current = np.asarray(current, dtype=bool)
    margin = np.asarray(margin, dtype=float)
    if current.shape != margin.shape or not np.isfinite(margin).all() or not np.isfinite(threshold) or threshold > 0:
        raise ValueError("Invalid candidate margins or transferred threshold")
    protected = np.zeros_like(current)
    photo_negative = np.zeros_like(current)
    for ids in tracks:
        ids = np.asarray(ids)
        supports = current[ids] & (margin[ids] >= 0.)
        protected[ids] = supports.sum() > supports.astype(int)
        photo_negative[ids] = len(ids) >= 2 and (margin[ids] < 0.).all()
    return {"incumbent": current,
            "source_p05": current & ~(switched & (margin < threshold) & ~protected),
            "zero": current & ~(switched & (margin < 0.) & ~protected),
            "photos_only": current & ~(switched & photo_negative)}


def rows_with_truth(truth, rows):
    by_frame = defaultdict(list)
    for i, (key, _, obj) in enumerate(rows):
        by_frame[key].append((i, to_poly(obj["points"])))
    positive = np.zeros(len(rows), dtype=bool)
    unreachable = []
    for key, objs in truth.items():
        hot = [(i, to_poly(o["points"])) for i, o in enumerate(objs) if o["label"] == "hotspot"]
        pred = by_frame[key]
        matched = match([p for _, p in hot], [p for _, p in pred])
        for _, pi in matched:
            positive[pred[pi][0]] = True
        for hi in set(range(len(hot))) - {g for g, _ in matched}:
            idx, target = hot[hi]
            overlap = max((iou(target, shape)[0] for _, shape in pred), default=0.)
            unreachable.append({"frame": frame_id(key), "annotation": idx, "cause": cause_of(objs[idx]),
                                "max_iou": overlap, "detector_polygons": len(pred)})
    return positive, unreachable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "runs", "prior", "pairs", "margins", "baseline", "train-root", "groups", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--evidence", choices=("dino", "thermal_residual"), default="dino")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output")
    args.seeds = SEEDS
    groups = load_groups(args.groups)
    annotations = load_train_gt("IR", root=args.train_root)
    pairs = json.loads(args.pairs.read_bytes())
    margins = json.loads(args.margins.read_bytes())
    baseline = json.loads(args.baseline.read_bytes())
    if (margins.get("kind", "dino") != args.evidence or margins["groups_sha256"] != digest(args.groups) or
            (args.evidence == "dino" and margins["weights_sha256"] != PINNED)):
        raise ValueError("Different evidence, pretrained weights or group table")
    pooled = defaultdict(lambda: defaultdict(ClassStats))
    report = {"margins_sha256": digest(args.margins), "baseline_sha256": digest(args.baseline),
              "pairs_sha256": digest(args.pairs), "bank_by_site": margins["bank_by_site"], "sites": {}}
    for site in HOT_SITES:
        truth = {k: v for k, v in annotations.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, info = verified_inputs(args, site, truth, pairs)
        inputs = margins["sites"][site]
        if (inputs["excluded"] != site or inputs["scores_sha256"] != info["sha256"] or
                inputs["rows_sha256"] != row_digest(rows) or set(inputs["training_sites"]) != set(groups.values()) - {site}):
            raise ValueError(f"Fold or detector row mismatch in {site}")
        m = np.asarray(inputs["margin"])
        labels, unreachable = rows_with_truth(truth, rows)
        _, self_masks, mixed, switches, _ = route(*arrays, tracks)
        per_seed = {}
        for seed in SEEDS:
            switch = switches[seed][PRIMARY]
            old = mixed[seed] if switch else self_masks[seed]
            per_seed[str(seed)] = veto(old, switch, m, inputs["threshold"], tracks)
        per_seed["majority"] = {method: np.sum([per_seed[str(seed)][method] for seed in SEEDS], axis=0) >= 2
                                for method in per_seed["0"]}
        covered = np.zeros(len(rows), dtype=bool)
        for ids in tracks:
            covered[ids] = True
        current = per_seed["majority"]["incumbent"]
        errors = []
        for idx in np.flatnonzero(current & ~labels):
            key, i, _ = rows[idx]
            errors.append({"frame": frame_id(key), "index": i, "margin": float(m[idx]), "tracked": bool(covered[idx])})
        summaries = {}
        for who, masks in per_seed.items():
            stats, reference_hits = score_calls(truth, rows, masks["incumbent"])
            old_row = stats.row()
            reference_row = baseline["by_site"][site][who]["v76"]
            if any(old_row[k] != reference_row[k] for k in ("tp", "fp", "fn", "cause_recall", "F1_TIoU")):
                raise ValueError(f"Unable to reproduce incumbent for {site}/{who}")
            summaries[who] = {}
            for method, calls in masks.items():
                new_stats, hits = (stats, reference_hits) if method == "incumbent" else score_calls(truth, rows, calls)
                pooled[who][method].merge(new_stats)
                summaries[who][method] = dict(new_stats.row(), lost_matches=sorted(reference_hits - hits),
                                              gained_matches=sorted(hits - reference_hits))
        report["sites"][site] = {"geometry": info["geometry_pairs"], "seed_switches": [switches[s][PRIMARY] for s in SEEDS],
            "source_threshold": inputs["threshold"], "source_calibration": inputs["calibration"],
            "ap_on_detected": float(average_precision_score(labels, m)), "scored": len(rows),
            "matched_if_all_selected": int(labels.sum()), "without_one_to_one_match": unreachable,
            "tracked_majority_tp_fp": [int((current & covered & truth_mask).sum()) for truth_mask in (labels, ~labels)],
            "majority_false_proposals": errors, "outcomes": summaries}
    report["pooled"] = {who: {m: stat.row() for m, stat in methods.items()} for who, methods in pooled.items()}
    regions = {site: item["outcomes"] for site, item in report["sites"].items()}
    for site, results in (regions | {"pooled": report["pooled"]}).items():
        summary = {}
        for method in results["0"]:
            values = [results[str(s)][method]["F1_TIoU"] for s in SEEDS]
            summary[method] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
        report.setdefault("seed_mean_std", {})[site] = summary
        print(site, {m: (r["tp"], r["fp"], round(r["F1_TIoU"], 5)) for m, r in results["majority"].items()}, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
