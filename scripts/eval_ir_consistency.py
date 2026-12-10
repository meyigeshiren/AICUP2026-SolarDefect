"""Replay pre-registered trust decisions on actual held-out IR detector crops."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from diag_common import GROUPS_CSV, TRAIN, ClassStats, frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, cause_of
from eval_ir_detected_cutpoints import read_site, top_count
from eval_ir_site_otsu import otsu_calls
from evaluate import match, to_poly
from hotspot_cutpoints import V70_GRAY_RATE, logit, otsu_cut
from multiview_vote import components
from score_ir_detector_crops import digest

SEEDS = (0, 1, 2)
AGREEMENT = 0.80
MIN_POSITIVE_TRACKS = 10
PRIMARY = "peers_with_base"
RARE = {"H_bypass", "H_cellcrack"}


def logit_calls(probabilities):
    x = logit(probabilities)
    return x >= otsu_cut(x)


def jaccard(left, right):
    union = int(np.count_nonzero(left | right))
    return float(np.count_nonzero(left & right) / union) if union else None


def physical_agreement(mask, tracks):
    rates = []
    for indices in tracks:
        positives = int(mask[indices].sum())
        if positives:
            negatives = len(indices) - positives
            union_pairs = len(indices) * (len(indices) - 1) - negatives * (negatives - 1)
            rates.append(positives * (positives - 1) / union_pairs)
    return (float(np.mean(rates)) if rates else None), len(rates)


def low_agreement(value):
    return value is not None and value < AGREEMENT


def route(base, tiny, small, tracks):
    """Inputs have axes (seed, detector crop, view); routing does not consume labels or site IDs."""
    # ModuleClassifier averages its views in float32, then the deployment ensemble averages members.
    base_p, tiny_p, small_p = [a.mean(axis=2, dtype=np.float32).astype(float) for a in (base, tiny, small)]
    adapted = (tiny_p + small_p) / 2
    self_masks = [logit_calls(p) for p in adapted]
    mixed_masks = [otsu_calls(np.sqrt(b * p)) for b, p in zip(base_p, adapted, strict=True)]
    routes, evidence = {}, {}
    for seed in SEEDS:
        a, b = (s for s in SEEDS if s != seed)
        self_j = jaccard(self_masks[a], self_masks[b])
        mixed_j = jaccard(mixed_masks[a], mixed_masks[b])
        arch_j = jaccard(logit_calls(tiny_p[seed]), logit_calls(small_p[seed]))
        views = (tiny[seed].astype(float) + small[seed].astype(float)) / 2
        flip_j = jaccard(logit_calls(views[:, 0]), logit_calls(views[:, 1]))
        physical_j, support = physical_agreement(self_masks[seed], tracks)
        routes[seed] = {
            PRIMARY: low_agreement(self_j) and mixed_j is not None and mixed_j > self_j,
            "peers_self_only": low_agreement(self_j),
            "architectures": low_agreement(arch_j),
            "horizontal_flip": low_agreement(flip_j),
            "physical_views": support >= MIN_POSITIVE_TRACKS and low_agreement(physical_j),
        }
        evidence[seed] = {"peers": [a, b], "self_j": self_j, "mixed_j": mixed_j, "architecture_j": arch_j,
                          "flip_j": flip_j, "physical_j": physical_j, "positive_tracks": support}
    return adapted, self_masks, mixed_masks, routes, evidence


def registered_tracks(frames, rows, pairs):
    index = {(key, detector_index): i for i, (key, detector_index, _) in enumerate(rows)}
    usable_pairs = [p for p in pairs if p["H"] and p["a"] != p["b"]
                    and all("test/IR/image/" + p[k] in frames for k in ("a", "b"))]
    tracks = []
    groups = components(frames, usable_pairs)
    for group in groups:
        if len({key for key, _ in group}) == len(group) and all(item in index for item in group):
            tracks.append(np.array([index[item] for item in group], dtype=int))
    return tracks, {"pairs": len(usable_pairs), "components": len(groups), "valid_tracks": len(tracks),
                    "covered_crops": sum(len(track) for track in tracks)}


def verified_inputs(args, site, truth, pairs):
    rows, info = read_site(site, args, truth)
    current = json.loads((args.scores / f"{site}.json").read_bytes())
    prior = json.loads((args.prior / f"{site}.json").read_bytes())
    if current["view_order"] != ["original", "horizontal_flip"] or current["raw_sha256"] != prior["raw_sha256"]:
        raise ValueError(f"View order or detector source differs for {site}")
    names = set(info["models"])
    expected = {f"{arm}{s}" for arm in ("base", "tiny", "small") for s in SEEDS} - {"base0"} | {"base"}
    if names != expected:
        raise ValueError(f"Unexpected model set for {site}: {names}")
    for arm in ("base", "tiny", "small"):
        for s in SEEDS:
            name = "base" if arm == "base" and s == 0 else f"{arm}{s}"
            m = info["models"][name]
            reference_groups = set(info["models"]["base"]["train_groups"])
            if (m["seed"] != s or m["epoch"] != 12 or set(m["train_groups"]) != reference_groups or
                    site in reference_groups or len(reference_groups) != 11 or
                    (arm == "base" and (m["extra_index"] or m["mmd_weight"] != 0)) or
                    (arm != "base" and (not m["extra_index"] or m["mmd_weight"] != 0.01)) or
                    ("small" if arm == "small" else "tiny") not in m["backbone"]):
                raise ValueError(f"Invalid labeled split or training provenance for {site}/{name}")
    for name, record in prior["models"].items():
        if record["sha256"] != info["models"][name]["sha256"]:
            raise ValueError(f"Prior weight differs for {site}/{name}")
    frames = current["frames"]
    if set(prior["frames"]) != set(frames):
        raise ValueError(f"Missing prior frames for {site}")
    max_diff = 0.0
    for key, objects in frames.items():
        for obj, old in zip(objects, prior["frames"][key], strict=True):
            if obj["points"] != old["points"] or bool(obj["scores"]) != bool(old["scores"]):
                raise ValueError(f"Invalid prior detector alignment in {key}")
            if obj["scores"]:
                if set(obj["views"]) != names:
                    raise ValueError(f"Incomplete view outputs in {key}")
                max_diff = max(max_diff, *(abs(obj["scores"][name] - p) for name, p in old["scores"].items()))
    if max_diff > 1e-5:
        raise ValueError(f"Deployment probability replay differs by {max_diff} in {site}")
    arrays = []
    for arm in ("base", "tiny", "small"):
        array = np.array([[obj["views"]["base" if arm == "base" and s == 0 else f"{arm}{s}"]
                           for _, _, obj in rows] for s in SEEDS], dtype=np.float32)
        if array.shape != (3, len(rows), 2) or not np.all((array >= 0) & (array <= 1)):
            raise ValueError(f"Invalid {arm} view tensor in {site}")
        arrays.append(array)
    tracks, coverage = registered_tracks(frames, rows, pairs)
    info.update(geometry_pairs=coverage, max_prior_probability_difference=max_diff,
                sha256=digest(args.scores / f"{site}.json"))
    return rows, arrays, tracks, info


def score_calls(truth, rows, mask):
    predicted = defaultdict(list)
    for i in np.flatnonzero(mask):
        key, _, obj = rows[i]
        predicted[key].append(obj)
    stats, hits = ClassStats(), set()
    for key, annotations in truth.items():
        ids = [i for i, obj in enumerate(annotations) if obj["label"] == "hotspot"]
        gt = [annotations[i] for i in ids]
        picks = predicted[key]
        stats.add(gt, picks, cause_of)
        if gt and picks:
            pairs = match([to_poly(o["points"]) for o in gt], [to_poly(o["points"]) for o in picks])
            hits.update((key, ids[i], cause_of(gt[i])) for i, _ in pairs)
    if len(hits) != stats.tp:
        raise ValueError("Per-instance match count does not equal true positives")
    return stats, hits


def gate_failures(name, summary, details):
    fails = []
    pooled = summary[name]["ALL"]
    for ref in ("gray_rate", "xsite"):
        if pooled["mean"] < summary[ref]["ALL"]["mean"] + .05:
            fails.append(f"Pooled mean misses the {ref} margin")
    if pooled["std"] > .05:
        fails.append("Pooled standard deviation exceeds 0.05")
    for site in HOT_SITES:
        if summary[name][site]["mean"] < summary["gray_rate"][site]["mean"] - .10:
            fails.append(f"{site} below the gray-rate site floor")
        measurements = [details[s][name][site] for s in SEEDS]
        if np.mean([r["pred"] for r in measurements]) > 5 * measurements[0]["gt"] + 10:
            fails.append(f"{site} above the site count limit")
        for s, row in zip(SEEDS, measurements, strict=True):
            lost = row["lost_vs_self"]
            if site == "G01" and (row["tp"] != 7 or row["pred"] > 45):
                fails.append(f"G01 s{s}: TP {row['tp']}, predicted {row['pred']}")
            if site == "G02" and lost:
                fails.append(f"G02 s{s}: lost {len(lost)} self matches")
            rare = [cause for _, _, cause in lost if cause in RARE]
            if rare:
                fails.append(f"{site} s{s}: lost {len(rare)} prior rare matches")
    return fails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path, help="last round's four caches and detected_cutpoints.json")
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train-root", default=TRAIN, type=Path, help="official train directory containing IR/label")
    parser.add_argument("--groups", default=GROUPS_CSV, type=Path, help="official train_groups.csv")
    args = parser.parse_args()
    args.seeds = SEEDS
    if args.out.exists():
        parser.error("Choose a new output path")
    pairs = json.loads(args.pairs.read_bytes())
    prior_path = args.prior / "detected_cutpoints.json"
    prior = json.loads(prior_path.read_bytes())
    groups = load_groups(args.groups)
    gt = load_train_gt("IR", root=args.train_root)
    inputs, decisions = {}, {}
    details = {s: defaultdict(dict) for s in SEEDS}
    totals = {s: defaultdict(ClassStats) for s in SEEDS}
    for site in HOT_SITES:
        truth = {k: v for k, v in gt.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, inputs[site] = verified_inputs(args, site, truth, pairs)
        if set(inputs[site]["models"]["base"]["train_groups"]) != set(groups.values()) - {site}:
            raise ValueError(f"Classifier groups do not match the official split for {site}")
        print(f"{site}: {len(rows)} scored crops, {len(tracks)} registered module tracks", flush=True)
        adapted, self_masks, mixed_masks, switches, evidence = route(*arrays, tracks)
        decisions[site] = {s: dict(evidence[s], switches=switches[s]) for s in SEEDS}
        for s in SEEDS:
            masks = {"self": self_masks[s], "geometric": mixed_masks[s],
                     "gray_rate": top_count(adapted[s], round(V70_GRAY_RATE * len(rows))),
                     "xsite": adapted[s] >= prior["xsite_thresholds"][str(s)][site]}
            scored = {m: score_calls(truth, rows, mask) for m, mask in masks.items()}
            choices = {name: name for name in scored}
            choices.update({m: "geometric" if switch else "self" for m, switch in switches[s].items()})
            self_hits = scored["self"][1]
            for m, choice in choices.items():
                stats, hits = scored[choice]
                row = stats.row()
                if m in ("self", "gray_rate", "xsite"):
                    ref = prior["detail"][str(s)]["otsu" if m == "self" else m][site]
                    if (row["pred"] != ref["pred"] or row["cause_recall"] != ref["cause_recall"]
                            or abs(row["F1_TIoU"] - ref["F1_TIoU"]) > 1e-9):
                        raise ValueError(f"Reference baseline differs for {site}/s{s}/{m}")
                details[s][m][site] = dict(row, picked=choice, lost_vs_self=sorted(self_hits - hits),
                                           gained_vs_self=sorted(hits - self_hits))
                totals[s][m].merge(stats)
    summary = {}
    for m in totals[0]:
        for s in SEEDS:
            details[s][m]["ALL"] = totals[s][m].row()
        summary[m] = {}
        for site in [*HOT_SITES, "ALL"]:
            scores = [details[s][m][site]["F1_TIoU"] for s in SEEDS]
            summary[m][site] = {"mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1))}
    checks = {m: gate_failures(m, summary, details) for m in decisions[HOT_SITES[0]][0]["switches"]}
    report = {"primary": PRIMARY, "seeds": SEEDS, "agreement_threshold": AGREEMENT, "inputs": inputs,
              "pairs_sha256": digest(args.pairs), "previous_metrics_sha256": digest(prior_path),
              "decisions": decisions, "summary": summary, "detail": details, "failed_criteria": checks}
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(data)
    for m, result in summary.items():
        print(m, {g: round(result[g]["mean"], 4) for g in [*HOT_SITES, "ALL"]})
    print("Primary gate:", checks[PRIMARY] or "passed")


if __name__ == "__main__":
    main()
