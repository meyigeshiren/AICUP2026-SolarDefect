"""Evaluate site-level Otsu and transferred normal-frame maximum cutoffs on two all-normal held-out sites."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from diag_common import frame_id, load_groups, load_train_gt
from eval_ir_consistency import AGREEMENT, jaccard, logit_calls, registered_tracks, score_calls
from expand_ir_polygons import expand
from hotspot_cutpoints import logit
from infer import ModuleClassifier
from score_ir_detector_crops import crop_views, digest

SITES = ("G01", "G03", "G09", "G12")
NORMAL = ("G09", "G12")


def finite_cut(maxima, alpha):
    values = np.sort(np.asarray(maxima, dtype=float))
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(values[rank - 1]) if rank <= len(values) else None


def blocks(keys, pairs):
    parents = {k: k for k in keys}

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for row in pairs:
        a, b = ("test/IR/image/" + row[k] for k in ("a", "b"))
        if row["H"] and a in parents and b in parents:
            parents[root(a)] = root(b)
    grouped = defaultdict(list)
    for k in keys:
        grouped[root(k)].append(k)
    return list(grouped.values())


def summarize(truth, rows, calls):
    metric, hits = score_calls(truth, rows, calls)
    return {"metric": metric.row(), "matched": sorted(hits),
            "frames_with_alerts": len({rows[i][0] for i in np.flatnonzero(calls)})}


def frame_relative(values, keys, rows):
    relative = np.zeros_like(values, dtype=float)
    maxima = {}
    by_frame = defaultdict(list)
    for i, (k, _, _) in enumerate(rows):
        by_frame[k].append(i)
    for k in keys:
        ids = by_frame[k]
        if not ids:
            maxima[k] = [0.] * len(values)
            continue
        logits = logit(values[:, ids])
        relative[:, ids] = logits - np.median(logits, axis=1, keepdims=True)
        maxima[k] = relative[:, ids].max(1).tolist()
    return relative, maxima


def peer_evidence(masks, tracks):
    agreement = [jaccard(masks[(s+1) % 3], masks[(s+2) % 3]) for s in range(3)]
    use_cut = np.asarray([v is not None and v < AGREEMENT for v in agreement])
    photo = np.zeros_like(masks)
    for ids in tracks:
        photo[:, ids] = masks[:, ids] & (masks[:, ids].sum(1)[:, None] >= 2)
    return agreement, use_cut[:, None], photo


def replicated_tracks(calls, tracks):
    return sum(int(np.count_nonzero(calls[indices]) >= 2) for indices in tracks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("train-root", "groups", "dev", "classifiers", "pairs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh output path")
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    groups = load_groups(a.groups)
    frames = {k for k, site in groups.items() if site in SITES}
    truth = load_train_gt("IR", frames, a.train_root)
    split_path = a.dev / "data/split_manifest.json"
    split = json.loads(split_path.read_bytes())
    raw_path = a.dev / "validation_raw.json"
    raw = json.loads(raw_path.read_bytes())
    if (split["all_training"] or set(split["train_groups"]) != set(groups.values()) - set(SITES) or
            set(split["val_groups"]) != set(SITES) or set(raw) != set(truth) or set(split["frames"]["val"]) != frames):
        raise ValueError("The development detector or labeled groups differ")
    models, weights = {}, {}
    for s in range(3):
        name = str(s)
        path = a.classifiers / f"seed{s}/IR_last.pt"
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if (set(state["train_groups"]) != set(split["train_groups"]) or state["epoch"] != 12 or
                state["args"]["seed"] != s or state["args"]["input_mode"] != "absolute" or
                state["classes"] != ["normal", "hotspot"]):
            raise ValueError(f"Unexpected classifier training split or recipe at {path}")
        weights[name] = digest(path)
        del state
        models[name] = ModuleClassifier(path, "IR")
    pairs = json.loads(a.pairs.read_bytes())
    data = {}
    for site in SITES:
        target = {k: v for k, v in truth.items() if groups[frame_id(k)] == site}
        positives = sum(o["label"] == "hotspot" for obs in target.values() for o in obs)
        if (site in NORMAL) != (positives == 0):
            raise ValueError("Unexpected official hotspot coverage in calibration group")
        rows, scores, maximum = [], defaultdict(list), {}
        for k in target:
            img = cv2.imread(str(a.train_root / "IR/image" / Path(k).name))
            if img is None:
                raise FileNotFoundError(k)
            valid = [(k, i, {"points": expand(o["points"], .5) or o["points"]}) for i, o in enumerate(raw[k])
                     if len(o["points"]) >= 3 and cv2.contourArea(np.float32(o["points"])) > 1]
            rows.extend(valid)
            frame_scores = defaultdict(list)
            for start in range(0, len(valid), 32):
                pp = [obj["points"] for _, _, obj in valid[start:start + 32]]
                for member, values in crop_views(img, pp, models):
                    frame_scores[member].extend(values.mean(1).tolist())
            maximum[k] = [max(frame_scores[str(s)], default=0.) for s in range(3)]
            for s in range(3):
                scores[str(s)].extend(frame_scores[str(s)])
        values = np.array([scores[str(s)] for s in range(3)])
        relative, relative_max = frame_relative(values, target, rows)
        data[site] = (target, rows, values, maximum, blocks(target, pairs), relative, relative_max)
        print(site, len(target), len(rows), positives, flush=True)
    report = {"sources": {"groups": digest(a.groups), "split": digest(split_path), "raw": digest(raw_path),
                          "detector": digest(a.dev / "training/IR/weights/last.pt"), "pairs": digest(a.pairs)},
              "classifiers": weights, "classifier_training_groups": split["train_groups"], "sites": {}}
    for site, (target, rows, values, maxima, pieces, relative, _) in data.items():
        masks = np.stack([logit_calls(v) for v in values])
        tracks, coverage = registered_tracks({k: raw[k] for k in target}, rows, pairs)
        agreement, use_cut, photo = peer_evidence(masks, tracks)
        repeats = replicated_tracks(masks.sum(0) >= 2, tracks)
        site_report = {"frames": len(target), "proposals": len(rows), "registered_photo_components": len(pieces),
                       "median_module_max_per_seed": np.median(list(maxima.values()), axis=0).tolist(),
                       "otsu": summarize(target, rows, masks.sum(0) >= 2),
                       "fixed_half": summarize(target, rows, (values >= .5).sum(0) >= 2),
                       "otsu_per_seed": [summarize(target, rows, mask) for mask in masks], "transfer": {},
                       "peer_jaccard": agreement, "apply_gate": use_cut.ravel().tolist(), "photo_coverage": coverage,
                       "replicated_majority_tracks": repeats, "adaptive": {}}
        for source in NORMAL:
            if source == site:
                continue
            _, _, _, source_max, source_blocks, _, source_relative_max = data[source]
            bags = {"frame": np.asarray(list(source_max.values())), "component": np.stack([
                np.max([source_max[k] for k in piece], axis=0) for piece in source_blocks])}
            for unit, scores in bags.items():
                for alpha in (.10, .05):
                    cuts = [finite_cut(scores[:, s], alpha) for s in range(3)]
                    row = {"units": len(scores), "per_seed_cut": cuts}
                    if all(cut is not None for cut in cuts):
                        selected = masks & (values > np.asarray(cuts)[:, None])
                        row["result"] = summarize(target, rows, selected.sum(0) >= 2)
                        row["per_seed_pred"] = selected.sum(1).tolist()
                    site_report["transfer"][f"{source}_{unit}_{alpha:.2f}"] = row
            cuts = np.array([finite_cut(bags["frame"][:, s], .10) for s in range(3)])
            relative_calibration = np.asarray(list(source_relative_max.values()))
            relative_cuts = np.array([finite_cut(column, .10) for column in relative_calibration.T])
            if None in cuts or None in relative_cuts:
                continue
            absolute_ok = values > cuts[:, None]
            relative_ok = relative > relative_cuts[:, None]
            rules = {"peer_gated": ~use_cut | absolute_ok, "photo_supported": absolute_ok | photo,
                     "relative": relative_ok, "absolute_or_relative": absolute_ok | relative_ok,
                     "peer_gated_or_photo": ~use_cut | absolute_ok | photo,
                     "two_replicated_modules_keep_site": (repeats >= 2) | absolute_ok}
            site_report["adaptive"][source] = {
                "absolute_cut": cuts.tolist(), "relative_cut": relative_cuts.tolist(),
                "methods": {name: summarize(target, rows, (masks & keep).sum(0) >= 2) for name, keep in rules.items()}}
        report["sites"][site] = site_report
        print(site, "Otsu", site_report["otsu"]["metric"]["tp"], site_report["otsu"]["metric"]["fp"],
              {k: v["result"]["metric"]["pred"] for k, v in site_report["transfer"].items() if "result" in v}, flush=True)
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
