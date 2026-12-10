"""Measure high-resolution IR proposals and preserve the incumbent classifier's module identities."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import PRIMARY, SEEDS, registered_tracks, route, score_calls
from eval_ir_neighbor_guard import rows_with_truth
from evaluate import match, to_poly
from expand_ir_polygons import expand
from infer import run
from score_ir_detector_crops import digest
from select_eo_edge_geometry import halfway


def aligned_geometries(rows, new):
    """Use an alternate outline only for a one-to-one IoU match. Keep unmatched incumbent outlines."""
    a = [to_poly(row["points"]) for row in rows]
    b = [to_poly(row["points"]) for row in new]
    matched = dict(match(a, b))
    half, full = [], []
    for i, obj in enumerate(rows):
        proposed = obj["points"]
        mid = None
        if i in matched:
            proposed = new[matched[i]]["points"]
            mid = halfway(np.float32(obj["points"]), np.float32(proposed))
        half.append(dict(obj, points=mid.round(3).tolist() if mid is not None else obj["points"]))
        full.append(dict(obj, points=proposed))
    return half, full, len(matched)


def majority(frames, rows, pairs):
    tracks, _ = registered_tracks(frames, rows, pairs)
    arrays = [np.array([[obj["views"]["base" if s == 0 and arm == "base" else f"{arm}{s}"]
                        for _, _, obj in rows] for s in SEEDS], dtype=np.float32) for arm in ("base", "tiny", "small")]
    _, single, mixed, switches, _ = route(*arrays, tracks)
    return np.sum([mixed[s] if switches[s][PRIMARY] else single[s] for s in SEEDS], axis=0) >= 2


def main():
    from ultralytics import YOLO
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "scores", "train-root", "groups", "pairs", "baseline", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--site", choices=HOT_SITES, action="append")
    parser.add_argument("--size", type=int, default=1280)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh path")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    groups = load_groups(args.groups)
    annotations = load_train_gt("IR", root=args.train_root)
    pairs = json.loads(args.pairs.read_bytes())
    reference = json.loads(args.baseline.read_bytes())
    report = {"size": args.size, "orig_size": 960, "conf": .05, "expand": .5, "sites": {},
              "groups_sha256": digest(args.groups), "baseline_sha256": digest(args.baseline),
              "pairs_sha256": digest(args.pairs)}
    for site in args.site or HOT_SITES:
        fold = args.runs / "ir_folds_base_20261124" / f"base_{site}"
        split = json.loads((fold / "data/split_manifest.json").read_bytes())
        weight = fold / "training/IR/weights/last.pt"
        path = args.scores / f"{site}.json"
        data = json.loads(path.read_bytes())
        truth = {k: v for k, v in annotations.items() if groups[frame_id(k)] == site}
        frames = data["frames"]
        if (split["val_groups"] != [site] or split["evaluation_is_training_data"] or
                set(split["train_groups"]) != set(groups.values()) - {site} or data["held_out"] != site or
                set(frames) != set(truth) or data["raw_sha256"] != digest(fold / "validation_raw.json") or
                data["expand_px"] != .5 or data["view_order"] != ["original", "horizontal_flip"]):
            raise ValueError(f"Inconsistent held-out detector inputs in {site}")
        yolo = YOLO(str(weight))
        pred = run(yolo, [args.train_root / "IR/image" / Path(k).name for k in frames], "IR", .05, .05, args.size)
        by_method = defaultdict(list)
        count = Counter()
        for key, objects in frames.items():
            incumbent = [o for o in objects if o["scores"]]
            new = []
            for obj in pred[frame_id(key)]:
                pts = obj["points"]
                if len(pts) < 3 or cv2.contourArea(np.float32(pts)) <= 1:
                    continue
                new.append({"points": expand(pts, .5) or pts})
            half, full, matched = aligned_geometries(incumbent, new)
            count.update(anchors=len(incumbent), high_res=len(new), matched_across_resolutions=matched)
            indices = [i for i, o in enumerate(objects) if o["scores"]]
            for method, items in (("incumbent", incumbent), ("midpoint", half), ("alternate", full)):
                by_method[method].extend((key, i, obj) for i, obj in zip(indices, items, strict=True))
            by_method["all_high_res"].extend((key, i, obj) for i, obj in enumerate(new))
        calls = majority(frames, by_method["incumbent"], pairs)
        summaries = {}
        reference_hits = None
        for name, rows in by_method.items():
            labels, missed = rows_with_truth(truth, rows)
            out = {"could_match": int(labels.sum()), "missed_geometry": missed}
            if name != "all_high_res":
                stats, hits = score_calls(truth, rows, calls)
                if name == "incumbent":
                    reference_hits = hits
                    old = reference["by_site"][site]["majority"]["v76"]
                    if any(stats.row()[k] != old[k] for k in ("F1_TIoU", "tp", "fp", "fn")):
                        raise ValueError("Incumbent does not reproduce")
                out.update(hotspot=stats.row(), gained=sorted(hits - reference_hits), lost=sorted(reference_hits - hits))
            summaries[name] = out
        report["sites"][site] = {"actual_frames": len(frames), "sources": {"model_sha256": digest(weight),
            "incumbent_sha256": digest(path), "split_sha256": digest(fold / "data/split_manifest.json")},
            "counts": dict(count), "metrics": summaries}
        print(site, {k: (v["could_match"], v.get("hotspot", {}).get("tp"), v.get("hotspot", {}).get("F1_TIoU"))
                     for k, v in summaries.items()}, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
