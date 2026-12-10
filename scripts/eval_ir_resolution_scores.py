"""Re-score 1280 IR detector polygons with the nine archived LOSO classifiers and test duplicate-aware rescues."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from audit_ir_overlapping_hotspots import suppress
from audit_ir_projected_hotspots import append_new_outlines, projected_methods
from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import PRIMARY, SEEDS, registered_tracks, route, score_calls
from eval_ir_resolution_geometry import aligned_geometries, majority
from eval_ir_field_border import decisions, field_contacts
from expand_ir_photo_pairs import merged_pairs
from evaluate import iou, match, to_poly
from expand_ir_polygons import expand
from infer import ModuleClassifier, run
from score_ir_detector_crops import crop_views, digest
from select_eo_edge_geometry import halfway


def fresh_candidates(old, new):
    """Return alternate polygon indices not already represented by any anchor, including contained fragments."""
    a, b = [[to_poly(o["points"]) for o in objs] for objs in (old, new)]
    matched = {j for _, j in match(a, b)}
    result = []
    for j, p in enumerate(b):
        if j in matched or p is None:
            continue
        edges = p.bounds
        for g in a:
            if g is None:
                continue
            lo, top, right, bottom = g.bounds
            if edges[0] >= right or lo >= edges[2] or edges[1] >= bottom or top >= edges[3]:
                continue
            if iou(g, p)[1] > .5 * min(g.area, p.area):
                break
        else:
            result.append(j)
    return result


def rescore(frames, images, models):
    for key, objects in frames.items():
        image = cv2.imread(str(images / Path(key).name))
        if image is None:
            raise FileNotFoundError(key)
        for start in range(0, len(objects), 32):
            batch = objects[start:start + 32]
            for name, values in crop_views(image, [obj["points"] for obj in batch], models):
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid high-resolution score in {key}")
                for obj, pair in zip(batch, values, strict=True):
                    obj.setdefault("views", {})[name] = pair.tolist()
    return [(key, i, obj) for key, items in frames.items() for i, obj in enumerate(items)]


def method_summary(truth, rows, calls, original):
    stats, hits = score_calls(truth, rows, calls)
    return dict(stats.row(), lost=sorted(original - hits), gained=sorted(hits - original))


def positive_union(anchors, old_calls, alternatives, votes, drop_fragments):
    by_frame, new_by_frame = defaultdict(list), defaultdict(list)
    for idx in np.flatnonzero(old_calls):
        key, _, obj = anchors[idx]
        by_frame[key].append(obj)
    for idx in np.flatnonzero(votes >= 2):
        key, _, obj = alternatives[idx]
        new_by_frame[key].append((obj, votes[idx]))
    result = []
    for key in sorted(by_frame.keys() | new_by_frame.keys()):
        old = by_frame[key]
        new = [o for o, _ in new_by_frame[key]]
        pairs = match([to_poly(o["points"]) for o in old], [to_poly(o["points"]) for o in new])
        mapped = dict(pairs)
        kept = []
        for i, obj in enumerate(old):
            points = obj["points"]
            if i in mapped:
                mid = halfway(np.float32(points), np.float32(new[mapped[i]]["points"]))
                if mid is not None:
                    points = mid.round(3).tolist()
            kept.append({"points": points})
        add = fresh_candidates(old, new) if drop_fragments else sorted(set(range(len(new))) - set(mapped.values()))
        kept.extend(new[i] for i in add if new_by_frame[key][i][1] == 3)
        result.extend((key, i, obj) for i, obj in enumerate(kept))
    return result


def suppress_union(rows, rule):
    """Drop the smaller outline in an overlapping pair within the same photograph."""
    kept = []
    for _, group in groupby(rows, key=lambda row: row[0]):
        group = list(group)
        objects = [row[2] for row in group]
        polygons = [to_poly(obj["points"]) for obj in objects]
        areas = [poly.area if poly is not None else 0. for poly in polygons]
        selected = suppress(objects, areas, rule)
        kept.extend(row for i, row in enumerate(group) if i in selected)
    return kept


def main():
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "scores", "train-root", "groups", "pairs", "geometry", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--deduplicate-union", action="store_true")
    p.add_argument("--projection-pairs", type=Path)
    p.add_argument("--combined-reference", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh report")
    if bool(args.projection_pairs) != bool(args.combined_reference) or (args.projection_pairs and not args.deduplicate_union):
        p.error("Cross-photo fusion requires the reference, the photo pairs, and --deduplicate-union")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    geometry = json.loads(args.geometry.read_bytes())
    groups = load_groups(args.groups)
    truth_all = load_train_gt("IR", root=args.train_root)
    pairs = json.loads(args.pairs.read_bytes())
    images = args.train_root / "IR/image"
    report = {"geometry_sha256": digest(args.geometry), "sites": {}}
    if args.projection_pairs:
        expanded = merged_pairs(args.pairs, args.projection_pairs, "train")
        combined_reference = json.loads(args.combined_reference.read_bytes())
        report["photo_fusion_sources"] = {"registrations": digest(args.projection_pairs), "baseline": digest(args.combined_reference)}
    if geometry["size"] != 1280 or geometry["groups_sha256"] != digest(args.groups) or geometry["pairs_sha256"] != digest(args.pairs):
        raise ValueError("Unexpected geometry validation inputs")
    for site in HOT_SITES:
        truth = {k: v for k, v in truth_all.items() if groups[frame_id(k)] == site}
        fold = args.runs / "ir_folds_base_20261124" / f"base_{site}"
        weight = fold / "training/IR/weights/last.pt"
        path = args.scores / f"{site}.json"
        data = json.loads(path.read_bytes())
        old = data["frames"]
        source = geometry["sites"][site]["sources"]
        if digest(weight) != source["model_sha256"] or digest(path) != source["incumbent_sha256"] or set(old) != set(truth):
            raise ValueError("Different detector, score cache or fold")
        yolo = YOLO(str(weight))
        pred = run(yolo, [images / Path(k).name for k in old], "IR", .05, .05, 1280)
        del yolo
        frames, anchors, mids, new_ids = {}, [], [], set()
        for key, items in old.items():
            fresh = []
            for obj in pred[frame_id(key)]:
                pts = obj["points"]
                if len(pts) >= 3 and cv2.contourArea(np.float32(pts)) > 1:
                    fresh.append({"points": expand(pts, .5) or pts})
            frames[key] = fresh
            valid = [(i, o) for i, o in enumerate(items) if o["scores"]]
            base = [o for _, o in valid]
            h, _, _ = aligned_geometries(base, fresh)
            for (i, obj), middle in zip(valid, h, strict=True):
                anchors.append((key, i, obj))
                mids.append((key, i, middle))
            new_ids.update((key, j) for j in fresh_candidates(base, fresh))
        old_calls = majority(old, anchors, pairs)
        base_stats, original = score_calls(truth, anchors, old_calls)
        if base_stats.row()["F1_TIoU"] != geometry["sites"][site]["metrics"]["incumbent"]["hotspot"]["F1_TIoU"]:
            raise ValueError("Different incumbent")
        models = {}
        for name, member in data["models"].items():
            checkpoint = Path(member["checkpoint"])
            if digest(checkpoint) != member["sha256"] or set(member["train_groups"]) != set(groups.values()) - {site}:
                raise ValueError(f"Invalid classifier {name} in {site}")
            models[name] = ModuleClassifier(checkpoint, "IR")
        rows = rescore(frames, images, models)
        del models
        tracks, coverage = registered_tracks(frames, rows, pairs)
        arrays = [np.float32([[o["views"]["base" if s == 0 and arm == "base" else f"{arm}{s}"]
                               for _, _, o in rows] for s in SEEDS]) for arm in ("base", "tiny", "small")]
        _, self_masks, mixed, switches, _ = route(*arrays, tracks)
        votes = np.sum([mixed[s] if switches[s][PRIMARY] else self_masks[s] for s in SEEDS], axis=0)
        full = method_summary(truth, rows, votes >= 2, original)
        fresh_indices = [i for i, (k, j, _) in enumerate(rows) if (k, j) in new_ids and votes[i] == 3]
        rescued = [rows[i] for i in fresh_indices]
        result = {"1280_reclassified": full, "midpoint_plus_unanimous_new": method_summary(truth, mids + rescued,
            np.concatenate([old_calls, np.ones(len(rescued), dtype=bool)]), original),
            "midpoint": method_summary(truth, mids, old_calls, original)}
        for name, drop in (("positive_union", False), ("positive_union_no_fragments", True)):
            positive = positive_union(anchors, old_calls, rows, votes, drop)
            result[name] = method_summary(truth, positive, np.ones(len(positive), dtype=bool), original)
            if args.deduplicate_union and drop:
                for rule in ("iou50", "contained80"):
                    kept = suppress_union(positive, rule)
                    result[name + "_" + rule] = method_summary(truth, kept, np.ones(len(kept), dtype=bool), original)
                    if rule == "iou50" and args.projection_pairs:
                        base_union = kept
        if args.projection_pairs:
            old_tracks, _ = registered_tracks(old, anchors, pairs)
            old_arrays = [np.float32([[o["views"]["base" if s == 0 and arm == "base" else f"{arm}{s}"]
                for _, _, o in anchors] for s in SEEDS]) for arm in ("base", "tiny", "small")]
            edge, corner, raster, _ = field_contacts(anchors, images)
            masks, _, old_switches = decisions(old_arrays, old_tracks, edge, corner, raster)
            if sum(old_switches) >= 2:
                base_union = [r for r, hot in zip(anchors, masks["majority"]["switched_raster_untracked"], strict=True) if hot]
            replay = method_summary(truth, base_union, np.ones(len(base_union), dtype=bool), original)
            ref = combined_reference["sites"][site]["actual"]
            if json.loads(json.dumps(replay)) != ref:
                raise ValueError(f"Cross-photo starting point differs in {site}")
            by_frame = {k: [] for k in old}
            for (k, i, obj), hot in zip(anchors, old_calls, strict=True):
                by_frame[k].append((i, obj, hot))
            additions, _ = projected_methods(by_frame, expanded)
            for mode, extras in (("one", additions["combined_one"]), ("two", additions["combined_two"]),
                                 ("two_matching_one_missing", additions["matched_two"] + additions["missing_one"])):
                final = append_new_outlines(base_union, extras)
                result["photo_" + mode] = method_summary(truth, final, np.ones(len(final), dtype=bool), original)
        # One stride-32 feature cell at the baseline 960 detector input, expressed in the native 640-wide frame.
        short_side = np.median([min(cv2.minAreaRect(np.float32(o["points"]))[1]) for _, _, o in anchors])
        small = bool(short_side * 960 / 640 <= 32)
        result["size_routed_union"] = result["positive_union"] if small else result["midpoint"]
        report["sites"][site] = {"sources": source, "classifiers": {k: m["sha256"] for k, m in data["models"].items()},
            "geometry": coverage, "scored": len(rows), "new_nonduplicate_proposals": len(new_ids),
            "median_native_short_side": float(short_side), "size_route_uses_union": small,
            "unanimous_new": len(rescued), "switches": [v[PRIMARY] for v in switches.values()], "metrics": result}
        print(site, {k: (m["tp"], m["fp"], round(m["F1_TIoU"], 5)) for k, m in result.items()}, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
