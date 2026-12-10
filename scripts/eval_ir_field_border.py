"""Evaluate image-field truncation and registered-photo coverage against true held-out hotspot proposals."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from diag_common import ClassStats, frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import PRIMARY, SEEDS, registered_tracks, route, score_calls, verified_inputs
from eval_ir_neighbor_guard import rows_with_truth
from expand_ir_photo_pairs import merged_pairs
from evaluate import iou, to_poly
from rootcause import categorize
from score_ir_detector_crops import digest

V77_SHA = "40e4a50ad29da4603a627ba688ad84f2d5bf3a0cc8b0d2dca4ff8c4e73c6c76a"
PIXELS = 3.


def field_bounds(image):
    """Find the active rectangular field, ignoring isolated pixels and thin overlays in the black margin."""
    mask = image.max(2) > 8
    row, col = mask.sum(1), mask.sum(0)
    if not mask.any():
        return None
    ys = np.flatnonzero(row >= max(1, .05 * row.max()))
    xs = np.flatnonzero(col >= max(1, .05 * col.max()))
    return np.array([xs[0], ys[0], xs[-1], ys[-1]], dtype=float)


def field_contacts(rows, images):
    edge, corner, raster, bounds, sizes = [], [], [], {}, {}
    for key, _, obj in rows:
        if key not in bounds:
            image = cv2.imread(str(images / Path(key).name))
            if image is None:
                raise FileNotFoundError(key)
            bounds[key] = field_bounds(image)
            sizes[key] = image.shape[:2]
        points = np.asarray(obj["points"])
        x0, y0 = points.min(0)
        x1, y1 = points.max(0)
        height, width = sizes[key]
        raster.append(min(x0, y0, width - 1 - x1, height - 1 - y1) <= PIXELS)
        field = bounds[key]
        if field is None:
            edge.append(False)
            corner.append(False)
            continue
        left, top, right, bottom = field
        side = x0 <= left + PIXELS or x1 >= right - PIXELS
        cap = y0 <= top + PIXELS or y1 >= bottom - PIXELS
        edge.append(side or cap)
        corner.append(side and cap)
    return np.asarray(edge), np.asarray(corner), np.asarray(raster), bounds


def calls_by_rule(current, switched, edge, corner, raster, covered):
    return {"incumbent": current, "switched_corner_untracked": current & ~(switched & corner & ~covered),
            "switched_edge_untracked": current & ~(switched & edge & ~covered),
            "switched_corner": current & ~(switched & corner),
            "any_site_corner_untracked": current & ~(corner & ~covered),
            "switched_raster_untracked": current & ~(switched & raster & ~covered),
            "any_site_raster_untracked": current & ~(raster & ~covered)}


def decisions(arrays, tracks, edge, corner, raster):
    _, self_masks, mixed, switches, _ = route(*arrays, tracks)
    covered = np.zeros(len(edge), dtype=bool)
    for ids in tracks:
        covered[ids] = True
    seeds = {}
    for s in SEEDS:
        switched = switches[s][PRIMARY]
        current = mixed[s] if switched else self_masks[s]
        seeds[str(s)] = calls_by_rule(current, switched, edge, corner, raster, covered)
    seeds["majority"] = {m: sum(seeds[str(s)][m].astype(int) for s in SEEDS) >= 2 for m in seeds["0"]}
    return seeds, covered, [switches[s][PRIMARY] for s in SEEDS]


def train_report(args):
    groups = load_groups(args.groups)
    truth_all = load_train_gt("IR", root=args.train_root)
    pairs = merged_pairs(args.pairs, args.extra_pairs, "train")
    reference = json.loads(args.baseline.read_bytes())
    stats = defaultdict(lambda: defaultdict(ClassStats))
    sites = {}
    for site in HOT_SITES:
        truth = {k: v for k, v in truth_all.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, info = verified_inputs(args, site, truth, pairs)
        edge, corner, raster, bounds = field_contacts(rows, args.train_root / "IR/image")
        masks, covered, switches = decisions(arrays, tracks, edge, corner, raster)
        labels, _ = rows_with_truth(truth, rows)
        alerts = []
        for i in np.flatnonzero(masks["majority"]["incumbent"]):
            key, j, o = rows[i]
            poly = to_poly(o["points"])
            overlap, label = max(((iou(poly, to_poly(gt["points"]))[0], gt["label"]) for gt in truth[key]),
                                 default=(0., None))
            alerts.append({"frame": frame_id(key), "i": j, "true_proposal": bool(labels[i]), "edge": bool(edge[i]),
                "corner": bool(corner[i]), "raster": bool(raster[i]), "covered": bool(covered[i]),
                "active_field": bounds[key].tolist() if bounds[key] is not None else None,
                "best_gt_iou": overlap, "best_gt_label": label})
        results = {}
        for seed, methods in masks.items():
            baseline, hits = score_calls(truth, rows, methods["incumbent"])
            old = reference["by_site"][site][seed]["v76"]
            if any(baseline.row()[k] != old[k] for k in ("tp", "fp", "fn", "F1_TIoU")):
                raise ValueError(f"Different reference for {site}/{seed}")
            results[seed] = {}
            for method, mask in methods.items():
                measured, matched = (baseline, hits) if np.array_equal(mask, methods["incumbent"]) else score_calls(truth, rows, mask)
                stats[seed][method].merge(measured)
                results[seed][method] = dict(measured.row(), lost=sorted(hits - matched), gained=sorted(matched - hits))
        sites[site] = {"scores_sha256": info["sha256"], "seed_switches": switches, "results": results,
                       "incumbent_alerts": alerts}
        print(site, {m: (r["tp"], r["fp"], round(r["F1_TIoU"], 5)) for m, r in results["majority"].items()}, flush=True)
    pooled = {s: {m: v.row() for m, v in methods.items()} for s, methods in stats.items()}
    averages = {}
    for site, by_seed in {**{g: item["results"] for g, item in sites.items()}, "pooled": pooled}.items():
        averages[site] = {}
        for m in by_seed["0"]:
            f1 = [by_seed[str(s)][m]["F1_TIoU"] for s in SEEDS]
            averages[site][m] = {"mean": float(np.mean(f1)), "std": float(np.std(f1, ddof=1))}
    return {"tolerance_px": PIXELS, "baseline_sha256": digest(args.baseline), "pairs_sha256": digest(args.pairs),
            "extra_pairs_sha256": digest(args.extra_pairs) if args.extra_pairs else None,
            "sites": sites, "pooled": pooled, "seed_mean_std": averages}


def test_report(args):
    from check_ir_consistency_test import BASE, TINY, SMALL, verified_sites
    from verify_submission_guard import run as guard

    paths = ("views", "v70", "v77", "clusters", "pairs", "base_reference", "self_reference")
    if digest(args.v77) != V77_SHA:
        raise ValueError("Expected the official V77 artifact")
    inputs = {name: json.loads(getattr(args, name).read_bytes()) for name in paths}
    views, ref, clusters = inputs["views"], inputs["v77"], inputs["clusters"]
    by_group, _ = verified_sites(views, inputs["v70"], clusters, inputs["base_reference"], inputs["self_reference"])
    report, demotions = {}, []
    for site, rows in by_group.items():
        keys = {k for k, _, _ in rows}
        is_palette = {bool(clusters["palette"][Path(k).name]) for k in keys}
        if len(is_palette) != 1:
            raise ValueError("Mixed palette within a virtual site")
        frames = {k: views["frames"][k] for k in keys}
        lookup = {}
        for key in keys:
            for obj in ref[key]:
                token = tuple(map(tuple, obj["points"]))
                if (key, token) in lookup:
                    raise ValueError("Duplicate V77 polygon identity")
                lookup[(key, token)] = obj
        official = [lookup[(key, tuple(map(tuple, obj["points"])))] for key, _, obj in rows]
        original = np.asarray([o["label"] == "hotspot" for o in official])
        if original.sum() != sum(o["label"] == "hotspot" for k in keys for o in ref[k]):
            raise ValueError("Unaccounted V77 prediction")
        if is_palette == {True}:
            report[site] = {"palette": True, "rows": len(rows), "hotspots": int(original.sum()), "removed": 0}
            continue
        tracks, geometry = registered_tracks(frames, rows, inputs["pairs"])
        arrays = [np.float32([[o["views"][m] for _, _, o in rows] for m in names]) for names in (BASE, TINY, SMALL)]
        edge, corner, raster, _ = field_contacts(rows, args.images)
        masks, _, switches = decisions(arrays, tracks, edge, corner, raster)
        if not np.array_equal(original, masks["majority"]["incumbent"]):
            raise ValueError(f"Could not reproduce labeled V77 gray polygons in site {site}")
        corner_removed = int((original & ~masks["majority"]["switched_corner_untracked"]).sum())
        changed = np.flatnonzero(original & ~masks["majority"]["switched_raster_untracked"])
        report[site] = {"palette": False, "rows": len(rows), "hotspots": int(original.sum()), "geometry": geometry,
            "switches": switches, "removed": len(changed), "corner_only_removed": corner_removed,
            "reasons": dict(Counter(categorize("hotspot", official[i]["reason"]) for i in changed)),
            "removed_detector_indices": [(rows[i][0], rows[i][1]) for i in changed]}
        demotions.extend(official[i] for i in changed)
    for obj in demotions:
        obj["label"] = "solar_panel"
        obj.pop("reason")
    with tempfile.TemporaryDirectory() as tmp:
        comparison = Path(tmp) / "comparison.json"
        comparison.write_text(json.dumps(ref, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        telemetry = guard(comparison, args.v77, args.test_list, args.clusters)
    return {"tolerance_px": PIXELS, "input_sha256": {p: digest(getattr(args, p)) for p in paths},
            "virtual_sites": report, "raster_vs_v77_guard": {"severity": telemetry.exit_code, "items": telemetry.items}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="mode", required=True)
    train, test = cmds.add_parser("train"), cmds.add_parser("test")
    train.add_argument("--extra-pairs", type=Path)
    for cli, names in ((train, ("scores", "prior", "runs", "train-root", "groups", "baseline", "pairs", "out")),
                       (test, ("views", "v70", "v77", "images", "clusters", "pairs", "base-reference", "self-reference", "test-list", "out"))):
        for name in names:
            cli.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new report path")
    args.seeds = SEEDS
    cv2.setNumThreads(1)
    report = train_report(args) if args.mode == "train" else test_report(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
