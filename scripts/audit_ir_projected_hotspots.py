"""Test whether independently registered photos can recover missing IR modules and hotspot calls."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import box
from shapely.strtree import STRtree

from audit_ir_overlapping_hotspots import overlap
from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES
from eval_ir_consistency import PRIMARY, SEEDS, route, score_calls, verified_inputs
from eval_ir_field_border import V77_SHA
from evaluate import iou, to_poly
from expand_ir_photo_pairs import merged_pairs
from score_ir_detector_crops import digest


FRAME = box(0, 0, 639, 511)


class Photo:
    def __init__(self, items):
        self.rows = items
        self.polygons = [to_poly(obj["points"]) for _, obj, hot in items]
        self.tree = STRtree(self.polygons)
        self.centers = np.array([list(poly.centroid.coords)[0] if poly is not None else [np.inf, np.inf]
                                 for poly in self.polygons])
        self.hot = [i for i, (_, _, hot) in enumerate(items) if hot and self.polygons[i] is not None]

    def matches(self, shape):
        return sorted(((iou(shape, self.polygons[j])[0], int(j)) for j in self.tree.query(shape)), reverse=True)


def project(poly, matrix):
    if poly is None or poly.geom_type != "Polygon":
        return None
    points = np.float64(poly.exterior.coords[:-1])
    moved = cv2.perspectiveTransform(points[:, None, :], matrix)[:, 0, :]
    if not np.isfinite(moved).all() or np.any((moved < 0) | (moved > [639, 511])):
        return None
    shape = to_poly(moved)
    if shape is None or shape.geom_type != "Polygon" or shape.area <= 1 or not FRAME.covers(shape):
        return None
    return shape


def supported_projections(source, target, matrix):
    """Require two distinct nearby source modules to also match separate modules in the target."""
    for i in source.hot:
        donor = source.polygons[i]
        projected = project(donor, matrix)
        if projected is None:
            continue
        overlaps = target.matches(projected)
        if any(target.rows[j][2] and (ratio >= .5 or overlap(projected, target.polygons[j])[1] >= .8)
               for ratio, j in overlaps):
            continue
        normal = overlaps[0][1] if overlaps and overlaps[0][0] >= .5 else None
        matched = {normal} if normal is not None else set()
        dist = np.linalg.norm(source.centers - source.centers[i], axis=1)
        nearby = np.flatnonzero((dist > 0.) & (dist <= 4 * np.sqrt(donor.area)))
        n_seen = 0
        for k in nearby[np.argsort(dist[nearby], kind="stable")[:6]]:
            neighbor = project(source.polygons[k], matrix)
            if neighbor is None:
                continue
            hits = target.matches(neighbor)
            j = next((j for v,j in hits if v >= .5 and j not in matched), None)
            if j is not None:
                matched.add(j)
                n_seen += 1
            if n_seen == 2:
                yield normal, projected, i
                break


def cluster_projections(candidates):
    """Require compatible outlines throughout a cluster. Count each donor photograph only once."""
    groups = []
    for source_key, target_index, shape in sorted(candidates, key=lambda z: (z[0], z[1] is None, z[1] or 0)):
        for index, shapes in groups:
            if index == target_index and all(iou(shape, other)[0] >= .5 for other in shapes.values()):
                shapes.setdefault(source_key, shape)
                break
        else:
            groups.append((target_index, {source_key: shape}))
    return sorted(groups, key=lambda z: (-len(z[1]), z[0] is None))


def projected_methods(observations, pairs, witnesses=False):
    photos = {key: Photo(items) for key, items in observations.items()}
    proposed = defaultdict(list)
    donors = {}
    counter = Counter()
    for pair in pairs:
        a, b = ("test/IR/image/" + pair[k] for k in ("a", "b"))
        if not pair["H"] or a == b or a not in photos or b not in photos:
            continue
        h = np.asarray(pair["H"], dtype=float)
        for source, target, matrix in ((a, b, h), (b, a, np.linalg.inv(h))):
            for normal, shape, i in supported_projections(photos[source], photos[target], matrix):
                proposed[target].append((source, normal, shape))
                if witnesses:
                    donors[(source, target, shape.wkb)] = photos[source].rows[i][1].get("reason")
            counter["directed_pairs"] += 1
    output = {k: [] for k in ("matched_one", "missing_one", "combined_one", "matched_two", "missing_two", "combined_two")}
    for key, candidates in sorted(proposed.items()):
        groups = cluster_projections(candidates)
        for name, rows in output.items():
            selected = []
            need = 2 if name.endswith("_two") else 1
            for index, shapes in groups:
                if len(shapes) < need or (index is None and name.startswith("matched")) or (
                        index is not None and name.startswith("missing")):
                    continue
                if index is None:
                    members = list(shapes.values())
                    shape = max(members, key=lambda poly: sum(iou(poly, other)[0] for other in members))
                    obj = {"points": np.round(shape.exterior.coords[:-1], 3).tolist()}
                    if witnesses:
                        obj["other_reasons"] = [donors[(source, key, s.wkb)] for source,s in shapes.items()]
                else:
                    shape = photos[key].polygons[index]
                    obj = photos[key].rows[index][1]
                if any(major >= .5 or contained >= .8 for major, contained in (overlap(shape, old) for old in selected)):
                    continue
                selected.append(shape)
                rows.append((key, len(rows), obj))
    return output, dict(counter)


def append_new_outlines(current, candidates):
    """Give every accepted outline priority over projections from other photographs."""
    occupied = defaultdict(list)
    for key, _, obj in current:
        occupied[key].append(to_poly(obj["points"]))
    added = []
    for row in candidates:
        key, _, obj = row
        poly = to_poly(obj["points"])
        overlaps = (overlap(poly, other) for other in occupied[key])
        if poly is not None and not any(major >= .5 or contained >= .8 for major, contained in overlaps):
            occupied[key].append(poly)
            added.append(row)
    return current + added


def audit_folds(args, pairs):
    truth_all = load_train_gt("IR", root=args.train_root)
    groups = load_groups(args.groups)
    registrations = json.loads(args.pairs.read_bytes())
    sites = {}
    for site in HOT_SITES:
        truth = {k: v for k, v in truth_all.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, info = verified_inputs(args, site, truth, registrations)
        _, single, mix, switches, _ = route(*arrays, tracks)
        calls = np.sum([mix[s] if switches[s][PRIMARY] else single[s] for s in SEEDS], axis=0) >= 2
        by_frame = {k: [] for k in truth}
        for (k, i, obj), hot in zip(rows, calls, strict=True):
            by_frame[k].append((i, obj, hot))
        added, stats = projected_methods(by_frame, pairs)
        before, anchors = score_calls(truth, rows, calls)
        outgoing = [r for r, hot in zip(rows, calls, strict=True) if hot]
        methods = {}
        for name, extra in added.items():
            merged = outgoing + extra
            metric, hits = score_calls(truth, merged, np.ones(len(merged), dtype=bool))
            methods[name] = dict(metric.row(), changes=len(extra), gained=sorted(hits - anchors), lost=sorted(anchors - hits))
        sites[site] = {"baseline": before.row(), "score_sha256": info["sha256"], "counts": stats, "methods": methods}
        print(site, {k: (v["tp"], v["fp"]) for k,v in methods.items()}, flush=True)
    return sites


def audit_test(args, pairs):
    if digest(args.v77) != V77_SHA:
        raise ValueError("Expected the scored V77")
    data, clusters = (json.loads(path.read_bytes()) for path in (args.v77, args.clusters))
    keys = [k for k in data if "/IR/" in k and clusters["palette"][Path(k).name]]
    frames = {k: [(i, obj, obj["label"] == "hotspot") for i,obj in enumerate(data[k])] for k in keys}
    pre = sum(int(hot) for items in frames.values() for _, _, hot in items)
    if len(frames) != 200 or pre != 1264:
        raise ValueError("Different scored palette subset")
    additions, stats = projected_methods(frames, pairs)
    result = {k: {"added": len(rows), "affected_frames": len({row[0] for row in rows})} for k,rows in additions.items()}
    print("palette", result, flush=True)
    return {"frames": len(frames), "baseline_hotspots": pre, "pairs": stats, "methods": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="mode", required=True)
    for mode, extra in (("folds", ("scores", "prior", "runs", "train-root", "groups")), ("palette", ("v77", "clusters"))):
        sub = cli.add_parser(mode)
        for name in ("pairs", "extra-pairs", "out", *extra):
            sub.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new report path")
    args.seeds = SEEDS
    pairs = merged_pairs(args.pairs, args.extra_pairs, "train" if args.mode == "folds" else "test")
    result = audit_folds(args, pairs) if args.mode == "folds" else audit_test(args, pairs)
    source = {k: digest(v) for k,v in vars(args).items() if isinstance(v, Path) and v.is_file()}
    with args.out.open("x", encoding="utf8") as stream:
        json.dump({"sources": source, "mode": args.mode, "results": result}, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
