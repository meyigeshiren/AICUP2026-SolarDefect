"""Refine matched module outlines from YOLO segmentation probabilities at native image coordinates."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import gcd
from pathlib import Path
import sys

import cv2
import numpy as np
from shapely.geometry import box
from shapely.strtree import STRtree

from panel_selftrain import SIZES, polygon, read_json
from panel_teacher import sha256


@dataclass
class MaskTile:
    x: int
    y: int
    probs: np.ndarray
    confidence: float

    @property
    def bounds(self):
        h, w = self.probs.shape
        return self.x, self.y, self.x + w, self.y + h

    def unflip(self, view, size):
        w, h = size
        x, y, x2, y2 = self.bounds
        p = self.probs
        if "h" in view:
            x, p = w - x2, p[:, ::-1]
        if "v" in view:
            y, p = h - y2, p[::-1, :]
        return MaskTile(x, y, p, self.confidence)


def native_probability_tiles(proto, prediction, boxes, size):
    """Ultralytics 8.4.198 native mask scaling before threshold; retain only each instance ROI."""
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.ops import scale_masks

    w, h = size
    dim, mh, mw = proto.shape
    gain = min(4 * mh / h, 4 * mw / w)
    pad = (4 * mh - max(round(h * gain), 1)) | (4 * mw - max(round(w * gain), 1))
    factor = 4 // gcd(4, pad | pad // 2)
    step = max(1, 8_000_000 // (h * w + factor * factor * mh * mw))
    bounds = torch.ceil(boxes).int().tolist()
    confidence = prediction[:, 4].tolist()
    coefficients = prediction[:, 6:].float() @ proto.float().reshape(dim, -1)
    tiles = []
    for start in range(0, len(prediction), step):
        values = coefficients[start:start + step].reshape(1, -1, mh, mw)
        if factor > 1:
            values = F.interpolate(values, scale_factor=factor, mode="bilinear", align_corners=False)
        masks = scale_masks(values, (h, w))[0]
        for off, logits in enumerate(masks):
            i = start + off
            x1, y1, x2, y2 = bounds[i]
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 > x1 and y2 > y1:
                local = logits[y1:y2, x1:x2].sigmoid().cpu().numpy()
                tiles.append(MaskTile(x1, y1, local, confidence[i]))
    return tiles


def soft_mask_predictor():
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor
    from ultralytics.utils.ops import scale_boxes

    class ProbabilityPredictor(SegmentationPredictor):
        def construct_result(self, pred, img, orig_img, img_path, proto):
            boxes = scale_boxes(img.shape[2:], pred[:, :4].clone(), orig_img.shape)
            result = Results(orig_img, path=img_path, names=self.model.names)
            result.panel_tiles = native_probability_tiles(proto, pred, boxes, orig_img.shape[1::-1])
            return result

    return ProbabilityPredictor


def outline(binary, dx, dy):
    contours, _ = cv2.findContours(binary.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 12:
        return None
    hull = cv2.convexHull(contour)
    length = cv2.arcLength(hull, True)
    for ratio in (0.008, 0.012, 0.018, 0.025, 0.035, 0.05):
        approx = cv2.approxPolyDP(hull, ratio * length, True)
        if len(approx) == 4:
            quad = approx.reshape(-1, 2)
            break
    else:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return polygon(quad + (dx, dy))


def overlap(a, b):
    area = a.intersection(b).area
    return area / (a.area + b.area - area)


def unique_matches(anchors, shapes, minimum):
    coords = [i for i, p in enumerate(anchors) if p is not None]
    tree = STRtree([anchors[i] for i in coords])
    edges = []
    for j, cand in enumerate(shapes):
        if cand is None:
            continue
        for pos in tree.query(cand):
            i = coords[pos]
            if overlap(anchors[i], cand) >= minimum:
                edges.append((i, j))
    left, right = Counter(i for i, _ in edges), Counter(j for _, j in edges)
    return [(i, j) for i, j in edges if left[i] == right[j] == 1]


def fused_outline(anchor, members, size, prior_weight, expand):
    w, h = size
    bounds = [t.bounds for t, _ in members]
    if anchor is not None and prior_weight:
        bounds.append(anchor.bounds)
    lo_x, lo_y = np.floor(np.min(bounds, axis=0)[:2]).astype(int)
    hi_x, hi_y = np.ceil(np.max(bounds, axis=0)[2:]).astype(int) + 1
    lo_x, hi_x = np.clip([lo_x, hi_x], 0, w)
    lo_y, hi_y = np.clip([lo_y, hi_y], 0, h)
    if lo_x >= hi_x or lo_y >= hi_y:
        return None
    combined = np.zeros((hi_y - lo_y, hi_x - lo_x), np.float32)
    if prior_weight and anchor is not None:
        pts = np.rint(np.array(anchor.exterior.coords) - (lo_x, lo_y)).astype("int32")
        cv2.fillPoly(combined, [pts], float(prior_weight))
    else:
        prior_weight = 0
    denominator = prior_weight
    for tile, weight in members:
        x0, y0, x1, y1 = tile.bounds
        combined[y0-lo_y:y1-lo_y, x0-lo_x:x1-lo_x] += tile.probs * weight
        denominator += weight
    fitted = outline(combined > denominator / 2, lo_x, lo_y)
    if fitted is None:
        return None
    if expand:
        fitted = fitted.buffer(expand, join_style="mitre")
    clipped = fitted.intersection(box(0, 0, w - 1, h - 1))
    if clipped.geom_type != "Polygon" or clipped.is_empty or clipped.area <= 1:
        return None
    return clipped


def refine(objects, sources, size, minimum, prior_weight, expand, add_unmatched, refine_labels=None):
    anchors = [polygon(o["points"]) for o in objects]
    # A distinct source is one checkpoint, size and transformed view.
    assignments = defaultdict(list)
    extras = []
    for weight, candidates in sources:
        shapes = [outline(t.probs > 0.5, t.x, t.y) for t in candidates]
        for i, j in unique_matches(anchors, shapes, minimum):
            assignments[i].append((candidates[j], weight))
        if add_unmatched:
            covered = STRtree([p for p in anchors if p is not None])
            free = [(j, p) for j, p in enumerate(shapes) if p is not None and candidates[j].confidence >= 0.8
                    and all(overlap(p, covered.geometries[k]) < 0.3 for k in covered.query(p))]
            extras.append((weight, [(candidates[j], p) for j, p in free]))
    output = list(objects)
    changed = Counter()
    for i, votes in assignments.items():
        if refine_labels is not None and objects[i]["label"] not in refine_labels:
            continue
        shape = fused_outline(anchors[i], votes, size, prior_weight, expand)
        if shape is None or overlap(anchors[i], shape) < minimum:
            continue
        points = np.around(shape.exterior.coords[:-1], 3).tolist()
        rounded = polygon(points)
        if rounded is not None and not rounded.equals(anchors[i]):
            output[i] = dict(objects[i], points=points)
            changed["refined_" + objects[i]["label"]] += 1
    if add_unmatched:
        tracks = []
        for weight, free in extras:
            shapes = [p for _, p in free]
            links = unique_matches([track[0] for track in tracks], shapes, 0.7)
            assigned = {j for _, j in links}
            for i, j in links:
                tracks[i][1].append((free[j][0], weight))
            for j, (candidate, shape) in enumerate(free):
                if j not in assigned:
                    tracks.append((shape, [(candidate, weight)]))
        occupied = [polygon(o["points"]) for o in output]
        occupied = [p for p in occupied if p is not None]
        for _, votes in sorted(tracks, key=lambda r: -len(r[1])):
            if len(votes) < 2:
                continue
            shape = fused_outline(None, votes, size, 0, expand)
            if shape is None or any(overlap(shape, p) >= 0.3 for p in occupied):
                continue
            points = np.around(shape.exterior.coords[:-1], 3).tolist()
            if polygon(points) is not None:
                output.append({"label": "solar_panel", "points": points})
                occupied.append(shape)
                changed["added_solar_panel"] += 1
    return output, changed


def geometry_metrics(truth, predictions):
    from evaluate import CLASSES, evaluate, match, to_poly
    scored = evaluate(truth, predictions, text=False)
    by_class = {c: scored[f"TIoU_{c}"] for c in CLASSES}
    def panels(data):
        return {key: [dict(row, label="solar_panel") for row in rows] for key, rows in data.items()}
    pooled = evaluate(panels(truth), panels(predictions), text=False)["TIoU_solar_panel"]
    matched = sum(len(match([to_poly(o["points"]) for o in objs],
                            [to_poly(o["points"]) for o in predictions[key]])) for key, objs in truth.items())
    n_gt, n_pred = sum(map(len, truth.values())), sum(map(len, predictions.values()))
    return {"per_class": by_class, "all_module_F1_TIoU": pooled,
            "one_to_one_at_iou_0.5": {"tp": matched, "fp": n_pred - matched, "fn": n_gt - matched}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "images", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source", nargs=5, action="append", required=True,
                        metavar=("WEIGHTS", "SIZE", "VIEW", "COLOR", "WEIGHT"),
                        help="VIEW orig/h/v/hv; COLOR raw/gray; e.g. last.pt 960 h raw 1")
    parser.add_argument("--mod", required=True, choices=tuple(SIZES))
    parser.add_argument("--gt", type=Path, help="restrict validation to and score the provided held-out keys")
    parser.add_argument("--prior-weight", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.55)
    parser.add_argument("--expand", type=float, default=0)
    parser.add_argument("--labels", nargs="+", choices=("solar_panel", "hotspot", "crack"),
                        help="refine only these existing labels; every anchor still participates in matching")
    parser.add_argument("--add-unmatched", action="store_true", help="add new normal panels corroborated by two sources")
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        raise FileExistsError(args.out)
    if (not 0.5 <= args.match_iou <= 1 or not np.isfinite(args.prior_weight)
            or args.prior_weight < 0 or not np.isfinite(args.expand)):
        parser.error("Invalid prior weight or IoU threshold")
    from ultralytics import YOLO
    from irnorm import ir_to_gray
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A lab GPU is required")
    models = {}
    sources = []
    for fname, size, view, color, weight in args.source:
        if view not in {"orig", "h", "v", "hv"} or color not in {"gray", "raw"}:
            parser.error("Invalid view or color")
        path = Path(fname).resolve(strict=True)
        spec = (path, int(size), view, color)
        if spec in [s[:4] for s in sources] or not 0 < float(weight) < float("inf"):
            parser.error("Repeated source or invalid weight")
        if path not in models:
            models[path] = YOLO(str(path))
        sources.append((*spec, float(weight)))
    base = read_json(args.base)
    gt = read_json(args.gt) if args.gt else None
    keys = sorted(k for k in (gt if gt is not None else base) if f"/{args.mod}/" in k)
    if not keys or any(k not in base for k in keys):
        raise ValueError("Baseline must cover every requested image")
    results = {} if gt is not None else dict(base)
    telemetry = Counter()
    predictor = soft_mask_predictor()
    for k in keys:
        img = cv2.imread(str(args.images / Path(k).name))
        if img is None or img.shape[1::-1] != SIZES[args.mod]:
            raise ValueError(f"Image shape mismatch: {k}")
        votes = []
        for path, size, view, color, weight in sources:
            inp = ir_to_gray(img) if color == "gray" else img
            if view != "orig":
                inp = cv2.flip(inp, {"h": 1, "v": 0, "hv": -1}[view])
            result = models[path].predict(inp, predictor=predictor, device=0, imgsz=size, conf=0.25,
                                          agnostic_nms=True, retina_masks=True, max_det=300, verbose=False)[0]
            votes.append((weight, [t.unflip(view, img.shape[1::-1]) for t in result.panel_tiles]))
        output, counts = refine(base[k], votes, img.shape[1::-1], args.match_iou,
                                args.prior_weight, args.expand, args.add_unmatched, args.labels)
        results[k] = output
        telemetry.update(counts)
    metrics = {}
    if gt is not None:
        selected = {k: gt[k] for k in keys}
        raw_baseline = {k: base[k] for k in keys}
        metrics = {"baseline": geometry_metrics(selected, raw_baseline),
                   "refined": geometry_metrics(selected, results)}
        if args.mod == "IR":
            from expand_ir_polygons import expand
            old = {k: [dict(o, points=expand(o["points"], 0.5) or o["points"]) if len(o["points"]) >= 3 else o
                       for o in rows] for k, rows in raw_baseline.items()}
            metrics["baseline_plus_0.5px"] = geometry_metrics(selected, old)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, allow_nan=False)
    manifest = {"command": sys.argv, "images": len(keys), "base_sha256": sha256(args.base),
                "weights_sha256": {str(p): sha256(p) for p in models}, "output_sha256": sha256(args.out),
                "counts": telemetry, "metrics": metrics}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
