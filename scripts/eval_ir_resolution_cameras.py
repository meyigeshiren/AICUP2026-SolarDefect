"""Run the 960/1280 IR detector and five production classifiers end to end on two real external cameras."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon, box

from diag_common import ClassStats
from eval_ir_detected_cutpoints import top_count
from eval_ir_resolution_scores import positive_union
from evaluate import match, to_poly
from infer import ModuleClassifier, run
from score_ir_detector_crops import crop_views, digest


def external_outline(points, width, height):
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area <= 1:
        return None
    grown = polygon.buffer(.5, join_style="mitre", mitre_limit=10).intersection(box(0, 0, width, height))
    if grown.geom_type == "Polygon" and not grown.is_empty:
        return np.round(np.asarray(grown.exterior.coords)[:-1], 3).tolist()
    return points


def selections(scores, count):
    old = top_count(scores.mean(axis=1), count)
    seed = np.stack([(scores[:, 0] + scores[:, 3]) / 2., (scores[:, 1] + scores[:, 4]) / 2., scores[:, 2]])
    unanimous = np.stack([top_count(values, count) for values in seed]).all(axis=0)
    return old, np.where(old, 2 + unanimous.astype(int), 0)


def measure(truth, rows):
    pred = defaultdict(list)
    for key, _, obj in rows:
        pred[key].append(obj)
    stats = ClassStats()
    hits = set()
    for key, objects in truth.items():
        gt = [(i, o) for i, o in enumerate(objects) if o["label"] == "hotspot"]
        stats.add([o for _, o in gt], pred[key])
        pairs = match([to_poly(o["points"]) for _, o in gt], [to_poly(o["points"]) for o in pred[key]])
        hits.update((key, gt[i][0]) for i, _ in pairs)
    return stats.row(), hits


def evaluate_camera(directory, detector, models):
    truth, paths = {}, []
    for label in sorted((directory / "annotations").glob("*.json")):
        items = json.loads(label.read_bytes())["instances"]
        if not items:
            continue
        if any(type(o["defected_module"]) is not bool for o in items):
            raise ValueError(f"Invalid external flags in {label}")
        truth[label.stem] = [{"label": "hotspot" if o["defected_module"] else "solar_panel",
                              "points": [[c["x"], c["y"]] for c in o["corners"]]} for o in items]
        paths.append(directory / "images" / f"{label.stem}.jpg")
    if not paths:
        raise ValueError(f"No annotated images in {directory}")
    detected, stats = {}, {}
    for size in (960, 1280):
        raw = run(detector, paths, "IR", .05, .05, size)
        rows, probabilities = [], []
        matchable = all_matched = 0
        for path in paths:
            key = path.stem
            image = cv2.imread(str(path))
            h, w = image.shape[:2]
            pp = [external_outline(o["points"], w, h) for o in raw[key] if len(o["points"]) >= 3]
            polys = [p for p in pp if p is not None]
            gt = truth[key]
            shapes = [to_poly(p) for p in polys]
            matchable += len(match([to_poly(o["points"]) for o in gt if o["label"] == "hotspot"], shapes))
            all_matched += len(match([to_poly(o["points"]) for o in gt], shapes))
            rows.extend((key, i, {"points": p}) for i, p in enumerate(polys))
            for i in range(0, len(polys), 32):
                values = dict(crop_views(image, polys[i:i + 32], models))
                probabilities.extend(np.stack([values[k].mean(axis=1) for k in models], axis=1).tolist())
        scores = np.asarray(probabilities)
        if scores.shape != (len(rows), 5) or not np.isfinite(scores).all():
            raise ValueError("Invalid module probabilities")
        detected[size] = (rows, scores)
        stats[size] = {"returned_polygons": len(rows), "geometry_matched_modules": all_matched,
                       "geometry_matched_external_defects": matchable}
        print(directory.name, size, stats[size], flush=True)
    rate = 1264 / 16447 if directory.name == "dataset_2" else 143 / 11791
    count = round(len(detected[960][0]) * rate)
    output = {"frames": len(paths), "labeled_modules": sum(map(len, truth.values())),
              "labeled_defects": sum(o["label"] == "hotspot" for v in truth.values() for o in v),
              "geometry": stats, "fixed_count": count, "methods": {}}
    old_rows, old_scores = detected[960]
    new_rows, new_scores = detected[1280]
    old, _ = selections(old_scores, count)
    new, votes = selections(new_scores, count)
    selections_by_size = {"960": [old_rows[i] for i in np.flatnonzero(old)],
                          "1280_fixed_count": [new_rows[i] for i in np.flatnonzero(new)],
                          "positive_union_no_fragments": positive_union(old_rows, old, new_rows, votes, True)}
    original = None
    for name, chosen in selections_by_size.items():
        metrics, hits = measure(truth, chosen)
        if original is None:
            original = hits
        output["methods"][name] = dict(metrics, gained=sorted(hits - original), lost=sorted(original - hits))
        print(directory.name, name, metrics["tp"], metrics["fp"], metrics["F1_TIoU"], flush=True)
    return output


def main():
    import torch
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "detector", "legacy", "external", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh results path")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    external = json.loads(args.external.read_bytes())
    models, audited = {}, {}
    for name in ("tiny0", "tiny1", "tiny2", "small0", "small1"):
        path = args.legacy / name / "IR_all.pt"
        audited[name] = digest(path)
        if audited[name] != external["model_sha256"][name]:
            raise ValueError(f"Wrong production weight for {name}")
        models[name] = ModuleClassifier(path, "IR")
    detector = YOLO(str(args.detector))
    result = {"detector_sha256": digest(args.detector), "classifiers": audited, "external_report_sha256": digest(args.external), "cameras": {}}
    for subset in ("dataset_2", "dataset_1"):
        camera = evaluate_camera(args.data / subset, detector, models)
        previous = external["cameras"][subset]
        if (camera["frames"], camera["labeled_modules"], camera["labeled_defects"]) != (previous["images"], previous["modules"], previous["external_positive"]):
            raise ValueError("Different external annotations")
        result["cameras"][subset] = camera
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
