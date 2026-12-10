"""Compare full-frame and overlapping-tile panel geometry and end-to-end ranking on real IR cameras."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.strtree import STRtree
from sklearn.metrics import average_precision_score
import torch

from eval_ir_resolution_cameras import external_outline, measure
from eval_ir_detected_cutpoints import top_count
from evaluate import match, to_poly
from infer import mask_to_poly, ModuleClassifier
from score_ir_detector_crops import crop_views, digest


def crops_for(width, height):
    tw, th = (5 * width + 7) // 8, (5 * height + 7) // 8
    return [(x, y, x + tw, y + th) for y in (0, height - th) for x in (0, width - tw)]


def is_internal_cut(points, window, width, height):
    x0, y0, x1, y1 = window
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    return ((x0 > 0 and lower[0] <= 2) or (y0 > 0 and lower[1] <= 2) or
            (x1 < width and upper[0] >= x1 - x0 - 3) or (y1 < height and upper[1] >= y1 - y0 - 3))


def proposals(model, rendered, windows, valid):
    height, width = rendered.shape[:2]
    found = []
    for win in windows:
        x0, y0, x1, y1 = win
        part = rendered[y0:y1, x0:x1]
        pred = model.predict(part, imgsz=960, conf=.05, agnostic_nms=True, retina_masks=True, max_det=300, verbose=False)[0]
        if pred.masks is None:
            continue
        for mask, conf in zip(pred.masks.data.cpu().numpy(), pred.boxes.conf.cpu().numpy(), strict=True):
            points = mask_to_poly(mask.astype(bool), valid[y0:y1, x0:x1])
            if points is None or is_internal_cut(points, win, width, height):
                continue
            mapped = np.asarray(points) + np.array([x0, y0])
            poly = external_outline(mapped.tolist(), width, height)
            if poly is not None:
                found.append({"points": poly, "score": float(conf)})
    return found


def merge(anchors, extras):
    """Keep full-frame identities and greedily add high-confidence nonoverlapping candidates from crops."""
    ordered = sorted(extras, key=lambda o: -o["score"])
    shapes = [to_poly(o["points"]) for o in anchors + ordered]
    tree = STRtree(shapes)
    used = set(range(len(anchors)))
    rows = list(anchors)
    for i, obj in enumerate(ordered, start=len(anchors)):
        g = shapes[i]
        neighbors = [int(j) for j in tree.query(g) if int(j) in used]
        if any(g.intersection(shapes[j]).area > .5 * min(g.area, shapes[j].area) for j in neighbors):
            continue
        used.add(i)
        rows.append(obj)
    return rows


def scores_for(variants, image, models):
    table = {}
    for method, items in variants.items():
        for obj in items:
            polygon = tuple(map(tuple, obj["points"]))
            if polygon not in table:
                table[polygon] = obj["points"]
    keys = list(table)
    probs = {}
    for i in range(0, len(keys), 32):
        k = keys[i:i + 32]
        views = [v.mean(axis=1) for _, v in crop_views(image, [table[p] for p in k], models)]
        probs.update(zip(k, np.mean(views, axis=0).tolist(), strict=True))
    return {method: [probs[tuple(map(tuple, obj["points"]))] for obj in items] for method, items in variants.items()}


def evaluate_camera(directory, yolo, models, reference, student=None):
    truth, rows, scores = {}, defaultdict(list), defaultdict(list)
    reachable, all_matched = defaultdict(int), defaultdict(int)
    matched_rows = defaultdict(list)
    clahe = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))
    for label in sorted((directory / "annotations").glob("*.json")):
        ann = json.loads(label.read_bytes())["instances"]
        if not ann:
            continue
        key = label.stem
        if any(type(o["defected_module"]) is not bool for o in ann):
            raise ValueError("Unexpected external labels")
        truth[key] = [{"label": "hotspot" if o["defected_module"] else "solar_panel",
                       "points": [[c["x"], c["y"]] for c in o["corners"]]} for o in ann]
        image = cv2.imread(str(directory / "images" / (key + ".jpg")))
        if image is None:
            raise FileNotFoundError(key)
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
        full, tiles = [(0, 0, w, h)], crops_for(w, h)
        valid = image.max(axis=2) > 8
        a = proposals(yolo, display, full, valid)
        if student is None:
            b = proposals(yolo, display, tiles, valid)
            c = proposals(yolo, enhanced, full, valid)
            d = proposals(yolo, enhanced, tiles, valid)
            variants = {"960": a, "tiled": merge([], b), "full_plus_tiles": merge(a, b),
                        "full_plus_contrast": merge(a, c), "full_plus_contrast_tiles": merge(a, d)}
        else:
            native = proposals(student, image, full, valid)
            student_gray = proposals(student, display, full, valid)
            variants = {"960": a, "student_native": native, "student_gray": student_gray,
                        "teacher_plus_student_native": merge(a, native),
                        "teacher_plus_student_gray": merge(a, student_gray)}
        # Use the same raw-camera crop classifier for all geometric variants.
        prob = scores_for(variants, image, models)
        gt = [to_poly(o["points"]) for o in truth[key]]
        hot = [p for p, o in zip(gt, truth[key], strict=True) if o["label"] == "hotspot"]
        for name, objs in variants.items():
            polys = [to_poly(o["points"]) for o in objs]
            hit_indices = {j for _, j in match(hot, polys)}
            reachable[name] += len(hit_indices)
            all_matched[name] += len(match(gt, polys))
            matched_rows[name].extend(i in hit_indices for i in range(len(objs)))
            rows[name].extend((key, i, o) for i, o in enumerate(objs))
            scores[name].extend(prob[name])
    baseline = reference["geometry"]["960"]
    if (len(rows["960"]), reachable["960"], all_matched["960"]) != (baseline["returned_polygons"], baseline["geometry_matched_external_defects"], baseline["geometry_matched_modules"]):
        raise ValueError(f"Did not reproduce original camera geometry in {directory}")
    results = {}
    rate = 1264 / 16447 if directory.name == "dataset_2" else 143 / 11791
    for method, objects in rows.items():
        values = np.asarray(scores[method])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite crop scores")
        pairs = {}
        for mode, n in (("incumbent_count", reference["fixed_count"]), ("deployment_rate", round(len(objects)*rate))):
            selected = [objects[i] for i in np.flatnonzero(top_count(values, n))]
            stats, _ = measure(truth, selected)
            pairs[mode] = stats
        results[method] = {"proposals": len(objects), "all_matched": all_matched[method], "reachable_defects": reachable[method],
            "detector_matched_AP": float(average_precision_score(matched_rows[method], values)), "defect": pairs}
        if method == "960":
            old = reference["methods"]["960"]
            if any(abs(pairs["incumbent_count"][k] - old[k]) > 1e-9 for k in ("tp","fp","F1_TIoU")):
                raise ValueError("Different incumbent crop ranking")
        print(directory.name, method, len(objects), all_matched[method], reachable[method],
              [(s["tp"], s["fp"], round(s["F1_TIoU"], 4)) for s in pairs.values()], flush=True)
    return results


def main():
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "detector", "legacy", "camera-reference", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--student", type=Path, help="Compare an independently trained panel segmenter on both image renderings")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Choose a fresh output path")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    reference = json.loads(args.camera_reference.read_bytes())
    if digest(args.detector) != reference["detector_sha256"]:
        raise ValueError("Detector belongs to another camera run")
    models = {}
    for name in ("tiny0", "tiny1", "tiny2", "small0", "small1"):
        path = args.legacy / name / "IR_all.pt"
        if digest(path) != reference["classifiers"][name]:
            raise ValueError("Production checkpoint mismatch")
        models[name] = ModuleClassifier(path, "IR")
    yolo = YOLO(str(args.detector))
    result = {"camera_reference_sha256": digest(args.camera_reference), "cameras": {}}
    student = YOLO(str(args.student)) if args.student else None
    if student is not None:
        result["student_sha256"] = digest(args.student)
        if len(student.names) != 1:
            raise ValueError("Expected the one-class panel student")
    for camera in ("dataset_2", "dataset_1"):
        result["cameras"][camera] = evaluate_camera(args.data / camera, yolo, models, reference["cameras"][camera], student)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
