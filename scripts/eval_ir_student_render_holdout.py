"""On original G03 detector frames test whether the real-camera student's gains survive seven renderings."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from diag_common import load_groups, load_train_gt
from eval_ir_detected_cutpoints import top_count
from eval_ir_resolution_cameras import measure
from eval_ir_sliced_cameras import proposals, scores_for
from evaluate import match, to_poly
from infer import ModuleClassifier
from ir_context import PALETTE_NAMES, colorize
from score_ir_detector_crops import digest


def main():
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train-root", "groups", "fold", "teacher-split", "teacher", "student-manifest",
                 "student", "camera-reference", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh path")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    groups = load_groups(a.groups)
    truth = load_train_gt("IR", {k for k, g in groups.items() if g == "G03"}, a.train_root)
    source = json.loads(a.fold.read_bytes())
    teacher_split = json.loads(a.teacher_split.read_bytes())
    student_info = json.loads(a.student_manifest.read_bytes())
    if ("G03" in teacher_split["train_groups"] or "G03" not in teacher_split["val_groups"] or
            source["held_out"] != "G03" or set(truth) != set(source["frames"])):
        raise ValueError("Teacher or classifier overlaps official G03")
    if student_info["holdout"] != "G03" or digest(a.student) != json.loads(a.camera_reference.read_bytes())["student_sha256"]:
        raise ValueError("Unexpected panel student or holdout")
    masks = {"teacher": YOLO(str(a.teacher)), "student_gray": YOLO(str(a.student))}
    models, hashes = {}, {}
    for name in ("tiny0", "tiny1", "tiny2", "small0", "small1"):
        info = source["models"][name]
        path = Path(info["checkpoint"])
        hashes[name] = digest(path)
        if hashes[name] != info["sha256"] or set(info["train_groups"]) != set(groups.values()) - {"G03"}:
            raise ValueError("Different G03 held-out classifiers")
        models[name] = ModuleClassifier(path, "IR")
    result = {"sources": {k: digest(getattr(a, k)) for k in
        ("groups", "fold", "teacher_split", "teacher", "student_manifest", "student", "camera_reference")},
        "models": hashes, "frames": len(truth), "palettes": {}}
    for palette in ("native", *PALETTE_NAMES):
        rows, probabilities = {k: [] for k in masks}, {k: [] for k in masks}
        geometry = {k: [0, 0] for k in masks}
        for key, objects in truth.items():
            image = cv2.imread(str(a.train_root / "IR/image" / Path(key).name))
            if image is None:
                raise FileNotFoundError(key)
            raw_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if palette != "native":
                synthetic = colorize(raw_gray, palette)
                synthetic[image.max(axis=2) <= 8] = 0
                image = synthetic
            gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            h, w = gray.shape[:2]
            variants = {k: proposals(detector, gray, [(0, 0, w, h)], image.max(2) > 8) for k, detector in masks.items()}
            scored = scores_for(variants, image, models)
            gt = [to_poly(o["points"]) for o in objects]
            hot = [q for q, o in zip(gt, objects, strict=True) if o["label"] == "hotspot"]
            for k, items in variants.items():
                pts = [to_poly(o["points"]) for o in items]
                geometry[k][0] += len(match(gt, pts))
                geometry[k][1] += len(match(hot, pts))
                rows[k].extend((key, i, o) for i, o in enumerate(items))
                probabilities[k].extend(scored[k])
        rate = 143/11791 if palette == "native" else 1264/16447
        count = round(len(rows["teacher"])*rate)
        current, ref_hits = {}, None
        for k, items in rows.items():
            calls = top_count(np.asarray(probabilities[k]), count)
            stats, hits = measure(truth, [items[i] for i in np.flatnonzero(calls)])
            if ref_hits is None:
                ref_hits = hits
            current[k] = {"proposals": len(items), "could_match_all": geometry[k][0], "could_match_hot": geometry[k][1],
                          "hotspot": stats, "gained_H_bypass": len(hits - ref_hits), "lost_H_bypass": len(ref_hits - hits)}
        result["palettes"][palette] = current
        print(palette, count, {k: (v["could_match_all"], v["could_match_hot"], v["hotspot"]["tp"],
              round(v["hotspot"]["F1_TIoU"], 4)) for k, v in current.items()}, flush=True)
    with a.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
