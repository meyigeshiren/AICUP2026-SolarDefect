"""Rescore saved module detections without rerunning segmentation.

Example (a group-held-out classifier, never an --all checkpoint):
    python src/reclassify.py --split val --base work/pred_val_thermal.json \
        --cls-eo work/cls_v2/EO.pt --out work/pred_val_cls_v2.json
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from infer import ANOMALY, ModuleClassifier, combine
from prepare_data import GROUPS
from rootcause import ReasonPicker

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--cls-eo", required=True)
    ap.add_argument("--thr-eo", type=float, default=.5)
    ap.add_argument("--reason-matrix", default=str(ROOT / "work/reason_matrix.json"))
    ap.add_argument("--scene-text-prior", action="store_true",
                    help="experimental scene-level root-cause prior; does not establish module correspondence")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = json.loads(Path(a.base).read_text(encoding="utf-8"))
    clf = ModuleClassifier(a.cls_eo, "EO")
    if a.split == "val":
        import torch
        ck = torch.load(a.cls_eo, map_location="cpu")
        if "train_groups" not in ck:
            raise ValueError("Classifier has no split provenance. Train a new group-held-out checkpoint for validation.")
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(GROUPS))}
        holdout = {groups[Path(k).stem] for k in data}
        overlap = holdout.intersection(ck["train_groups"])
        if overlap:
            raise ValueError(f"Classifier trained on validation groups: {sorted(overlap)}")
    folder, split = ("9_16_train_set", "train") if a.split == "val" else ("9_30_test_set", "test")
    for i, (key, objects) in enumerate(data.items()):
        if "/EO/" not in key:
            continue
        path = ROOT / "data" / folder / split / "EO/image" / Path(key).name
        raw = cv2.imread(str(path))
        if raw is None:
            raise FileNotFoundError(path)
        for o, p in zip(objects, clf(raw, [o["points"] for o in objects])):
            o["score"] = float(1 - p[0])
            o["label"] = ANOMALY["EO"] if o["score"] >= a.thr_eo else "solar_panel"
            o["post"] = dict(zip(clf.classes[1:], map(float, p[1:])))
            o.pop("reason", None)
        if i % 50 == 0:
            print(f"processed {i}/{len(data)} images", flush=True)
    picker = ReasonPicker(a.reason_matrix)
    for key, objects in data.items():
        eo_key = key.replace("/IR/", "/EO/")
        eo = data.get(eo_key, [])
        ir = data.get(eo_key.replace("/EO/", "/IR/"), [])
        has_hot = any(o["label"] == "hotspot" for o in ir)
        has_crack = any(o["label"] == "crack" for o in eo)
        if "/EO/" in key:
            label = "crack"
            prior = {"C_struct": .8, "C_surface": .2} if has_hot else {"C_surface": .7, "C_struct": .2, "C_impact": .1}
        else:
            label = "hotspot"
            prior = {"H_board": .85, "H_cellcrack": .15} if has_crack else {"H_hidden": .85, "H_bypass": .15}
        for o in objects:
            if o["label"] == label:
                if label == "hotspot" and o.get("reason") and not o.get("post"):
                    # A clean submission omits the thermal classifier's posterior.
                    # Retain its existing description rather than replacing it
                    # with a scene prior that has lost that information.
                    continue
                posterior = combine(prior, o.get("post")) if a.scene_text_prior else (o.get("post") or picker.label_prior(label))
                o["reason"] = picker.pick(posterior, label)[0]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
