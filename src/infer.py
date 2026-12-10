"""Run the EO / IR YOLO-seg models, turn masks into module polygons, attach root-cause text.

    python src/infer.py --split val  --out work/pred_val.json
    python src/infer.py --split test --out submission.json
"""
import argparse
import csv
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
from ultralytics import YOLO

from irnorm import ir_to_gray
from rootcause import ReasonPicker

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ANOMALY = {"EO": "crack", "IR": "hotspot"}


def mask_to_poly(mask, valid):
    """Binary instance mask -> 4-point polygon, clipped to the non-black (annotated) area."""
    m = (mask & valid).astype(np.uint8)
    if m.sum() < 20:
        m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) <= 0:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.03, 0.05):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) <= 4:
            break
    if len(ap) < 4:
        ap = cv2.boxPoints(cv2.minAreaRect(c)).reshape(-1, 1, 2)
    return [[float(x), float(y)] for x, y in ap.reshape(-1, 2)]


class ModuleClassifier:
    """Second stage: warped module crop -> p(normal), p(category...)."""

    def __init__(self, path, mod):
        import torch
        from train_cls import CLASSES, DEFAULT_BACKBONE, make_model
        ck = torch.load(path, map_location="cpu")
        self.classes = ck["classes"]
        if (self.classes[0] != "normal" or set(self.classes[1:]) not in
                ({ANOMALY[mod]}, set(CLASSES[mod][1:]))):
            raise ValueError(f"Unexpected {mod} classifier classes in {path}: {self.classes}")
        self.train_groups = ck.get("train_groups")
        backbone = ck.get("args", {}).get("backbone", DEFAULT_BACKBONE)
        self.frame_relative = ck.get("args", {}).get("input_mode", "absolute") == "frame-relative"
        self.model = make_model(mod, pretrained=False, num_classes=len(self.classes), backbone=backbone)
        self.model.load_state_dict(ck["state_dict"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.mod = mod
        self.torch = torch

    def frame_reference(self, img, polys):
        """Median module level over all of a frame's polygons (training uses annotated modules)."""
        from crops import warp_module
        from train_cls import image_level
        import numpy as np
        return float(np.median([image_level(warp_module(img, q, self.mod)) for q in polys])) if polys else None

    def __call__(self, img, polys, reference=None):
        """reference: frame_reference over the whole frame; required for frame-relative models
        when polys is only part of a frame."""
        from crops import warp_module
        from train_cls import preprocess
        if not polys:
            return []
        if self.frame_relative and reference is None:
            reference = self.frame_reference(img, polys)
        reference = reference if self.frame_relative else None
        x = self.torch.stack([preprocess(warp_module(img, q, self.mod), self.mod, reference) for q in polys])
        with self.torch.no_grad():
            p = self.model(x.to(self.device)).float().softmax(1).cpu().numpy()
        # flipped views as cheap test-time augmentation
        with self.torch.no_grad():
            p += self.model(x.flip(3).to(self.device)).float().softmax(1).cpu().numpy()
        return p / 2

    def anomaly_probability(self, img, polys, reference=None):
        """Includes every cause in a multiclass checkpoint. Binary heads retain their original score."""
        return self(img, polys, reference)[:, 1:].sum(axis=1) if len(polys) else np.empty(0)


class ThermalScorer:
    """Physics features + logistic regression (src/thermal.py) for IR hotspots."""

    def __init__(self, path):
        import pickle
        d = pickle.load(open(path, "rb"))
        self.clf, self.cat_clf = d["clf"], d["cat_clf"]
        self.classes = ["normal"] + list(self.cat_clf.classes_)
        self.train_groups = d.get("train_groups")

    def __call__(self, raw, polys):
        from thermal import module_features
        if not polys:
            return []
        X = module_features(ir_to_gray(raw), polys)
        p = self.clf.predict_proba(X)[:, 1]
        c = self.cat_clf.predict_proba(X)
        return np.hstack([(1 - p)[:, None], p[:, None] * c])


def run(model, paths, mod, conf, anomaly_thr, imgsz, clf=None):
    names = model.names
    labels = set(names.values() if isinstance(names, dict) else names)
    if labels != {"solar_panel", ANOMALY[mod]}:
        raise ValueError(f"Unexpected {mod} detector classes: {names}")
    out = {}
    for p in paths:
        raw = cv2.imread(str(p))
        if raw is None:
            raise FileNotFoundError(p)
        img = raw
        h, w = img.shape[:2]
        valid = img.max(axis=2) > 8
        if mod == "IR":
            img = ir_to_gray(img)
        r = model.predict(img, imgsz=imgsz, conf=conf, agnostic_nms=True, retina_masks=True,
                          verbose=False, max_det=300)[0]
        objs = []
        if r.masks is None and len(r.boxes):
            raise ValueError(f"{mod} detector returned boxes without segmentation masks for {p}")
        if r.masks is not None:
            masks = r.masks.data
            if masks.shape[-2:] != (h, w):
                from ultralytics.utils.ops import scale_masks
                masks = scale_masks(masks[None].float(), (h, w))[0] > 0.5
            masks = masks.cpu().numpy().astype(bool)
            cls = r.boxes.cls.cpu().numpy().astype(int)
            scores = r.boxes.conf.cpu().numpy()
            for m, c, s in zip(masks, cls, scores, strict=True):
                poly = mask_to_poly(m, valid)
                if poly is None:
                    continue
                # a low-confidence anomaly is still a module: keep it as solar_panel
                is_anom = names[c] == ANOMALY[mod] and s >= anomaly_thr
                objs.append({"label": ANOMALY[mod] if is_anom else "solar_panel", "points": poly,
                             "score": float(s)})
        if clf is not None:  # classifier decides anomaly vs normal for every detected module
            probs = clf(raw, [o["points"] for o in objs])
            for o, pr in zip(objs, probs):
                o["score"] = float(1 - pr[0])
                o["label"] = ANOMALY[mod] if o["score"] >= anomaly_thr else "solar_panel"
                o["post"] = {k: float(v) for k, v in zip(clf.classes[1:], pr[1:])
                             if k not in ANOMALY.values()}
        out[p.stem] = objs
    return out


def combine(prior, post):
    """Product of the cross-modal prior and the classifier's category posterior."""
    if not post:
        return prior
    keys = set(prior) | set(post)
    v = {k: (prior.get(k, 0.0) + 0.05) * (post.get(k, 0.0) + 0.05) for k in keys}
    z = sum(v.values())
    return {k: x / z for k, x in v.items()}


def validation_keys(detector, mod, gt_path):
    train_yaml = (detector.ckpt or {}).get("train_args", {}).get("data")
    dataset = Path(train_yaml).parent if isinstance(train_yaml, str) else None
    manifest = dataset / "split_manifest.json" if dataset else None
    if gt_path is None:
        gt_path = (dataset if manifest and manifest.is_file() else ROOT / "work/yolo") / "val_gt.json"
    keys = [k for k in json.loads(gt_path.read_text(encoding="utf-8")) if k.startswith(f"test/{mod}/image/")]
    frames = {Path(k).stem for k in keys}
    if not manifest or not manifest.is_file():
        warnings.warn(f"{mod} detector split provenance unavailable; verify {gt_path} against its training run.")
    for path in {manifest, gt_path.with_name("split_manifest.json")}:
        if path and path.is_file():
            split = json.loads(path.read_text(encoding="utf-8"))
            if split["all_training"] or frames.intersection(split["frames"]["train"]):
                raise ValueError(f"{mod} validation includes detector training data: {path}")
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--val-gt", type=Path, help="validation GT for the detector split (defaults to its prepared dataset)")
    ap.add_argument("--eo", default=str(ROOT / "work" / "runs" / "EO" / "weights" / "best.pt"))
    ap.add_argument("--ir", default=str(ROOT / "work" / "runs" / "IR" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--thr-eo", type=float, default=0.25, help="min crack score")
    ap.add_argument("--thr-ir", type=float, default=0.25, help="min hotspot score")
    ap.add_argument("--cls-eo", help="second-stage classifier weights (EO)")
    ap.add_argument("--cls-ir", help="second-stage classifier weights (IR)")
    ap.add_argument("--thermal", help="IR hotspot model from src/thermal.py (overrides --cls-ir)")
    ap.add_argument("--keep-debug", action="store_true", help="keep score/post fields")
    ap.add_argument("--reason-matrix", default=str(ROOT / "work" / "reason_matrix.json"))
    ap.add_argument("--scene-text-prior", action="store_true",
                    help="experimental scene-level root-cause prior; does not establish module correspondence")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.split == "test":
        with (DATA / "evaluation_kit/author-kit_1012/test_images.csv").open(encoding="utf-8-sig", newline="") as f:
            test_keys = [row["filename"] for row in csv.DictReader(f)]
    preds = {}
    for mod, w, imgsz, cw in [("EO", a.eo, 1280, a.cls_eo), ("IR", a.ir, 640, a.cls_ir)]:
        detector = YOLO(w)
        if a.split == "val":
            keys = validation_keys(detector, mod, a.val_gt)
            paths = [DATA / "9_16_train_set/train" / mod / "image" / Path(k).name for k in keys]
        else:
            keys = [k for k in test_keys if k.startswith(f"test/{mod}/image/")]
            paths = [DATA / "9_30_test_set" / k for k in keys]
        clf = ModuleClassifier(cw, mod) if cw else None
        if mod == "IR" and a.thermal:
            clf = ThermalScorer(a.thermal)
        if a.split == "val" and clf and keys:
            from prepare_data import GROUPS
            with GROUPS.open(newline="") as f:
                groups = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
            if clf.train_groups is None or any(groups[p.stem] in clf.train_groups for p in paths):
                raise ValueError(f"{mod} classifier needs a checkpoint trained outside these validation groups")
        raw = run(detector, paths, mod, a.conf, a.thr_eo if mod == "EO" else a.thr_ir, imgsz, clf)
        preds.update({k: raw[p.stem] for k, p in zip(keys, paths, strict=True)})

    picker = ReasonPicker(a.reason_matrix)
    if not preds:
        raise ValueError("No images in the requested split")
    for s in sorted({Path(k).stem for k in preds}):
        eo = preds.get(f"test/EO/image/{s}.jpg", [])
        ir = preds.get(f"test/IR/image/{s}.jpg", [])
        has_crack = any(o["label"] == "crack" for o in eo)
        has_hot = any(o["label"] == "hotspot" for o in ir)
        # cross-modal prior: hotspots on frames with an EO crack are crack-induced and vice versa
        eo_prior = {"C_struct": 0.8, "C_surface": 0.2} if has_hot else {"C_surface": 0.7, "C_struct": 0.2, "C_impact": 0.1}
        ir_prior = {"H_board": 0.85, "H_cellcrack": 0.15} if has_crack else {"H_hidden": 0.85, "H_bypass": 0.15}
        for objs, label, prior in [(eo, "crack", eo_prior), (ir, "hotspot", ir_prior)]:
            for o in objs:
                if o["label"] == label:
                    posterior = combine(prior, o.get("post")) if a.scene_text_prior else (o.get("post") or picker.label_prior(label))
                    o["reason"] = picker.pick(posterior, label)[0]
                if not a.keep_debug:
                    o.pop("score", None)
                    o.pop("post", None)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, allow_nan=False)
    print("wrote", a.out, sum(len(v) for v in preds.values()), "objects")


if __name__ == "__main__":
    main()
