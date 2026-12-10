"""Compare fixed palette routing on synthetic renderings of a labeled held-out detector fold."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crops import warp_module
from diag_common import ClassStats, frame_id, load_groups, load_train_gt
from evaluate import match, to_poly
from ir_context import PALETTE_NAMES, colorize
from ir_palette_route import identify_palette
import ir_palette_route
from rootcause import categorize
from score_ir_context import PROTECTED_PALETTES, expanded, palette_rerank, read, select_calls
from train_cls import make_model, preprocess
from train_cls_v2 import Frames, Modules, build_model, file_hash, load_image, make_loader, predict, prediction_rows


class LegacyPanels(Dataset):
    def __init__(self, frames, rows, palette):
        self.frames, self.rows, self.palette = frames, rows, palette

    @lru_cache(maxsize=4)
    def image(self, key):
        image = load_image(self.frames.images[key])
        if self.palette != "native":
            image = colorize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), self.palette)
        return image

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        key, i = row["key"], row["index"]
        crop = warp_module(self.image(key), self.frames.polygons[key][i], "IR")
        return preprocess(crop, "IR"), 0


def legacy_scores(models, dataset, batch, workers):
    scores = []
    with torch.inference_mode():
        for x, _ in make_loader(dataset, batch, workers):
            x = x.cuda(non_blocking=True)
            # Existing production classifiers use two-view, float32 probability averaging.
            p = sum(m(v).float().softmax(1)[:, 1] for m in models for v in (x, x.flip((3,)))) / (len(models) * 2)
            scores.extend(p.cpu().tolist())
    return np.asarray(scores)


def class_metrics(gt, indexed, mask):
    selected = defaultdict(list)
    for (key, _, obj), called in zip(indexed, mask, strict=True):
        if called:
            selected[key].append(obj)
    stats = ClassStats()
    for key, objects in gt.items():
        positives = [o for o in objects if o["label"] == "hotspot"]
        stats.add(positives, selected[key], lambda o: categorize("hotspot", o["reason"]))
    return stats.row()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--groups", type=Path, required=True)
    p.add_argument("--train-root", type=Path, required=True)
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--legacy", type=Path, nargs="+", required=True)
    p.add_argument("--palettes", choices=["native", *PALETTE_NAMES], nargs="+", default=["native", *PALETTE_NAMES])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the lab GPU")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    groups = load_groups(args.groups)
    data = expanded(read(args.raw), .5)
    data = {k: objs for k, objs in data.items() if "/IR/" in k}
    gt = load_train_gt("IR", {k for k, g in groups.items() if g == args.site}, args.train_root)
    if set(data) != set(gt):
        raise ValueError("Detector inputs disagree with the designated left-out site")
    frames = Frames()
    rows = prediction_rows(frames, data, args.train_root / "IR" / "image")
    indexed = [(r["key"], r["index"], data[r["key"]][r["index"]]) for r in rows]
    truth = set()
    for key, items in data.items():
        hotspots = [obj for obj in gt[key] if obj["label"] == "hotspot"]
        pairs = match([to_poly(obj["points"]) for obj in hotspots], [to_poly(obj["points"]) for obj in items])
        truth.update((key, i) for _, i in pairs)
    labels = np.array([(k, i) in truth for k, i, _ in indexed])
    if not labels.any() or labels.all():
        raise ValueError("No matched detector hotspots or negatives")
    ck = torch.load(args.context, map_location="cpu", mmap=True)
    run = ck["run"]
    if args.site in run["train_groups"] or args.site != run["args"]["holdout"]:
        raise ValueError("Context model saw the held-out group")
    size = run["args"]["size"]
    model = build_model(run["backbone"], size)
    model.load_state_dict(ck["state_dict"])
    model = model.cuda().eval()
    models = []
    for path in args.legacy:
        ck = torch.load(path, map_location="cpu", mmap=True)
        if not ck.get("train_groups") or args.site in ck["train_groups"] or ck["classes"] != ["normal", "hotspot"]:
            raise ValueError(f"Invalid held-out binary legacy model {path}")
        m = make_model("IR", pretrained=False, backbone=ck["args"]["backbone"], num_classes=2)
        m.load_state_dict(ck["state_dict"])
        models.append(m.cuda().eval())
    report = {"site": args.site, "context_sha256": file_hash(args.context), "legacy_sha256": [file_hash(p) for p in args.legacy],
              "audit_sha256": file_hash(__file__), "route_sha256": file_hash(ir_palette_route.__file__),
              "raw_sha256": file_hash(args.raw), "renderer": "native plus six palettes on official gray frames",
              "comparison": "previous self logit-Otsu count; conditional 3:1 rank blend preserves that count",
              "palettes": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for palette in args.palettes:
        legacy_data = LegacyPanels(frames, rows, palette)
        inferred = {}
        for key, polys in frames.polygons.items():
            inferred[key] = identify_palette(legacy_data.image(key), polys.values())
        names = [inferred[k] for k, _, _ in indexed]
        counts = Counter(inferred.values())
        old = legacy_scores(models, legacy_data, args.batch, args.workers)
        new = predict(model, Modules(frames, rows, size, palette=palette), args.batch, args.workers)
        _, old_calls = select_calls([old], [1], "logit", "otsu", np.zeros(len(old), dtype=bool))
        calls = palette_rerank([old, new], old_calls, names)
        old_metrics = class_metrics(gt, indexed, old_calls)
        routed = class_metrics(gt, indexed, calls)
        protected = np.array([n in PROTECTED_PALETTES for n in names])
        blended_rank = .75 * rankdata(old) + .25 * rankdata(new)
        entry = {"frames_inferred_as": dict(counts), "old_ap": float(average_precision_score(labels, old)),
                 "new_ap": float(average_precision_score(labels, new)),
                 "unrouted_rank_blend_ap": float(average_precision_score(labels, blended_rank)),
                 "modules": len(rows), "matched_positive_modules": int(labels.sum()),
                 "old": old_metrics, "routed": routed, "protected_changed": int((calls[protected] != old_calls[protected]).sum())}
        report["palettes"][palette] = entry
        args.out.with_suffix(".partial").write_text(json.dumps(report, indent=2))
        print(palette, dict(counts), f"AP {entry['old_ap']:.4f}/{entry['new_ap']:.4f}",
              f"TIoU {old_metrics['F1_TIoU']:.4f}/{routed['F1_TIoU']:.4f}", flush=True)
    args.out.with_suffix(".partial").replace(args.out)


if __name__ == "__main__":
    main()
