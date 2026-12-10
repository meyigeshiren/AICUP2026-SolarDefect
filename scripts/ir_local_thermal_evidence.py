"""Score hot spots from within-panel thermal residuals and neighboring modules with nested site calibration."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, cause_of
from crops import warp_module
from ir_neighbor_evidence import row_digest
from score_ir_detector_crops import digest
from thermal import make_clf

N_PEERS = 8


def local_peer_features(raw, centers, areas):
    raw, centers, areas = np.asarray(raw), np.asarray(centers), np.asarray(areas)
    if len(raw) == 1:
        return np.concatenate((raw, np.zeros_like(raw), np.zeros_like(raw)), axis=1)
    distance = np.square(centers[:, None] - centers[None, :]).sum(axis=2)
    scale_ratio = np.maximum(areas[:, None], areas[None, :]) / np.maximum(1., np.minimum(areas[:, None], areas[None, :]))
    # Prefer similarly sized modules before filling from farther scales.
    distance = distance + (scale_ratio > 2.) * (distance.max() + 1.)
    np.fill_diagonal(distance, np.inf)
    peers = np.argsort(distance, axis=1, kind="stable")[:, :min(N_PEERS, len(raw) - 1)]
    return np.concatenate((raw, raw - np.median(raw[peers], axis=1), raw - np.median(raw, axis=0)), axis=1)


@torch.inference_mode()
def frame_features(image, polys, device):
    if not polys:
        return np.empty((0, 33), dtype=np.float32)
    crops = [cv2.resize(warp_module(image, p, "IR")[12:-12, 8:-8], (32, 48), interpolation=cv2.INTER_AREA)
             for p in polys]
    x = torch.from_numpy(np.stack(crops)).to(device).float().unsqueeze(1) / 255
    def quantile(a, levels):
        return torch.quantile(a.flatten(1), x.new_tensor(levels), dim=1)
    lo, mid, hi, top = quantile(x, [.10, .50, .95, .99])
    # Reflect within the crop at the boundary so the external frame/sky is never used as a cold reference.
    def residual(k):
        bg = F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="reflect"), k, stride=1)
        return x - bg
    fine, coarse = residual(7), residual(15)
    peak7, peak15 = quantile(fine, [.99])[0], quantile(coarse, [.99])[0]
    hot_blob = quantile(F.avg_pool2d(coarse, 3, stride=1), [.98])[0]
    cols = x.mean(2).flatten(1)
    bands = x.reshape(len(x), 4, 12, 32).mean((2, 3))
    hot_frac = (x > mid[:, None, None, None] + .06).float().mean((1, 2, 3))
    raw = torch.stack([mid, mid - lo, hi - mid, top - mid, hot_frac, peak7, peak15, hot_blob,
                       cols.amax(1) - cols.amin(1), bands.amax(1) - bands.amin(1), x.std((1, 2, 3))], dim=1)
    pts = [np.asarray(p, dtype=np.float32) for p in polys]
    return local_peer_features(raw.cpu().numpy(), np.array([p.mean(0) for p in pts]),
                               np.array([cv2.contourArea(p) for p in pts]))


def feature_table(frames, image_dir, device):
    rows, features = [], []
    for key, objects in frames.items():
        image = cv2.imread(str(image_dir / Path(key).name), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(key)
        indices = [(i, o) for i, o in enumerate(objects) if "scores" not in o or o["scores"]]
        rows.extend((key, i, o) for i, o in indices)
        features.append(frame_features(image, [o["points"] for _, o in indices], device))
    x = np.vstack(features)
    if len(x) != len(rows) or not np.isfinite(x).all():
        raise ValueError("Invalid IR feature extraction")
    return rows, x


def source_fit(x, y, group, site):
    source = group != site
    model = make_clf().fit(x[source], y[source])
    by_source, pos_scores = {}, []
    for held in sorted(set(group[source & y])):
        training = source & (group != held)
        calib = source & (group == held) & y
        cross = make_clf().fit(x[training], y[training]).predict_proba(x[calib])[:, 1] - .5
        by_source[held] = {"positives": int(calib.sum()), "p05": float(np.quantile(cross, .05))}
        pos_scores.extend(cross.tolist())
    return model, min(0., float(np.quantile(pos_scores, .05))), by_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-root", "groups", "scores", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    if not torch.cuda.is_available():
        raise RuntimeError("Run the thermal extraction on the lab GPU")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    groups = load_groups(args.groups)
    truth = load_train_gt("IR", root=args.train_root)
    images = args.train_root / "IR/image"
    rows, x = feature_table(truth, images, "cuda")
    group = np.array([groups[frame_id(k)] for k, _, _ in rows])
    y = np.array([o["label"] == "hotspot" for _, _, o in rows])
    causes = np.array([cause_of(o) if o["label"] == "hotspot" else "normal" for _, _, o in rows])
    report = {"kind": "thermal_residual", "groups_sha256": digest(args.groups), "train_rows_sha256": row_digest(rows),
              "bank_by_site": {g: dict(Counter(causes[group == g].tolist())) for g in sorted(set(group))}, "sites": {}}
    for site in HOT_SITES:
        model, threshold, calib = source_fit(x, y, group, site)
        path = args.scores / f"{site}.json"
        data = json.loads(path.read_bytes())
        if (data["held_out"] != site or data["expand_px"] != .5 or
                set(data["frames"]) != {k for k in truth if groups[frame_id(k)] == site}):
            raise ValueError("Different held-out detector geometry")
        queries, features = feature_table(data["frames"], images, "cuda")
        margin = model.predict_proba(features)[:, 1] - .5
        report["sites"][site] = {"excluded": site, "training_sites": sorted(set(groups.values()) - {site}),
            "scores_sha256": digest(path), "rows_sha256": row_digest(queries), "threshold": threshold,
            "calibration": calib, "margin": margin.tolist()}
        print(site, len(margin), "cross-fitted source threshold", threshold + .5, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
