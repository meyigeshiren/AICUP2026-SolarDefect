"""Score real IR detector polygons against labeled modules from other solar sites with frozen DINOv2."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from diag_common import frame_id, load_groups, load_train_gt
from crops import warp_module
from diag_oof_audit import HOT_SITES, cause_of
from score_ir_detector_crops import digest

BACKBONE = "vit_large_patch14_dinov2.lvd142m"
PINNED = "0424a5d1b515278cba3c6640ccbeaacc41de59d3a93df0dd5e494285eea2b355"
HEIGHT, WIDTH, PATCH = 168, 112, 14
MAX_NORMAL = 96
NEIGHBORS = 3


def row_digest(rows):
    packed = json.dumps([(key, idx) for key, idx, *_ in rows], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(packed.encode()).hexdigest()


def reference_rows(truth, groups):
    """Keep every defect, and spread normal examples over frames before taking a second one."""
    selected, normal = [], defaultdict(lambda: defaultdict(list))
    for key, objects in sorted(truth.items()):
        site = groups[frame_id(key)]
        for i, obj in enumerate(objects):
            if obj["label"] not in {"hotspot", "solar_panel"}:
                raise ValueError(f"Unexpected class in {key}")
            cause = cause_of(obj) if obj["label"] == "hotspot" else "normal"
            row = (key, i, obj, site, cause)
            if cause == "normal":
                normal[site][key].append(row)
            else:
                selected.append(row)
    rng = np.random.default_rng(0)
    for site, frames in sorted(normal.items()):
        keys = sorted(frames)
        rng.shuffle(keys)
        for key in keys:
            rng.shuffle(frames[key])
        count = 0
        while keys and count < MAX_NORMAL:
            remaining = []
            for key in keys:
                selected.append(frames[key].pop())
                count += 1
                if count == MAX_NORMAL:
                    break
                if frames[key]:
                    remaining.append(key)
            keys = remaining
    return sorted(selected, key=lambda row: (row[0], row[1]))


@lru_cache(maxsize=3)
def read_gray(path):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class Crops(Dataset):
    def __init__(self, rows, images):
        self.rows, self.images = rows, images

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        key, _, obj, *_ = self.rows[index]
        image = read_gray(self.images / Path(key).name)
        crop = warp_module(image, obj["points"], "IR")[10:-10, 6:-6]
        return cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def encode(model, rows, images, batch):
    loader = DataLoader(Crops(rows, images), batch_size=batch, num_workers=3, pin_memory=True)
    device = next(model.parameters()).device
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    embeddings = []
    for data in loader:
        g = data.to(device, non_blocking=True).unsqueeze(1).float().div_(255.)
        g = torch.cat([g, g.flip((-1,))], dim=0)
        brightness = F.avg_pool2d(g, PATCH, PATCH).flatten(1)
        with torch.autocast("cuda", dtype=torch.float16):
            tokens = model.forward_features((g - mean) / std)
        patches = tokens[:, model.num_prefix_tokens:].float()
        if patches.shape[:2] != brightness.shape:
            raise ValueError("Image tiles and patch tokens are misaligned")
        idx = brightness.topk(brightness.shape[1] // 4, dim=1).indices
        bright = patches.gather(1, idx.unsqueeze(-1).expand(-1, -1, patches.shape[-1])).mean(1)
        cls = tokens[:, 0].float()
        parts = []
        for vector in (cls, bright):
            a, b = F.normalize(vector, dim=-1).chunk(2, dim=0)
            parts.append(F.normalize(a + b, dim=-1))
        embeddings.append(F.normalize(torch.cat(parts, dim=1), dim=1).cpu())
    return torch.cat(embeddings)


def distinct_frame_similarity(query, bank, frame_keys):
    """Each source photograph can supply at most one of the three nearest neighbors."""
    frames, ids = np.unique(frame_keys, return_inverse=True)
    if len(frames) < NEIGHBORS or len(frame_keys) != len(bank):
        raise ValueError("At least three distinct reference frames per class are required")
    where = torch.as_tensor(ids, device=query.device, dtype=torch.long)
    by_frame = query.new_full((len(query), len(frames)), -torch.inf)
    by_frame.scatter_reduce_(1, where.expand(len(query), -1), query @ bank.T, reduce="amax")
    return by_frame.topk(NEIGHBORS, dim=1).values.mean(dim=1)


def margins(queries, bank, rows, excluded, device):
    indices = [[i for i, row in enumerate(rows) if row[3] not in excluded and (row[4] != "normal") == defect]
               for defect in (False, True)]
    refs = [(bank[ids].to(device), [rows[i][0] for i in ids]) for ids in indices]
    result = []
    for chunk in queries.split(512):
        q = chunk.to(device)
        normal, hot = [distinct_frame_similarity(q, features, keys) for features, keys in refs]
        result.append((hot - normal).cpu().numpy())
    values = np.concatenate(result)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite reference margin")
    return values


def fit_threshold(bank, rows, excluded, device):
    """Cross-fit source positives. Both the evaluation site and the calibration site are excluded."""
    by_source, values = {}, []
    for source in sorted({r[3] for r in rows if r[4] != "normal"} - set(excluded)):
        which = [i for i, r in enumerate(rows) if r[3] == source and r[4] != "normal"]
        scores = margins(bank[which], bank, rows, set(excluded) | {source}, device)
        by_source[source] = {"positives": len(which), "p05": float(np.quantile(scores, .05))}
        values.extend(scores.tolist())
    if not values:
        raise ValueError("No source positives for calibration")
    return min(0., float(np.quantile(values, .05))), by_source


def load_encoder(weights):
    import timm

    if digest(weights) != PINNED:
        raise ValueError("Unexpected frozen DINOv2-L weight digest")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    return timm.create_model(BACKBONE, pretrained=True, pretrained_cfg_overlay={"file": str(weights)},
                             num_classes=0, img_size=(HEIGHT, WIDTH)).eval().requires_grad_(False).cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train-root", "groups", "scores", "weights", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    groups = load_groups(args.groups)
    truth = load_train_gt("IR", root=args.train_root)
    bank_rows = reference_rows(truth, groups)
    images = args.train_root / "IR/image"
    model = load_encoder(args.weights)
    device = next(model.parameters()).device
    bank = encode(model, bank_rows, images, args.batch)
    sources = {g: dict(Counter(r[4] for r in bank_rows if r[3] == g)) for g in sorted(set(groups.values()))}
    report = {"backbone": BACKBONE, "weights_sha256": PINNED, "groups_sha256": digest(args.groups),
              "bank_rows_sha256": row_digest(bank_rows), "bank_by_site": sources, "sites": {}}
    print("Reference bank", len(bank), sources, flush=True)
    for site in HOT_SITES:
        path = args.scores / f"{site}.json"
        data = json.loads(path.read_bytes())
        if data["held_out"] != site or data["expand_px"] != .5:
            raise ValueError(f"Unexpected detector provenance in {site}")
        expected = {k for k in truth if groups[frame_id(k)] == site}
        if set(data["frames"]) != expected or set(data["models"]["base"]["train_groups"]) != set(groups.values()) - {site}:
            raise ValueError(f"Unexpected frame set or training split for {site}")
        rows = [(k, i, obj) for k, objects in data["frames"].items() for i, obj in enumerate(objects) if obj["scores"]]
        query = encode(model, rows, images, args.batch)
        result = margins(query, bank, bank_rows, {site}, device)
        threshold, calibration = fit_threshold(bank, bank_rows, {site}, device)
        report["sites"][site] = {"rows_sha256": row_digest(rows), "scores_sha256": digest(path),
                                 "excluded": site, "training_sites": sorted(set(groups.values()) - {site}),
                                 "calibration": calibration, "threshold": threshold, "margin": result.tolist()}
        print(site, "scored", len(rows), "source threshold", threshold, flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
