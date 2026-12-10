"""Train three-seed hotspot verifiers that compare a rectified panel to the same pixels on nearby panels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diag_common import frame_id, load_groups, load_train_gt
from diag_oof_audit import HOT_SITES, cause_of
from eval_ir_consistency import PRIMARY, SEEDS, route, score_calls, verified_inputs
from eval_ir_detected_cutpoints import top_count
from eval_ir_neighbor_guard import rows_with_truth
from ir_heat_transplant import ordered_quad, rectify
from score_ir_detector_crops import digest


def paired_crops(gray, polygons):
    if not polygons:
        return np.empty((0, 2, 40, 24), dtype=np.uint8)
    quads = [ordered_quad(np.float32(p)) for p in polygons]
    strips = np.stack([rectify(gray, q, (28, 44))[2:-2, 2:-2] for q in quads])
    centers = np.array([q.mean(0) for q in quads])
    sizes = np.array([max(1., cv2.contourArea(q)) for q in quads])
    axes = np.array([q[3] + q[2] - q[1] - q[0] for q in quads])
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-6)
    dot = axes @ axes.T
    distance = np.square(centers[:, None] - centers[None, :]).sum(2)
    ratio = sizes[:, None] / sizes[None, :]
    compatible = (ratio >= .5) & (ratio <= 2.) & (np.abs(dot) >= np.cos(np.deg2rad(20)))
    np.fill_diagonal(compatible, False)
    peers = []
    for i, active in enumerate(compatible):
        found = np.flatnonzero(active)
        if len(found) < 3:
            peers.append(np.full_like(strips[i], np.median(strips[i])))
            continue
        ids = found[np.argsort(distance[i, found], kind="stable")[:7]]
        aligned = [strips[j] if dot[i, j] >= 0 else strips[j, ::-1, ::-1] for j in ids]
        peers.append(np.median(aligned, axis=0))
    return np.clip(np.rint(np.stack([strips, np.stack(peers)], axis=1)), 0, 255).astype(np.uint8)


def tensors(frames, images):
    rows, patches = [], []
    for k, objects in frames.items():
        gray = cv2.imread(str(images / Path(k).name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(k)
        selected = [(k, i, o) for i, o in enumerate(objects) if "scores" not in o or o["scores"]]
        rows.extend(selected)
        patches.append(paired_crops(gray, [o["points"] for _, _, o in selected]))
    return rows, torch.from_numpy(np.concatenate(patches)).cuda()


class Verifier(nn.Module):
    def __init__(self, use_peers):
        super().__init__()
        self.use_peers = use_peers
        self.layers = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU())
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        target = x[:, :1]
        center = target.flatten(2).median(2).values[:, :, None, None]
        reference = x[:, 1:] if self.use_peers else center
        y = self.layers(torch.cat(((target - .5) * 2., (target - center) * 4., (target - reference) * 4.), 1))
        return self.head(torch.cat([y.amax((2, 3)), y.mean((2, 3))], 1)).flatten()


def epoch_ids(causes, group, held, rng):
    source = group != held
    positive = []
    labels = sorted(set(causes[source]) - {"normal"})
    by_cause = [np.flatnonzero(source & (causes == label)) for label in labels]
    target = max(map(len, by_cause))
    for ids in by_cause:
        positive.extend(ids)
        positive.extend(rng.choice(ids, target - len(ids), replace=True))
    normals = np.flatnonzero(source & (causes == "normal"))
    negative = rng.choice(normals, min(len(normals), 2 * len(positive)), replace=False)
    return rng.permutation(np.concatenate((positive, negative)).astype(np.int64))


def train_model(patches, causes, groups, site, seed, use_peers, lut):
    torch.manual_seed(seed + 1202)
    rng = np.random.default_rng(seed + 1202)
    model = Verifier(use_peers).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    labels = torch.from_numpy((causes != "normal").astype(np.float32)).cuda()
    # Fixed ten epochs and matched minibatches for the two arms. Every source defect appears in every epoch.
    for _ in range(10):
        sample = epoch_ids(causes, groups, site, rng)
        for start in range(0, len(sample), 96):
            idx = torch.from_numpy(sample[start:start + 96]).cuda()
            x = patches[idx]
            if rng.random() < .5:
                x = lut[x.long()]
            x = x.float() / 255.
            size = (len(x), 1, 1, 1)
            gain = torch.rand(size, device=x.device) * .5 + .75
            offset = torch.rand(size, device=x.device) * .16 - .08
            x = (x * gain + offset).clamp(0, 1)
            if rng.random() < .5:
                x = x.flip(3)
            if rng.random() < .5:
                x = x.flip(2)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(x), labels[idx]).backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model, patches):
    parts = []
    for chunk in patches.split(192):
        x = chunk.float() / 255.
        parts.append((model(x).sigmoid() + model(x.flip(3)).sigmoid()) / 2)
    return torch.cat(parts).cpu().numpy()


def main():
    from sklearn.metrics import average_precision_score

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train-root", "groups", "scores", "prior", "runs", "pairs", "palette", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a fresh report")
    if not torch.cuda.is_available():
        raise RuntimeError("Train on the lab GPU")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    a.seeds = SEEDS
    gt = load_train_gt("IR", root=a.train_root)
    groups = load_groups(a.groups)
    pairs = json.loads(a.pairs.read_bytes())
    table = np.uint8(json.loads(a.palette.read_bytes())["fits"][0]["bgr_table"])
    lut = torch.from_numpy(cv2.cvtColor(table[:, None], cv2.COLOR_BGR2GRAY).ravel()).cuda()
    images = a.train_root / "IR/image"
    source_rows, source_pixels = tensors(gt, images)
    source_groups = np.array([groups[frame_id(k)] for k, _, _ in source_rows])
    causes = np.array([cause_of(o) if o["label"] == "hotspot" else "normal" for _, _, o in source_rows])
    report = {"input_sha256": {k: digest(getattr(a, k)) for k in ("groups", "pairs", "palette")},
              "epochs": 10, "batch": 96, "seeds": list(SEEDS), "variants": ["single_panel", "peer_median"], "sites": {}}
    print("Training supervision", Counter(causes.tolist()), flush=True)
    for site in HOT_SITES:
        truth = {k: v for k, v in gt.items() if groups[frame_id(k)] == site}
        rows, arrays, tracks, info = verified_inputs(a, site, truth, pairs)
        frames = json.loads((a.scores / f"{site}.json").read_bytes())["frames"]
        scored_rows, pixels = tensors(frames, images)
        if [(k, i) for k, i, _ in rows] != [(k, i) for k, i, _ in scored_rows]:
            raise ValueError("Misaligned held-out detector scores")
        true_calls, _ = rows_with_truth(truth, rows)
        adapted, single, mixed, switches, _ = route(*arrays, tracks)
        incumbent = np.sum([mixed[s] if switches[s][PRIMARY] else single[s] for s in SEEDS], axis=0) >= 2
        original, old_hits = score_calls(truth, rows, incumbent)
        supervised = arrays[0].mean(2)
        base = np.mean([np.sqrt(supervised[s] * adapted[s]) if switches[s][PRIMARY] else adapted[s]
                        for s in SEEDS], axis=0)
        base_rank = top_count(base, int(incumbent.sum()))
        continuous_control, _ = score_calls(truth, rows, base_rank)
        data = {"weights_exclude": site, "source_cause_counts": dict(Counter(causes[source_groups != site].tolist())),
                "detector_score_sha256": info["sha256"], "incumbent": original.row(),
                "incumbent_probability_rank_same_count": continuous_control.row(), "variants": {}}
        for variant, use_peers in (("single_panel", False), ("peer_median", True)):
            probs = np.stack([predict(train_model(source_pixels, causes, source_groups, site, seed, use_peers, lut), pixels)
                              for seed in SEEDS])
            methods = {"same_count": top_count(probs.mean(0), int(incumbent.sum())),
                       "mix_25_same_count": top_count(.75 * base + .25 * probs.mean(0), int(incumbent.sum())),
                       "reject_only_if_all_below_half": incumbent & (probs >= .5).any(0)}
            scores = {}
            for mode, calls in methods.items():
                stats, hits = score_calls(truth, rows, calls)
                scores[mode] = dict(stats.row(), gained=sorted(hits - old_hits), lost=sorted(old_hits - hits))
            per_seed = [score_calls(truth, rows, top_count(p, int(incumbent.sum())))[0].row() for p in probs]
            data["variants"][variant] = {"mean_score_ap": float(average_precision_score(true_calls, probs.mean(0))),
                "methods": scores, "seed_same_count": per_seed}
            print(site, variant, [(k, v["tp"], v["fp"], round(v["F1_TIoU"], 4)) for k, v in scores.items()], flush=True)
        report["sites"][site] = data
    with a.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
