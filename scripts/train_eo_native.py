"""Train or score a one-seed native-resolution EO panel classifier on the lab GPU."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eo_native import hard_negative, read_frame, rectified, surface_curve
from rootcause import categorize

BACKBONES = {"convnext": "convnext_large.fb_in22k_ft_in1k", "dinov2": "vit_large_patch14_dinov2.lvd142m"}
MEAN = np.float32([.485, .456, .406])
STD = np.float32([.229, .224, .225])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def objects(train, groups):
    with groups.open(encoding="utf-8-sig") as f:
        sites = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    rows = []
    for path in sorted((train / "EO/label").glob("*.json")):
        for i, obj in enumerate(json.loads(path.read_bytes())["shapes"]):
            label = obj["label"]
            if label not in {"crack", "solar_panel"}:
                raise ValueError(f"Unknown EO label {label}")
            rows.append({"frame": path.stem + ".jpg", "index": i, "points": obj["points"],
                         "group": sites[path.stem], "cause": categorize(label, obj["reason"]) if label == "crack" else "normal",
                         "positive": int(label == "crack"), "directory": str(train / "EO/image")})
    if not rows:
        raise ValueError(f"No EO training objects under {train}")
    return rows


def predictions(base, directory):
    rows = []
    objmap = json.loads(base.read_bytes())
    for key, obs in sorted(objmap.items()):
        if "/EO/" not in key:
            continue
        for i, o in enumerate(obs):
            if o["label"] not in {"solar_panel", "crack"}:
                raise ValueError(f"Invalid EO label in {key}")
            try:
                # Only validate geometry here. Scores preserve the original object indices.
                from evaluate import to_poly
                poly = to_poly(o["points"])
                if poly is None or poly.area < 1:
                    continue
            except (TypeError, ValueError):
                continue
            rows.append({"frame": Path(key).name, "index": i, "points": o["points"], "positive": 0,
                         "directory": str(directory)})
    return rows


class Panels(Dataset):
    def __init__(self, rows, size, training=False):
        self.rows, self.size, self.training = rows, size, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = rectified(read_frame(Path(row["directory"]) / row["frame"]), row["points"], self.size)
        target = row["positive"]
        if self.training:
            rng = np.random.default_rng(random.getrandbits(64))
            operation = row.get("augment")
            if operation == "surface":
                image, target = surface_curve(image, rng), 1
            elif operation == "hard":
                image = hard_negative(image, rng)
            elif operation in {"poisson", "feather"}:
                from crack_transplant import CANON, paste, poisson_paste
                donor = row["donor"]
                donor_image = rectified(read_frame(Path(donor["directory"]) / donor["frame"]),
                                        donor["points"], self.size, padding=0)
                h, w = image.shape[:2]
                q = np.float32([[.05*w,.05*h], [.95*w,.05*h], [.95*w,.95*h], [.05*w,.95*h]])
                fn = poisson_paste if operation == "poisson" else paste
                image = fn(image, cv2.resize(donor_image, CANON), q)
                target = 1
            if rng.random() < .5:
                image = image[:, ::-1]
            if rng.random() < .5:
                image = image[::-1]
            image = np.clip(image.astype(np.float32) * rng.uniform(.9, 1.1) + rng.uniform(-8, 8), 0, 255)
        rgb = (image[:,:,::-1].astype(np.float32)/255 - MEAN) / STD
        return torch.from_numpy(rgb.transpose(2,0,1).copy()), target


def epoch_rows(train, pseudo, rng, normal_count, per_cause, blend):
    real = defaultdict(list)
    for r in train:
        real[r["cause"]].append(r)
    normals = real.pop("normal")
    selected = []
    for group in real.values():
        selected.extend(group)
        selected.extend(rng.choices(group, k=max(0, per_cause-len(group))))
    chosen = rng.sample(normals, min(normal_count, len(normals)))
    selected.extend(chosen)
    sources = [r for group in real.values() for r in group]
    for i, r in enumerate(rng.sample(chosen, min(len(chosen), max(2, len(sources))))):
        if blend != "none" and i % 4 == 3:
            selected.append(dict(r, augment=blend, donor=rng.choice(sources)))
        else:
            selected.append(dict(r, augment="hard" if i % 2 else "surface"))
    for y in (0, 1):
        pool = [r for r in pseudo if r["positive"] == y]
        selected.extend(rng.sample(pool, min(len(pool), max(1, len(sources)))))
    rng.shuffle(selected)
    return selected


def make_model(backbone, size, weights, tune_last):
    import timm
    model_args = {"num_classes": 2, "drop_path_rate": 0.0}
    if backbone == "dinov2":
        # A 384 crop is padded to 392 at the network boundary. No source detail is resized.
        model_args["img_size"] = math.ceil(size / 14) * 14
    model = timm.create_model(BACKBONES[backbone], pretrained=True,
                              pretrained_cfg_overlay={"file": str(weights)}, **model_args)
    model.requires_grad_(False)
    if tune_last:
        blocks = model.blocks if backbone == "dinov2" else model.stages[-1].blocks
        blocks[-1].requires_grad_(True)
    model.get_classifier().requires_grad_(True)
    return model


def forward(model, x, backbone):
    if backbone == "dinov2":
        pad = (-x.shape[-1]) % 14
        if pad:
            x = torch.nn.functional.pad(x, (pad//2, pad-pad//2, pad//2, pad-pad//2), mode="replicate")
    return model(x)


def loader(rows, args, training=False):
    return DataLoader(Panels(rows, args.size, training), batch_size=args.batch,
                      num_workers=args.workers, shuffle=False, pin_memory=True)


def episodic_memo(model, images, backbone, norm, lr):
    """One marginal-entropy step on the final normalization affine. Restore it after each ROI."""
    params = list(norm.parameters(recurse=False))
    original = [p.detach().clone() for p in params]
    grad_flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(True)
        marginal = forward(model, images, backbone).float().softmax(1).mean(0)
        entropy = -(marginal * marginal.clamp_min(1e-9).log()).sum()
        grads = torch.autograd.grad(entropy, params)
        with torch.no_grad():
            for p, g in zip(params, grads, strict=True):
                p.add_(g, alpha=-lr)
            return forward(model, images, backbone).float().softmax(1).mean(0)[1].item()
    finally:
        with torch.no_grad():
            for p, value, flag in zip(params, original, grad_flags, strict=True):
                p.copy_(value)
                p.requires_grad_(flag)


def scores(model, rows, args, tta):
    model.eval()
    all_p = []
    memo = args.action == "score" and args.memo
    final_norm = None
    if memo:
        norms = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm) and m.elementwise_affine]
        if not norms:
            raise ValueError("No affine LayerNorm found for episodic adaptation")
        final_norm = norms[-1]
    adapted = 0
    for x, _ in loader(rows, args):
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            views = ((), (2,), (3,), (2,3)) if tta else ((),)
            with torch.inference_mode():
                p = torch.stack([forward(model, x.flip(dims) if dims else x, args.backbone).float().softmax(1)[:,1]
                                 for dims in views])
                batch = p.mean(0).cpu().tolist()
                split = torch.where((p.min(0).values < .5) & (p.max(0).values >= .5))[0].tolist() if memo else []
        for i in split:
            views_i = torch.cat([x[i:i+1].flip(dims) if dims else x[i:i+1] for dims in views])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch[i] = episodic_memo(model, views_i, args.backbone, final_norm, args.memo_lr)
            adapted += 1
        all_p.extend(batch)
    if memo:
        print(f"Episodic MEMO on {adapted} of {len(rows)} EO modules", flush=True)
    return np.asarray(all_p)


def metrics(rows, prob):
    y = np.array([r["positive"] for r in rows], dtype=bool)
    counts = Counter(r["cause"] for r in rows if r["positive"])
    return {"ap": float(average_precision_score(y, prob)) if y.any() else None, "positive": int(y.sum()),
            "normal": int((~y).sum()), "p05_tp": int(np.sum(y & (prob >= .5))),
            "p05_fp": int(np.sum(~y & (prob >= .5))), "causes": dict(counts),
            "hits_at_05": dict(Counter(r["cause"] for r,p in zip(rows,prob) if r["positive"] and p>=.5))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["train", "score"])
    ap.add_argument("--train-root", type=Path)
    ap.add_argument("--groups", type=Path)
    ap.add_argument("--holdout", help="One acquisition site, e.g. G01, or ALL for selected final model")
    ap.add_argument("--predictions", type=Path, help="Submission-style polygons to score")
    ap.add_argument("--images", type=Path, help="EO image directory for score or pseudo training")
    ap.add_argument("--pseudo", type=Path, help="Automatic multi-view pseudo-label manifest")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--weights", type=Path, required=True, help="Local timm pretrained model.safetensors or .bin")
    ap.add_argument("--backbone", choices=BACKBONES, default="convnext")
    ap.add_argument("--head-only", action="store_true", help="Initial linear-probe trial")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--normals", type=int, default=1200)
    ap.add_argument("--per-cause", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--blend", choices=["none","poisson","feather"], default="poisson")
    ap.add_argument("--memo", action="store_true", help="Score-only, adapt single ROIs whose four views disagree")
    ap.add_argument("--memo-lr", type=float, default=.001)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error("Run GPU execution on the lab GPU")
    if args.epochs < 1 or args.batch < 1 or args.normals < 1 or args.per_cause < 1 or args.size < 64:
        ap.error("epochs, batch, sampling counts and crop size must be positive")
    if args.action == "train" and (not all([args.train_root, args.groups, args.holdout]) or
                                   (args.pseudo and not args.images)):
        ap.error("train requires train-root, groups, holdout and images when using pseudo labels")
    if args.action == "score" and not all([args.checkpoint, args.predictions, args.images]):
        ap.error("score requires checkpoint, predictions and images")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cv2.setNumThreads(1)
    rng = random.Random(args.seed)
    cfg = vars(args).copy()
    cfg = {k: str(v) if isinstance(v, Path) else v for k,v in cfg.items()}
    cfg["pretrained_sha256"] = sha(args.weights)
    if args.action == "score":
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        source = ckpt["config"]
        if source["pretrained_sha256"] != cfg["pretrained_sha256"]:
            raise ValueError("Pretrained model differs from the model used for training")
        args.backbone, args.size, args.head_only = source["backbone"], source["size"], source["head_only"]
    model = make_model(args.backbone, args.size, args.weights, not args.head_only).cuda()
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    if args.action == "score":
        if set(ckpt["delta"]) != names:
            raise ValueError("Checkpoint and trainable parameter sets differ")
        model.load_state_dict(ckpt["delta"], strict=False)
        rows = predictions(args.predictions, args.images)
        p = scores(model, rows, args, tta=True)
        write_scores(args.out / "scores.json", rows, p, args.predictions)
        cfg.update(checkpoint_sha256=sha(args.checkpoint), predictions_sha256=sha(args.predictions),
                   backbone=args.backbone, size=args.size, head_only=args.head_only, count=len(rows))
        (args.out / "run.json").write_text(json.dumps(cfg, indent=2))
        return
    rows = objects(args.train_root, args.groups)
    if args.holdout not in {r["group"] for r in rows} | {"ALL"}:
        raise ValueError("Unknown holdout site")
    train = [r for r in rows if r["group"] != args.holdout]
    val = [r for r in rows if r["group"] == args.holdout]
    pseudo = []
    if args.pseudo:
        pseudo_manifest = json.loads(args.pseudo.read_bytes())
        if pseudo_manifest["source_split"] != "unlabeled_test":
            raise ValueError("Only unlabeled-test pseudo rows may supplement official training")
        pseudo = [dict(r, directory=str(args.images)) for r in pseudo_manifest["rows"]]
        if any(not r["frame"].startswith("test_") or Path(r["frame"]).name != r["frame"] for r in pseudo):
            raise ValueError("Unexpected frame in pseudo manifest")
        cfg["pseudo_sha256"] = sha(args.pseudo)
    cfg.update(train_cause_counts=dict(Counter(r["cause"] for r in train)),
               holdout_cause_counts=dict(Counter(r["cause"] for r in val)), pseudo_count=len(pseudo),
               train_groups=sorted({r["group"] for r in train}), group_table_sha256=sha(args.groups))
    (args.out / "run.json").write_text(json.dumps(cfg, indent=2))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=.02)
    history = []
    for ep in range(args.epochs):
        model.train()
        total = count = 0
        for x, y in loader(epoch_rows(train, pseudo, rng, args.normals, args.per_cause, args.blend), args, True):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(forward(model,x,args.backbone).float(), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            count += len(y)
        rec = {"epoch": ep+1, "loss": total/count, "rows": count}
        last = ep == args.epochs-1
        if val:
            p = scores(model,val,args,tta=last)
            rec.update(metrics(val,p), views=4 if last else 1)
            if last:
                write_scores(args.out / "holdout.json", val, p, None)
        history.append(rec)
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(rec), flush=True)
        if last:
            delta = {n: p.detach().cpu() for n,p in model.named_parameters() if n in names}
            torch.save({"delta":delta, "config":cfg}, args.out / "EO_last_delta.pt")


def write_scores(path, rows, p, polygon_file):
    out = {"source_sha256": sha(polygon_file) if polygon_file else None, "frames": {}}
    if polygon_file:
        out["frames"] = {Path(key).name: {} for key in json.loads(polygon_file.read_bytes()) if "/EO/" in key}
    for r, score in zip(rows, p, strict=True):
        out["frames"].setdefault(r["frame"], {})[r["index"]] = float(score)
    path.write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
