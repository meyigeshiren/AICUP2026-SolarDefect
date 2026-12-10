"""Train/evaluate an IR hotspot classifier using 3x3 panel context and a binary mask."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import timm
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ir_context import PALETTE_NAMES, augment, context_crop, contour, normalize_panels, panel_quantiles
from rootcause import CATEGORIES, categorize
from train_cls import MEAN, STD, anomaly_epoch_rows, classification_loss, features_and_logits, mmd


BACKBONES = {"convnext": "convnext_large.fb_in22k_ft_in1k", "dino": "vit_large_patch14_dinov2.lvd142m",
             "tiny": "convnext_tiny.fb_in22k_ft_in1k"}
CAUSES = [c for c in CATEGORIES if c.startswith("H_")]


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


class Frames:
    """Store frame geometry once. Cached renders are process-local and bounded."""
    def __init__(self):
        self.images, self.polygons, self.profiles = {}, {}, {}

    def add(self, key, path, objects):
        if key in self.images:
            raise ValueError(f"Duplicate frame {key}")
        self.images[key] = path
        polys = {}
        for index, obj in enumerate(objects):
            try:
                polys[index] = contour(obj["points"])
            except ValueError:
                if obj.get("label") == "hotspot":
                    raise ValueError(f"Invalid hotspot polygon in {key}[{index}]")
        self.polygons[key] = polys
        if polys:
            self.profiles[key] = panel_quantiles(load_image(path), polys.values())
        return polys

    @lru_cache(maxsize=8)
    def render(self, key, palette):
        return normalize_panels(load_image(self.images[key]), self.profiles[key], palette)


def official_rows(data, groups_file, frames):
    with groups_file.open(encoding="utf-8-sig") as stream:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(stream)}
    rows = []
    for label in sorted((data / "IR" / "label").glob("*.json")):
        objects = json.loads(label.read_bytes())["shapes"]
        key = "train/IR/image/" + label.stem + ".jpg"
        polys = frames.add(key, data / "IR" / "image" / (label.stem + ".jpg"), objects)
        for index in polys:
            obj = objects[index]
            if obj["label"] not in ("solar_panel", "hotspot"):
                raise ValueError(f"Unexpected IR class in {label}: {obj['label']}")
            cause = categorize("hotspot", obj["reason"]) if obj["label"] == "hotspot" else "normal"
            rows.append({"key": key, "index": index, "group": groups[label.stem], "cause": cause,
                         "cls": int(cause != "normal"), "cause_cls": CAUSES.index(cause) + 1 if cause != "normal" else 0})
    if not rows:
        raise ValueError(f"No official IR modules at {data}")
    return rows


def prediction_rows(frames, base, image_dir):
    rows = []
    for key, objects in sorted(base.items()):
        if "/IR/" not in key:
            continue
        polys = frames.add(key, image_dir / Path(key).name, objects)
        rows.extend({"key": key, "index": i, "cls": 0} for i in polys)
    if not rows:
        raise ValueError("No valid IR detector proposals")
    return rows


def multiview_pseudo(frames, base, image_dir, pairs, teacher=None, positive=.9, negative=.1):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from multiview_vote import components
    indexed = {(r["key"], r["index"]): r for r in prediction_rows(frames, base, image_dir)}
    result = []
    for comp in components(base, pairs):
        if len({key for key, _ in comp}) != len(comp) or not all(node in indexed for node in comp):
            continue
        if teacher is not None:
            ps = [teacher[key][str(i)] for key, i in comp]
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in ps):
                raise ValueError("Invalid teacher probability on a registered track")
            if min(ps) >= positive:
                target = 1
            elif max(ps) <= negative:
                target = 0
            else:
                continue
        else:
            labels = {base[key][i]["label"] == "hotspot" for key, i in comp}
            if len(labels) != 1:
                continue
            target = int(labels.pop())
        result.extend(dict(indexed[node], cls=target) for node in comp)
    return result


class Modules(Dataset):
    def __init__(self, frames, rows, size, train=False, palette="native", color_prob=.55):
        self.frames, self.rows, self.size = frames, rows, size
        self.train, self.palette, self.color_prob = train, palette, color_prob

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, n):
        row = self.rows[n]
        key, idx, palette = row["key"], row["index"], self.palette
        if self.train and len(self.frames.profiles[key]) > 1 and random.random() < self.color_prob:
            palette = random.choice(PALETTE_NAMES)
        image = self.frames.render(key, palette)
        rgb, mask = context_crop(image, self.frames.polygons[key][idx], self.size)
        if self.train:
            rgb, mask = augment(rgb, mask, random)
        rgb = (rgb[..., ::-1].astype(np.float32) / 255 - MEAN) / STD
        channels = np.concatenate((rgb, mask[..., None]), axis=2).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(channels)), row["cls"]


def build_model(backbone, size, pretrained_file=None, tail_only=True):
    kwargs = {"img_size": size} if "patch14" in backbone else {}
    if pretrained_file:
        kwargs["pretrained_cfg_overlay"] = {"file": str(pretrained_file)}
    model = timm.create_model(backbone, pretrained=bool(pretrained_file), num_classes=2, **kwargs)
    transformer = hasattr(model, "patch_embed")
    parent, name = (model.patch_embed, "proj") if transformer else (model.stem, "0")
    first = getattr(parent, name)
    if first.in_channels != 3 or first.groups != 1:
        raise ValueError(f"Unsupported first convolution for {backbone}")
    four = nn.Conv2d(4, first.out_channels, first.kernel_size, first.stride, first.padding,
                     first.dilation, bias=first.bias is not None, padding_mode=first.padding_mode)
    with torch.no_grad():
        four.weight[:, :3].copy_(first.weight)
        four.weight[:, 3:].copy_(first.weight.mean(dim=1, keepdim=True))
        if first.bias is not None:
            four.bias.copy_(first.bias)
    setattr(parent, name, four)
    if tail_only:
        model.requires_grad_(False)
        blocks = [model.blocks[-2:], model.norm, model.head] if transformer else [model.stages[-1], model.head]
        for block in blocks:
            block.requires_grad_(True)
    return model


def make_loader(dataset, batch, workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=False)


def accumulation_window(step, rows, batch, steps):
    start = (step // steps) * steps * batch
    total = min(steps * batch, rows - start)
    end_of_window = (step + 1) % steps == 0 or (step + 1) * batch >= rows
    return total, end_of_window


def train_mask_projection(model):
    projection = model.patch_embed.proj if hasattr(model, "patch_embed") else model.stem[0]
    weight = projection.weight
    if weight.shape[1] != 4 or weight.requires_grad:
        raise ValueError("Mask-only training requires a frozen four-channel input projection")
    weight.requires_grad_(True)

    def mask_gradient(grad):
        out = grad.clone()
        out[:, :3].zero_()
        return out

    weight.register_hook(mask_gradient)
    return weight


def predict(model, dataset, batch, workers):
    scores = []
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in make_loader(dataset, batch, workers):
            x = x.cuda(non_blocking=True)
            p = sum(model(v).float().softmax(dim=1)[:, 1]
                    for v in (x, x.flip((3,)), x.flip((2,)), x.flip((2, 3)))) * .25
            scores.extend(p.cpu().tolist())
    if not np.isfinite(scores).all():
        raise ValueError("Model returned nonfinite scores")
    return np.asarray(scores)


def metrics(rows, scores):
    actual = np.array([r["cls"] for r in rows], dtype=bool)
    flagged = scores >= .5
    tp = int((flagged & actual).sum())
    fp, fn = int((flagged & ~actual).sum()), int((~flagged & actual).sum())
    return {"n": len(rows), "positives": int(actual.sum()), "ap": float(average_precision_score(actual, scores)),
            "tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "detected_by_cause": {cause: sum(bool(keep) and r["cause"] == cause for keep, r in zip(flagged, rows))
                                   for cause in CAUSES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, required=True, help="Official train/ directory with IR/image and IR/label")
    parser.add_argument("--groups", type=Path, required=True)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--holdout")
    split.add_argument("--all", action="store_true")
    parser.add_argument("--backbone", choices=BACKBONES, default="convnext")
    parser.add_argument("--weights", required=True, type=Path, help="Pinned original public timm .safetensors")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--accum-steps", type=int, default=1, help="Microbatches per optimizer update")
    parser.add_argument("--init-checkpoint", type=Path, help="Start from a matching fold's weights with a fresh optimizer")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--normals-per-epoch", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--color-prob", type=float, default=.55)
    parser.add_argument("--full-finetune", action="store_true")
    parser.add_argument("--train-mask-projection", action="store_true", help="Learn the fourth input kernel while retaining the pretrained RGB kernels")
    parser.add_argument("--stress", nargs="*", choices=PALETTE_NAMES, default=list(PALETTE_NAMES))
    parser.add_argument("--skip-crop-evaluation", action="store_true", help="Evaluate the saved model on actual detector polygons in a separate scoring run")
    parser.add_argument("--pseudo-base", type=Path)
    parser.add_argument("--pseudo-pairs", type=Path)
    parser.add_argument("--pseudo-images", type=Path)
    parser.add_argument("--teacher-scores", type=Path)
    parser.add_argument("--pseudo-per-class", type=int, default=240)
    parser.add_argument("--mmd-weight", type=float, default=0.)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    if args.epochs < 1 or args.batch < 1 or args.accum_steps < 1 or args.normals_per_epoch < 1 or not 0 <= args.color_prob <= 1:
        parser.error("Invalid epochs, batch size, normal sample count or palette probability")
    if args.size < 56 or (args.backbone == "dino" and args.size % 14):
        parser.error("DINOv2 requires a multiple of 14; use at least 56 pixels")
    if args.mmd_weight < 0 or args.pseudo_per_class < 0:
        parser.error("MMD weight and pseudo count must be nonnegative")
    if args.full_finetune and args.train_mask_projection:
        parser.error("Choose full fine-tuning or a mask-only input update")
    extras = [args.pseudo_base, args.pseudo_pairs, args.pseudo_images]
    if (any(extras) or args.teacher_scores or args.mmd_weight) and not all(extras):
        parser.error("Pseudo-labels and MMD require --pseudo-base, --pseudo-pairs and --pseudo-images")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f).exists() for f in ("run.json", "last.pt")):
        raise FileExistsError(f"Choose a fresh experiment directory: {args.out}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    frames = Frames()
    rows = official_rows(args.train_root, args.groups, frames)
    sites = {r["group"] for r in rows}
    if args.holdout and args.holdout not in sites:
        raise ValueError(f"Unknown held-out site {args.holdout}")
    validation = [r for r in rows if r["group"] == args.holdout]
    labeled = [r for r in rows if r["group"] != args.holdout]
    positives, normals = [r for r in labeled if r["cls"]], [r for r in labeled if not r["cls"]]
    if not positives or not normals or (args.holdout and not any(r["cls"] for r in validation)):
        raise ValueError("Training and requested evaluation need positive and negative supervision")
    pseudo = multiview_pseudo(frames, json.loads(args.pseudo_base.read_bytes()), args.pseudo_images,
                              json.loads(args.pseudo_pairs.read_bytes()),
                              json.loads(args.teacher_scores.read_bytes()) if args.teacher_scores else None) if all(extras) else []
    pseudo_pos, pseudo_neg = [r for r in pseudo if r["cls"]], [r for r in pseudo if not r["cls"]]
    if args.mmd_weight and not pseudo_neg:
        raise ValueError("MMD requires registered, confident target negatives")
    backbone = BACKBONES[args.backbone]
    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    coverage = {subset: dict(Counter(r["cause"] for r in entries)) for subset, entries
                in (("train", labeled), ("validation", validation))}
    run = {"args": args_dict, "backbone": backbone, "train_groups": sorted({r["group"] for r in labeled}),
           "coverage": coverage, "absent_train_causes": sorted(set(CAUSES) - coverage["train"].keys()),
           "initial_sha256": file_hash(args.weights), "source_sha256": file_hash(__file__),
           "context_sha256": file_hash(Path(__file__).with_name("ir_context.py")),
           "pseudo_inputs_sha256": {str(p): file_hash(p) for p in [args.pseudo_base, args.pseudo_pairs, args.teacher_scores] if p},
           "multiview_pseudo": {"positive": len(pseudo_pos), "negative": len(pseudo_neg)},
           "versions": {"timm": timm.__version__, "torch": str(torch.__version__), "opencv": cv2.__version__}}
    model = build_model(backbone, args.size, args.weights, not args.full_finetune)
    if args.init_checkpoint:
        inherited = torch.load(args.init_checkpoint, map_location="cpu", mmap=True, weights_only=True)
        parent = inherited["run"]
        if (parent["backbone"] != backbone or parent["train_groups"] != run["train_groups"] or
                parent["initial_sha256"] != run["initial_sha256"] or parent["context_sha256"] != run["context_sha256"] or
                any(parent["args"][key] != args_dict[key] for key in ("holdout", "all", "size", "seed"))):
            raise ValueError("Inherited weights use different supervision, architecture, preprocessing or seed")
        model.load_state_dict(inherited["state_dict"], strict=True)
        run["parent_sha256"] = file_hash(args.init_checkpoint)
        del inherited
    (args.out / "run.json").write_text(json.dumps(run, indent=2))
    print("Training", backbone, args.seed, coverage, run["multiview_pseudo"], flush=True)
    model = model.cuda()
    mask_weight = train_mask_projection(model) if args.train_mask_projection else None
    trainable = [p for p in model.parameters() if p.requires_grad]
    param_groups = [{"params": [p for p in trainable if p is not mask_weight]}]
    if mask_weight is not None:
        # Decoupled weight decay would otherwise modify the RGB kernels even with zero gradients.
        param_groups.append({"params": [mask_weight], "weight_decay": 0.})
    opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=.04)
    history = []
    for epoch in range(args.epochs):
        start = time.monotonic()
        positive_rows = anomaly_epoch_rows(positives, balance_causes=True)
        sampled = positive_rows + random.sample(normals, min(len(normals), args.normals_per_epoch))
        n_extra = min(args.pseudo_per_class, len(pseudo_pos), len(pseudo_neg))
        sampled += random.sample(pseudo_pos, n_extra) + random.sample(pseudo_neg, n_extra)
        loader = make_loader(Modules(frames, sampled, args.size, True, color_prob=args.color_prob),
                             args.batch, args.workers, shuffle=True)
        target_loader = None
        if args.mmd_weight:
            chosen = random.choices(pseudo_neg, k=len(sampled))
            target_loader = iter(make_loader(Modules(frames, chosen, args.size), args.batch, args.workers))
        model.train()
        losses = []
        updates = 0
        for step, (x, y) in enumerate(loader):
            if step % args.accum_steps == 0:
                opt.zero_grad(set_to_none=True)
                progress = (epoch + step / len(loader)) / args.epochs
                lr = args.lr * min(1., (progress + 1 / (args.epochs * len(loader))) / .06) * (.15 + .85 * (.5 + .5 * math.cos(math.pi * progress)))
                for group in opt.param_groups:
                    group["lr"] = lr
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fs, logits = features_and_logits(model, x)
                loss = classification_loss(logits, y)
                if target_loader is not None:
                    xt, _ = next(target_loader)
                    ft, _ = features_and_logits(model, xt.cuda(non_blocking=True))
                    if (y == 0).sum() >= 2 and len(ft) >= 2:
                        loss = loss + args.mmd_weight * mmd(fs[y == 0], ft)
            window_rows, update = accumulation_window(step, len(sampled), args.batch, args.accum_steps)
            (loss * (len(y) / window_rows)).backward()
            if update:
                torch.nn.utils.clip_grad_norm_(trainable, 2., error_if_nonfinite=True)
                opt.step()
                updates += 1
            losses.append(loss.detach())
        record = {"epoch": epoch + 1, "loss": float(torch.stack(losses).mean()), "seconds": time.monotonic() - start,
                  "examples": len(sampled), "optimizer_updates": updates, "nominal_batch": args.batch * args.accum_steps,
                  "unique_training_defects": len({(r["key"], r["index"]) for r in positive_rows}),
                  "cause_exposures": dict(Counter(r["cause"] for r in positive_rows))}
        history.append(record)
        (args.out / "history.json").write_text(json.dumps(history, indent=2))
        print(record, flush=True)
    # A single prespecified last checkpoint, compressed to fp16 for the shared 16 GB workstation disk.
    state = {k: v.detach().to(device="cpu", dtype=torch.float16) if v.is_floating_point() else v.detach().cpu()
             for k, v in model.state_dict().items()}
    output = args.out / "last.pt"
    torch.save({"state_dict": state, "run": run}, output.with_suffix(".partial"))
    output.with_suffix(".partial").replace(output)
    print("Saved", output, file_hash(output), flush=True)
    if validation and not args.skip_crop_evaluation:
        # Validate the exact serialized parameters used for later inference.
        model.load_state_dict(state)
        stats = {}
        for palette in ["native", *dict.fromkeys(args.stress)]:
            scores = predict(model, Modules(frames, validation, args.size, palette=palette), args.batch * 2, args.workers)
            stats[palette] = metrics(validation, scores)
            np.savez_compressed(args.out / f"validation_{palette}.npz", score=scores,
                                frame=[r["key"] for r in validation], index=[r["index"] for r in validation],
                                cause=[r["cause"] for r in validation])
            (args.out / "validation.json").write_text(json.dumps(stats, indent=2))
            print("Evaluation", palette, stats[palette], flush=True)


if __name__ == "__main__":
    main()
