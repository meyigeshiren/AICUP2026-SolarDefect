"""Score held-out or test detector panels with context models, optionally adapt or combine per site."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hotspot_cutpoints import gmm_cut, gmm_fit, otsu_cut
from ir_context import PALETTE_NAMES
from ir_palette_route import identify_palette
from rule_reason_candidate import best_sentences, cause
from train_cls_v2 import Frames, Modules, build_model, file_hash, make_loader, predict, prediction_rows


def read(path):
    return json.loads(path.read_bytes())


def by_site(rows, sites):
    if sites is not None and {r["key"] for r in rows} - set(sites):
        raise ValueError("Virtual-site table is missing scored frames")
    groups = defaultdict(list)
    for row in rows:
        groups[sites[row["key"]] if sites else 0].append(row)
    return groups


def expanded(base, offset):
    if offset:
        from expand_ir_polygons import expand
        for key, objects in base.items():
            if "/IR/" not in key:
                continue
            for obj in objects:
                points = obj["points"]
                if len(points) >= 3:
                    obj["points"] = expand(points, offset) or points
    return base


def adapt_norms(model, dataset, batch, workers, lr, seed):
    """One unlabeled entropy pass. Freeze all weights except normalization affine terms."""
    torch.manual_seed(seed)
    model.eval().requires_grad_(False)
    norm_types = (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)
    parameters = []
    for module in model.modules():
        if isinstance(module, norm_types):
            for p in module.parameters(recurse=False):
                p.requires_grad_(True)
                parameters.append(p)
    if not parameters:
        raise ValueError("No normalization affine terms for TENT")
    opt = torch.optim.SGD(parameters, lr=lr)
    total, count = 0., 0
    for x, _ in make_loader(dataset, batch, workers, shuffle=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs = model(x.cuda(non_blocking=True)).float().log_softmax(1)
            loss = -(probs.exp() * probs).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt.step()
        total += float(loss.detach()) * len(x)
        count += len(x)
    return total / count


def score(args):
    if args.out.exists() or args.out.with_suffix(".meta.json").exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available():
        raise RuntimeError("Use the lab GPU")
    if args.tent_lr < 0 or (args.tent_lr and not (args.sites or args.held_out)):
        raise ValueError("Site adaptation requires nonnegative learning rate and a site assignment")
    ckpt = torch.load(args.checkpoint, map_location="cpu", mmap=True)
    run = ckpt["run"]
    if args.held_out and (args.held_out in run["train_groups"] or args.held_out != run["args"]["holdout"]):
        raise ValueError("Checkpoint split disagrees with requested held-out evaluation")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    base = expanded(read(args.base), args.expand_px)
    if args.held_out:
        if not args.groups:
            raise ValueError("--held-out requires official --groups CSV")
        from diag_common import frame_id, load_groups
        groups = load_groups(args.groups)
        if any(groups.get(frame_id(k)) != args.held_out for k in base if "/IR/" in k):
            raise ValueError("Detector frames include a different site")
    frames = Frames()
    rows = prediction_rows(frames, base, args.images)
    sites = read(args.sites)["assign"]["IR"] if args.sites else None
    result = {k: {} for k in base if "/IR/" in k}
    metadata = {"base_sha256": file_hash(args.base), "checkpoint_sha256": file_hash(args.checkpoint),
                "palette": args.palette, "tent_lr": args.tent_lr, "held_out": args.held_out, "expand_px": args.expand_px,
                "sites_sha256": file_hash(args.sites) if args.sites else None,
                "model_training_groups": run["train_groups"], "seed": run["args"]["seed"], "by_site": {}}
    model = build_model(run["backbone"], run["args"]["size"]).cuda()
    for group, subset in by_site(rows, sites).items():
        model.load_state_dict(ckpt["state_dict"])
        data = Modules(frames, subset, run["args"]["size"], palette=args.palette)
        entropy = adapt_norms(model, data, args.batch, args.workers, args.tent_lr, run["args"]["seed"]) if args.tent_lr else None
        scores = predict(model, data, args.batch, args.workers)
        for row, p in zip(subset, scores, strict=True):
            result[row["key"]][str(row["index"])] = float(p)
        metadata["by_site"][str(group)] = {"modules": len(subset), "mean_adaptation_entropy": entropy,
                                          "mean_probability": float(scores.mean())}
        print("Scored", group, metadata["by_site"][str(group)], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False)
    metadata["score_sha256"] = file_hash(args.out)
    args.out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2))


def select_calls(columns, weights, method, cut, prior, quantile=None):
    values = np.asarray(columns, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (values.ndim != 2 or len(values) != len(weights) or values.shape[1] != len(prior) or
            not np.isfinite(values).all() or ((values < 0) | (values > 1)).any() or
            not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("Invalid aligned probability arrays or ensemble weights")
    if method == "rank":
        value = np.average([rankdata(p, method="average") / (len(p) + 1) for p in values], axis=0, weights=weights)
    elif method == "logit":
        value = expit(np.average(logit(np.clip(values, 1e-6, 1 - 1e-6)), axis=0, weights=weights))
    else:
        raise ValueError(method)
    if cut in ("quota", "quantile"):
        count = int(np.sum(prior)) if cut == "quota" else round(len(prior) * quantile)
        keep = np.zeros(len(prior), dtype=bool)
        keep[np.lexsort((np.arange(len(prior)), ~prior, -value))[:count]] = True
    elif cut == "fixed":
        keep = value >= .5
    elif np.ptp(value) == 0 or len(value) < 2:
        keep = np.asarray(prior).copy()
    else:
        logits = logit(np.clip(value, 1e-6, 1 - 1e-6))
        threshold = gmm_cut(gmm_fit(logits)[1]) if cut == "gmm" else otsu_cut(logits)
        keep = logits >= threshold
    return value, keep


PROTECTED_PALETTES = {"unknown", "jet", "turbo"}


def palette_rerank(columns, prior, render_names):
    """Keep previous labels on protected frames. Allocate the original count among eligible panels."""
    prior = np.asarray(prior, dtype=bool)
    eligible = np.array([name not in PROTECTED_PALETTES for name in render_names], dtype=bool)
    calls = prior.copy()
    if eligible.any():
        _, calls[eligible] = select_calls(np.asarray(columns)[:, eligible], [3, 1], "rank", "quota", prior[eligible])
    return calls


def apply(args):
    if args.out.exists() or args.out.with_suffix(".meta.json").exists():
        raise FileExistsError(args.out)
    if args.cut == "quantile" and (args.quantile is None or not 0 <= args.quantile <= 1):
        raise ValueError("Quantile requires a predicted positive fraction between 0 and 1")
    base = read(args.base)
    scores = [read(p) for p in args.scores]
    sites = read(args.sites)["assign"]["IR"] if args.sites else None
    ir = {k for k in base if "/IR/" in k}
    from ir_context import contour
    def valid(obj):
        try:
            contour(obj["points"])
            return True
        except ValueError:
            return False
    rows = [{"key": k, "index": i} for k in sorted(ir) for i, obj in enumerate(base[k]) if valid(obj)]
    ids = {(r["key"], str(r["index"])) for r in rows}
    digest = file_hash(args.base)
    for path, s in zip(args.scores, scores, strict=True):
        if {k for k in s if k not in ir} or {(k, i) for k in s for i in s[k]} != ids:
            raise ValueError(f"Missing or unexpected geometry score in {path}")
        meta = path.with_suffix(".meta.json")
        if meta.exists() and read(meta).get("base_sha256") != digest:
            raise ValueError(f"Geometry digest mismatch in {path}")
    weights = args.weights if args.weights else np.ones(len(scores))
    eo = read(args.reason_eo) if args.reason_eo else base
    sentences = best_sentences(read(args.matrix)["matrix"])
    from irnorm import ir_to_gray
    from thermal import module_features
    from train_cls_v2 import load_image
    render_names = {}
    if args.palette_route:
        if len(scores) != 2 or args.weights or args.mix != "rank" or args.cut != "quota":
            raise ValueError("Palette routing takes previous and new scores, --mix rank --cut quota, weights fixed 3:1")
        for key in sorted(ir):
            polygons = [obj["points"] for obj in base[key] if valid(obj)]
            render_names[key] = identify_palette(load_image(args.images / Path(key).name), polygons)
    summary = {}
    for site, subset in by_site(rows, sites).items():
        ids = [(r["key"], r["index"]) for r in subset]
        cols = [[s[k][str(i)] for k, i in ids] for s in scores]
        prior = np.array([base[k][i]["label"] == "hotspot" for k, i in ids])
        if args.palette_route:
            keep = palette_rerank(cols, prior, [render_names[k] for k, _ in ids])
        else:
            _, keep = select_calls(cols, weights, args.mix, args.cut, prior, args.quantile)
        counts = Counter(old=int(prior.sum()), new=int(keep.sum()))
        images = {}
        for (key, i), before, after in zip(ids, prior, keep, strict=True):
            if before == after:
                continue
            obj = base[key][i]
            if after:
                if key not in images:
                    images[key] = ir_to_gray(load_image(args.images / Path(key).name))
                features = module_features(images[key], [obj["points"]])[0]
                eo_crack = any(o["label"] == "crack" for o in eo.get(key.replace("/IR/", "/EO/"), []))
                base[key][i] = {"label": "hotspot", "points": obj["points"],
                                "reason": sentences[cause(features[2], features[3], features[4], eo_crack)]}
                counts["promoted"] += 1
            else:
                base[key][i] = {"label": "solar_panel", "points": obj["points"]}
                counts["demoted"] += 1
        summary[str(site)] = dict(counts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(base, out, ensure_ascii=False, allow_nan=False)
    details = {"base_sha256": digest, "scores_sha256": {str(p): file_hash(p) for p in args.scores},
               "mix": args.mix, "weights": [3, 1] if args.palette_route else list(weights), "cut": args.cut, "quantile": args.quantile,
               "palette_route": args.palette_route, "render_counts": dict(Counter(render_names.values())),
               "sites_sha256": file_hash(args.sites) if args.sites else None,
               "matrix_sha256": file_hash(args.matrix), "reason_eo_sha256": file_hash(args.reason_eo) if args.reason_eo else digest,
               "sha256": file_hash(args.out), "sites": summary}
    args.out.with_suffix(".meta.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details), flush=True)


def audit(args):
    """Apply the same polygon selection and the project's per-class TIoU on a true held-out site."""
    from diag_common import ClassStats, frame_id, load_groups, load_train_gt
    from rootcause import categorize
    if args.out.exists():
        raise FileExistsError(args.out)
    groups = load_groups(args.groups)
    gt = load_train_gt("IR", {fid for fid, site in groups.items() if site == args.held_out}, args.train_root)
    meta = read(args.scores.with_suffix(".meta.json"))
    if meta["held_out"] != args.held_out or meta["base_sha256"] != file_hash(args.base):
        raise ValueError("Held-out scores and detector geometry disagree")
    data = expanded(read(args.base), meta["expand_px"])
    data = {k: objs for k, objs in data.items() if "/IR/" in k}
    if set(data) != set(gt):
        raise ValueError("Incomplete or overlapping held-out frame set")
    scores = read(args.scores)
    ids = [(k, i) for k in sorted(data) for i in range(len(data[k])) if str(i) in scores[k]]
    prior = np.array([data[k][i]["label"] == "hotspot" for k, i in ids])
    methods = {"context": np.array([scores[k][str(i)] for k, i in ids])}
    if args.reference:
        ref = read(args.reference)
        if (ref["raw_sha256"] != meta["base_sha256"] or ref["held_out"] != args.held_out
                or ref["expand_px"] != meta["expand_px"] or any(args.held_out in ref["models"][m]["train_groups"] for m in args.members)):
            raise ValueError("Reference geometry or training-site provenance differs")
        vals = [np.mean([ref["frames"][k][i]["scores"][name] for name in args.members]) for k, i in ids]
        methods["reference"] = np.asarray(vals)
        if any(ref["frames"][k][i]["points"] != data[k][i]["points"] for k,i in ids):
            raise ValueError("Reference coordinates differ")
    output = {}
    for model_name, ps in methods.items():
        for cut in ("fixed", "quota", "otsu", "gmm"):
            _, mask = select_calls([ps], [1], "logit", cut, prior)
            selected = defaultdict(list)
            for (k, i), hot in zip(ids, mask, strict=True):
                if hot:
                    selected[k].append(data[k][i])
            stats = ClassStats()
            for key, items in gt.items():
                stats.add([o for o in items if o["label"] == "hotspot"], selected[key],
                          lambda o: categorize("hotspot", o["reason"]))
            output[f"{model_name}/{cut}"] = stats.row()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump({"scores_sha256": file_hash(args.scores), "reference_sha256": file_hash(args.reference) if args.reference else None,
                   "site": args.held_out, "results": output}, out, indent=2)
    for name, stats in output.items():
        print(name, {k:stats[k] for k in ["tp", "fp", "fn", "F1_TIoU"]}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    s = sub.add_parser("score")
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--tent-lr", type=float, default=0, help="One independent entropy pass per site, 0 disables TENT")
    s.add_argument("--batch", type=int, default=24)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--held-out")
    s.add_argument("--groups", type=Path)
    s.add_argument("--expand-px", type=float, default=0., help="Use 0.5 for raw detector folds and 0 for submissions")
    s.add_argument("--palette", choices=["native", *PALETTE_NAMES], default="native")
    a = sub.add_parser("apply")
    a.add_argument("--scores", type=Path, nargs="+", required=True)
    a.add_argument("--weights", type=float, nargs="+")
    a.add_argument("--palette-route", action="store_true", help="Keep Jet, Turbo and uncertain palette labels; rank 3:1 elsewhere")
    a.add_argument("--mix", choices=["rank", "logit"], default="logit")
    a.add_argument("--cut", choices=["quota", "quantile", "fixed", "otsu", "gmm"], default="quota")
    a.add_argument("--quantile", type=float)
    a.add_argument("--reason-eo", type=Path)
    a.add_argument("--matrix", type=Path, required=True)
    e = sub.add_parser("audit")
    e.add_argument("--base", type=Path, required=True)
    e.add_argument("--scores", type=Path, required=True)
    e.add_argument("--train-root", type=Path, required=True)
    e.add_argument("--groups", type=Path, required=True)
    e.add_argument("--held-out", required=True)
    e.add_argument("--reference", type=Path, help="Prior score_ir_detector_crops held-out output")
    e.add_argument("--members", nargs="+", default=["tiny0", "small0"])
    e.add_argument("--out", type=Path, required=True)
    for cmd in (a, s):
        cmd.add_argument("--base", type=Path, required=True)
        cmd.add_argument("--images", type=Path, required=True, help="IR/image directory")
        cmd.add_argument("--sites", type=Path, help="Virtual site JSON with assign.IR")
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"score": score, "apply": apply, "audit": audit}[args.step](args)


if __name__ == "__main__":
    main()
