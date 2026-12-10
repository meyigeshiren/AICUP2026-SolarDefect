"""Paired held-out evaluation of normalized-only TENT and the original five-model IR rank ensemble."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_ir_palette_route import class_metrics
from diag_common import load_groups, load_train_gt
from evaluate import match, to_poly
from score_ir_context import expanded, read, select_calls
from train_cls_v2 import file_hash


V70_MEMBERS = ["tiny0", "tiny1", "tiny2", "small0", "small1"]


def variants(old, plain, adapted):
    """Keep both the direct model decisions and quota-controlled reranking visible."""
    empty = np.zeros_like(old, dtype=bool)
    _, baseline = select_calls([old], [1], "logit", "otsu", empty)
    output = {"old_five/otsu": (old, baseline)}
    for name, scores in (("plain", plain), ("tent", adapted)):
        _, otsu = select_calls([scores], [1], "logit", "otsu", empty)
        _, keep_count = select_calls([scores], [1], "logit", "quota", baseline)
        rank, mixed = select_calls([old, scores], [3, 1], "rank", "quota", baseline)
        output[name + "/otsu"] = (scores, otsu)
        output[name + "/old_count"] = (scores, keep_count)
        output["old_five_plus_" + name + "/old_count"] = (rank, mixed)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "views", "plain", "tent", "groups", "train-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--site", required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    source_hash = file_hash(args.raw)
    views = read(args.views)
    if (views["held_out"] != args.site or views["raw_sha256"] != source_hash or views["expand_px"] != .5 or
            any(not views["models"][m]["train_groups"] or args.site in views["models"][m]["train_groups"] for m in V70_MEMBERS)):
        raise ValueError("Unexpected five-member held-out reference or detector geometry")
    pm, tm = [read(f.with_suffix(".meta.json")) for f in (args.plain, args.tent)]
    for m in (pm, tm):
        if m["base_sha256"] != source_hash or m["expand_px"] != .5 or m["held_out"] != args.site:
            raise ValueError("Context scores belong to a different detector split")
    if (pm["checkpoint_sha256"] != tm["checkpoint_sha256"] or pm["tent_lr"] != 0 or tm["tent_lr"] <= 0
            or pm["palette"] != tm["palette"] or pm["score_sha256"] != file_hash(args.plain)
            or tm["score_sha256"] != file_hash(args.tent)):
        raise ValueError("Expected paired scores from the same checkpoint, palette and geometry")
    data = expanded(read(args.raw), .5)
    data = {k: objs for k, objs in data.items() if "/IR/" in k}
    groups = load_groups(args.groups)
    gt = load_train_gt("IR", {fid for fid, s in groups.items() if s == args.site}, args.train_root)
    plain, adapted = read(args.plain), read(args.tent)
    if any(set(d) != set(gt) for d in (data, views["frames"], plain, adapted)):
        raise ValueError("Mismatched frame coverage")
    indexed, truth, older, before, after = [], [], [], [], []
    for k, objects in sorted(data.items()):
        ref = views["frames"][k]
        if len(ref) != len(objects) or any(r["points"] != obj["points"] for r, obj in zip(ref, objects, strict=True)):
            raise ValueError("Mismatched actual polygons")
        ids = [i for i, obj in enumerate(ref) if obj["scores"]]
        if any(set(table[k]) != {str(i) for i in ids} for table in [plain, adapted]):
            raise ValueError("Missing paneled scores")
        hot = [to_poly(o["points"]) for o in gt[k] if o["label"] == "hotspot"]
        matched = {ids[j] for _, j in match(hot, [to_poly(objects[i]["points"]) for i in ids])}
        for i in ids:
            indexed.append((k, i, objects[i]))
            truth.append(i in matched)
            older.append(np.mean([ref[i]["scores"][m] for m in V70_MEMBERS], dtype=np.float32))
            before.append(plain[k][str(i)])
            after.append(adapted[k][str(i)])
    selections = variants(*map(np.asarray, (older, before, after)))
    baseline = selections["old_five/otsu"][1]
    report = {}
    for label, (scores, mask) in selections.items():
        result = class_metrics(gt, indexed, mask)
        result.update(ap=float(average_precision_score(truth, scores)), changes_vs_old=int((baseline != mask).sum()))
        report[label] = result
        print(label, "TP/FP/FN", result["tp"], result["fp"], result["fn"], "TIoU", round(result["F1_TIoU"], 5), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump({"site": args.site, "members": V70_MEMBERS, "heldout_sites_use_unlabeled_scores_only": True,
                   "tent_lr": tm["tent_lr"], "models_sha256": {m:views["models"][m]["sha256"] for m in V70_MEMBERS},
                   "context_sha256": pm["checkpoint_sha256"], "raw_sha256": source_hash,
                   "plain_scores_sha256": pm["score_sha256"], "tent_scores_sha256": tm["score_sha256"],
                   "views_sha256": file_hash(args.views), "results": report}, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
