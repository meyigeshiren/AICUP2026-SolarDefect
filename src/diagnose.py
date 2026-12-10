"""Diagnose saved validation predictions without training or loading a text model.

Only use training holdouts here. Never use test images as ground truth.
"""
import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import CLASSES, evaluate, match, to_poly
from rootcause import categorize


def diagnose(gt, pred):
    metrics = evaluate(gt, pred, text=False)
    # This is a bound for the measured localization score, not a score forecast.
    metrics["total_if_text_perfect"] = 0.7 * metrics["F1_TIoU"] + 0.3
    metrics.pop("score")  # --no-text cannot measure the total competition score
    metrics.pop("F1_TEXT")
    metrics.pop("per_category")
    metrics.pop("n_matched")
    confusion = {c: Counter() for c in CLASSES}
    category = defaultdict(Counter)
    for key, gs in gt.items():
        ps = pred.get(key, [])
        pairs = dict(match([to_poly(o["points"]) for o in gs],
                           [to_poly(o["points"]) for o in ps]))
        for i, g in enumerate(gs):
            label = ps[pairs[i]]["label"] if i in pairs else "missed_geometry"
            confusion[g["label"]][label] += 1
            if g["label"] != "solar_panel":
                cat = g.get("group") or categorize(g["label"], g["reason"])
                category[cat]["gt"] += 1
                category[cat]["geometry_matched"] += int(i in pairs)
        # Official text eligibility is determined separately, within each label.
        for label in ("crack", "hotspot"):
            gl = [g for g in gs if g["label"] == label]
            pl = [p for p in ps if p["label"] == label]
            for i, _ in match([to_poly(g["points"]) for g in gl],
                              [to_poly(p["points"]) for p in pl]):
                g = gl[i]
                cat = g.get("group") or categorize(label, g["reason"])
                category[cat]["text_eligible"] += 1
    # Collapse all labels solely to measure geometry independent of recognition.
    ag_gt, ag_pred = copy.deepcopy(gt), copy.deepcopy(pred)
    for data in (ag_gt, ag_pred):
        for objects in data.values():
            for obj in objects:
                obj["label"] = "solar_panel"
    metrics["class_agnostic_geometry_F1"] = evaluate(ag_gt, ag_pred, text=False)["F1_TIoU"]
    return {"metrics": metrics, "confusion_gt_to_prediction": confusion,
            "inferred_cause_coverage": category,
            "unmatched_inferred_causes": sorted(k for k, v in category.items() if not v["text_eligible"]),
            "missing_images": len(set(gt) - set(pred)),
            "extra_images": len(set(pred) - set(gt)),
            "note": "Cause categories are inferred from training text; official categories/references are private."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    result = diagnose(gt, pred)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
