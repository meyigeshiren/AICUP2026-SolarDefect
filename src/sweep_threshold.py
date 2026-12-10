"""Select an EO threshold on held-out *detected* polygons, without text scoring."""
import argparse
import copy
import json
from pathlib import Path

from diagnose import diagnose
from evaluate import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True, help="debug predictions from reclassify.py")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default="0.025,0.05,0.075,0.1,0.15,0.2,0.3,0.5,0.7,0.8,0.85,0.9,0.925,0.95,0.975,0.99,0.995")
    a = ap.parse_args()
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    gt, pred, baseline = load(a.gt), load(a.pred), load(a.baseline)
    if set(gt) != set(pred) or set(gt) != set(baseline):
        raise ValueError("Ground truth and predictions must cover the same validation images.")
    for key, objects in pred.items():
        if "/EO/" in key and any("score" not in o for o in objects):
            raise ValueError("EO objects need anomaly probabilities from reclassify.py.")
    baseline_result = evaluate(gt, baseline, text=False)
    rows, best_pred = [], None
    best_value = -1
    for threshold in map(float, a.thresholds.split(",")):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be in [0,1]")
        candidate = copy.deepcopy(pred)
        for key, objects in candidate.items():
            if "/EO/" in key:
                for o in objects:
                    o["label"] = "crack" if o["score"] >= threshold else "solar_panel"
        metrics = evaluate(gt, candidate, text=False)
        row = {"threshold": threshold, **{k: v for k, v in metrics.items() if k.startswith("TIoU_") or k == "F1_TIoU"}}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if row["F1_TIoU"] > best_value:
            best, best_pred, best_value = row, candidate, row["F1_TIoU"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    selected = out.with_name("selected_val_predictions.json")
    selected.write_text(json.dumps(best_pred, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    report = {"baseline": {k: v for k, v in baseline_result.items() if k.startswith("TIoU_") or k == "F1_TIoU"},
              "best": best, "thresholds": rows, "selected_prediction": str(selected),
              "improved": best["F1_TIoU"] > baseline_result["F1_TIoU"] + 1e-6
                          and best["TIoU_crack"] > baseline_result["TIoU_crack"] + 1e-3,
              "diagnostic": diagnose(gt, best_pred),
              "note": "Threshold selected on development holdout; text unscored. Not an official score or independent final test."}
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out, "improved:", report["improved"], flush=True)


if __name__ == "__main__":
    main()
