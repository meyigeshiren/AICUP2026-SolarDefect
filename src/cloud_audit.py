"""Run training-only resolution and all-positive-group classification audits.

No new submission is produced. Test labels are not available or used.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from stress_classifier import metrics

ROOT = Path(__file__).resolve().parents[1]
FOLDS = {
    "G01_surface": ["G01", "G03", "G09", "G12"],
    "G04_structure": ["G04", "G05", "G08", "G11"],
    "G07_impact": ["G02", "G06", "G07", "G10"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    status = {"state": "running", "stage": "starting", "started_at": time.time()}

    def save():
        status["updated_at"] = time.time()
        (a.out / "audit_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    def run(stage, args):
        status["stage"] = stage
        save()
        print("STAGE", stage, flush=True)
        subprocess.run([sys.executable, "-u", *map(str, args)], cwd=ROOT, check=True)

    save()
    try:
        run("resolution_stress", ["src/stress_classifier.py", "--checkpoint", a.baseline_run / "training/EO.pt",
                                   "--out", a.out / "resolution_stress.json"])
        oof_labels, oof_scores, oof_groups = [], [], []
        folds = {}
        seen_groups = set()
        for name, groups in FOLDS.items():
            directory = a.baseline_run / "training" if name == "G01_surface" else a.out / name
            if name != "G01_surface":
                run(f"training_{name}", ["src/train_cls.py", "--mod", "EO", "--device", "cuda", "--batch", "32",
                                         "--workers", "2", "--epochs", str(a.epochs), "--normals-per-epoch", "2000",
                                         "--synthetic-rate", ".25", "--val-groups", ",".join(groups), "--out", directory])
            data = np.load(directory / "EO_val_best.npz", allow_pickle=False)
            actual_groups = set(data["groups"].tolist())
            if actual_groups != set(groups) or seen_groups & actual_groups:
                raise ValueError(f"Fold coverage mismatch: {name}")
            seen_groups.update(actual_groups)
            labels, scores = data["labels"], 1 - data["probabilities"][:, 0]
            folds[name] = {"groups": groups, "metrics_at_original_threshold": metrics(labels, scores, .975), "checkpoint": str(directory / "EO.pt")}
            oof_labels.append(labels)
            oof_scores.append(scores)
            oof_groups.append(data["groups"])
        labels, scores, groups = np.concatenate(oof_labels), np.concatenate(oof_scores), np.concatenate(oof_groups)
        report = {"folds": folds, "OOF": metrics(labels, scores, .975), "per_group": {
            str(g): metrics(labels[groups == g], scores[groups == g], .975) for g in np.unique(groups)},
            "resolution_stress": json.loads((a.out / "resolution_stress.json").read_text()),
            "recommend_new_submission": False,
            "note": "Crop classification audit only, not polygon TIoU. Each acquisition group is held out once. Best epochs are selected using their development folds. The public-score discrepancy remains unresolved; do not generate a new submission from this audit alone."}
        (a.out / "classification_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        status.update(state="complete", stage="complete", report=str(a.out / "classification_audit.json"))
        print("AUDIT_COMPLETE", json.dumps(report["OOF"]), flush=True)
    except BaseException as e:
        status.update(state="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
