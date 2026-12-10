"""Run a bounded held-out EO experiment and record stage/status for monitoring.

Run this inside Colab or school GPU infrastructure, never implicitly locally.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--normals-per-epoch", type=int, default=2000)
    ap.add_argument("--synthetic-rate", type=float, default=.25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-resolution", type=float, default=1.0)
    ap.add_argument("--val-scales", default="1")
    a = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Cloud GPU unavailable; refusing CPU training.")
    a.out.mkdir(parents=True, exist_ok=True)
    status = {"state": "running", "stage": "starting", "started_at": time.time(),
              "gpu": torch.cuda.get_device_name(0), "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}}

    def save():
        status["updated_at"] = time.time()
        (a.out / "job_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    training = a.out / "training"
    commands = [
        ("training", ["src/train_cls.py", "--mod", "EO", "--device", "cuda", "--batch", str(a.batch),
                      "--workers", str(a.workers), "--epochs", str(a.epochs), "--normals-per-epoch", str(a.normals_per_epoch),
                      "--synthetic-rate", str(a.synthetic_rate), "--min-resolution", str(a.min_resolution),
                      "--val-scales", a.val_scales, "--out", str(training)]),
        ("reclassifying_validation", ["src/reclassify.py", "--split", "val", "--base", "work/pred_val_thermal.json",
                                     "--cls-eo", str(training / "EO.pt"), "--out", str(a.out / "val_debug.json")]),
        ("selecting_threshold", ["src/sweep_threshold.py", "--gt", "work/yolo/val_gt.json", "--pred", str(a.out / "val_debug.json"),
                                 "--baseline", "work/pred_val_thermal.json", "--out", str(a.out / "validation_report.json")]),
    ]
    save()
    try:
        for stage, args in commands:
            status["stage"] = stage
            save()
            print("STAGE", stage, flush=True)
            subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)
        status["state"] = "complete"
        status["stage"] = "complete"
        status["report"] = str(a.out / "validation_report.json")
    except BaseException as e:
        status["state"] = "failed"
        status["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
