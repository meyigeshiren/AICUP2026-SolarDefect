"""Produce a submission using the exact EO checkpoint/threshold validated in Colab.

This does not retrain, use paid APIs, or upload to a leaderboard.
"""
import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_feedback(run_dir):
    path = run_dir / "official_feedback.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("hold_submission"):
        raise ValueError("This run failed public validation and is on submission hold. Complete a new model audit before generating another candidate.")


def preserve_ir_predictions(data, base):
    """Keep the complete IR component fixed while testing an EO-only change."""
    for key, objects in data.items():
        if "/IR/" not in key:
            continue
        original = base[key]
        if [(o["label"], o["points"]) for o in objects] != [(o["label"], o["points"]) for o in original]:
            raise ValueError(f"Unexpected IR geometry/class change: {key}")
        data[key] = copy.deepcopy(original)


def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    with zipfile.ZipFile(archive) as z:
        if any(not (base / m.filename).resolve().is_relative_to(base) for m in z.infolist()):
            raise ValueError("Unsafe archive path")
        z.extractall(base)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--drive-dir", type=Path, required=True)
    ap.add_argument("--reuse-predictions", action="store_true",
                    help="reuse this run's checksum-verified classifier output for a text/export fix")
    a = ap.parse_args()
    check_feedback(a.run_dir)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Cloud GPU unavailable; refusing CPU inference.")
    report = json.loads((a.run_dir / "validation_report.json").read_text(encoding="utf-8"))
    if not report["improved"]:
        raise ValueError("Validation did not improve; candidate generation stopped.")
    checkpoint = a.run_dir / "training/EO.pt"
    threshold = report["best"]["threshold"]
    status = {"state": "running", "stage": "preparing_test_data", "started_at": time.time(),
              "checkpoint": str(checkpoint), "threshold": threshold,
              "strategy": "same group-held-out checkpoint used for validation; all IR predictions including text from v3b"}

    def save():
        status["updated_at"] = time.time()
        (a.run_dir / "candidate_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    save()
    try:
        for filename, destination, expected in [
            ("9_30_test_set.zip", ROOT / "data", ROOT / "data/9_30_test_set/test"),
            ("evaluation_kit.zip", ROOT / "data/evaluation_kit", ROOT / "data/evaluation_kit/author-kit_1012"),
        ]:
            if not expected.exists():
                extract(a.drive_dir / filename, destination)
            if not expected.is_dir():
                raise FileNotFoundError(expected)
        candidate = a.run_dir / "submission_colab_eo_holdout.json"
        status["stage"] = "reclassifying_test"
        save()
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if a.reuse_predictions:
            previous = json.loads((a.run_dir / "candidate_manifest.json").read_text(encoding="utf-8"))
            if (previous["checkpoint_sha256"] != checkpoint_sha or previous["threshold"] != threshold
                    or previous["candidate_sha256"] != hashlib.sha256(candidate.read_bytes()).hexdigest()):
                raise ValueError("Cached predictions do not match this validated checkpoint/threshold/checksum.")
        else:
            subprocess.run([sys.executable, "-u", "src/reclassify.py", "--split", "test", "--base", "work/submission_v3b.json",
                            "--cls-eo", str(checkpoint), "--thr-eo", str(threshold), "--out", str(candidate)], cwd=ROOT, check=True)
        # Debug probabilities were retained for development, but aren't needed in submissions.
        data = json.loads(candidate.read_text(encoding="utf-8"))
        preserve_ir_predictions(data, json.loads((ROOT / "work/submission_v3b.json").read_text(encoding="utf-8")))
        for objects in data.values():
            for obj in objects:
                obj.pop("score", None)
                obj.pop("post", None)
        candidate.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        status["stage"] = "checking_format"
        save()
        subprocess.run([sys.executable, "data/evaluation_kit/author-kit_1012/make_submission.py", "--check", str(candidate)], cwd=ROOT, check=True)
        manifest = {"candidate": str(candidate), "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
                    "checkpoint_sha256": checkpoint_sha, "threshold": threshold,
                    "validation": report["best"], "images": len(data),
                    "objects": dict(Counter(obj["label"] for objects in data.values() for obj in objects)),
                    "official_score": None, "format_check_passed": True, "automatically_submitted": False,
                    "strategy": status["strategy"]}
        (a.run_dir / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        status.update(state="complete", stage="complete", candidate=str(candidate))
    except BaseException as e:
        status.update(state="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
