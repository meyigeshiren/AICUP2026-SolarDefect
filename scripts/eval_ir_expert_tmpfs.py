"""Refit one held-out external-data IR expert in Linux tmpfs and retain only evaluation reports."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-root", required=True, type=Path)
    parser.add_argument("--site", required=True, choices=("G02", "G04"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--camera-fit", type=Path)
    parser.add_argument("--renders", nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new evaluation path")
    import resource

    memory = Path("/dev/shm")
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", str(memory)], text=True).strip()
    available_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
    if fs != "tmpfs" or shutil.disk_usage(memory).free < 4 * 1024**3 or available_kib < 12 * 1024**2:
        raise RuntimeError("Insufficient tmpfs or system memory for one transient fold")
    # A Tiny checkpoint is 107 MiB. Limit the maximum file size for both child programs.
    resource.setrlimit(resource.RLIMIT_FSIZE, (160 * 1024**2, 160 * 1024**2))
    root = args.lab_root.resolve()
    project = root / "project"
    groups = project / "data/supplement/SolarDefectDataset_supplement/train_groups.csv"
    with tempfile.TemporaryDirectory(prefix="solar-ir-", dir=memory) as tmp:
        trial = Path(tmp)
        train = [sys.executable, "-u", str(project / "src/train_cls.py"), "--mod", "IR", "--binary", "--balance-causes",
                 "--input-mode", "absolute", "--seed", "0", "--val-groups", args.site, "--checkpoint", "last",
                 "--device", "cuda", "--epochs", "12", "--batch", "32", "--workers", "4", "--normals-per-epoch",
                 "2000", "--min-resolution", "0.5", "--extra-index", str(project / "work/crops/IR_ext/index.csv"),
                 "--extra-per-epoch", "2000", "--out", str(trial)]
        subprocess.run(train, cwd=project, check=True)
        audit = [sys.executable, "-u", str(Path(__file__).with_name("eval_ir_expert_holdout.py").resolve()),
                 "--site", args.site, "--groups", str(groups), "--train-root", str(project / "data/9_16_train_set/train"),
                 "--raw", str(root / f"runs/ir_folds_base_20261124/base_{args.site}/validation_raw.json"),
                 "--legacy", str(root / f"runs/codex_ir_consistency_20261201a/{args.site}.json"),
                 "--expert", str(trial / "IR_last.pt"), "--out", str(trial / "comparison.json")]
        if args.camera_fit:
            audit.extend(["--camera-fit", str(args.camera_fit.resolve())])
        if args.renders:
            audit.extend(["--renders", *args.renders])
        subprocess.run(audit, cwd=project, check=True)
        report = json.loads((trial / "comparison.json").read_bytes())
        report["external_training"] = {"command": train, "history": json.loads((trial / "IR_history.json").read_bytes()),
                                       "sampling": json.loads((trial / "IR_sampling.json").read_bytes())}
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())


if __name__ == "__main__":
    main()
