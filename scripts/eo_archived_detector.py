"""Replay the Nov 4 exported inference function with the exact final-epoch or validation-best checkpoint."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab", type=Path, required=True)
    p.add_argument("--weights", choices=["best","last"], default="last")
    p.add_argument("--sites", nargs="+", default=["G01","G03"])
    p.add_argument("--test", action="store_true")
    p.add_argument("--conf", type=float, default=.25, help="Score threshold before detector NMS")
    p.add_argument("--anomaly-thr", type=float, default=.25, help="Score threshold for a crack label")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 0 < args.conf <= args.anomaly_thr <= 1:
        p.error("Expected 0 < detection confidence <= crack threshold <= 1")
    receipt = args.out.with_suffix(".receipt.json")
    if args.out.exists() or receipt.exists():
        raise FileExistsError(args.out)
    arch = args.lab / "runs/20261104_022045_scale_detector"
    code = arch / "source/infer.py"
    weights = arch / f"training/EO/weights/{args.weights}.pt"
    project = args.lab / "project"
    sys.path.insert(0, str(project/"src"))
    spec = importlib.util.spec_from_file_location("archived_detector",code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from ultralytics import YOLO
    if args.test:
        images = sorted((project/"data/9_30_test_set/test/EO/image").glob("*.jpg"))
    else:
        split = json.loads((arch/"split_manifest.json").read_bytes())
        if set(args.sites) - set(split["val_groups"]):
            raise ValueError("Requested sites include frames used for supervised training")
        groups = project / "data/supplement/SolarDefectDataset_supplement/train_groups.csv"
        with groups.open(encoding="utf-8-sig") as f:
            ids = sorted(r["frame_id"] for r in csv.DictReader(f) if r["group"] in args.sites)
        images = [project/"data/9_16_train_set/train/EO/image"/(fid+".jpg") for fid in ids]
    if not images or any(not image.is_file() for image in images):
        raise FileNotFoundError("Missing detector inference images")
    raw = module.run(YOLO(str(weights)),images,"EO",conf=args.conf,anomaly_thr=args.anomaly_thr,imgsz=1280)
    out = {f"test/EO/image/{f.name}":raw[f.stem] for f in images}
    with args.out.open("x",encoding="utf-8") as stream:
        json.dump(out,stream,allow_nan=False)
    manifest = {"stage":"archived_detector_inference","weight_file":str(weights),"seed_from_training":42,
                "weights_sha256":digest(weights),"archived_infer_sha256":digest(code),
                "source_split_sha256":digest(arch/"split_manifest.json"),"output_sha256":digest(args.out),
                "frames":len(images),"scope":"official_unlabeled_test" if args.test else args.sites,
                "imgsz":1280,"conf":args.conf,"anomaly_thr":args.anomaly_thr}
    receipt.write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest),flush=True)


if __name__=="__main__":
    main()
