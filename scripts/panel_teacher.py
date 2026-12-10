"""Export scored geometry from a frozen IR/EO teacher on unlabeled test images."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mod", choices=("IR", "EO"), required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--train-split", required=True, type=Path,
                        help="original frozen teacher's split manifest")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--imgsz", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from infer import run
    from ultralytics import YOLO

    paths = sorted(args.images.glob("*.jpg"))
    if not paths:
        raise ValueError(f"No image files in {args.images}")
    if args.out.exists() or args.out.with_suffix(".provenance.json").exists():
        raise FileExistsError(args.out)
    split = json.loads(args.train_split.read_text(encoding="utf-8"))
    if not split.get("train_groups"):
        raise ValueError("Teacher split manifest must include the supervised train_groups")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = run(YOLO(str(args.weights)), paths, args.mod, 0.05, 0.05, args.imgsz)
    scored = {f"test/{args.mod}/image/{path.name}": raw[path.stem] for path in paths}
    temp = args.out.with_suffix(".partial")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(scored, stream, allow_nan=False)
    temp.rename(args.out)
    meta = {"command": sys.argv, "weights_sha256": sha256(args.weights),
            "split_sha256": sha256(args.train_split), "train_groups": split["train_groups"],
            "raw_sha256": sha256(args.out), "frames": len(paths)}
    args.out.with_suffix(".provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
