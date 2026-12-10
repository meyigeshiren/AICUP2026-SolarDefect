"""Run the all-data EO detector on the official EO test images and save raw objects."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--keys-from', type=Path, required=True, help='a submission listing the test keys')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from ultralytics import YOLO
    from infer import run
    keys = sorted(k for k in json.loads(args.keys_from.read_text(encoding='utf-8')) if '/EO/' in k)
    raw = run(YOLO(str(args.weights)), [args.test_root / k for k in keys], 'EO', conf=0.05, anomaly_thr=0.05,
              imgsz=args.imgsz)
    args.out.write_text(json.dumps({k: raw[Path(k).stem] for k in keys}))


if __name__ == '__main__':
    main()
