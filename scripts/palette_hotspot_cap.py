"""Cap hotspots on pseudo-colour IR test frames (diagnostic for palette false alarms).

On frames whose mean HSV saturation exceeds the threshold, keep at most --keep hotspots per frame,
ranked by hot-tail contrast (99.9th percentile minus median of the module interior on the gray
conversion); the others become solar_panel. Gray frames, EO frames and geometry are unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from thermal import module_features  # noqa: E402
from irnorm import ir_to_gray  # noqa: E402


def is_palette(image, saturation):
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].mean()) > saturation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True, help='directory containing test/IR/image')
    parser.add_argument('--keep', type=int, default=1)
    parser.add_argument('--saturation', type=float, default=40.0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = json.loads(args.source.read_text(encoding='utf-8'))
    stats = Counter()
    for key, objects in data.items():
        if '/IR/' not in key:
            continue
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        hot = [i for i, obj in enumerate(objects) if obj['label'] == 'hotspot']
        if not hot or not is_palette(image, args.saturation):
            continue
        stats['palette_frames_with_hotspots'] += 1
        contrast = module_features(ir_to_gray(image), [objects[i]['points'] for i in hot])[:, 1]
        keep = {hot[j] for j in np.argsort(-contrast)[:args.keep]}
        for i in hot:
            if i not in keep:
                objects[i] = {'label': 'solar_panel', 'points': objects[i]['points']}
                stats['demoted'] += 1
    stats.update(Counter(o['label'] for v in data.values() for o in v))
    args.out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(dict(stats), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
