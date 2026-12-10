"""Promote base IR panels to hotspots when a second detector calls them hotspot with high score.

Polygons and all existing objects are kept; only the label (and reason) of matched panels changes.
Each detector hotspot polygon supports only its single best-overlapping base object (IoU >= 0.5, all
labels), so calls on an existing hotspot, duplicated or not, cannot promote an overlapping panel. With several --raw files a panel is
promoted only when every detector directly matches that same panel.
New reasons use the physics rule with the paired-EO crack flag taken from --reason-eo (the file whose
EO cracks defined the base reasons), so existing hotspot reasons stay untouched.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import iou, to_poly  # noqa: E402
from irnorm import ir_to_gray  # noqa: E402
from rule_reason_candidate import best_sentences, cause  # noqa: E402
from thermal import module_features  # noqa: E402


def is_palette(image):
    # Frames are padded with black; averaging over padding hid strongly coloured frames (review 2026-11-24).
    foreground = image.max(axis=2) > 8
    if not foreground.any():
        return False
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1][foreground].mean()) > 40


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True, action='append',
                        help='detector raw output keyed like the submission; repeat to require agreement')
    parser.add_argument('--reason-eo', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--palette-threshold', type=float)
    parser.add_argument('--gray-threshold', type=float)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    base = json.loads(args.base.read_text(encoding='utf-8'))
    if len({path.resolve() for path in args.raw}) != len(args.raw):
        parser.error('--raw files must be different')
    raws = [json.loads(path.read_text(encoding='utf-8')) for path in args.raw]
    frames = {key for key in base if '/IR/' in key}
    if any(frames - set(raw) for raw in raws):
        raise ValueError('A --raw file lacks IR frames of the base submission')
    reason_eo = json.loads(args.reason_eo.read_text(encoding='utf-8'))
    sentences = best_sentences(json.loads(args.matrix.read_text(encoding='utf-8'))['matrix'])
    counts = Counter()
    for key in sorted(k for k in base if '/IR/' in k):
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        palette = is_palette(image)
        threshold = args.palette_threshold if palette else args.gray_threshold
        kind = 'palette' if palette else 'gray'
        if threshold is None:
            continue
        anchors = [to_poly(o['points']) for o in base[key]]
        supported = None
        for raw in raws:
            calls = [o for o in raw[key] if o['label'] == 'hotspot' and o['score'] >= threshold]
            counts[kind + '_calls'] += len(calls)
            hits = set()
            for call in calls:
                polygon = to_poly(call['points'])
                # An existing hotspot wins an exact tie, so object order cannot create a second hotspot.
                overlap, _, index = max(((iou(a, polygon)[0], base[key][i]['label'] == 'hotspot', i)
                                         for i, a in enumerate(anchors)), default=(0.0, False, -1))
                if overlap >= 0.5:
                    hits.add(index)
            supported = hits if supported is None else supported & hits
        chosen = [i for i in sorted(supported) if base[key][i]['label'] == 'solar_panel']
        eo = any(o['label'] == 'crack' for o in reason_eo.get(key.replace('/IR/', '/EO/'), []))
        if chosen:
            features = module_features(ir_to_gray(image), [base[key][i]['points'] for i in chosen])
            for i, row in zip(chosen, features):
                base[key][i] = {'label': 'hotspot', 'points': base[key][i]['points'],
                                'reason': sentences[cause(row[2], row[3], row[4], eo)]}
        counts[kind + '_promoted'] += len(chosen)
    print(dict(counts))
    if args.out:
        if args.out.exists():
            raise FileExistsError(args.out)
        args.out.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        print(hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
