"""Replace IR hotspot reasons with a physics-rule cause and that cause's best training sentence.

Cause rule (thresholds from training hotspot feature medians; see docs/experiments 2026-11-15):
  column-third imbalance >= 30 and row-third < 20  -> H_bypass (one hot substring)
  row-third imbalance >= 45 and column-third < 30  -> H_cellcrack (one hot cell row)
  paired EO frame has a crack                      -> H_board
  hot-area fraction >= 0.15                        -> H_board
  otherwise                                        -> H_hidden
The sentence for each cause maximizes the leave-one-out BERTScore matrix (work/reason_matrix.json).
Only reasons change; labels, polygons and EO entries are copied unchanged.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from irnorm import ir_to_gray  # noqa: E402
from thermal import module_features  # noqa: E402

CAUSES = ('H_board', 'H_hidden', 'H_bypass', 'H_cellcrack')


def cause(hot_fraction, column_third, row_third, eo_crack):
    if column_third >= 30 and row_third < 20:
        return 'H_bypass'
    if row_third >= 45 and column_third < 30:
        return 'H_cellcrack'
    if eo_crack or hot_fraction >= 0.15:
        return 'H_board'
    return 'H_hidden'


def best_sentences(matrix):
    return {c: max(matrix, key=lambda sentence: matrix[sentence][c]) for c in CAUSES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True, help='directory containing test/IR/image')
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sentences = best_sentences(json.loads(args.matrix.read_text(encoding='utf-8'))['matrix'])
    data = json.loads(args.source.read_text(encoding='utf-8'))
    counts = Counter()
    for key, objects in data.items():
        if '/IR/' not in key:
            continue
        hot = [i for i, obj in enumerate(objects) if obj['label'] == 'hotspot']
        if not hot:
            continue
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        eo_crack = any(o['label'] == 'crack' for o in data.get(key.replace('/IR/', '/EO/'), []))
        features = module_features(ir_to_gray(image), [objects[i]['points'] for i in hot])
        for i, row in zip(hot, features):
            c = cause(row[2], row[3], row[4], eo_crack)
            objects[i]['reason'] = sentences[c]
            counts[c] += 1
    args.out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(dict(counts), {c: s for c, s in sentences.items()}, hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
