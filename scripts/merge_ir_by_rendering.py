"""Take IR entries from --gray-source on gray frames and from --palette-source on pseudo-colour frames.

The palette test is the foreground-only saturation test of ir_promote.py. EO entries come from
--palette-source; both sources must share keys and EO entries.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ir_promote import is_palette  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gray-source', type=Path, required=True)
    parser.add_argument('--palette-source', type=Path, required=True)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    gray = json.loads(args.gray_source.read_text(encoding='utf-8'))
    palette = json.loads(args.palette_source.read_text(encoding='utf-8'))
    if set(gray) != set(palette) or any(gray[k] != palette[k] for k in gray if '/EO/' in k):
        raise ValueError('Sources differ in keys or EO entries')
    merged, counts = {}, Counter()
    for key in palette:
        if '/IR/' not in key:
            merged[key] = palette[key]
            continue
        image = cv2.imread(str(args.test_root / key))
        if image is None:
            raise RuntimeError(f'Cannot read {key}')
        kind = 'palette' if is_palette(image) else 'gray'
        merged[key] = palette[key] if kind == 'palette' else gray[key]
        counts[kind + '_frames'] += 1
        counts[kind + '_hotspots'] += sum(o['label'] == 'hotspot' for o in merged[key])
    with open(args.out, 'x', encoding='utf-8') as stream:  # exclusive create
        stream.write(json.dumps(merged, ensure_ascii=False, allow_nan=False))
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
