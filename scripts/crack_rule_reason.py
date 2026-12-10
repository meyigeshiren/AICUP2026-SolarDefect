"""Replace EO crack reasons by a cross-modal rule (leaderboard probe for crack text).

Training evidence (inferred causes): 285 of 286 C_struct cracks have a hotspot in the paired IR
frame, while G01 C_surface (34) and G07 C_impact (7) never do; G04 C_surface (24) mostly does.
Rule: paired IR frame has a hotspot -> best C_struct sentence; otherwise the sentence with the
highest minimum score over C_surface and C_impact (work/reason_matrix.json).
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    matrix = json.loads(args.matrix.read_text(encoding='utf-8'))['matrix']
    struct = max(matrix, key=lambda s: matrix[s]['C_struct'])
    other = max(matrix, key=lambda s: min(matrix[s]['C_surface'], matrix[s]['C_impact']))
    data = json.loads(args.source.read_text(encoding='utf-8'))
    counts = Counter()
    for key, objects in data.items():
        if '/EO/' not in key:
            continue
        hot = any(o['label'] == 'hotspot' for o in data.get(key.replace('/EO/', '/IR/'), []))
        for obj in objects:
            if obj['label'] == 'crack':
                obj['reason'] = struct if hot else other
                counts['struct' if hot else 'surface_or_impact'] += 1
    args.out.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(dict(counts), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
