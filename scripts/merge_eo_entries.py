"""Combine IR entries from one submission with EO entries (objects and reasons) from another."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ir', type=Path, required=True)
    parser.add_argument('--eo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ir = json.loads(args.ir.read_text(encoding='utf-8'))
    eo = json.loads(args.eo.read_text(encoding='utf-8'))
    if set(ir) != set(eo):
        raise ValueError('Submission keys differ')
    merged = {key: eo[key] if '/EO/' in key else ir[key] for key in ir}
    args.out.write_text(json.dumps(merged, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(dict(Counter(o['label'] for v in merged.values() for o in v)), hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
