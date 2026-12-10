"""Convert Raptor Maps InfraredSolarModules (MIT) into IR module crops for train_cls --extra-index.

Mapping to inferred training causes (approximate; documented for the final report):
  Diode, Diode-Multi -> H_bypass; Cracking -> H_board; Cell, Hot-Spot -> H_hidden;
  Cell-Multi, Hot-Spot-Multi -> H_cellcrack; No-Anomaly -> normal.
Vegetation, Shadowing, Soiling and Offline-Module are excluded because the competition labels
for those conditions are unknown. Images (24x40 portrait) are resized to the IR crop size.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from crops import CROP  # noqa: E402

CLASSES_IR = ["normal", "H_board", "H_hidden", "H_bypass", "H_cellcrack"]
MAPPING = {'No-Anomaly': 'normal', 'Diode': 'H_bypass', 'Diode-Multi': 'H_bypass', 'Cracking': 'H_board',
           'Cell': 'H_hidden', 'Hot-Spot': 'H_hidden', 'Cell-Multi': 'H_cellcrack', 'Hot-Spot-Multi': 'H_cellcrack'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='extracted InfraredSolarModules directory')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.source / 'module_metadata.json').read_text(encoding='utf-8'))
    width, height = CROP['IR']
    rows = []
    for key, item in sorted(metadata.items(), key=lambda kv: int(kv[0])):
        cause = MAPPING.get(item['anomaly_class'])
        if cause is None:
            continue
        source = (args.source / item['image_filepath']).resolve()
        if args.source.resolve() not in source.parents:
            raise ValueError(f'Path escapes dataset: {source}')
        gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (40, 24):
            raise ValueError(f'Unexpected image {source}')
        crop = cv2.cvtColor(cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        path = args.out / f'ext_{int(key):05d}.jpg'
        cv2.imwrite(str(path), crop)
        rows.append({'path': str(path), 'fid': f'ext_{int(key):05d}', 'group': 'EXT',
                     'cls': CLASSES_IR.index(cause), 'source_class': item['anomaly_class']})
    with open(args.out / 'index.csv', 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows))


if __name__ == '__main__':
    main()
