"""Prepare image-conditioned root-cause training records from training annotations only."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

import cv2
from irnorm import ir_to_gray


SYSTEM = ('你是太陽光電巡檢工程師。根據目標異常模組與場景影像，'
          '用一句繁體中文說明最可能的成因。兩種模態只有場景關聯，'
          '不可假設像素或單片模組已對齊。')


def target_crop(image, points):
    height, width = image.shape[:2]
    xs, ys = zip(*points)
    x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    x1, y1 = min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Empty target crop')
    return image[y0:y1, x0:x1].copy()


def shrink(image, longest):
    h, w = image.shape[:2]
    factor = min(1.0, longest / max(h, w))
    if factor < 1:
        image = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA)
    return image


def messages(record, directory, answer=False):
    mod = record['modality']
    other = 'IR' if mod == 'EO' else 'EO'
    content = [{'type': 'text', 'text': f'目標為{mod}影像中的{record["label"]}。第一張是目標區域裁切。'},
               {'type': 'image', 'image': str(directory / record['images'][0])},
               {'type': 'text', 'text': f'第二張是目標所在的完整{mod}場景。'},
               {'type': 'image', 'image': str(directory / record['images'][1])},
               {'type': 'text', 'text': f'第三張是同編號{other}場景，只作場景參考，未對齊目標模組。'},
               {'type': 'image', 'image': str(directory / record['images'][2])},
               {'type': 'text', 'text': '請用一句繁體中文說明目標異常最可能的成因。'}]
    result = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': content}]
    if answer:
        result.append({'role': 'assistant', 'content': record['reason']})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True, help='Project containing data/')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--official', type=Path, required=True)
    ap.add_argument('--val-groups', default='G01,G03,G09,G12')
    a = ap.parse_args()
    sys.path.insert(0, str(a.official / 'reason'))
    from common import approx_group
    cv2.setNumThreads(1)
    train = a.root / 'data/9_16_train_set/train'
    groups = {r['frame_id']: r['group'] for r in csv.DictReader(
        (a.root / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv').open())}
    heldout = set(a.val_groups.split(','))
    assert heldout and heldout <= set(groups.values())
    a.out.mkdir(parents=True, exist_ok=False)
    images = a.out / 'images'
    images.mkdir()
    pools = {'crack': Counter(), 'hotspot': Counter()}
    records = {'train': [], 'val': []}
    coverage = {'train': Counter(), 'val': Counter()}
    def read(mod, stem):
        im = cv2.imread(str(train / mod / 'image' / (stem + '.jpg')))
        if im is None:
            raise FileNotFoundError(f'{mod}/{stem}')
        return ir_to_gray(im) if mod == 'IR' else im
    def write(name, im):
        p = images / name
        if not p.exists() and not cv2.imwrite(str(p), im):
            raise RuntimeError(f'Cannot save {p}')
        return p.relative_to(a.out).as_posix()
    for mod in ['EO', 'IR']:
        other = 'IR' if mod == 'EO' else 'EO'
        for path in sorted((train / mod / 'label').glob('*.json')):
            stem = path.stem
            group = groups[stem]
            split = 'val' if group in heldout else 'train'
            ann = json.loads(path.read_text(encoding='utf-8'))
            targets = [(i, o) for i, o in enumerate(ann['shapes'])
                       if o['label'] in pools and (o.get('reason') or '').strip()]
            if not targets:
                continue
            image, paired = read(mod, stem), read(other, stem)
            assert image.shape[1] == ann['imageWidth'] and image.shape[0] == ann['imageHeight']
            scene_path = write(f'{mod}_{stem}_scene.jpg', shrink(image, 768))
            pair_path = write(f'{other}_{stem}_scene.jpg', shrink(paired, 768))
            for index, obj in targets:
                roi = shrink(target_crop(image, obj['points']), 448)
                crop = write(f'{mod}_{stem}_{index}_target.jpg', roi)
                record = {'id': f'{mod}/{stem}#{index}', 'frame': stem, 'group': group,
                          'modality': mod, 'label': obj['label'], 'reason': obj['reason'].strip(),
                          'images': [crop, scene_path, pair_path]}
                records[split].append(record)
                record['inferred_cause'] = approx_group(obj['label'], record['reason'])
                coverage[split][record['inferred_cause']] += 1
                if split == 'train':
                    pools[obj['label']][record['reason']] += 1
    for split, rows in records.items():
        assert rows
        (a.out / (split + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    tr, va = records['train'], records['val']
    assert not {r['frame'] for r in tr} & {r['frame'] for r in va}
    assert not {r['group'] for r in tr} & {r['group'] for r in va}
    assert not {p for r in tr for p in r['images']} & {p for r in va for p in r['images']}
    manifest = {'train_groups': sorted({r['group'] for r in tr}),
                'val_groups': sorted({r['group'] for r in va}),
                'requested_val_groups': sorted(heldout),
                'counts': {k: len(v) for k, v in records.items()},
                'inferred_cause_coverage': {k: dict(v) for k, v in coverage.items()},
                'source': 'Training images and their annotations only',
                'pixel_alignment_assumed': False, 'candidate_sentences_from_training_only': True}
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (a.out / 'candidates.json').write_text(json.dumps({k: v.most_common() for k, v in pools.items()}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
