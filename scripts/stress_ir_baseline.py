"""Re-evaluate a held-out v70-era classifier under six deterministic thermal palettes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ir_context import PALETTE_NAMES, colorize
from train_cls import make_model, preprocess


class RenderedCrops(Dataset):
    def __init__(self, rows, palette):
        self.rows, self.palette = rows, palette

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path = self.rows[index]['path']
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        return preprocess(colorize(gray, self.palette), 'IR')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--fold', nargs=2, action='append', metavar=('SITE', 'CHECKPOINT'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--palettes', nargs='+', default=['gray', *PALETTE_NAMES],
                        choices=['gray', *PALETTE_NAMES])
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available():
        raise RuntimeError('Run on the lab GPU')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with args.index.open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    reports = {}
    for site, filename in args.fold:
        path = Path(filename)
        ckpt = torch.load(path, map_location='cpu', mmap=True)
        if not ckpt.get('train_groups') or site in ckpt['train_groups'] or ckpt['classes'] != ['normal', 'hotspot']:
            raise ValueError(f'Invalid binary held-out checkpoint: {filename}')
        if ckpt['args'].get('input_mode', 'absolute') != 'absolute':
            raise ValueError('Absolute-input checkpoint required')
        model = make_model('IR', pretrained=False, backbone=ckpt['args']['backbone'], num_classes=2)
        model.load_state_dict(ckpt['state_dict'])
        model = model.to('cuda').eval()
        selected = [r for r in rows if r['group'] == site]
        labels = np.array([int(r['cls']) for r in selected])
        if not (labels > 0).any() or not (labels == 0).any():
            raise ValueError(f'{site} needs positive and negative validation examples')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        reports[site] = {'checkpoint': filename, 'sha256': digest, 'seed': ckpt['args']['seed'],
                         'train_groups': ckpt['train_groups'], 'n': len(labels),
                         'positives': int((labels > 0).sum()), 'palettes': {}}
        for palette in args.palettes:
            loader = DataLoader(RenderedCrops(selected, palette), batch_size=args.batch,
                                num_workers=args.workers, shuffle=False, pin_memory=True)
            probs = []
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                for x in loader:
                    x = x.cuda(non_blocking=True)
                    ensemble = sum(model(view).float().softmax(1)[:, 1]
                                   for view in (x, x.flip((3,)), x.flip((2,)), x.flip((2, 3)))) * 0.25
                    probs.append(ensemble.cpu().numpy())
            scores = np.concatenate(probs)
            alarms = scores >= .5
            report = {'ap': float(average_precision_score(labels > 0, scores)), 'tp': int((alarms & (labels > 0)).sum()),
                      'fp': int((alarms & (labels == 0)).sum()), 'fn': int((~alarms & (labels > 0)).sum())}
            reports[site]['palettes'][palette] = report
            print(site, palette, report, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(reports, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
