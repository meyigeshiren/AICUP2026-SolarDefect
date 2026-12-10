"""Score the development detector polygons with seed-averaged classifiers and rerun fusion evaluation.

Uses the established development split (validation groups G01, G03, G09, G12) and the 640-pixel
detector polygons saved from it, so results compare directly with the earlier fusion experiments.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
VAL_GROUPS = 'G01,G03,G09,G12'


def train(out, mode, seed, epochs, extra=()):
    command = [sys.executable, '-u', str(ROOT / 'src/train_cls.py'), '--mod', 'IR', '--binary',
               '--balance-causes', '--input-mode', mode, '--seed', str(seed), '--checkpoint', 'last',
               '--device', 'cuda', '--epochs', str(epochs), '--batch', '32', '--workers', '4',
               '--normals-per-epoch', '2000', '--val-groups', VAL_GROUPS, '--min-resolution', '0.5',
               '--val-scales', '1,0.5', '--out', str(out), *extra]
    subprocess.run(command, check=True)
    return out / 'IR_last.pt'


def score(checkpoints, raw):
    from infer import ModuleClassifier
    from prepare_data import TRAIN
    totals = {key: np.zeros(len(objects)) for key, objects in raw.items()}
    for checkpoint in checkpoints:
        classifier = ModuleClassifier(checkpoint, 'IR')
        for key, objects in raw.items():
            polygons = [obj['points'] for obj in objects]
            if not polygons:
                continue
            image = cv2.imread(str(TRAIN / 'IR/image' / Path(key).name))
            if image is None:
                raise RuntimeError(f'Cannot read {key}')
            reference = classifier.frame_reference(image, polygons) if classifier.frame_relative else None
            p = np.concatenate([classifier(image, polygons[j:j + 16], reference)[:, 1]
                                for j in range(0, len(polygons), 16)])
            totals[key] += p
        del classifier
    return {key: (values / len(checkpoints)).tolist() for key, values in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, required=True, help='validation_gt.json and validation_raw.json')
    parser.add_argument('--thermal', type=Path, required=True, help='thermal probabilities.json on the same polygons')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--modes', default='frame-relative,absolute')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--extra-index', type=Path, help='external crops; adds an "<mode>+external" variant')
    parser.add_argument('--extra-per-epoch', type=int, default=2000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = json.loads((args.geometry / 'validation_raw.json').read_text())
    variants = [(mode, mode, ()) for mode in args.modes.split(',')]
    if args.extra_index:
        variants = [(f'{mode}+external', mode, ('--extra-index', str(args.extra_index),
                                                 '--extra-per-epoch', str(args.extra_per_epoch)))
                    for mode, _, _ in variants]
    for name, mode, extra in variants:
        checkpoints = [train(args.out / 'training' / name / f'seed{seed}', mode, int(seed), args.epochs, extra)
                       for seed in args.seeds.split(',')]
        scores = args.out / 'scores' / name
        (scores / 'control').mkdir(parents=True)
        (scores / 'thermal').mkdir()
        (scores / 'control/probabilities.json').write_text(json.dumps(score(checkpoints, raw)))
        shutil.copyfile(args.thermal, scores / 'thermal/probabilities.json')
        subprocess.run([sys.executable, str(ROOT / 'scripts/eval_ir_score_fusion.py'), '--geometry', str(args.geometry),
                        '--scores', str(scores), '--out', str(args.out / f'fusion_{name}.json'),
                        '--total-alarm-budget', '7', '--detector-confidence-floor', '0.5'], check=True)


if __name__ == '__main__':
    main()
