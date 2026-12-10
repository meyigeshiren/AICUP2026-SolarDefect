"""Leave-one-hotspot-group-out comparison of IR module classifiers (backbone, input mode, seed ensembles)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ('G01', 'G02', 'G03', 'G04')
FALSE_ALARM_RATES = (0.001, 0.005, 0.01)


def summarize(npz_path):
    data = np.load(npz_path)
    return summarize_scores(data['labels'] > 0, 1 - data['probabilities'][:, 0])


def summarize_scores(y, score):
    normals = np.sort(score[~y])[::-1]
    result = {'defects': int(y.sum()), 'normals': int((~y).sum()),
              'ap': float(average_precision_score(y, score)), 'recall_at_false_alarm_rate': {}}
    for rate in FALSE_ALARM_RATES:
        allowed = int(rate * len(normals))
        threshold = normals[allowed] if allowed < len(normals) else -np.inf
        result['recall_at_false_alarm_rate'][str(rate)] = {
            'allowed_false_alarms': allowed, 'recall': float((score[y] > threshold).mean())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbones', required=True, help='comma-separated timm model names')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--input-modes', default='absolute')
    parser.add_argument('--seeds', default='0')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    seeds = [int(seed) for seed in args.seeds.split(',')]
    configurations = [(backbone, mode) for backbone in args.backbones.split(',')
                      for mode in args.input_modes.split(',')]
    for (backbone, mode), fold in [(c, f) for c in configurations for f in FOLDS]:
        name = f"{backbone.split('.')[0]}_{mode}"
        last_scores = []
        for seed in seeds:
            run = args.out / name / fold / f'seed{seed}'
            command = [sys.executable, '-u', str(ROOT / 'src/train_cls.py'), '--mod', 'IR', '--binary',
                       '--balance-causes', '--backbone', backbone, '--input-mode', mode, '--seed', str(seed),
                       '--device', 'cuda', '--epochs', str(args.epochs), '--batch', '32', '--workers', '4',
                       '--normals-per-epoch', '4000', '--val-groups', fold, '--min-resolution', '0.5',
                       '--val-scales', '1,0.5', '--out', str(run)]
            subprocess.run(command, check=True)
            sampling = json.loads((run / 'IR_sampling.json').read_text(encoding='utf-8'))
            latest = np.load(run / 'IR_val_latest.npz')
            last_scores.append(1 - latest['probabilities'][:, 0])
            labels = latest['labels'] > 0
            results.setdefault(name, {}).setdefault(fold, {})[f'seed{seed}'] = {
                # Best epoch is selected on this holdout (optimistic); the last epoch is not.
                'best_epoch_selected_on_holdout': summarize(run / 'IR_val_best.npz'),
                'last_epoch': summarize(run / 'IR_val_latest.npz'),
                'unseen_validation_causes': sampling['unseen_validation_causes'],
                'val_cause_counts': sampling['val_cause_counts'],
            }
            (args.out / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        # Validation rows come from the same deterministic index order in every seed.
        results[name][fold]['seed_mean_last_epoch'] = summarize_scores(labels, np.mean(last_scores, axis=0))
        (args.out / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
