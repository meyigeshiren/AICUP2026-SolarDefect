"""Fit both IR fusion components on all authorized official training groups."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path('/kaggle/working/solar')
OUTPUT = Path('/kaggle/working/ir_full_fusion')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    status = {'state': 'starting', 'official_score': None}
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Kaggle GPU required')
        status['gpu'] = torch.cuda.get_device_name(0)
        os.environ['WANDB_MODE'] = 'disabled'
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                        'timm==1.0.30', 'scikit-learn'], check=True)
        manifests = list(Path('/kaggle/input').rglob('input_manifest.json'))
        sources = [p.parent for p in manifests if (p.parent / 'src/thermal.py').is_file()]
        if len(sources) != 1:
            raise RuntimeError('Expected exactly one IR training dataset')
        sys.path.insert(0, str(sources[0] / 'scripts'))
        from kaggle_ir_trial import stage_inputs, save_json

        stage_inputs(sources[0], ROOT)
        sys.path.insert(0, str(ROOT / 'src'))
        import joblib
        from thermal import make_clf, training_table

        status['state'] = 'fitting_thermal'
        save_json(OUTPUT / 'status.json', status)
        features, labels, groups, causes = training_table(augment=False)
        cause_counts = {cause: int((causes == cause).sum()) for cause in sorted(set(causes[labels]))}
        if 'H_bypass' not in cause_counts or len(set(groups)) != 12:
            raise RuntimeError('Incomplete official IR training coverage')
        joblib.dump(make_clf().fit(features, labels), OUTPUT / 'thermal.joblib')
        status.update(state='training_convnext', hotspots=int(labels.sum()), cause_counts=cause_counts)
        save_json(OUTPUT / 'status.json', status)
        subprocess.run([sys.executable, '-u', str(ROOT / 'src/train_cls.py'), '--mod', 'IR',
                        '--all', '--binary', '--balance-causes', '--device', 'cuda',
                        '--epochs', '12', '--batch', '32', '--workers', '2',
                        '--normals-per-epoch', '2000', '--min-resolution', '0.5',
                        '--out', str(OUTPUT / 'training')], check=True)
        history = json.loads((OUTPUT / 'training/IR_history.json').read_text())
        if len(history) != 12 or any(row['unique_training_anomalies'] != status['hotspots'] for row in history):
            raise RuntimeError('Incomplete hotspot exposure')
        checkpoint = torch.load(OUTPUT / 'training/IR_all.pt', map_location='cpu')
        if set(checkpoint['train_groups']) != set(groups) or checkpoint['val_groups']:
            raise RuntimeError('Unexpected ConvNeXt split')
        with (OUTPUT / 'environment.txt').open('w') as stream:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=stream, check=True)
        status.update(state='complete', groups=sorted(set(groups)), epochs=len(history),
                      detector_confidence_floor=0.5, score_calibration='pending')
        save_json(OUTPUT / 'status.json', status)
    except BaseException:
        status.update(state='failed', error=traceback.format_exc())
        (OUTPUT / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
