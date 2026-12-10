"""Validate second-stage EO crack recognition on the two existing geometry folds."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

INPUT = Path('/kaggle/input')
ROOT = Path('/kaggle/working/solar')
OUTPUT = Path('/kaggle/working/eo_classifier')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def relabel(objects, scores, threshold, rescue):
    return [dict(obj, label='crack' if score >= threshold or
                 (rescue and obj['label'] == 'crack' and obj['score'] >= 0.25) else 'solar_panel')
            for obj, score in zip(objects, scores, strict=True)]


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Kaggle GPU required')
    OUTPUT.mkdir(parents=True)
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['YOLO_CONFIG_DIR'] = '/kaggle/working/yolo_config'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm==1.0.30',
                    'ultralytics==8.4.198', 'shapely', 'scikit-learn==1.6.1'], check=True)
    import cv2

    manifests = [p for p in INPUT.rglob('input_manifest.json')
                 if (p.parent / 'scripts/kaggle_ir_trial.py').is_file()]
    eo_manifests = sorted(p for p in manifests if (p.parent / 'data/9_16_train_set/train/EO/label').is_dir())
    if not eo_manifests or any(read(p) != read(eo_manifests[0]) for p in eo_manifests[1:]):
        raise RuntimeError('Missing or inconsistent EO training manifests')
    eo_source = eo_manifests[0].parent
    classifier_manifest, = [p for p in manifests if (p.parent / 'src/train_cls.py').is_file()]
    sys.path.insert(0, str(eo_source / 'scripts'))
    from kaggle_ir_trial import stage_inputs, save_json

    stage_inputs(eo_source, ROOT)
    hashes = read(classifier_manifest)
    for filename in ('train_cls.py', 'crops.py', 'resolution.py'):
        relative = f'src/{filename}'
        source = classifier_manifest.parent / relative
        if hashlib.sha256(source.read_bytes()).hexdigest() != hashes[relative]:
            raise RuntimeError(f'Classifier source checksum mismatch: {relative}')
        shutil.copyfile(source, ROOT / relative)
    shutil.copytree(ROOT / 'src', OUTPUT / 'source')
    sys.path.insert(0, str(ROOT / 'src'))
    from diagnose import diagnose
    from infer import ModuleClassifier
    from prepare_data import TRAIN

    geometry, = [p.parent for p in INPUT.rglob('results.json') if p.parent.name == 'eo_geometry']
    results = {}
    for group in ('G01', 'G07'):
        split = read(geometry / group / 'split_manifest.json')
        if split['all_training'] or set(split['train_groups']) & set(split['val_groups']):
            raise RuntimeError('Invalid detector fold')
        target = OUTPUT / group
        target.mkdir()
        save_json(target / 'split_manifest.json', split)
        save_json(OUTPUT / 'status.json', {'state': 'training', 'fold': group})
        subprocess.run([sys.executable, '-u', str(ROOT / 'src/train_cls.py'), '--mod', 'EO',
                        '--binary', '--balance-causes', '--device', 'cuda', '--epochs', '12',
                        '--batch', '32', '--workers', '2', '--normals-per-epoch', '2000',
                        '--min-resolution', '0.75', '--val-scales', '1,0.75',
                        '--val-groups', ','.join(split['val_groups']), '--out', str(target / 'training')],
                       check=True)
        weights = target / 'training/EO.pt'
        checkpoint = torch.load(weights, map_location='cpu')
        if set(checkpoint['train_groups']) != set(split['train_groups']):
            raise RuntimeError('Detector and classifier training groups differ')
        classifier = ModuleClassifier(weights, 'EO')
        results[group] = {}
        save_json(OUTPUT / 'status.json', {'state': 'validating', 'fold': group})
        for size in (1280, 1920):
            base = read(geometry / group / f'predictions_{size}.json')
            if {Path(key).stem for key in base} != set(split['frames']['val']):
                raise RuntimeError('Detector predictions do not cover the held-out fold')
            gt, scores = {}, {}
            for key, objects in base.items():
                frame = Path(key).stem
                gt[key] = read(TRAIN / 'EO/label' / f'{frame}.json')['shapes']
                image = cv2.imread(str(TRAIN / 'EO/image' / Path(key).name))
                if image is None:
                    raise RuntimeError(f'Missing validation image {key}')
                points = [obj['points'] for obj in objects]
                scores[key] = [float(p[1]) for i in range(0, len(points), 16)
                               for p in classifier(image, points[i:i + 16])]
            save_json(target / f'probabilities_{size}.json', scores)
            cases = {'detector': {key: relabel(objects, [-1] * len(objects), 1, True)
                                  for key, objects in base.items()}}
            for mode in ('replace', 'rescue'):
                for threshold in (0.5, 0.8, 0.95, 0.975):
                    cases[f'{mode}_{threshold}'] = {
                        key: relabel(objects, scores[key], threshold, mode == 'rescue')
                        for key, objects in base.items()}
            reports = {}
            for name, pred in cases.items():
                d = diagnose(gt, pred)
                found = d['confusion_gt_to_prediction']['crack'].get('crack', 0)
                total = sum(o['label'] == 'crack' for objects in pred.values() for o in objects)
                d.update(cracks_found=found, crack_predictions=total, total_false_alarms=total-found)
                reports[name] = d
            results[group][str(size)] = reports
            save_json(OUTPUT / 'results.json', results)
            print(f'Completed EO {group} at {size}', flush=True)
        del classifier
        torch.cuda.empty_cache()
    save_json(OUTPUT / 'status.json', {'state': 'complete', 'gpu': torch.cuda.get_device_name(0),
                                      'official_score': None, 'scope': 'EO development holdout'})


if __name__ == '__main__':
    main()
