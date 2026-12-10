"""Compare IR detector resolutions with frozen development classifiers."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/kaggle/working/solar')
INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/ir_geometry')


def locate(pattern):
    files = list(INPUT.rglob(pattern))
    if len(files) != 1:
        raise RuntimeError(f'Expected one {pattern}, found {len(files)}')
    return files[0]


def main():
    OUTPUT.mkdir(parents=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Kaggle GPU required')
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['YOLO_CONFIG_DIR'] = '/kaggle/working/yolo_config'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'timm==1.0.30', 'ultralytics==8.4.198', 'scikit-learn==1.6.1',
                    'shapely'], check=True)
    import cv2
    import joblib
    import numpy as np
    from ultralytics import YOLO

    source = next(p.parent for p in INPUT.rglob('input_manifest.json')
                  if (p.parent / 'scripts/kaggle_ir_trial.py').is_file())
    sys.path.insert(0, str(source / 'scripts'))
    from kaggle_ir_trial import stage_inputs, save_json
    stage_inputs(source, ROOT)
    sys.path.insert(0, str(ROOT / 'src'))
    from diagnose import diagnose
    from evaluate import evaluate, match, to_poly
    from infer import ModuleClassifier, run
    from thermal import ir_to_gray, module_features

    gt_path = locate('validation_gt.json')
    gt = json.loads(gt_path.read_text(encoding='utf-8'))
    split = json.loads((gt_path.parent / 'split_manifest.json').read_text())
    if split['all_training'] or set(split['train_groups']) & set(split['val_groups']):
        raise RuntimeError('Invalid validation split')
    classifier_path = locate('control/training/IR.pt')
    checkpoint = torch.load(classifier_path, map_location='cpu')
    if set(checkpoint['train_groups']) != set(split['train_groups']):
        raise RuntimeError('IR detector and classifier have different training groups')
    classifier = ModuleClassifier(classifier_path, 'IR')
    thermal = joblib.load(locate('thermal.joblib'))
    detector = YOLO(str(locate('IR/weights/best.pt')))
    paths = {key: ROOT / 'data/9_16_train_set/train/IR/image' / Path(key).name for key in gt}
    center = np.array([-1.7653206476227712, 7.058525906873167])
    scale = np.array([1.3844524173010624, 8.169926009647345])
    threshold = -0.5594435129672506
    results = {}
    for size in (640, 512, 960):
        raw = run(detector, paths.values(), 'IR', conf=0.05, anomaly_thr=0.05, imgsz=size)
        pred, oracle = {}, {}
        for key, path in paths.items():
            objects = raw[path.stem]
            polygons = [o['points'] for o in objects]
            geometry = [to_poly(p) for p in polygons]
            pairs = match([to_poly(o['points']) for o in gt[key]], geometry)
            matched = {j: gt[key][i]['label'] for i, j in pairs}
            oracle[key] = [dict(o, label=matched.get(j, 'solar_panel')) for j, o in enumerate(objects)]
            if polygons:
                image = cv2.imread(str(path))
                neural = np.concatenate([classifier(image, polygons[j:j + 16])[:, 1]
                                         for j in range(0, len(polygons), 16)])
                heat = thermal.predict_proba(module_features(ir_to_gray(image), polygons))[:, 1]
                p = np.clip(np.column_stack((neural, heat)), 1e-7, 1 - 1e-7)
                scores = ((np.log(p / (1 - p)) - center) / scale).mean(axis=1)
            else:
                scores = []
            pred[key] = [dict(o, label='hotspot' if o['score'] >= 0.5 and score >= threshold
                              else 'solar_panel') for o, score in zip(objects, scores, strict=True)]
        diagnostic = diagnose(gt, pred)
        diagnostic['oracle_hotspot_tiou'] = evaluate(gt, oracle, text=False)['TIoU_hotspot']
        diagnostic['hotspot_predictions'] = sum(o['label'] == 'hotspot' for rows in pred.values() for o in rows)
        results[str(size)] = diagnostic
        save_json(OUTPUT / f'predictions_{size}.json', pred)
        save_json(OUTPUT / 'results.json', results)
        print(f'Finished IR size {size}', flush=True)
    save_json(OUTPUT / 'status.json', {'state': 'complete', 'gpu': torch.cuda.get_device_name(0),
              'official_score': None, 'split': split, 'detector_confidence_floor': 0.5,
              'fusion_threshold': threshold, 'calibration_scope': 'pooled development'})


if __name__ == '__main__':
    main()
