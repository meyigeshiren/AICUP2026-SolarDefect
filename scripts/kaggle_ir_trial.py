"""Private Kaggle GPU IR segmentation experiment with group-held-out evaluation."""
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile


ROOT = Path('/kaggle/working/solar')
OUTPUT = Path('/kaggle/working/results')


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def stage_inputs(input_root, destination):
    """Accept both Kaggle's extracted dataset and the original local archive."""
    manifests = list(input_root.rglob('input_manifest.json'))
    if len(manifests) == 1:
        source = manifests[0].parent
        shutil.copytree(source, destination, dirs_exist_ok=True)
    else:
        bundles = list(input_root.rglob('solar_training.zip'))
        if len(bundles) != 1 or manifests:
            raise RuntimeError('Expected one uniquely identifiable training dataset')
        with zipfile.ZipFile(bundles[0]) as archive:
            archive.extractall(destination)
    manifest = json.loads((destination / 'input_manifest.json').read_text())
    for relative, expected in manifest.items():
        actual = hashlib.sha256((destination / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Input checksum mismatch: {relative}')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    status = {'state': 'starting', 'official_score': None, 'modality': 'IR'}
    save_json(OUTPUT / 'status.json', status)
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Kaggle CUDA accelerator required')
        status['gpu'] = torch.cuda.get_device_name(0)
        save_json(OUTPUT / 'status.json', status)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                        'ultralytics==8.4.198', 'shapely', 'scipy'], check=True)
        os.environ['YOLO_CONFIG_DIR'] = '/kaggle/working/yolo_config'
        os.environ['WANDB_MODE'] = 'disabled'
        ROOT.mkdir(parents=True, exist_ok=True)
        stage_inputs(Path('/kaggle/input'), ROOT)
        shutil.copy2(ROOT / 'input_manifest.json', OUTPUT / 'input_manifest.json')
        shutil.copytree(ROOT / 'src', OUTPUT / 'source', dirs_exist_ok=True)
        sys.path.insert(0, str(ROOT / 'src'))
        import prepare_data
        # Reuse the existing split and preprocessing, preparing only IR for this trial.
        prepare_data.NAMES = {'IR': ['solar_panel', 'hotspot']}
        split_dir = ROOT / 'work/ir_split'
        sys.argv = ['prepare_data.py', '--out', str(split_dir)]
        prepare_data.main()
        split = json.loads((split_dir / 'split_manifest.json').read_text())
        if set(split['train_groups']) & set(split['val_groups']):
            raise RuntimeError('Group leakage')
        if set(split['frames']['train']) & set(split['frames']['val']):
            raise RuntimeError('Frame leakage')
        shutil.copy2(split_dir / 'split_manifest.json', OUTPUT / 'split_manifest.json')
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'],
                       stdout=(OUTPUT / 'environment.txt').open('w'), check=True)
        from ultralytics import YOLO
        model = YOLO('yolo11m-seg.pt')
        status.update(state='training', epochs=50, epoch=0, history=[])
        status['pretrained_sha256'] = hashlib.sha256(Path('yolo11m-seg.pt').read_bytes()).hexdigest()
        save_json(OUTPUT / 'status.json', status)

        def epoch_done(trainer):
            status['epoch'] = trainer.epoch + 1
            status['history'].append({'epoch': trainer.epoch + 1,
                                      'metrics': {k: float(v) for k, v in trainer.metrics.items()}})
            save_json(OUTPUT / 'status.json', status)

        model.add_callback('on_fit_epoch_end', epoch_done)
        model.train(data=str(split_dir / 'IR.yaml'), epochs=50, imgsz=640,
                    batch=8, device=0, workers=2, seed=42, optimizer='AdamW',
                    lr0=0.001, scale=0.4, mosaic=0.5, copy_paste=0.0,
                    degrees=10, flipud=0.5, fliplr=0.5,
                    hsv_h=0.0, hsv_s=0.0, hsv_v=0.15,
                    close_mosaic=10, patience=15, save_period=10, plots=False,
                    project=str(OUTPUT / 'training'), name='IR', exist_ok=False)
        status.update(state='validating')
        save_json(OUTPUT / 'status.json', status)
        from infer import run
        from evaluate import evaluate
        from diagnose import diagnose
        gt = json.loads((split_dir / 'val_gt.json').read_text())
        paths = [prepare_data.TRAIN / 'IR/image' / Path(key).name for key in sorted(gt)]
        best = YOLO(str(OUTPUT / 'training/IR/weights/best.pt'))
        raw = run(best, paths, 'IR', conf=0.05, anomaly_thr=0.05, imgsz=640)
        raw = {key: raw[Path(key).stem] for key in gt}
        save_json(OUTPUT / 'validation_raw.json', raw)
        save_json(OUTPUT / 'validation_gt.json', gt)
        groups = {r['frame_id']: r['group'] for r in csv.DictReader(open(prepare_data.GROUPS))}
        from rootcause import categorize
        distribution = {}
        for group in sorted(set(groups.values())):
            counts = Counter()
            causes = Counter()
            for label_path in sorted((prepare_data.TRAIN / 'IR/label').glob('*.json')):
                if groups[label_path.stem] != group:
                    continue
                objects = json.loads(label_path.read_text(encoding='utf-8'))['shapes']
                counts.update(obj['label'] for obj in objects)
                causes.update(categorize(obj['label'], obj.get('reason'))
                              for obj in objects if obj['label'] == 'hotspot')
            distribution[group] = {'split': 'val' if group in split['val_groups'] else 'train',
                                   'objects': dict(counts), 'inferred_causes': dict(causes)}
        save_json(OUTPUT / 'group_distribution.json', distribution)
        reports = []
        for threshold in [0.05, 0.1, 0.2, 0.25, 0.4, 0.6, 0.8]:
            pred = {key: [{**obj, 'label': 'solar_panel'
                          if obj['label'] == 'hotspot' and obj['score'] < threshold
                          else obj['label']} for obj in objects]
                    for key, objects in raw.items()}
            metrics = evaluate(gt, pred, text=False)
            metrics.pop('score')
            metrics.pop('F1_TEXT')
            by_group = {}
            for group in split['val_groups']:
                subset = {key: objects for key, objects in gt.items() if groups[Path(key).stem] == group}
                result = evaluate(subset, {key: pred[key] for key in subset}, text=False)
                by_group[group] = {
                    'metrics': {k: v for k, v in result.items() if k.startswith('TIoU_')},
                    'ground_truth_objects': dict(Counter(obj['label'] for objects in subset.values() for obj in objects)),
                    'predicted_objects': dict(Counter(obj['label'] for key in subset for obj in pred[key])),
                }
            reports.append({'threshold': threshold, 'metrics': metrics, 'by_group': by_group})
        save_json(OUTPUT / 'threshold_metrics.json', reports)
        save_json(OUTPUT / 'diagnostics_raw.json', diagnose(gt, raw))
        status.update(state='complete', validation_scope='IR only; development holdout',
                      results=reports, official_score=None)
        save_json(OUTPUT / 'status.json', status)
    except BaseException:
        status.update(state='failed', error=traceback.format_exc())
        save_json(OUTPUT / 'status.json', status)
        raise


if __name__ == '__main__':
    main()
