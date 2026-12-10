"""Train an EO crack detector on group folds and compare input resolution."""
import json
import os
from pathlib import Path
import subprocess
import sys

INPUT = Path('/kaggle/input')
ROOT = Path('/kaggle/working/solar')
OUTPUT = Path('/kaggle/working/eo_geometry')


def main():
    OUTPUT.mkdir(parents=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Kaggle GPU required')
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ['YOLO_CONFIG_DIR'] = '/kaggle/working/yolo_config'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'ultralytics==8.4.198', 'shapely'], check=True)
    import yaml
    from ultralytics import YOLO

    source = next(p.parent for p in INPUT.rglob('input_manifest.json')
                  if (p.parent / 'scripts/kaggle_ir_trial.py').is_file())
    sys.path.insert(0, str(source / 'scripts'))
    from kaggle_ir_trial import stage_inputs, save_json
    stage_inputs(source, ROOT)
    sys.path.insert(0, str(ROOT / 'src'))
    import prepare_data
    from diagnose import diagnose
    from infer import run

    prepare_data.NAMES = {'EO': ['solar_panel', 'crack']}
    results = {}
    for primary_group in ('G01', 'G07'):
        fold = OUTPUT / primary_group
        fold.mkdir()
        prepared = ROOT / 'work' / primary_group
        sys.argv = ['prepare_data.py', '--out', str(prepared), '--val-groups', f'{primary_group},G09,G12']
        prepare_data.main()
        split = json.loads((prepared / 'split_manifest.json').read_text())
        if set(split['train_groups']) & set(split['val_groups']) or set(split['frames']['train']) & set(split['frames']['val']):
            raise RuntimeError('Group or frame leakage')
        if not all(split['original_object_counts']['EO'][part]['crack'] for part in ('train', 'val')):
            raise RuntimeError('Missing crack instances in a fold')
        save_json(fold / 'split_manifest.json', split)
        files = []
        for image in sorted((prepared / 'EO/train/images').glob('*.jpg')):
            label = prepared / 'EO/train/labels' / f'{image.stem}.txt'
            has_crack = any(row.startswith('1 ') for row in label.read_text().splitlines())
            files.extend([str(image)] * (2 if has_crack else 1))
        listing = fold / 'training_images.txt'
        listing.write_text('\n'.join(files) + '\n')
        config = yaml.safe_load((prepared / 'EO.yaml').read_text())
        config['train'] = str(listing)
        config_path = fold / 'train.yaml'
        config_path.write_text(yaml.safe_dump(config))
        save_json(OUTPUT / 'status.json', {'state': 'training', 'fold': primary_group})
        model = YOLO('yolo11s-seg.pt')
        model.train(data=str(config_path), epochs=16, imgsz=1280, batch=4, device=0,
                    seed=42, workers=2, optimizer='AdamW', lr0=0.001, patience=16,
                    scale=0.4, mosaic=0.5, copy_paste=0.0, close_mosaic=5, plots=False,
                    project=str(fold), name='training')
        del model
        torch.cuda.empty_cache()
        detector = YOLO(str(fold / 'training/weights/best.pt'))
        gt = json.loads((prepared / 'val_gt.json').read_text())
        paths = [prepare_data.TRAIN / 'EO/image' / Path(key).name for key in gt]
        results[primary_group] = {}
        for size in (1280, 1920):
            raw = run(detector, paths, 'EO', conf=0.10, anomaly_thr=0.10, imgsz=size)
            pred = {key: raw[Path(key).stem] for key in gt}
            save_json(fold / f'predictions_{size}.json', pred)
            metrics = {}
            for threshold in (0.25, 0.50, 0.75):
                classified = {key: [dict(o, label='solar_panel') if
                              o['label'] == 'crack' and o['score'] < threshold else o for o in rows]
                              for key, rows in pred.items()}
                metrics[str(threshold)] = diagnose(gt, classified)
            results[primary_group][str(size)] = metrics
            save_json(OUTPUT / 'results.json', results)
        del detector
        torch.cuda.empty_cache()
    save_json(OUTPUT / 'status.json', {'state': 'complete', 'official_score': None,
                                      'gpu': torch.cuda.get_device_name(0)})


if __name__ == '__main__':
    main()
