"""Train scale-augmented module segmentation using group-held-out training data only."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--model', default='yolo11m-seg.pt')
    ap.add_argument('--anomaly-repeat', type=int, default=2)
    a = ap.parse_args()
    assert a.epochs >= 6 and a.batch > 0 and a.anomaly_repeat >= 1
    root = a.root.resolve()
    project = root / 'project'
    run = root / 'runs' / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_scale_detector')
    run.mkdir(parents=True, exist_ok=False)
    (root / 'latest_detector_run.txt').write_text(str(run))
    os.environ['YOLO_CONFIG_DIR'] = str(root / 'ultralytics-config')
    import torch
    import yaml
    from ultralytics import YOLO
    assert torch.cuda.is_available(), 'CUDA required; refusing CPU fallback'
    data = project / 'work/detector_fold_g01'
    split = json.loads((data / 'split_manifest.json').read_text())
    assert not split['all_training']
    assert not set(split['train_groups']) & set(split['val_groups'])
    assert not set(split['frames']['train']) & set(split['frames']['val'])
    shutil.copy2(data / 'split_manifest.json', run / 'split_manifest.json')
    snapshots = run / 'source'
    snapshots.mkdir()
    for name in ['lab_detection_trial.py', 'infer.py', 'evaluate.py']:
        shutil.copy2(project / 'src' / name, snapshots / name)
    status = {'pid': os.getpid(), 'state': 'starting', 'run': str(run),
              'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'epochs': a.epochs, 'batch': a.batch, 'pretraining': a.model,
              'official_score': None, 'test_inference': False,
              'history': {}, 'label_counts': {},
              'scope_note': 'First fold holds out G01/G03/G09/G12; does not cover all crack styles.'}

    def save():
        temp = run / 'status.tmp'
        temp.write_text(json.dumps(status, indent=2))
        temp.replace(run / 'status.json')

    try:
        save()
        for mod, size in [('EO', 1280), ('IR', 640)]:
            base = yaml.safe_load((data / f'{mod}.yaml').read_text())
            label_dir = data / mod / 'train/labels'
            paths = []
            counts = Counter()
            positive_images = 0
            for image in sorted((data / mod / 'train/images').glob('*.jpg')):
                lines = (label_dir / (image.stem + '.txt')).read_text().splitlines()
                classes = [int(row.split()[0]) for row in lines if row.strip()]
                positive = 1 in classes
                positive_images += int(positive)
                repeats = a.anomaly_repeat if positive else 1
                paths.extend([str(image)] * repeats)
                counts.update({str(cls): classes.count(cls) * repeats for cls in set(classes)})
            assert paths and positive_images
            listing = run / f'{mod}_train_images.txt'
            listing.write_text('\n'.join(paths) + '\n')
            base.update(train=str(listing), val=str(data / mod / 'val/images'))
            config = run / f'{mod}.yaml'
            config.write_text(yaml.safe_dump(base, allow_unicode=True))
            status['label_counts'][mod] = {'effective_training_objects': dict(counts),
                'original_positive_images': positive_images, 'training_image_entries': len(paths)}
            status.update(state='training', modality=mod, epoch=0)
            status['history'][mod] = []
            save()
            model = YOLO(a.model)
            if Path(a.model).is_file():
                status.setdefault('pretrained_sha256', {})[mod] = hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
            def epoch_done(trainer):
                if trainer.epoch >= a.epochs:
                    status.setdefault('best_checkpoint_metrics', {})[mod] = {
                        k: float(v) for k, v in trainer.metrics.items()}
                    save()
                    return
                record = {'epoch': trainer.epoch + 1,
                          'metrics': {k: float(v) for k, v in trainer.metrics.items()}}
                status['history'][mod].append(record)
                status['epoch'] = trainer.epoch + 1
                save()
            model.add_callback('on_fit_epoch_end', epoch_done)
            model.train(data=str(config), imgsz=size, epochs=a.epochs, batch=a.batch,
                        project=str(run / 'training'), name=mod, exist_ok=False,
                        device=0, workers=4, seed=42, optimizer='AdamW', lr0=0.001,
                        degrees=10, flipud=0.5, fliplr=0.5, scale=0.9,
                        mosaic=1.0, copy_paste=0.3, copy_paste_mode='mixup',
                        hsv_h=0.0, hsv_s=0.2 if mod == 'EO' else 0.0,
                        hsv_v=0.2 if mod == 'EO' else 0.15,
                        close_mosaic=5, patience=a.epochs, save_period=5, plots=False)
            assert (run / 'training' / mod / 'weights/best.pt').is_file()
            del model
            torch.cuda.empty_cache()
        status.update(state='validating', modality='both')
        save()
        from infer import run as predict
        from evaluate import evaluate
        gt = json.loads((data / 'val_gt.json').read_text())
        preds = {}
        for mod, size in [('EO', 1280), ('IR', 640)]:
            keys = sorted(k for k in gt if Path(k).parts[1] == mod)
            paths = [project / 'data/9_16_train_set/train' / mod / 'image' / Path(k).name for k in keys]
            outputs = predict(YOLO(str(run / 'training' / mod / 'weights/best.pt')),
                              paths, mod, conf=0.25, anomaly_thr=0.25, imgsz=size)
            preds.update({key: outputs[Path(key).stem] for key in keys})
        assert set(preds) == set(gt)
        result = evaluate(gt, preds, text=False)
        result.pop('score', None)
        result.update(F1_TEXT=None, official_score=None, validation_only=True,
                      note='Group-held-out first fold; text unscored. Not a public leaderboard score.')
        (run / 'validation_predictions.json').write_text(json.dumps(preds))
        (run / 'validation_metrics.json').write_text(json.dumps(result, indent=2))
        status.update(state='complete', result=result)
        save()
        print('DETECTOR_TRIAL_COMPLETE', json.dumps(result), flush=True)
    except BaseException as error:
        status.update(state='failed', error=f'{type(error).__name__}: {error}')
        save()
        raise


if __name__ == '__main__':
    main()
