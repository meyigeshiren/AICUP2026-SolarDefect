"""Development simulation of pseudo-label self-training for new sites.

Target groups play the unlabeled test sites: their labels are hidden from training and used only for
evaluation. Round 0 trains a teacher on the other groups; each later round adds the target images
with the previous model's confident predictions (panels >= --panel-conf, anomalies >= --anomaly-conf)
as pseudo-labels and retrains from the pretrained weights. Every round reports the official-style
localization metrics on the target ground truth.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def yolo_lines(objects, width, height, names):
    from prepare_data import yolo_segment
    return '\n'.join(yolo_segment(names.index(obj['label']), obj['points'], width, height) for obj in objects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mod', choices=['EO', 'IR'], default='EO')
    parser.add_argument('--target-groups', default='G01,G07')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--model', default='yolo11m-seg.pt')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--panel-conf', type=float, default=0.5)
    parser.add_argument('--anomaly-conf', type=float, default=0.25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('WANDB_MODE', 'disabled')
    import cv2
    import prepare_data
    from diagnose import diagnose
    from infer import run
    from ultralytics import YOLO
    anomaly = 'hotspot' if args.mod == 'IR' else 'crack'
    names = ['solar_panel', anomaly]
    prepare_data.NAMES = {args.mod: names}
    sys.argv = ['prepare_data.py', '--out', str(args.out / 'data'), '--val-groups', args.target_groups]
    prepare_data.main()
    data = args.out / 'data' / args.mod
    gt = {k: v for k, v in json.loads((args.out / 'data/val_gt.json').read_text(encoding='utf-8')).items()
          if f'/{args.mod}/' in k}
    target_paths = {k: data / 'val/images' / Path(k).name for k in gt}
    report = []
    weights = None
    for round_index in range(args.rounds + 1):
        if round_index:
            # Pseudo-label the target images with the previous model; the true labels stay unused.
            pseudo_dir = data / 'train'
            raw = run(YOLO(str(weights)), list(target_paths.values()), args.mod, conf=0.05, anomaly_thr=0.05,
                      imgsz=args.imgsz)
            added = {'images': 0, 'panels': 0, anomaly: 0}
            for key, path in target_paths.items():
                objects = [o for o in raw[path.stem] if
                           (o['label'] == 'solar_panel' and o['score'] >= args.panel_conf) or
                           (o['label'] == anomaly and o['score'] >= args.anomaly_conf)]
                image = cv2.imread(str(path))
                name = f'pseudo_r{round_index}_{path.stem}'
                shutil.copyfile(path, pseudo_dir / 'images' / f'{name}.jpg')
                (pseudo_dir / 'labels' / f'{name}.txt').write_text(
                    yolo_lines(objects, image.shape[1], image.shape[0], names))
                # Only the newest round's pseudo-labels are kept.
                for old in (pseudo_dir / 'images').glob(f'pseudo_r{round_index - 1}_*'):
                    old.unlink()
                for old in (pseudo_dir / 'labels').glob(f'pseudo_r{round_index - 1}_*'):
                    old.unlink()
                added['images'] += 1
                added['panels'] += sum(o['label'] == 'solar_panel' for o in objects)
                added[anomaly] += sum(o['label'] == anomaly for o in objects)
            for cache in data.glob('**/*.cache'):
                cache.unlink()
        else:
            added = None
        model = YOLO(args.model)
        model.train(data=str(args.out / f'data/{args.mod}.yaml'), epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, device=0, workers=8, seed=42, optimizer='AdamW', lr0=0.001, scale=0.5,
                    mosaic=0.5, degrees=10, flipud=0.5, fliplr=0.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.15,
                    close_mosaic=10, patience=0, val=False, plots=False,
                    project=str(args.out / 'training'), name=f'round{round_index}', exist_ok=False)
        weights = args.out / f'training/round{round_index}/weights/last.pt'
        raw = run(YOLO(str(weights)), list(target_paths.values()), args.mod, conf=0.05, anomaly_thr=0.05,
                  imgsz=args.imgsz)
        pred = {k: raw[p.stem] for k, p in target_paths.items()}
        entry = {'round': round_index, 'pseudo_labels_added': added, 'by_threshold': {}}
        for threshold in (0.1, 0.25, 0.5):
            classified = {k: [dict(o, label='solar_panel') if o['label'] == anomaly and o['score'] < threshold else o
                              for o in rows] for k, rows in pred.items()}
            d = diagnose(gt, classified)
            entry['by_threshold'][str(threshold)] = {'metrics': d['metrics'], 'causes': d['inferred_cause_coverage']}
        report.append(entry)
        (args.out / 'results.json').write_text(json.dumps(report, indent=2))
        print(round_index, added, {t: {k: round(v, 4) for k, v in e['metrics'].items() if isinstance(v, float)}
                                   for t, e in entry['by_threshold'].items()}, flush=True)


if __name__ == '__main__':
    main()
