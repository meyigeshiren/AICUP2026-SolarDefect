"""Train an IR or EO YOLO segmentation detector on the lab GPU (development split or all training data).

Development mode holds out G01, G03, G09, G12 (the established split) and reports native detector
metrics on those frames, so it can be compared with the submitted 640-pixel detector. --all trains
on every training frame for test inference (no holdout metric is reported).
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--mod', choices=['IR', 'EO'], default='IR')
    parser.add_argument('--model', default='yolo11l-seg.pt')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--val-fraction', type=float,
                        help='within-group holdout: last fraction of each group frames (contiguous block) as validation')
    parser.add_argument('--freeze', type=int, default=0)
    parser.add_argument('--strong-aug', action='store_true')
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--mosaic', type=float, help='override YOLO mosaic probability')
    parser.add_argument('--transplant', type=int, help='add this many defect-transplant synthetic images')
    parser.add_argument('--heat-transplant', choices=['std', 'mean', 'excess', 'sham'],
                        help='IR only: replace 25%% of training slots by matched composites')
    parser.add_argument('--transplant-seed', type=int, default=0)
    parser.add_argument('--transplant-mean-only', action='store_true')
    parser.add_argument('--transplant-targets', type=Path, help='YOLO dir of target frames for --transplant')
    parser.add_argument('--yolo-seed', type=int, default=42)
    parser.add_argument('--transplant-blend', choices=['feather', 'poisson'], default='feather')
    parser.add_argument('--val-groups', help='group holdout (default: the established development split)')
    parser.add_argument('--zoom', nargs=2, type=float, metavar=('MIN', 'MAX'),
                        help='add survey-scale zoom-out mosaics with module short edges in [MIN, MAX] px')
    args = parser.parse_args()
    if args.heat_transplant:
        if args.mod != 'IR':
            parser.error('--heat-transplant requires --mod IR')
        if args.transplant or args.zoom:
            parser.error('--heat-transplant cannot be combined with --transplant or --zoom')
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('WANDB_MODE', 'disabled')
    import prepare_data
    prepare_data.NAMES = {args.mod: ['solar_panel', 'hotspot' if args.mod == 'IR' else 'crack']}
    if args.val_fraction:
        import csv
        from collections import defaultdict
        by_group = defaultdict(list)
        for row in csv.DictReader(open(prepare_data.GROUPS)):
            by_group[row['group']].append(row['frame_id'])
        # Contiguous blocks limit near-duplicate neighbouring drone frames across the split.
        prepare_data.VAL_FRAMES = {f for frames in by_group.values()
                                   for f in sorted(frames)[len(frames) - max(1, round(args.val_fraction * len(frames))):]}
    sys.argv = (['prepare_data.py', '--out', str(args.out / 'data')] + (['--all'] if args.all else [])
                + (['--val-groups', args.val_groups] if args.val_groups else []))
    prepare_data.main()
    if args.transplant:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / 'scripts/crack_transplant.py'), '--train-dir',
                        str(args.out / 'data' / args.mod / 'train'), '--images', str(args.transplant),
                        '--seed', str(args.transplant_seed)] + (['--mean-only'] if args.transplant_mean_only else [])
                       + (['--target-dir', str(args.transplant_targets)] if args.transplant_targets else [])
                       + ['--blend', args.transplant_blend],
                       check=True)
    if args.heat_transplant:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / 'scripts/ir_heat_transplant.py'), '--train-dir',
                        str(args.out / 'data/IR/train'), '--blend', args.heat_transplant,
                        '--seed', str(args.transplant_seed)], check=True)
    if args.zoom:
        import subprocess
        subprocess.run([sys.executable, str(ROOT / 'scripts/zoom_out_augment.py'), '--train-dir',
                        str(args.out / 'data' / args.mod / 'train'), '--min-target', str(args.zoom[0]),
                        '--max-target', str(args.zoom[1])], check=True)
    from ultralytics import YOLO
    model = YOLO(args.model)
    augment = dict(scale=0.8, mosaic=1.0, degrees=20, translate=0.2, hsv_v=0.4, mixup=0.1) if args.strong_aug else         dict(scale=0.5, mosaic=0.5, degrees=10, hsv_v=0.15)
    if args.mosaic is not None:  # zoom-out mosaics are already multi-frame; YOLO mosaic on top multiplies masks
        augment['mosaic'] = args.mosaic
    model.train(data=str(args.out / f'data/{args.mod}.yaml'), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=0, workers=args.workers, seed=args.yolo_seed, optimizer='AdamW', lr0=0.001, copy_paste=0.0,
                flipud=0.5, fliplr=0.5, hsv_h=0.0, hsv_s=0.0, close_mosaic=10, freeze=args.freeze or None,
                patience=0 if args.all else args.patience, plots=False, **augment,
                project=str(args.out / 'training'), name=args.mod, exist_ok=False)
    if args.all:
        return
    from diagnose import diagnose
    from infer import run
    gt = json.loads((args.out / 'data/val_gt.json').read_text(encoding='utf-8'))
    gt = {key: value for key, value in gt.items() if f'/{args.mod}/' in key}
    detector = YOLO(str(args.out / f'training/{args.mod}/weights/last.pt'))  # no holdout-based checkpoint selection
    paths = [prepare_data.TRAIN / args.mod / 'image' / Path(key).name for key in gt]
    raw = run(detector, paths, args.mod, conf=0.05, anomaly_thr=0.05, imgsz=args.imgsz)
    pred = {key: raw[Path(key).stem] for key in gt}
    (args.out / 'validation_raw.json').write_text(json.dumps(pred))
    results = {}
    for threshold in (0.1, 0.25, 0.4, 0.6):
        classified = {key: [dict(o, label='solar_panel') if o['label'] != 'solar_panel' and o['score'] < threshold else o
                            for o in rows] for key, rows in pred.items()}
        d = diagnose(gt, classified)
        results[str(threshold)] = {'metrics': d['metrics'], 'causes': d['inferred_cause_coverage'],
                                   'confusion': d.get('confusion_gt_to_prediction')}
        print(threshold, {k: round(v, 4) for k, v in d['metrics'].items() if isinstance(v, float)}, flush=True)
    (args.out / 'results.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
