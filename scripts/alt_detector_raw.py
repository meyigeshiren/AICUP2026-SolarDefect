"""Write test EO detections of an alternative detector in the raw format {key: [{label, points, score}]}.

  --rtdetr WEIGHTS   Ultralytics RT-DETR (boxes; class 0 solar_panel, 1 crack as in our EO.yaml)
  --prb DETECTIONS   detections.json of the official pipeline (dets step) run with fine-tuned PRB-FPN
                     weights; only EO keys are kept, 'conf' becomes 'score'
Boxes become two-point rectangles.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rtdetr', type=Path)
    parser.add_argument('--prb', type=Path)
    parser.add_argument('--test-root', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=896)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if bool(args.rtdetr) == bool(args.prb):
        parser.error('give exactly one of --rtdetr or --prb')
    out = {}
    if args.rtdetr:
        from ultralytics import RTDETR
        model = RTDETR(str(args.rtdetr))
        names = model.names
        for path in sorted((args.test_root / 'test/EO/image').glob('*.jpg')):
            r = model.predict(str(path), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            objs = []
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                objs.append({'label': names[int(c)], 'points': [[x1, y1], [x2, y2]], 'score': float(s)})
            out[f'test/EO/image/{path.name}'] = objs
    else:
        dets = json.loads(args.prb.read_text(encoding='utf-8'))
        for key, value in dets.items():
            if '/EO/' in key:
                out[key] = [{'label': o['label'], 'points': o['points'], 'score': float(o.get('conf', 0))}
                            for o in value['objects']]
    args.out.write_text(json.dumps(out))
    print('frames', len(out), 'cracks', sum(o['label'] == 'crack' for v in out.values() for o in v))


if __name__ == '__main__':
    main()
