"""Compare actual held-out detector polygons to SAM2.1 box-prompted quadrilaterals."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import iou, tiou_image, to_poly


def from_mask(mask, original):
    contours, _ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours,key=cv2.contourArea)
    if len(contour)<3 or cv2.contourArea(contour)<5:
        return None
    outline = cv2.convexHull(contour)
    approx = cv2.approxPolyDP(outline,.015*cv2.arcLength(outline,True),True)
    corners = approx.reshape(-1,2) if len(approx)==4 else cv2.boxPoints(cv2.minAreaRect(outline))
    h,w = mask.shape
    corners = np.clip(corners,[0,0],[w-1,h-1]).round(2).tolist()
    new, orig = to_poly(corners), to_poly(original)
    if new is None or orig is None or iou(new,orig)[0] < .65:
        return None
    return corners


def report_measure(truth, predictions):
    gs=ps=r=s=0
    for k, objects in truth.items():
        gt = [to_poly(o["points"]) for o in objects if o["label"]=="solar_panel"]
        pred = [to_poly(o["points"]) for o in predictions[k] if o["label"]=="solar_panel"]
        a,b=tiou_image(gt,pred)
        gs+=len(gt)
        ps+=len(pred)
        r+=a
        s+=b
    recall,precision=r/max(1,gs),s/max(1,ps)
    return {"gt":gs,"predicted":ps,"R":recall,"P":precision,
            "TIoU_solar_panel":2*recall*precision/max(1e-12,recall+precision)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("detector","weights","train","groups","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--mod",choices=["IR","EO"],default="IR")
    ap.add_argument("--site",required=True)
    ap.add_argument("--limit",type=int)
    ap.add_argument("--batch",type=int,default=12,help="Box prompts per decoder call")
    args=ap.parse_args()
    import ultralytics
    from ultralytics.models.sam import SAM2Predictor
    if args.out.exists():
        raise FileExistsError(args.out)
    digest=hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if digest != "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69":
        raise ValueError("Expected Meta SAM 2.1 Tiny checkpoint")
    with args.groups.open(encoding="utf-8-sig") as f:
        sites={r["frame_id"]:r["group"] for r in csv.DictReader(f)}
    raw=json.loads(args.detector.read_bytes())
    keys=sorted(k for k in raw if f"/{args.mod}/" in k and sites[Path(k).stem]==args.site)
    if not keys:
        raise ValueError("No detector outputs for requested site")
    if args.limit:
        keys=keys[:args.limit]
    orig, proposed, truth={},{},{}
    changed=0
    predictor=SAM2Predictor(overrides={"task":"segment","mode":"predict","model":str(args.weights),
                                      "device":0,"conf":0.,"imgsz":1024,"verbose":False,"save":False})
    for k in keys:
        image=args.train/args.mod/"image"/Path(k).name
        truth[k]=json.loads((args.train/args.mod/"label"/(image.stem+".json")).read_bytes())["shapes"]
        orig[k]=raw[k]
        proposed[k]=[dict(o) for o in orig[k]]
        indices=[i for i,o in enumerate(raw[k]) if o["label"]=="solar_panel" and to_poly(o["points"]) is not None]
        if not indices:
            continue
        predictor.reset_image()
        predictor.set_image(str(image))
        for j in range(0,len(indices),args.batch):
            chunk=indices[j:j+args.batch]
            boxes=[list(to_poly(raw[k][i]["points"]).bounds) for i in chunk]
            res=predictor(source=str(image),bboxes=boxes)[0]
            if res.masks is None:
                continue
            for mid,mask in zip(res.boxes.cls.int().tolist(),res.masks.data.cpu().numpy(),strict=True):
                i=chunk[mid]
                new=from_mask(mask,raw[k][i]["points"])
                if new is not None:
                    proposed[k][i]["points"]=new
                    changed+=1
    b,r=report_measure(truth,orig),report_measure(truth,proposed)
    result={"site":args.site,"mod":args.mod,"frames":len(keys),"baseline":b,"sam":r,"replacements":changed,
            "delta":r["TIoU_solar_panel"]-b["TIoU_solar_panel"],"ultralytics":ultralytics.__version__,
            "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.detector,args.groups)},
            "weights_sha256":digest}
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
