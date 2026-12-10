"""Train one YOLO-seg model per modality.

    python src/train.py --mod EO --epochs 80
    python src/train.py --mod IR --epochs 80
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMGSZ = {"EO": 1280, "IR": 640}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", choices=["EO", "IR"], required=True)
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data", default=str(ROOT / "work" / "yolo"))
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="explicitly resume this run's last checkpoint")
    ap.add_argument("--project", default=str(ROOT / "work" / "runs"),
                    help="point at Google Drive so a Colab disconnect can resume")
    a = ap.parse_args()
    last = Path(a.project) / a.mod / "weights" / "last.pt"
    if last.exists():
        if not a.resume:
            raise ValueError("Run already has a checkpoint; use a new --project or explicit --resume.")
        print("resuming from", last)
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:  # raised when that run already finished
            print(e)
        return
    import torch
    if a.device.lower() != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU is unavailable; refusing automatic CPU fallback")
    YOLO(a.model).train(
        data=str(Path(a.data) / f"{a.mod}.yaml"),
        imgsz=IMGSZ[a.mod],
        epochs=a.epochs,
        batch=a.batch,
        device=a.device, seed=a.seed,
        project=a.project,
        name=a.mod,
        exist_ok=True,
        # modules are rigid quads on a black background: geometric aug ok, keep colors mostly
        degrees=10, flipud=0.5, fliplr=0.5, mosaic=1.0, hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,
        close_mosaic=10, patience=a.patience, workers=2,
    )


if __name__ == "__main__":
    main()
