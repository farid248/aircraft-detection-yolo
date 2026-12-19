#!/usr/bin/env python3
"""Fine-tune YOLOv8n on the tiled Airbus aircraft detection dataset."""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/aircraft.yaml"))
    ap.add_argument("--model", type=str, default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=2,
        project="runs",
        name="aircraft",
        exist_ok=True,
        seed=42,
        plots=True,
    )
    metrics = model.val(split="test")
    print("\nTEST METRICS")
    print(f"mAP50    = {metrics.box.map50:.4f}")
    print(f"mAP50-95 = {metrics.box.map:.4f}")
    print(f"precision= {metrics.box.mp:.4f}")
    print(f"recall   = {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
