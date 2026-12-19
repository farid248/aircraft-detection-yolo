#!/usr/bin/env python3
"""Evaluate the trained aircraft detector.

1. Metrics on the held-out test split (mAP@50, mAP@50-95, precision, recall).
2. Inference visualisations on the 6 *unseen* `extras` images shipped with
   the dataset — an honest generalisation check on images the model never saw.

Usage:
  python scripts/evaluate.py --weights weights/best.pt --data data/aircraft.yaml
"""
import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=REPO / "weights" / "best.pt")
    ap.add_argument("--data", type=Path, default=REPO / "data" / "aircraft.yaml")
    ap.add_argument("--raw", type=Path, default=REPO / "dataset_raw",
                    help="folder with extras/ images (unseen at training time)")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(str(args.weights))

    # ---- 1. test split metrics ----
    metrics = model.val(data=str(args.data), split="test")
    summary = {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }
    print("TEST METRICS:", json.dumps(summary, indent=2))

    (args.out).mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2))

    # ---- 2. inference on unseen extras ----
    extras = sorted(args.raw.glob("extras/*.jpg"))
    if not extras:
        extras = sorted((REPO / "demo" / "examples").glob("*.jpg"))
    n_detections = 0
    for img_path in extras:
        results = model.predict(str(img_path), conf=args.conf, imgsz=1280,
                                save=False)
        annotated = results[0].plot()  # BGR ndarray with boxes
        out_path = args.out / "extras" / f"{img_path.stem}_pred.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        n_detections += len(results[0].boxes)
        print(f"{img_path.name}: {len(results[0].boxes)} aircraft detected")
    print(f"\nextras: {len(extras)} unseen images, {n_detections} total detections")
    print(f"visualisations saved to {args.out / 'extras'}")


if __name__ == "__main__":
    main()
