#!/usr/bin/env python3
"""
Prepare the Airbus Aircraft Detection sample dataset for YOLOv8 training.

Pipeline:
  1. Read 2560x2560 Pleiades satellite tiles + polygon annotations (CSV).
  2. Slide a 640x640 window (stride 512) over each image.
  3. Keep tiles that contain aircraft (clipped boxes), plus a controlled
     fraction of empty background tiles (hard negatives reduce FP rate).
  4. Convert polygons -> YOLO format (cx, cy, w, h normalised).
  5. Split train/val/test BY SOURCE IMAGE to avoid near-duplicate leakage
     (tiles cropped from the same scene must live in the same split).

Usage:
  python prepare_aircraft_dataset.py --src work/aircraft/airbus_raw --dst work/datasets/aircraft
"""
import argparse
import ast
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

TILE = 640
STRIDE = 512
MIN_VISIBLE_RATIO = 0.40   # keep a box only if >=40% of its area stays inside the tile
MIN_BOX_PX = 8             # ignore degenerate slivers
EMPTY_TILE_KEEP_PROB = 0.16  # fraction of background tiles kept as negatives
MIN_BOX_DIM = 8


def parse_polygon(geom: str):
    """'[(x1,y1), ...]' string -> (x_min, y_min, x_max, y_max)."""
    pts = ast.literal_eval(geom)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def poly_to_yolo(box, tile_w, tile_h):
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / tile_w
    cy = ((y1 + y2) / 2.0) / tile_h
    w = (x2 - x1) / tile_w
    h = (y2 - y1) / tile_h
    return cx, cy, w, h


def clip_box(box, tx, ty, tsize):
    """Clip a box to a tile; return (clipped_box, visible_ratio) or None."""
    x1, y1, x2, y2 = box
    ix1, iy1 = max(x1, tx), max(y1, ty)
    ix2, iy2 = min(x2, tx + tsize), min(y2, ty + tsize)
    if ix2 <= ix1 or iy2 <= iy1:
        return None, 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    orig = max((x2 - x1) * (y2 - y1), 1e-6)
    ratio = inter / orig
    if ratio < MIN_VISIBLE_RATIO or (ix2 - ix1) < MIN_BOX_DIM or (iy2 - iy1) < MIN_BOX_DIM:
        return None, ratio
    # translate from image coords to tile-local coords (origin at tx, ty)
    return (ix1 - tx, iy1 - ty, ix2 - tx, iy2 - ty), ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="folder with images/ + annotations.csv")
    ap.add_argument("--dst", type=Path, required=True, help="output YOLO dataset root")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    ann = pd.read_csv(args.src / "annotations.csv")

    # group annotations per image
    boxes_per_img = defaultdict(list)
    classes_per_img = {}
    for _, row in ann.iterrows():
        boxes_per_img[row["image_id"]].append(parse_polygon(row["geometry"]))
        classes_per_img.setdefault(row["image_id"], set()).add(row["class"])

    images = sorted((args.src / "images").glob("*.jpg"))
    # ---- split by source image (leakage-safe) ----
    random.shuffle(images)
    n = len(images)
    n_train, n_val = int(n * 0.70), int(n * 0.20)
    split_of = {}
    for i, img in enumerate(images):
        split_of[img.name] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    for split in ("train", "val", "test"):
        (args.dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.dst / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(lambda: [0, 0])  # split -> [tiles, boxes]
    empty_kept = 0
    empty_total = 0

    for img_path in tqdm(images, desc="tiling"):
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        split = split_of[img_path.name]
        boxes = boxes_per_img.get(img_path.stem + ".jpg", []) or boxes_per_img.get(img_path.name, [])

        txs = list(range(0, max(W - TILE, 0) + 1, STRIDE))
        tys = list(range(0, max(H - TILE, 0) + 1, STRIDE))
        for ty in tys:
            for tx in txs:
                tile_boxes = []
                for b in boxes:
                    clipped, ratio = clip_box(b, tx, ty, TILE)
                    if clipped:
                        tile_boxes.append(clipped)
                if tile_boxes:
                    keep = True
                else:
                    empty_total += 1
                    keep = random.random() < EMPTY_TILE_KEEP_PROB
                    if keep:
                        empty_kept += 1
                if not keep:
                    continue

                tile = im.crop((tx, ty, tx + TILE, ty + TILE))
                name = f"{img_path.stem}__{tx}_{ty}"
                tile.save(args.dst / "images" / split / f"{name}.jpg", quality=90)
                with open(args.dst / "labels" / split / f"{name}.txt", "w") as f:
                    for b in tile_boxes:
                        f.write("0 %.6f %.6f %.6f %.6f\n" % poly_to_yolo(b, TILE, TILE))
                stats[split][0] += 1
                stats[split][1] += len(tile_boxes)

    data_yaml = {
        "path": str(args.dst.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "aircraft"},
    }
    (args.dst / "aircraft.yaml").write_text(json.dumps(data_yaml, indent=2))

    print("\n==== summary ====")
    for split in ("train", "val", "test"):
        tiles, boxes = stats[split]
        print(f"{split:5s}: {tiles:4d} tiles, {boxes:5d} aircraft boxes")
    print(f"empty tiles kept: {empty_kept}/{empty_total} ({empty_kept / max(empty_total,1):.1%})")
    src_imgs = {"train": 0, "val": 0, "test": 0}
    for k, v in split_of.items():
        src_imgs[v] += 1
    print("source image split:", dict(src_imgs))


if __name__ == "__main__":
    main()
