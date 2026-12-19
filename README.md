# Aircraft Detection in Satellite Imagery — YOLOv8

Fine-tuned **YOLOv8n** detector for aircraft in high-resolution satellite
imagery (Pléiades, ~50 cm/px). The repo ships a tiling pipeline for
2560×2560 tiles that keeps the splits leak-free, tiled sliding-window
inference for arbitrary image sizes, and held-out test metrics on airports
the model never saw.

- **Dataset**: Airbus Aircraft Detection sample — 103 Pléiades tiles of
  airports worldwide, 3,425 aircraft annotations (CC BY-NC-SA 4.0, fetched
  via `scripts/download_dataset.py`, not redistributed here)
- **Framework**: Ultralytics YOLOv8n, single class `aircraft`, trained on CPU

## Results

| metric (test split — 128 tiles / 379 aircraft, 11 unseen airports) | value |
|---|---|
| mAP@50 | **0.882** |
| mAP@50–95 | **0.603** |
| precision | **0.954** |
| recall | **0.852** |

<sup>YOLOv8n, 640 px tiles, trained ~6 epochs on CPU (2 cores). Exact values in
[`results/metrics.json`](results/metrics.json) — training curves in
[`results/training_curves.png`](results/training_curves.png), PR curve in
[`results/PR_curve.svg`](results/PR_curve.svg).</sup>

The model also runs on the 6 **unseen** `extras` images shipped with the
dataset (airports never seen in training) — 21–61 detections per airport,
visualisations in [`results/extras/`](results/extras). Sample tile predictions
in [`results/predictions/`](results/predictions).

## The tiling pipeline (the part that matters)

Aircraft occupy ~1% of a 2560×2560 satellite tile, so training on full tiles
is wasteful and detection quality collapses. The standard trick is tiling —
but two details separate a naive implementation from a correct one:

1. **Split by source image, not by tile.** Tiles cropped from the same
   scene are near-duplicates; if they land in different splits you leak
   validation data and your metrics lie. `scripts/prepare_dataset.py` assigns
   every source tile to train/val/test **before** cropping.
2. **Keep clipped boxes honest.** A box cut by a tile border is only kept if
   ≥ 40% of its area is visible, and its coordinates are translated to
   tile-local space — a bug here produces out-of-range YOLO labels that
   silently destroy training (I hit exactly that bug; there's a unit test
   for it now).
3. **Background tiles matter.** ~15% of empty (aircraft-free) tiles are kept
   in the training set as hard negatives — runways, terminals and parking
   lots look like context where aircraft appear, and the false-positive rate
   drops when the model sees them.

```
103 source tiles ──(70/20/10 split BY IMAGE)──> 851 train tiles (2,923 boxes)
                                             ├──> 221 val   tiles (647 boxes)
                                             └──> 128 test  tiles (379 boxes)
                                     + 81 empty background tiles (~15%)
```

Tiled inference (`demo/app.py`) slides a 640×640 window with 128 px overlap
over any-size input, translates boxes back to image coordinates and merges
duplicates with hand-written NMS.

## Project layout

```
scripts/
├── download_dataset.py     # Kaggle fetch of the Airbus sample (~92 MB)
├── prepare_dataset.py      # tiling + YOLO conversion + leakage-free split
├── train.py                # YOLOv8n fine-tune (CPU friendly)
└── evaluate.py             # test-split metrics + unseen-image inference
demo/app.py                 # Gradio demo with tiled detection
weights/best.pt             # fine-tuned weights (trained here, included)
data/aircraft.yaml          # dataset config
tests/test_prepare.py       # 7 unit tests for the tiling logic
results/                    # metrics, PR curves, prediction visualisations
```

## Reproduce

```bash
pip install -r requirements.txt

python scripts/download_dataset.py                 # -> dataset_raw/
python scripts/prepare_dataset.py \
        --src dataset_raw --dst dataset            # -> dataset/ (YOLO format)
python scripts/train.py --data data/aircraft.yaml   # fine-tune YOLOv8n
python scripts/evaluate.py                         # metrics + visualisations
python -m pytest tests/ -v                         # 7/7 green
```

Training runs comfortably on CPU (~5 min/epoch on 2 cores; the included
weights were trained entirely on CPU) or a few minutes on any GPU.

## Demo

```bash
python demo/app.py
```

Upload any aerial image (any size) or try the included **unseen** example
airports. Deploy free on Hugging Face Spaces (Gradio SDK): upload `demo/app.py`
as `app.py`, plus `src`-free folders `demo/examples`, `weights`, and a
`requirements.txt`.

## Attribution

Dataset: *Airbus Aircraft Detection sample dataset* — © Airbus DS (Pléiades
imagery), distributed on Kaggle under **CC BY-NC-SA 4.0**. The example images
in `demo/examples/` are from that dataset (unseen `extras/`) and remain under
the same license; everything else in this repo is MIT.

## Author

**Farid Mohamed** — AI & Computer Vision Engineer.
Deep Learning · Object Detection · LLMs · RAG — see my other repos.
