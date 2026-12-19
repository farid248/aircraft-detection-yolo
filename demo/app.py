"""Gradio demo: aircraft detection in high-resolution satellite imagery.

Run locally:
    python demo/app.py

The model was fine-tuned on 640x640 tiles of Pléiades imagery. This demo
runs tiled inference (sliding window with box merging), so you can upload
any aerial image — including full 2560x2560 tiles.
"""
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

WEIGHTS = REPO / "weights" / "best.pt"
EXAMPLES = sorted((REPO / "demo" / "examples").glob("*.jpg"))

TILE = 640
STRIDE = 512
model = YOLO(str(WEIGHTS)) if WEIGHTS.exists() else None


def detect_tiled(image: np.ndarray, conf: float):
    """Slide a 640x640 window over the image, run YOLO on each tile,
    translate boxes back to full-image coordinates and merge with NMS."""
    if model is None:
        raise gr.Error("weights/best.pt not found — run scripts/train.py first")
    if image is None:
        return None

    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]

    # pad to a multiple of the stride so every pixel is covered
    pad_h = max(0, (TILE if H <= TILE else (H // STRIDE + 1) * STRIDE) - H)
    pad_w = max(0, (TILE if W <= TILE else (W // STRIDE + 1) * STRIDE) - W)
    padded = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

    all_boxes, all_confs = [], []
    for y in range(0, max(padded.shape[0] - TILE, 0) + 1, STRIDE):
        for x in range(0, max(padded.shape[1] - TILE, 0) + 1, STRIDE):
            tile = padded[y: y + TILE, x: x + TILE]
            scale = max(1.0, TILE / max(tile.shape[:2]))
            if scale > 1.0:
                tile = cv2.resize(tile, None, fx=scale, fy=scale)
            res = model.predict(tile, conf=conf, imgsz=640, verbose=False)[0]
            for b in res.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                x1, y1, x2, y2 = (x1 / scale + x, y1 / scale + y,
                                  x2 / scale + x, y2 / scale + y)
                all_boxes.append([x1, y1, x2, y2])
                all_confs.append(float(b.conf))

    # merge overlapping detections from neighbouring tiles (greedy NMS)
    keep = _nms(all_boxes, all_confs, iou_thr=0.5)

    out = img.copy()
    for i in keep:
        x1, y1, x2, y2 = [int(v) for v in all_boxes[i]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (30, 200, 30), 3)
        cv2.putText(out, f"aircraft {all_confs[i]:.2f}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 200, 30), 2)
    header = f"**{len(keep)} aircraft** detected (conf ≥ {conf:.2f})"
    return header, cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _nms(boxes, confs, iou_thr=0.5):
    if not boxes:
        return []
    boxes_np = np.array(boxes, dtype=np.float32)
    confs_np = np.array(confs, dtype=np.float32)
    order = confs_np.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes_np[i, 0], boxes_np[order[1:], 0])
        yy1 = np.maximum(boxes_np[i, 1], boxes_np[order[1:], 1])
        xx2 = np.minimum(boxes_np[i, 2], boxes_np[order[1:], 2])
        yy2 = np.minimum(boxes_np[i, 3], boxes_np[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        areas = (boxes_np[:, 2] - boxes_np[:, 0]) * (boxes_np[:, 3] - boxes_np[:, 1])
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


with gr.Blocks(title="Aircraft Detection — Satellite Imagery (YOLOv8)") as demo:
    gr.Markdown(
        "# Aircraft Detection in Satellite Imagery\n"
        "YOLOv8n fine-tuned on 103 Pléiades tiles (Airbus sample dataset) with a "
        "leakage-free tiling pipeline. Tiled inference runs on any image size — "
        "try the unseen example airports below."
    )
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="numpy", label="Aerial image")
            conf_sl = gr.Slider(0.05, 0.9, value=0.25, step=0.05,
                                label="Confidence threshold")
            btn = gr.Button("Detect aircraft", variant="primary")
        with gr.Column():
            md_out = gr.Markdown()
            image_out = gr.Image(type="numpy", label="Detections")
    btn.click(detect_tiled, [image_in, conf_sl], [md_out, image_out])
    if EXAMPLES:
        gr.Examples(examples=[[str(p), 0.25] for p in EXAMPLES],
                    inputs=[image_in, conf_sl], label="Unseen airports (not in training data)")


if __name__ == "__main__":
    demo.launch()
