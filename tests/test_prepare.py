"""Unit tests for the tiling / annotation-conversion logic.

Run:  python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prepare_dataset import (clip_box, parse_polygon, poly_to_yolo,  # noqa: E402
                             TILE)


def test_parse_polygon():
    box = parse_polygon("[(135, 522), (245, 522), (245, 600), (135, 600), (135, 522)]")
    assert box == (135, 522, 245, 600)


def test_clip_box_fully_inside():
    clipped, ratio = clip_box((100, 100, 150, 150), 0, 0, TILE)
    assert clipped == (100, 100, 150, 150)
    assert ratio == 1.0


def test_clip_box_partially_inside_kept():
    # 40 px of a 100 px box inside the tile -> visible ratio 0.4 (kept)
    clipped, ratio = clip_box((-60, 0, 40, 100), 0, 0, TILE)
    assert clipped is not None
    assert clipped == (0, 0, 40, 100)
    assert abs(ratio - 0.4) < 1e-6


def test_clip_box_too_truncated_dropped():
    # only 10 px of a 100 px box inside (ratio 0.1 < 0.4) -> dropped
    clipped, _ = clip_box((-90, 0, 10, 100), 0, 0, TILE)
    assert clipped is None


def test_clip_box_translated_to_tile_local_coords():
    """The returned box must be relative to the tile origin, not the image."""
    clipped, _ = clip_box((1000, 1024, 1050, 1060), 512, 512, TILE)
    assert clipped == (488, 512, 538, 548)


def test_poly_to_yolo_normalised():
    cx, cy, w, h = poly_to_yolo((160, 240, 320, 400), 640, 640)
    assert abs(cx - 0.375) < 1e-6
    assert abs(cy - 0.5) < 1e-6
    assert abs(w - 0.25) < 1e-6
    assert abs(h - 0.25) < 1e-6


def test_all_values_in_range_for_valid_boxes():
    """Any clipped box must normalise to [0, 1] — the invariant YOLO requires."""
    for tx in (0, 512, 1920):
        for box in ((0, 0, 50, 50), (tx - 10, 100, tx + 100, 160)):
            clipped, _ = clip_box(box, tx, 0, TILE)
            if clipped is None:
                continue
            for v in poly_to_yolo(clipped, TILE, TILE):
                assert 0.0 <= v <= 1.0
