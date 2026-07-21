"""
Create a small LABELLED dataset to learn fine-tuning end-to-end.

Real helmet datasets (Roboflow, Kaggle) need a login, so this generates a
synthetic-but-real dataset in proper YOLO format so you can RUN training today
and see precision/recall come out. Each image is a simple road scene with riders;
each rider's head is either:
    class 0 = helmet     (smooth bright dome + visor)
    class 1 = no_helmet  (skin-tone head + hair)
and a bounding box label is written for every head.

    datasets/helmet/
      images/train/*.jpg   labels/train/*.txt    (YOLO format: cls cx cy w h, normalised)
      images/val/*.jpg     labels/val/*.txt
      data.yaml

IMPORTANT: this is a *mechanics* demo. A model trained here learns to tell a
bright dome from a bare head — it proves the pipeline, not production accuracy.
To go real, replace this folder with a downloaded helmet dataset (see
FEATURES.md §1.4) and keep the SAME data.yaml structure.

Usage:
    .venv/bin/python -m src.make_helmet_dataset
"""
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import config
from .logger import setup, get

log = get("DATASET")
ROOT = config.ROOT / "datasets" / "helmet"
IMG_W, IMG_H = 416, 416
HELMET_COLORS = [(220, 40, 40), (40, 90, 220), (240, 200, 40), (30, 170, 80)]
SKIN_COLORS   = [(232, 190, 152), (200, 150, 110), (170, 120, 85)]
HAIR_COLORS   = [(30, 25, 20), (60, 40, 25), (15, 15, 15)]


def _draw_rider(draw, rng):
    """Draw one rider on a motorcycle; return (class_id, bbox_xyxy)."""
    cx = rng.randint(60, IMG_W - 60)
    base_y = rng.randint(180, IMG_H - 60)
    body_w = rng.randint(34, 52)
    # motorcycle (dark rectangle + wheels)
    draw.rectangle([cx - body_w, base_y, cx + body_w, base_y + 40],
                   fill=(40, 40, 45))
    for wx in (cx - body_w, cx + body_w):
        draw.ellipse([wx - 14, base_y + 28, wx + 14, base_y + 56], fill=(20, 20, 20))
    # rider torso
    draw.rectangle([cx - 16, base_y - 46, cx + 16, base_y + 4],
                   fill=rng.choice([(50, 60, 120), (120, 50, 50), (60, 60, 60)]))
    # head region
    hr = rng.randint(15, 21)                       # head radius
    hcx, hcy = cx, base_y - 46 - hr
    box = [hcx - hr - 2, hcy - hr - 2, hcx + hr + 2, hcy + hr + 6]

    if rng.random() < 0.5:
        # HELMET: smooth bright dome + visor
        col = rng.choice(HELMET_COLORS)
        draw.pieslice([hcx - hr, hcy - hr, hcx + hr, hcy + hr], 180, 360, fill=col)
        draw.rectangle([hcx - hr, hcy, hcx + hr, hcy + hr // 2], fill=col)
        draw.rectangle([hcx - hr + 2, hcy + 2, hcx + hr - 2, hcy + 8],
                       fill=(20, 20, 30))        # visor
        cls = 0
    else:
        # NO HELMET: skin head + hair on top
        skin = rng.choice(SKIN_COLORS)
        draw.ellipse([hcx - hr, hcy - hr, hcx + hr, hcy + hr], fill=skin)
        draw.pieslice([hcx - hr, hcy - hr, hcx + hr, hcy + hr], 180, 360,
                      fill=rng.choice(HAIR_COLORS))
        cls = 1
    return cls, box


def _make_image(rng):
    # road background with lane markings + noise
    arr = np.full((IMG_H, IMG_W, 3), 90, dtype=np.int16)
    arr += rng.randint(-12, 12)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for y in range(0, IMG_H, 60):
        draw.rectangle([IMG_W // 2 - 4, y, IMG_W // 2 + 4, y + 30], fill=(210, 210, 210))

    labels = []
    for _ in range(rng.randint(1, 3)):
        cls, (x1, y1, x2, y2) = _draw_rider(draw, rng)
        cxn = ((x1 + x2) / 2) / IMG_W
        cyn = ((y1 + y2) / 2) / IMG_H
        wn  = (x2 - x1) / IMG_W
        hn  = (y2 - y1) / IMG_H
        labels.append(f"{cls} {cxn:.6f} {cyn:.6f} {wn:.6f} {hn:.6f}")
    return img, labels


def build(n_train=120, n_val=30, seed=42):
    rng = random.Random(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        (ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, labels = _make_image(rng)
            img.save(ROOT / "images" / split / f"{split}_{i:04d}.jpg", quality=85)
            (ROOT / "labels" / split / f"{split}_{i:04d}.txt").write_text("\n".join(labels))
        log.info("Wrote %d %s images -> %s", n, split, ROOT / "images" / split)

    yaml = (
        f"# Helmet dataset (synthetic demo). Replace images/ & labels/ with a\n"
        f"# real helmet dataset to train a production model; keep this structure.\n"
        f"path: {ROOT}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: helmet\n  1: no_helmet\n"
    )
    (ROOT / "data.yaml").write_text(yaml)
    log.info("Wrote data.yaml -> %s", ROOT / "data.yaml")
    log.info("Dataset ready. Next: .venv/bin/python -m src.train_helmet")


def main():
    setup()
    log.info("=== Building helmet dataset (synthetic demo) ===")
    build()


if __name__ == "__main__":
    main()
