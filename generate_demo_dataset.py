"""
Synthetic demo-dataset generator.

The real project is meant to be trained on an actual MRI dataset (see
README.md for the Kaggle download link). Since no MRI images ship with
this repository, this script procedurally generates small, synthetic
"brain-scan-like" grayscale images with class-dependent structural
features (progressively enlarged dark ventricles / thinner cortex for
more advanced dementia stages).

This lets you run `python generate_demo_dataset.py && python train.py`
and have a fully working, end-to-end pipeline (upload -> preprocess ->
predict -> Grad-CAM -> result page) within minutes, with no external
downloads required. Swap in the real dataset later and rerun train.py
for clinically meaningful accuracy.
"""

import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import config

IMG_SIZE = 256

# severity: 0 = NonDemented .. 3 = ModerateDemented
SEVERITY_BY_CLASS = {
    "NonDemented": 0,
    "VeryMildDemented": 1,
    "MildDemented": 2,
    "ModerateDemented": 3,
}


def _draw_brain_slice(severity, rng):
    """Draw one synthetic axial-brain-like slice as a function of severity."""
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=0)
    draw = ImageDraw.Draw(img)
    cx, cy = IMG_SIZE // 2, IMG_SIZE // 2

    # Skull (bright outer ring)
    skull_r = IMG_SIZE * 0.42
    draw.ellipse(
        [cx - skull_r, cy - skull_r, cx + skull_r, cy + skull_r],
        fill=60,
    )

    # Brain tissue — shrinks slightly with severity (cortical atrophy),
    # so the dark CSF gap between skull and brain grows.
    atrophy_shrink = severity * 0.025
    brain_r = skull_r * (0.88 - atrophy_shrink)
    tissue_base = 150 + rng.randint(-10, 10)
    draw.ellipse(
        [cx - brain_r, cy - brain_r, cx + brain_r, cy + brain_r],
        fill=tissue_base,
    )

    # Gyri/sulci style texture: random light and dark streaks
    for _ in range(60):
        angle = rng.uniform(0, 360)
        length = rng.uniform(brain_r * 0.2, brain_r * 0.9)
        x1 = cx + length * np.cos(np.radians(angle))
        y1 = cy + length * np.sin(np.radians(angle))
        x2 = cx + (length + rng.uniform(5, 15)) * np.cos(np.radians(angle))
        y2 = cy + (length + rng.uniform(5, 15)) * np.sin(np.radians(angle))
        shade = tissue_base + rng.randint(-25, 25)
        draw.line([x1, y1, x2, y2], fill=max(0, min(255, shade)), width=1)

    # Ventricles (dark butterfly-shaped region in the center) — grows
    # with severity, the key synthetic marker of "disease stage" here.
    vent_w = brain_r * (0.18 + severity * 0.11)
    vent_h = brain_r * (0.30 + severity * 0.13)
    for dx in (-1, 1):
        vx = cx + dx * vent_w * 0.6
        draw.ellipse(
            [vx - vent_w / 2, cy - vent_h / 2, vx + vent_w / 2, cy + vent_h / 2],
            fill=15,
        )

    # Extra sulcal widening (small dark specks) for higher severity
    num_specks = severity * 25
    for _ in range(num_specks):
        sx = cx + rng.uniform(-brain_r, brain_r)
        sy = cy + rng.uniform(-brain_r, brain_r)
        if (sx - cx) ** 2 + (sy - cy) ** 2 < brain_r ** 2:
            r = rng.uniform(1, 3)
            draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=rng.randint(20, 60))

    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))

    # Random rotation + slight zoom/shift for augmentation-like variety
    angle = rng.uniform(-15, 15)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)

    arr = np.array(img).astype("float32")
    noise = np.random.normal(0, 6, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype("uint8")

    return Image.fromarray(arr).convert("RGB")


def generate_split(split_name, count_per_class, seed_offset=0):
    for class_name, severity in SEVERITY_BY_CLASS.items():
        out_dir = os.path.join(config.DATASET_DIR, split_name, class_name)
        os.makedirs(out_dir, exist_ok=True)
        rng = random.Random(hash((split_name, class_name)) + seed_offset)
        for i in range(count_per_class):
            img = _draw_brain_slice(severity, rng)
            img.save(os.path.join(out_dir, f"{class_name.lower()}_{split_name}_{i:04d}.jpg"),
                      quality=90)
        print(f"  {split_name}/{class_name}: {count_per_class} images")


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic demo dataset.")
    parser.add_argument("--train", type=int, default=120, help="images per class (train)")
    parser.add_argument("--val", type=int, default=30, help="images per class (validation)")
    parser.add_argument("--test", type=int, default=30, help="images per class (test)")
    args = parser.parse_args()

    print("Generating synthetic demo dataset (for pipeline testing only — "
          "NOT real medical data)...")
    print("Train split:")
    generate_split("train", args.train, seed_offset=1)
    print("Validation split:")
    generate_split("validation", args.val, seed_offset=2)
    print("Test split:")
    generate_split("test", args.test, seed_offset=3)
    print("Done. Dataset written to:", config.DATASET_DIR)


if __name__ == "__main__":
    main()
