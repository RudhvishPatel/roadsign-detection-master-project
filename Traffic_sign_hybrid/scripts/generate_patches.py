#!/usr/bin/env python3
"""
scripts/generate_patches.py

For each split (train/val/test) and each subset (coco_sub, gtsrb, tt100k):
  - Reads combined/images/{split}/{subset}/<img>.jpg
  - Reads combined/labels/{split}/{subset}/<img>.txt
  - Crops each bbox to produce a patch
  - Saves to data/patches_small_signs/{subset}/{split}/<img>_<i>.jpg
"""

import os
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.getcwd()
COMBINED_IMG = os.path.join(PROJECT_ROOT, "data", "combined", "images")
COMBINED_LBL = os.path.join(PROJECT_ROOT, "data", "combined", "labels")
PATCH_ROOT   = os.path.join(PROJECT_ROOT, "data", "patches_small_signs")

# Ensure base output exists
os.makedirs(PATCH_ROOT, exist_ok=True)

# Loop over splits and subsets
for split in ["train", "val", "test"]:
    for subset in ["coco_sub", "gtsrb", "tt100k"]:
        img_dir = os.path.join(COMBINED_IMG, split, subset)
        lbl_dir = os.path.join(COMBINED_LBL, split, subset)
        out_dir = os.path.join(PATCH_ROOT, subset, split)
        os.makedirs(out_dir, exist_ok=True)

        images = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg",".png"))]
        print(f"\nProcessing {split}/{subset}: {len(images)} images")

        for fname in tqdm(images, desc=f"{split}/{subset}"):
            base = os.path.splitext(fname)[0]
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, base + ".txt")

            img = cv2.imread(img_path)
            h, w = img.shape[:2]

            if not os.path.exists(lbl_path):
                # No annotations for this image
                continue

            with open(lbl_path, "r") as f:
                for i, line in enumerate(f):
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    _, cx, cy, bw, bh = map(float, parts)
                    # Convert normalized to pixel coords
                    x1 = int((cx - bw/2) * w)
                    y1 = int((cy - bh/2) * h)
                    x2 = int((cx + bw/2) * w)
                    y2 = int((cy + bh/2) * h)
                    # Clip
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    patch = img[y1:y2, x1:x2]
                    if patch.size == 0:
                        continue
                    out_name = f"{base}_patch{i}.jpg"
                    out_path = os.path.join(out_dir, out_name)
                    cv2.imwrite(out_path, patch)

print("\n✅ Patches generated under data/patches_small_signs/")