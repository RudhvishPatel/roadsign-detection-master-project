#!/usr/bin/env python3
"""
scripts/convert_gtsrb.py

Convert GTSRB Training set into YOLO full‐image labels,
split into train/val/test (80/10/10), and place under combined/gtsrb.
"""

import os
import random
import shutil
from tqdm import tqdm

# === CONFIG ===
PROJECT_ROOT   = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"
GTSRB_SOURCE   = os.path.join(PROJECT_ROOT, "data", "GTSRB")  # or your raw GTSRB path
TRAINING_DIR   = os.path.join(GTSRB_SOURCE, "Training")

COMBINED_DIR   = os.path.join(PROJECT_ROOT, "data", "combined")
SPLITS         = {"train": 0.8, "val": 0.1, "test": 0.1}
OUT_IMG        = {s: os.path.join(COMBINED_DIR, "images", s, "gtsrb") for s in SPLITS}
OUT_LBL        = {s: os.path.join(COMBINED_DIR, "labels", s, "gtsrb") for s in SPLITS}

# Prepare output directories
for d in list(OUT_IMG.values()) + list(OUT_LBL.values()):
    os.makedirs(d, exist_ok=True)

# Map class folders (e.g. "00000") to integer IDs 0–42
classes = sorted([d for d in os.listdir(TRAINING_DIR)
                  if os.path.isdir(os.path.join(TRAINING_DIR, d))])
class_to_id = {cls: idx for idx, cls in enumerate(classes)}

for cls in classes:
    src_dir = os.path.join(TRAINING_DIR, cls)
    imgs = [f for f in os.listdir(src_dir)
            if f.lower().endswith(('.ppm', '.png', '.jpg', '.jpeg'))]
    random.shuffle(imgs)

    n = len(imgs)
    n_train = int(n * SPLITS["train"])
    n_val   = int(n * SPLITS["val"])
    # test gets the rest
    splits_list = (["train"] * n_train +
                   ["val"]   * n_val +
                   ["test"]  * (n - n_train - n_val))

    for img_name, split in zip(imgs, splits_list):
        src_img = os.path.join(src_dir, img_name)
        dst_img = os.path.join(OUT_IMG[split], f"{cls}_{img_name}")
        shutil.copy2(src_img, dst_img)

        # Assume full image bbox: cx=0.5, cy=0.5, w=1.0, h=1.0
        class_id = class_to_id[cls]
        lbl_name = f"{cls}_{os.path.splitext(img_name)[0]}.txt"
        dst_lbl  = os.path.join(OUT_LBL[split], lbl_name)
        with open(dst_lbl, "w") as f:
            f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")

    print(f"Processed {n} images for class {cls} → "
          f"{sum(1 for s in splits_list if s=='train')} train, "
          f"{sum(1 for s in splits_list if s=='val')} val, "
          f"{sum(1 for s in splits_list if s=='test')} test")

print("✅ GTSRB conversion & split complete.")