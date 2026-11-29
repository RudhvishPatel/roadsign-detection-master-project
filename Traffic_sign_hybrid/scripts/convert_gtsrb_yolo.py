#!/usr/bin/env python3
"""
scripts/convert_gtsrb_yolo.py

Convert GTSRB Training→data/GTSRB_yolo/images/train and labels/train.
Each image is labeled with its folder‐class and bbox=full image.
"""

import os
import shutil
from tqdm import tqdm
import cv2

PROJECT_ROOT = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"
SRC_ROOT     = os.path.join(PROJECT_ROOT, "data", "GTSRB", "Training")
OUT_IMG      = os.path.join(PROJECT_ROOT, "data", "GTSRB_yolo", "images", "train")
OUT_LBL      = os.path.join(PROJECT_ROOT, "data", "GTSRB_yolo", "labels", "train")

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

# Only consider directories with numeric names (00000..00042)
class_folders = [d for d in sorted(os.listdir(SRC_ROOT))
                 if os.path.isdir(os.path.join(SRC_ROOT, d)) and d.isdigit()]

for cls_folder in tqdm(class_folders, desc="GTSRB classes"):
    cls_id = int(cls_folder)  # class id 0..42
    src_dir = os.path.join(SRC_ROOT, cls_folder)

    for img in os.listdir(src_dir):
        if not img.lower().endswith('.ppm'):
            continue

        base = img[:-4]
        src_img = os.path.join(src_dir, img)
        dst_img = os.path.join(OUT_IMG, f"{cls_folder}_{base}.jpg")

        # Read .ppm and write as .jpg
        im = cv2.imread(src_img)
        if im is None:
            continue
        cv2.imwrite(dst_img, im)

        # Full‐image bbox (normalized to [0,1])
        h, w = im.shape[:2]
        cx, cy, rw, rh = 0.5, 0.5, 1.0, 1.0

        lbl_path = os.path.join(OUT_LBL, f"{cls_folder}_{base}.txt")
        with open(lbl_path, "w") as f:
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {rw:.6f} {rh:.6f}\n")