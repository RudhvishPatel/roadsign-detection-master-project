#!/usr/bin/env python3
"""
scripts/convert_tt100k.py

Use actual TT100K folders under data/tt100k_2021:
 - train/ → split into combined/train & combined/val (90/10)
 - test/  → combined/test (100%)
"""

import os
import random
import shutil
from tqdm import tqdm

# === CONFIG ===
PROJECT_ROOT = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"

# Your actual TT100K source folders
SRC_TRAIN_IMG = os.path.join(PROJECT_ROOT, "data", "tt100k_2021", "train")
SRC_TEST_IMG  = os.path.join(PROJECT_ROOT, "data", "tt100k_2021", "test")
# Assuming labels live alongside images in "labels" subfolder; adjust if needed:
SRC_TRAIN_LBL = SRC_TRAIN_IMG.replace("images", "labels")  # e.g. data/tt100k_2021/labels/train
SRC_TEST_LBL  = SRC_TEST_IMG.replace("images", "labels")

# Combined output
COMBINED_DIR = os.path.join(PROJECT_ROOT, "data", "combined")
OUT_IMG = {
    "train": os.path.join(COMBINED_DIR, "images", "train", "tt100k"),
    "val":   os.path.join(COMBINED_DIR, "images", "val",   "tt100k"),
    "test":  os.path.join(COMBINED_DIR, "images", "test",  "tt100k"),
}
OUT_LBL = {
    "train": os.path.join(COMBINED_DIR, "labels", "train", "tt100k"),
    "val":   os.path.join(COMBINED_DIR, "labels", "val",   "tt100k"),
    "test":  os.path.join(COMBINED_DIR, "labels", "test",  "tt100k"),
}

# Ensure output dirs exist
for p in list(OUT_IMG.values()) + list(OUT_LBL.values()):
    os.makedirs(p, exist_ok=True)

# 1) Split train→ train/val
all_train_files = [f for f in os.listdir(SRC_TRAIN_IMG) 
                   if f.lower().endswith(('.jpg','.png','.jpeg'))]
random.shuffle(all_train_files)
n = len(all_train_files)
n_val = max(1, int(0.1 * n))
val_files = set(all_train_files[:n_val])
train_files = all_train_files[n_val:]

# Helper to copy one file and its label
def copy_pair(fname, split):
    src_img = os.path.join(SRC_TRAIN_IMG if split!="test" else SRC_TEST_IMG, fname)
    dst_img = os.path.join(OUT_IMG[split], fname)
    shutil.copy2(src_img, dst_img)

    lbl_name = os.path.splitext(fname)[0] + ".txt"
    src_lbl_dir = SRC_TRAIN_LBL if split!="test" else SRC_TEST_LBL
    src_lbl = os.path.join(src_lbl_dir, lbl_name)
    dst_lbl = os.path.join(OUT_LBL[split], lbl_name)
    if os.path.exists(src_lbl):
        shutil.copy2(src_lbl, dst_lbl)
    else:
        # create empty label
        open(dst_lbl, "w").close()

# Process train split
for fname in tqdm(train_files, desc="TT100K → train"):
    copy_pair(fname, "train")

# Process val split
for fname in tqdm(val_files, desc="TT100K → val"):
    copy_pair(fname, "val")

# 2) Copy test → test
test_files = [f for f in os.listdir(SRC_TEST_IMG)
              if f.lower().endswith(('.jpg','.png','.jpeg'))]
for fname in tqdm(test_files, desc="TT100K → test"):
    copy_pair(fname, "test")

# Summary
print(f"\n✅ TT100K processing complete:")
print(f"   train: {len(train_files)} images")
print(f"   val:   {len(val_files)} images")
print(f"   test:  {len(test_files)} images")