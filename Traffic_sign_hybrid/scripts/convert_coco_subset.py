#!/usr/bin/env python3
"""
scripts/convert_coco_subset.py

Filters COCO to traffic‐related classes and converts to YOLO format
into your data/combined/{images,labels}/{train,val}/coco_sub folders.
"""

import os
import json
import shutil
from tqdm import tqdm

# === CONFIG ===
# Base of your local Traffic_sign_hybrid project
PROJECT_ROOT    = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"

COCO_ROOT       = os.path.join(PROJECT_ROOT, "data", "coco")
ANN_TRAIN       = os.path.join(COCO_ROOT, "annotations", "instances_train2017.json")
ANN_VAL         = os.path.join(COCO_ROOT, "annotations", "instances_val2017.json")
IMG_TRAIN_DIR   = os.path.join(COCO_ROOT, "train2017")
IMG_VAL_DIR     = os.path.join(COCO_ROOT, "val2017")

COMBINED_DIR    = os.path.join(PROJECT_ROOT, "data", "combined")
OUT_IMG_TRAIN   = os.path.join(COMBINED_DIR, "images", "train", "coco_sub")
OUT_LBL_TRAIN   = os.path.join(COMBINED_DIR, "labels", "train", "coco_sub")
OUT_IMG_VAL     = os.path.join(COMBINED_DIR, "images", "val",   "coco_sub")
OUT_LBL_VAL     = os.path.join(COMBINED_DIR, "labels", "val",   "coco_sub")

# COCO category IDs for traffic classes
TARGET_CAT_IDS = {
    10: "traffic_light",
    11: "fire_hydrant",
    12: "stop_sign",
}

# Ensure output dirs exist
for d in [OUT_IMG_TRAIN, OUT_LBL_TRAIN, OUT_IMG_VAL, OUT_LBL_VAL]:
    os.makedirs(d, exist_ok=True)

def convert(split_ann, img_dir, out_img_dir, out_lbl_dir):
    with open(split_ann) as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}

    ann_per_img = {}
    for ann in coco["annotations"]:
        cid = ann["category_id"]
        if cid not in TARGET_CAT_IDS:
            continue
        img_id = ann["image_id"]
        ann_per_img.setdefault(img_id, []).append(ann)

    for img_id, anns in tqdm(ann_per_img.items(), desc=os.path.basename(split_ann)):
        meta = images[img_id]
        fname = meta["file_name"]
        w, h = meta["width"], meta["height"]

        # Copy image
        src_img = os.path.join(img_dir, fname)
        dst_img = os.path.join(out_img_dir, fname)
        shutil.copy2(src_img, dst_img)

        # Write YOLO label
        lbl_path = os.path.join(out_lbl_dir, fname.replace(".jpg", ".txt"))
        with open(lbl_path, "w") as outf:
            for ann in anns:
                x, y, bw, bh = ann["bbox"]
                cx = (x + bw/2) / w
                cy = (y + bh/2) / h
                rw = bw / w
                rh = bh / h
                # map to 0,1,2 for our subset
                cls_id = list(TARGET_CAT_IDS.keys()).index(ann["category_id"])
                outf.write(f"{cls_id} {cx:.6f} {cy:.6f} {rw:.6f} {rh:.6f}\n")

if __name__ == "__main__":
    # Convert train2017 → combined/train/coco_sub
    convert(ANN_TRAIN, IMG_TRAIN_DIR, OUT_IMG_TRAIN, OUT_LBL_TRAIN)
    # Convert val2017   → combined/val/coco_sub
    convert(ANN_VAL,   IMG_VAL_DIR,   OUT_IMG_VAL,   OUT_LBL_VAL)
    print("✅ COCO subset conversion complete.")