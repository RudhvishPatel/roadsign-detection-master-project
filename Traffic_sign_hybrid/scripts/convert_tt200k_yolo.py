#!/usr/bin/env python3
"""
Convert TT100K raw (images + annotations) to YOLO under data/TT100K_yolo.
Assumes annotations in JSON or CSV—modify loader accordingly.
"""

import os, json, shutil
from tqdm import tqdm

PROJECT_ROOT = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"
SRC_ROOT     = os.path.join(PROJECT_ROOT, "data", "tt100k_2021")
OUT_IMG      = os.path.join(PROJECT_ROOT, "data", "TT100K_yolo", "images", "train")
OUT_LBL      = os.path.join(PROJECT_ROOT, "data", "TT100K_yolo", "labels", "train")
os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

# Example: JSON annotation format loader
ann_file = os.path.join(SRC_ROOT, "annotations.json")
anns = json.load(open(ann_file))

# Map filenames to list of bboxes
from collections import defaultdict
by_img = defaultdict(list)
for a in anns:
    fn = a["filename"]
    by_img[fn].append(a)

for fn, boxes in tqdm(by_img.items(), desc="TT100K full"):
    src = os.path.join(SRC_ROOT, "images", "train", fn)
    dst = os.path.join(OUT_IMG, fn)
    shutil.copy2(src, dst)

    # write YOLO label
    w,h = boxes[0]["image_width"], boxes[0]["image_height"]
    lbl = os.path.join(OUT_LBL, fn.replace(".jpg", ".txt"))
    with open(lbl, "w") as f:
        for b in boxes:
            cls_id = b["class_id"]  # adjust mapping
            x,y,w_box,h_box = b["bbox"]
            cx = (x + w_box/2)/w; cy = (y + h_box/2)/h
            rw = w_box/w; rh = h_box/h
            f.write(f"{cls_id} {cx:.6f} {cy:.6f} {rw:.6f} {rh:.6f}\n")