#!/usr/bin/env python3
"""
Convert full COCO2017 to YOLO format under data/COCO_yolo/{images,labels}/{train,val}.
"""

import os, json, shutil
from tqdm import tqdm

PROJECT_ROOT = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"
COCO_ROOT    = os.path.join(PROJECT_ROOT, "data", "coco")
OUT_ROOT     = os.path.join(PROJECT_ROOT, "data", "COCO_yolo")

# Paths
for split in ["train2017", "val2017"]:
    ann_file = os.path.join(COCO_ROOT, "annotations", f"instances_{split}.json")
    img_dir  = os.path.join(COCO_ROOT, split)
    out_img  = os.path.join(OUT_ROOT, "images", split)
    out_lbl  = os.path.join(OUT_ROOT, "labels", split)
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    coco = json.load(open(ann_file))
    img_m = {im["id"]:im for im in coco["images"]}
    ann_per = {}
    for ann in coco["annotations"]:
        ann_per.setdefault(ann["image_id"], []).append(ann)

    for img_id, anns in tqdm(ann_per.items(), desc=split):
        im = img_m[img_id]
        fname = im["file_name"]
        w,h = im["width"], im["height"]

        # copy image
        shutil.copy2(os.path.join(img_dir, fname), os.path.join(out_img, fname))

        # write labels
        lbl_path = os.path.join(out_lbl, fname.replace(".jpg", ".txt"))
        with open(lbl_path, "w") as f:
            for ann in anns:
                cat = ann["category_id"] - 1          # 0-based [0..79]
                x,y,bw,bh = ann["bbox"]
                cx = (x + bw/2)/w; cy = (y + bh/2)/h
                rw = bw/w; rh = bh/h
                f.write(f"{cat} {cx:.6f} {cy:.6f} {rw:.6f} {rh:.6f}\n")