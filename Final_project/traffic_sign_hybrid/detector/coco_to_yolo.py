"""
coco_to_yolo.py
─────────────────────────────────────────────────────────────────────────
Filter COCO 2017 annotations so that only:
  - traffic light (category_id = 9)
  - fire hydrant (category_id = 10)
  - stop sign (category_id = 11)
are kept.  Produce YOLO‐format labels and copy matching images.

Usage:
    python coco_to_yolo.py <coco_root> <dest_root>
"""

import os
import json
import shutil
from PIL import Image

def coco_to_yolo(coco_root, dest_root):
    # 1) Load annotations
    ann_dir = os.path.join(coco_root, "annotations")
    train_json = os.path.join(ann_dir, "instances_train2017.json")
    val_json   = os.path.join(ann_dir, "instances_val2017.json")

    with open(train_json, "r") as f:
        coco_train = json.load(f)
    with open(val_json, "r") as f:
        coco_val = json.load(f)

    # 2) Build image_id → filename lookup
    id2filename_train = {img["id"]: img["file_name"] for img in coco_train["images"]}
    id2filename_val   = {img["id"]: img["file_name"] for img in coco_val["images"]}

    # 3) Filter only category_id in {9,10,11}
    wanted_ids = {9, 10, 11}
    anns_train = [a for a in coco_train["annotations"] if a["category_id"] in wanted_ids]
    anns_val   = [a for a in coco_val["annotations"]   if a["category_id"] in wanted_ids]

    # 4) Create destination folders
    for split in ["train", "val"]:
        os.makedirs(os.path.join(dest_root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_root, "labels", split), exist_ok=True)

    # Map COCO IDs → YOLO IDs {9→0, 10→1, 11→2}
    coco_map = {9: 0, 10: 1, 11: 2}

    # 5) Process TRAIN images
    seen = set()
    for ann in anns_train:
        img_id = ann["image_id"]
        fname = id2filename_train[img_id]
        if fname not in seen:
            src = os.path.join(coco_root, "train2017", fname)
            dst = os.path.join(dest_root, "images", "train", fname)
            shutil.copy2(src, dst)
            seen.add(fname)

        x, y, w, h = ann["bbox"]
        img_path = os.path.join(dest_root, "images", "train", fname)
        im = Image.open(img_path)
        iw, ih = im.size

        x_center = (x + w / 2) / iw
        y_center = (y + h / 2) / ih
        w_norm = w / iw
        h_norm = h / ih

        class_id = coco_map[ann["category_id"]]
        label_fname = os.path.splitext(fname)[0] + ".txt"
        label_path = os.path.join(dest_root, "labels", "train", label_fname)
        with open(label_path, "a") as lf:
            lf.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    # 6) Process VAL images
    seen = set()
    for ann in anns_val:
        img_id = ann["image_id"]
        fname = id2filename_val[img_id]
        if fname not in seen:
            src = os.path.join(coco_root, "val2017", fname)
            dst = os.path.join(dest_root, "images", "val", fname)
            shutil.copy2(src, dst)
            seen.add(fname)

        x, y, w, h = ann["bbox"]
        img_path = os.path.join(dest_root, "images", "val", fname)
        im = Image.open(img_path)
        iw, ih = im.size

        x_center = (x + w / 2) / iw
        y_center = (y + h / 2) / ih
        w_norm = w / iw
        h_norm = h / ih

        class_id = coco_map[ann["category_id"]]
        label_fname = os.path.splitext(fname)[0] + ".txt"
        label_path = os.path.join(dest_root, "labels", "val", label_fname)
        with open(label_path, "a") as lf:
            lf.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    # 7) Write the three COCO classes into coco_classes.txt
    os.makedirs(dest_root, exist_ok=True)
    with open(os.path.join(dest_root, "coco_classes.txt"), "w") as cf:
        cf.write("traffic light\nfire hydrant\nstop sign\n")

    print("COCO → YOLO conversion (3 classes) complete.")
    print(f"  TRAIN images: {len(seen)}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python coco_to_yolo.py <coco_root> <dest_root>")
        sys.exit(1)
    coco_root = sys.argv[1]
    dest_root = sys.argv[2]
    coco_to_yolo(coco_root, dest_root)