"""
tt100k_to_yolo.py
─────────────────────────────────────────────────────────────────────────
Convert TT100K train+other into YOLO format by reading annotations_all.json.
Each local TT100K class_id is remapped to global YOLO ID = (local_tt100k_id + 3 + 43).

Usage:
    python tt100k_to_yolo.py <tt100k_root> <dest_root>
"""

import os
import json
import shutil
from PIL import Image

def tt100k_to_yolo(tt_root, dest_root):
    # 1) Prepare output dirs
    out_img = os.path.join(dest_root, "images", "train")
    out_lbl = os.path.join(dest_root, "labels", "train")
    os.makedirs(out_img, exist_ok=True)
    os.makedirs(out_lbl, exist_ok=True)

    offset = 3 + 43   # COCO(3) + GTSRB(43) = 46

    # 2) Load the big JSON once
    json_path = os.path.join(tt_root, "annotations_all.json")
    with open(json_path, 'r', encoding='utf-8') as jf:
        ann = json.load(jf)

    # 3) Build filename → objects list
    img2objects = {}
    for entry in ann.get("imgs", {}).values():
        # entry["path"] e.g. "train/29367.jpg"
        fname = os.path.basename(entry["path"])
        img2objects[fname] = entry.get("objects", [])

    # 4) Load TT100K class names → local indices
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "configs", "tt100k_classes.txt")
    with open(cfg_path, "r", encoding="utf-8") as cf:
        classes = [l.strip() for l in cf if l.strip()]
    class2idx = {cls: i for i, cls in enumerate(classes)}

    # 5) Copy negatives from other/ (empty labels)
    for fn in os.listdir(os.path.join(tt_root, "other")):
        if not fn.lower().endswith((".jpg", ".png")):
            continue
        shutil.copy2(
            os.path.join(tt_root, "other", fn),
            os.path.join(out_img, fn)
        )
        open(os.path.join(out_lbl, fn.rsplit('.',1)[0] + ".txt"), "w").close()

    # 6) Convert train/ images + JSON → YOLO labels
    for fn in os.listdir(os.path.join(tt_root, "train")):
        if not fn.lower().endswith((".jpg", ".png")):
            continue

        src = os.path.join(tt_root, "train", fn)
        dst = os.path.join(out_img, fn)
        shutil.copy2(src, dst)

        # get any objects for this image
        objs = img2objects.get(fn, [])
        label_lines = []

        if objs:
            img_w, img_h = Image.open(dst).size

            for o in objs:
                cls_str = o.get("category")
                bbox   = o.get("bbox", {})
                if cls_str not in class2idx or not bbox:
                    continue

                local_idx = class2idx[cls_str]
                xmin = float(bbox["xmin"])
                ymin = float(bbox["ymin"])
                xmax = float(bbox["xmax"])
                ymax = float(bbox["ymax"])

                bw = xmax - xmin
                bh = ymax - ymin
                cx = xmin + bw/2
                cy = ymin + bh/2

                x_center = cx / img_w
                y_center = cy / img_h
                w_norm   = bw / img_w
                h_norm   = bh / img_h

                global_id = offset + local_idx
                label_lines.append(
                    f"{global_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n"
                )

        # write (possibly empty) label file
        lbl_file = os.path.join(out_lbl, fn.rsplit('.',1)[0] + ".txt")
        with open(lbl_file, "w", encoding="utf-8") as lf:
            lf.writelines(label_lines)

    print("✅ TT100K → YOLO conversion complete.")
    print(f"   Images → {out_img}")
    print(f"   Labels → {out_lbl}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python tt100k_to_yolo.py <tt100k_root> <dest_root>")
        sys.exit(1)

    tt_root   = sys.argv[1]
    dest_root = sys.argv[2]
    tt100k_to_yolo(tt_root, dest_root)