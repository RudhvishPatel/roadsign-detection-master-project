"""
gtsrb_to_yolo.py
─────────────────────────────────────────────────────────────────────────
Convert the GTSRB training set into YOLO format.  Each local GTSRB class_id
is remapped to global YOLO ID = (local_gtsrb_id + 3).

Usage:
    python gtsrb_to_yolo.py <gtsrb_root> <dest_root>
"""

import os
import csv
import shutil
from PIL import Image

def gtsrb_to_yolo(gtsrb_root, dest_root):
    # Create destination directories
    train_img_out = os.path.join(dest_root, "images", "train")
    train_lbl_out = os.path.join(dest_root, "labels", "train")
    os.makedirs(train_img_out, exist_ok=True)
    os.makedirs(train_lbl_out, exist_ok=True)

    # The offset is 3 because COCO's 3 classes occupy IDs 0,1,2
    offset = 3

    # Loop over each class folder 00000–00042
    for class_folder in sorted(os.listdir(gtsrb_root)):
        class_dir = os.path.join(gtsrb_root, class_folder)
        if not os.path.isdir(class_dir):
            continue

        # Read the GT CSV file (e.g. GT-00000.csv)
        gt_csv = os.path.join(class_dir, f"GT-{class_folder}.csv")
        with open(gt_csv, "r") as f:
            reader = csv.reader(f, delimiter=';')
            next(reader)  # skip header

            for row in reader:
                # Filename, Width, Height, Roi.x1, Roi.y1, Roi.x2, Roi.y2, ClassId
                filename = row[0]
                img_w = int(row[1])
                img_h = int(row[2])
                x1 = int(row[3])
                y1 = int(row[4])
                x2 = int(row[5])
                y2 = int(row[6])
                local_cls = int(row[7])

                # Normalize to YOLO center / width / height
                box_w = x2 - x1
                box_h = y2 - y1
                xc = (x1 + box_w / 2) / img_w
                yc = (y1 + box_h / 2) / img_h
                w_norm = box_w / img_w
                h_norm = box_h / img_h

                # Convert image path (.ppm) to .jpg in output
                src_img = os.path.join(class_dir, filename)
                dst_img = os.path.join(train_img_out, filename.replace(".ppm", ".jpg"))

                # Convert .ppm → .jpg (PIL)
                with Image.open(src_img) as im:
                    rgb = im.convert("RGB")
                    rgb.save(dst_img, "JPEG")

                # Write YOLO label
                global_id = offset + local_cls
                lbl_name = filename.replace(".ppm", ".txt")
                lbl_path = os.path.join(train_lbl_out, lbl_name)
                with open(lbl_path, "w") as lf:
                    lf.write(f"{global_id} {xc:.6f} {yc:.6f} {w_norm:.6f} {h_norm:.6f}\n")

    print("GTSRB → YOLO conversion complete.")
    print(f"Wrote images to {train_img_out}")
    print(f"Wrote labels to {train_lbl_out}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python gtsrb_to_yolo.py <gtsrb_root> <dest_root>")
        sys.exit(1)
    gtsrb_root = sys.argv[1]
    dest_root = sys.argv[2]
    gtsrb_to_yolo(gtsrb_root, dest_root)