#!/usr/bin/env python3
import os
import random
import shutil

# Base combined directory
BASE_DIR = os.path.join(os.getcwd(), "data", "combined")

# Sources to split
SOURCES = ['coco_sub', 'gtsrb', 'tt100k']

for src in SOURCES:
    val_img_dir = os.path.join(BASE_DIR, 'images', 'val', src)
    val_lbl_dir = os.path.join(BASE_DIR, 'labels', 'val', src)
    test_img_dir = os.path.join(BASE_DIR, 'images', 'test', src)
    test_lbl_dir = os.path.join(BASE_DIR, 'labels', 'test', src)

    os.makedirs(test_img_dir, exist_ok=True)
    os.makedirs(test_lbl_dir, exist_ok=True)

    # List only image files
    files = [f for f in os.listdir(val_img_dir) 
             if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    n_total = len(files)

    if n_total == 0:
        print(f"⚠️  Skipping {src} — no files in val/")
        continue

    # Compute 10% of the set, at least 1, but no more than available
    n_sample = int(0.1 * n_total)
    n_sample = max(1, n_sample)
    n_sample = min(n_sample, n_total)

    test_samples = random.sample(files, n_sample)

    for fname in test_samples:
        base = os.path.splitext(fname)[0]
        # Move image
        shutil.move(os.path.join(val_img_dir, fname),
                    os.path.join(test_img_dir, fname))
        # Move label (if exists)
        lbl_file = f"{base}.txt"
        src_lbl = os.path.join(val_lbl_dir, lbl_file)
        dst_lbl = os.path.join(test_lbl_dir, lbl_file)
        if os.path.exists(src_lbl):
            shutil.move(src_lbl, dst_lbl)
        else:
            open(dst_lbl, "w").close()

    print(f"✅ Moved {len(test_samples)} files from {src} val → test")