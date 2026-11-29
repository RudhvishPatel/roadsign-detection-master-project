#!/usr/bin/env python3
import os, random, shutil, cv2
from tqdm import tqdm

# === CONFIG ===
PROJECT_ROOT  = "/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Traffic_sign_hybrid"
SRC_RAW       = os.path.join(PROJECT_ROOT, "data", "GTSRB", "Training")
COMBINED_DIR  = os.path.join(PROJECT_ROOT, "data", "combined")

# Output dirs
OUT_IMGS = {
    "train": os.path.join(COMBINED_DIR, "images", "train", "gtsrb"),
    "val":   os.path.join(COMBINED_DIR, "images", "val",   "gtsrb"),
    "test":  os.path.join(COMBINED_DIR, "images", "test",  "gtsrb"),
}
OUT_LBLS = {
    "train": os.path.join(COMBINED_DIR, "labels", "train", "gtsrb"),
    "val":   os.path.join(COMBINED_DIR, "labels", "val",   "gtsrb"),
    "test":  os.path.join(COMBINED_DIR, "labels", "test",  "gtsrb"),
}

for d in list(OUT_IMGS.values()) + list(OUT_LBLS.values()):
    os.makedirs(d, exist_ok=True)

# Gather all image files
all_files = []
for cls in os.listdir(SRC_RAW):
    cls_dir = os.path.join(SRC_RAW, cls)
    if not os.path.isdir(cls_dir): continue
    for f in os.listdir(cls_dir):
        if f.lower().endswith((".ppm", ".jpg", ".png")):
            all_files.append((cls, f))

random.shuffle(all_files)
n = len(all_files)
n_val  = max(1, int(0.1 * n))
n_test = max(1, int(0.1 * n))
# allocate splits
splits = (["val"] * n_val +
          ["test"] * n_test +
          ["train"] * (n - n_val - n_test))
assert len(splits) == n

for (cls, fname), split in tqdm(zip(all_files, splits), total=n, desc="GTSRB split"):
    src_img = os.path.join(SRC_RAW, cls, fname)
    # Read and save as JPEG
    im = cv2.imread(src_img)
    base = os.path.splitext(fname)[0]
    out_name = f"{cls}_{base}.jpg"
    dst_img = os.path.join(OUT_IMGS[split], out_name)
    cv2.imwrite(dst_img, im)

    # Create full-frame YOLO label
    h, w = im.shape[:2]
    cx, cy, rw, rh = 0.5, 0.5, 1.0, 1.0
    lbl_path = os.path.join(OUT_LBLS[split], out_name.replace(".jpg", ".txt"))
    with open(lbl_path, "w") as f:
        f.write(f"{cls} {cx} {cy} {rw} {rh}\n")

print("✅ GTSRB combined split complete.")