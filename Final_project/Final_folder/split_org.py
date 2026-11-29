import os
import glob
import shutil
import random

# --- Input directory ---
IMG_DIR = '/home/rpate311/cv/data/selected_image'
ANN_DIR = '/home/rpate311/cv/data/selected_annotations'

# --- Output base directory ---
OUT_DIR = '/home/rpate311/cv/data/dataset_split'
os.makedirs(OUT_DIR, exist_ok=True)

# --- Prepare output folders ---
splits = ['train', 'val', 'test']
for split in splits:
    os.makedirs(os.path.join(OUT_DIR, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, split, 'annotations'), exist_ok=True)

# --- Collect and shuffle files ---
images = sorted(glob.glob(os.path.join(IMG_DIR, '*.jpg')))
random.seed(42)
random.shuffle(images)

# --- Split sizes ---
train_split = 800
val_split = 200
test_split = 200

# --- Split logic ---
for i, img_path in enumerate(images[:train_split + val_split + test_split]):
    img_name = os.path.basename(img_path)
    json_name = img_name.replace('.jpg', '.json')
    json_path = os.path.join(ANN_DIR, json_name)

    if i < train_split:
        split = 'train'
    elif i < train_split + val_split:
        split = 'val'
    else:
        split = 'test'

    shutil.copy(img_path, os.path.join(OUT_DIR, split, 'images', img_name))
    if os.path.exists(json_path):
        shutil.copy(json_path, os.path.join(OUT_DIR, split, 'annotations', json_name))
    else:
        print(f"[WARNING] Missing annotation: {json_path}")