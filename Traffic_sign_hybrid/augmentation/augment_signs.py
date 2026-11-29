#!/usr/bin/env python3
# augmentation/augment_signs.py

import os
import cv2
from imgaug import augmenters as iaa
from tqdm import tqdm

# Config
INPUT_ROOT  = "./data/patches_small_signs"
OUTPUT_ROOT = "./data/augmented"
NUM_AUGS    = 5

# Define your augmentation pipeline
augmenters = iaa.Sequential([
    iaa.Fliplr(0.5),
    iaa.Affine(scale=(0.9,1.1), rotate=(-10,10), shear=(-5,5)),
    iaa.GaussianBlur((0,1.0)),
    iaa.AdditiveGaussianNoise(scale=(5,20)),
    iaa.Multiply((0.8,1.2)),
    iaa.LinearContrast((0.75,1.5))
])

def augment_folder(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    files = [f for f in os.listdir(src_dir)
             if f.lower().endswith(('.png','.jpg','.jpeg'))]
    if not files:
        return
    images, names = [], []
    for fname in files:
        img = cv2.imread(os.path.join(src_dir, fname))
        if img is None:
            continue
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        names.append(os.path.splitext(fname)[0])
    for i in range(NUM_AUGS):
        auged = augmenters(images=images)
        for name, aug in zip(names, auged):
            out_rgb = aug
            out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(dst_dir, f"{name}_aug{i}.jpg"), out_bgr)

def main():
    for subset in os.listdir(INPUT_ROOT):
        subset_src = os.path.join(INPUT_ROOT, subset)
        if not os.path.isdir(subset_src):
            continue
        for split in ["train","val","test"]:
            src = os.path.join(subset_src, split)
            dst = os.path.join(OUTPUT_ROOT, subset, split)
            print(f"Augmenting {subset}/{split}: ", end="")
            augment_folder(src, dst)
            count = len(os.listdir(dst)) if os.path.isdir(dst) else 0
            print(f"{count} outputs")

if __name__ == "__main__":
    main()