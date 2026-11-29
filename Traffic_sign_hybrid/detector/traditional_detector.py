#!/usr/bin/env python3
"""
detector/traditional_detector.py

Runs:
  - Multi-scale image pyramid
  - Adaptive color thresholding → candidate regions
  - Soft-NMS
  - DBSCAN merging
Draws boxes on input images and writes to output folder.
"""

import os
import cv2
from tqdm import tqdm
from features.extract_hybrid import (
    image_pyramid,
    generate_candidate_regions,
    soft_nms,
    merge_clusters
)
import yaml

# — Load config —
CFG = yaml.safe_load(open("detector/detector_config.yaml", "r"))
INPUT_DIR  = CFG["input_dir"]
OUTPUT_DIR = CFG["output_dir"]
os.makedirs(OUTPUT_DIR, exist_ok=True)

def detect_image(image):
    all_dets = []
    # 1) Multi-scale candidate generation
    for scaled, scale in image_pyramid(image):
        regs = generate_candidate_regions(scaled)
        for (x, y, w, h) in regs:
            x0, y0 = int(x/scale), int(y/scale)
            w0, h0 = int(w/scale), int(h/scale)
            all_dets.append({"bbox":[x0,y0,w0,h0], "score":1.0})

    # 2) Soft-NMS
    nmsed = soft_nms(all_dets,
                     iou_threshold=CFG["nms_iou_thresh"],
                     sigma=CFG["nms_sigma"],
                     score_thresh=CFG["nms_score_thresh"])

    # 3) DBSCAN merging
    merged = merge_clusters(nmsed,
                            eps=CFG["dbscan_eps"],
                            min_samples=CFG["dbscan_min_samples"])
    return merged

def visualize_and_save(img_path, detections):
    img = cv2.imread(img_path)
    for d in detections:
        x,y,w,h = d["bbox"]
        cv2.rectangle(img, (x,y), (x+w,y+h),
                      CFG["draw_color"], CFG["draw_thickness"])
    fname = os.path.basename(img_path)
    cv2.imwrite(os.path.join(OUTPUT_DIR, fname), img)

if __name__ == "__main__":
    for fname in tqdm(os.listdir(INPUT_DIR), desc="Detecting"):
        if not fname.lower().endswith(('.jpg','.png')):
            continue
        path = os.path.join(INPUT_DIR, fname)
        dets = detect_image(cv2.imread(path))
        visualize_and_save(path, dets)
    print(f"✅ Detections written to {OUTPUT_DIR}")