#!/usr/bin/env python3
"""
scripts/evaluate.py

Evaluate traditional detector on combined/test split:
 - Runs `detector/traditional_detector` logic per image
 - Compares predicted vs. ground-truth boxes at IoU>=0.5
 - Computes precision, recall, and F1 per subset and overall
"""
import os
import sys
# Add project root to path so imports resolve
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

"""
scripts/evaluate.py

Evaluate traditional detector on combined/test split:
 - Runs `detector/traditional_detector` logic per image
 - Compares predicted vs. ground-truth boxes at IoU>=0.5
 - Computes precision, recall, and F1 per subset and overall
"""
import os
import cv2
from features.nms_utils import compute_iou
from detector.traditional_detector import detect_image
from tqdm import tqdm

# Configuration
PROJECT_ROOT = os.getcwd()
TEST_IMG_ROOT = os.path.join(PROJECT_ROOT, 'data', 'combined', 'images', 'test')
TEST_LBL_ROOT = os.path.join(PROJECT_ROOT, 'data', 'combined', 'labels', 'test')
IOU_THRESHOLD = 0.5

# Metrics accumulator
total_tp = total_fp = total_fn = 0
subset_metrics = {}

# Iterate over each subset directory (coco_sub, gtsrb, tt100k)
for subset in sorted(os.listdir(TEST_IMG_ROOT)):
    img_dir = os.path.join(TEST_IMG_ROOT, subset)
    lbl_dir = os.path.join(TEST_LBL_ROOT, subset)
    tp = fp = fn = 0

    for fname in tqdm(sorted(os.listdir(img_dir)), desc=f'Evaluating {subset}'):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue
        img_path = os.path.join(img_dir, fname)
        # Load ground-truth boxes
        gt_boxes = []
        label_file = os.path.join(lbl_dir, fname.rsplit('.', 1)[0] + '.txt')
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, cx, cy, w, h = map(float, parts)
                img = cv2.imread(img_path)
                H, W = img.shape[:2]
                x = (cx - w/2) * W
                y = (cy - h/2) * H
                gt_boxes.append([x, y, w * W, h * H])

        # Predict detections
        preds = detect_image(cv2.imread(img_path))
        pred_boxes = [d['bbox'] for d in preds]

        matched = set()
        # Match pred to GT
        for pb in pred_boxes:
            matched_flag = False
            for i, gb in enumerate(gt_boxes):
                if i in matched:
                    continue
                if compute_iou(pb, gb) >= IOU_THRESHOLD:
                    tp += 1
                    matched.add(i)
                    matched_flag = True
                    break
            if not matched_flag:
                fp += 1
        # False negatives
        fn += len(gt_boxes) - len(matched)

    subset_metrics[subset] = (tp, fp, fn)
    total_tp += tp
    total_fp += fp
    total_fn += fn

# Calculate overall metrics
def calc_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    return precision, recall, f1

print("\n=== Per-Subset Metrics ===")
for subset, (tp, fp, fn) in subset_metrics.items():
    p, r, f1 = calc_metrics(tp, fp, fn)
    print(f"{subset}: Precision={p:.3f}, Recall={r:.3f}, F1={f1:.3f}")

print("\n=== Overall Metrics ===")
p, r, f1 = calc_metrics(total_tp, total_fp, total_fn)
print(f"Precision={p:.3f}, Recall={r:.3f}, F1={f1:.3f}")
