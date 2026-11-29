# classifier/utils/svm_utils.py

import os
import cv2
from classifier.utils.feature_extractor import extract_hybrid_features

def load_patch_features_labels(folder_path, split='train'):
    """
    Traverses:
      folder_path/
        <class1>/
          split/  ← 'train' or 'val'
        <class2>/
          split/
    Returns X (features) and y (string labels).
    """
    features, labels = [], []
    for cls in sorted(os.listdir(folder_path)):
        cls_split_dir = os.path.join(folder_path, cls, split)
        if not os.path.isdir(cls_split_dir):
            continue
        for fname in os.listdir(cls_split_dir):
            if not fname.lower().endswith(('.jpg','.jpeg','.png')):
                continue
            img = cv2.imread(os.path.join(cls_split_dir, fname))
            if img is None:
                continue
            feat = extract_hybrid_features(img)
            features.append(feat)
            labels.append(cls)
    return features, labels