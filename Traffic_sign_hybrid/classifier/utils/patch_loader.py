# classifier/utils/patch_loader.py

import os
import cv2
from classifier.utils.feature_extractor import extract_hybrid_features

def load_patch_features_labels(base_folder, splits=('train',)):
    """
    Walk through base_folder/{dataset}/{split}/{class} and return:
      X: list of feature vectors, y: list of class names.
    splits: tuple of ['train','val','test'] you want to include.
    """
    features, labels = [], []
    for dataset in sorted(os.listdir(base_folder)):
        dataset_dir = os.path.join(base_folder, dataset)
        if not os.path.isdir(dataset_dir):
            continue
        for split in splits:
            split_dir = os.path.join(dataset_dir, split)
            if not os.path.isdir(split_dir):
                continue
            for cls in sorted(os.listdir(split_dir)):
                cls_dir = os.path.join(split_dir, cls)
                if not os.path.isdir(cls_dir):
                    continue
                for fname in os.listdir(cls_dir):
                    if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                        continue
                    img_path = os.path.join(cls_dir, fname)
                    img = cv2.imread(img_path)
                    feat = extract_hybrid_features(img)
                    features.append(feat)
                    labels.append(cls)
    return features, labels