#!/usr/bin/env python3
"""
classifier/Stage1_svm/evaluate_svm.py

Evaluates the trained SVM on your validation split.
"""

import sys
import os

# ─────────────────────────────────────────────────────────────────────────────
# Ensure project root is on PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# ─────────────────────────────────────────────────────────────────────────────

import joblib
from sklearn.metrics import classification_report
from classifier.utils.svm_utils import load_patch_features_labels

# Load model
clf = joblib.load("./models/svm_classifier.pkl")

# Load val split
X_val, y_val = load_patch_features_labels("./data/augmented", split="val")

# Predict and report
y_pred = clf.predict(X_val)
print("=== SVM Classification Report on VAL ===")
print(classification_report(y_val, y_pred))