#!/usr/bin/env python3
"""
classifier/Stage1_svm/train_svm.py

Trains the Stage-1 SVM on your augmented patches.
"""

import sys
import os

# ─────────────────────────────────────────────────────────────────────────────
# Ensure that 'Traffic_sign_hybrid' (project root) is on PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# ─────────────────────────────────────────────────────────────────────────────

import joblib
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from classifier.utils.svm_utils import load_patch_features_labels

# Load features & labels from your data/augmented/<class>/train folders
X, y = load_patch_features_labels("./data/augmented", split="train")

# Build and search over SVM
clf = GridSearchCV(
    SVC(kernel="linear", probability=True),
    param_grid={"C": [0.1, 1, 10]},
    scoring="accuracy",
    cv=5
)
clf.fit(X, y)

# Save best estimator
os.makedirs("./models", exist_ok=True)
joblib.dump(clf.best_estimator_, "./models/svm_classifier.pkl")
print("✅ SVM model saved to ./models/svm_classifier.pkl")