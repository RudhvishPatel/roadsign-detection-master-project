# augmentation/preview_augmented.py

import matplotlib.pyplot as plt
import cv2
import os

AUG_DIR = "./data/augmented"
sample_files = sorted([f for f in os.listdir(AUG_DIR) if f.endswith(".jpg")])[:16]

plt.figure(figsize=(12, 12))
for idx, fname in enumerate(sample_files):
    img = cv2.imread(os.path.join(AUG_DIR, fname))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(4, 4, idx + 1)
    plt.imshow(img)
    plt.title(fname, fontsize=8)
    plt.axis('off')

plt.tight_layout()
plt.show()