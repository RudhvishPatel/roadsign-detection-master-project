# traffic_sign_hybrid/classifier/gtsrb_dataset.py

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import numpy as np

class GTSRBDataset(Dataset):
    def __init__(self, images_list, labels_list, transform=None):
        """
        images_list: list of NumPy arrays (H×W×3)
        labels_list: 1D NumPy array of ints (0–42)
        transform: torchvision transformations to apply (resize, normalize, etc.)
        """
        self.images = images_list
        self.labels = labels_list
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]  # NumPy array (H×W×3) in [0,1] or [0,255]
        label = int(self.labels[idx])
        # Convert NumPy→PIL Image so that torchvision transforms will accept it
        from PIL import Image
        img = Image.fromarray((img * 255).astype(np.uint8)) if img.max() <= 1.0 else Image.fromarray(img.astype(np.uint8))

        if self.transform is not None:
            img = self.transform(img)

        return img, label