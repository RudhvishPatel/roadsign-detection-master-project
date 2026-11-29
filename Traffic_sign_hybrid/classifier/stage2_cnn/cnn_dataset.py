# classifier/stage2_cnn/cnn_dataset.py

import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class PatchDataset(Dataset):
    def __init__(self, root_dir, train=True):
        self.root_dir = root_dir
        self.image_paths = []
        self.labels = []
        self.label_map = {}
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor()
        ])
        self._load(train)

    def _load(self, train):
        split = "train" if train else "val"
        classes = sorted(os.listdir(self.root_dir))
        for idx, cls in enumerate(classes):
            cls_split_dir = os.path.join(self.root_dir, cls, split)
            if not os.path.isdir(cls_split_dir):
                continue
            self.label_map[cls] = idx
            for img_file in os.listdir(cls_split_dir):
                if not img_file.lower().endswith(('.jpg','.jpeg','.png')):
                    continue
                self.image_paths.append(os.path.join(cls_split_dir, img_file))
                self.labels.append(idx)
        self.num_classes = len(self.label_map)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = self.labels[idx]
        return img, torch.tensor(label)