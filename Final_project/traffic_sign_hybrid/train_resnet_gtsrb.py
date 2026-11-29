# train_resnet18_gtsrb.py

import os
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import models, transforms
from PIL import Image

# Import the GTSRB loader (make sure readTrafficSigns.py is in this same directory)
from readTrafficSigns import readTrafficSigns

# --------------------------------------------------------------------------------
# 1) Hyperparameters & Paths
# --------------------------------------------------------------------------------
GTSRB_TRAIN_PATH = "./GTSRB/Training"   # path to the GTSRB training folder
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 64
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.1   # 10% of training data used for validation

RESNET_SAVE_DIR = "resnet_weights"
RESNET_SAVE_PATH = os.path.join(RESNET_SAVE_DIR, "resnet18_gtsrb_trained.pth")

# GTSRB mean and std (precomputed)
GTSRB_MEAN = [0.3403, 0.3121, 0.3214]
GTSRB_STD  = [0.2724, 0.2608, 0.2669]

# --------------------------------------------------------------------------------
# 2) Custom Dataset Wrapper
# --------------------------------------------------------------------------------
class GTSRBDataset(torch.utils.data.Dataset):
    def __init__(self, images_list, labels_list, transform=None):
        """
        images_list: list of NumPy arrays (H×W×3), each holds one PPM image
        labels_list: 1D NumPy array or Python list of ints (0–42)
        transform: torchvision transform to apply (to resize + tensor + normalize)
        """
        self.images = images_list
        self.labels = labels_list
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Read the NumPy array (values in [0,255] since plt.imread returns float in [0,1] or uint8)
        img_np = self.images[idx]
        label = int(self.labels[idx])

        # Convert NumPy to PIL Image for torchvision transforms
        # If plt.imread returned floats in [0,1], we multiply by 255
        if img_np.dtype != np.uint8:
            img_np = (img_np * 255).astype(np.uint8)
        img_pil = Image.fromarray(img_np)

        if self.transform:
            img_tensor = self.transform(img_pil)
        else:
            # Fallback: convert to tensor only
            from torchvision.transforms import ToTensor
            img_tensor = ToTensor()(img_pil)

        return img_tensor, label

# --------------------------------------------------------------------------------
# 3) Main Training Function
# --------------------------------------------------------------------------------
def main():
    # 3.1) Create directories if they don’t exist
    os.makedirs(RESNET_SAVE_DIR, exist_ok=True)

    # 3.2) Load GTSRB training data (images are NumPy arrays; labels are strings "0"–"42")
    print("Reading GTSRB training data from:", GTSRB_TRAIN_PATH)
    images_list, labels_str_list = readTrafficSigns(GTSRB_TRAIN_PATH)
    labels = np.array([int(lbl) for lbl in labels_str_list], dtype=np.int64)
    print(f"Total images loaded: {len(images_list)}, Total labels: {len(labels)}")

    # 3.3) Define transforms: resize to 32×32, convert to tensor, normalize
    train_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=GTSRB_MEAN, std=GTSRB_STD),
    ])

    # 3.4) Create full Dataset
    full_dataset = GTSRBDataset(images_list, labels, transform=train_transform)

    # 3.5) Split into training and validation
    val_size = int(len(full_dataset) * VALIDATION_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    print(f"Training samples: {train_size}, Validation samples: {val_size}")

    # 3.6) Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 3.7) Build ResNet18 and replace final fc
    print("Building ResNet18 model...")
    model = models.resnet18(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 43)  # 43 classes in GTSRB
    model = model.to(DEVICE)

    # 3.8) Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 3.9) Training Loop
    best_val_acc = 0.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, lbls in train_loader:
            imgs = imgs.to(DEVICE)
            lbls = lbls.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)               # shape: [batch_size, 43]
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)

        train_loss = running_loss / train_size
        train_acc  = correct / total * 100.0

        # 3.10) Validation step
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(DEVICE)
                lbls = lbls.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, lbls)

                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == lbls).sum().item()
                val_total += lbls.size(0)

        val_loss_epoch = val_loss / val_size
        val_acc_epoch  = val_correct / val_total * 100.0

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]  "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%  "
              f"Val Loss: {val_loss_epoch:.4f}, Val Acc: {val_acc_epoch:.2f}%")

        # 3.11) Save best checkpoint
        if val_acc_epoch > best_val_acc:
            best_val_acc = val_acc_epoch
            torch.save(model.state_dict(), RESNET_SAVE_PATH)
            print(f"  -> New best validation accuracy ({best_val_acc:.2f}%). Model saved to {RESNET_SAVE_PATH}")

    print("Training complete.")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Final model checkpoint at: {RESNET_SAVE_PATH}")


if __name__ == "__main__":
    main()