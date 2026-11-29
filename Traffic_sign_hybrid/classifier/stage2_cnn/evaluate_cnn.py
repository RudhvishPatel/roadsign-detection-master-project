import torch
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from sklearn.metrics import classification_report
from classifier.stage2_cnn.cnn_dataset import PatchDataset

model = resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 43)  # Adjust if needed
model.load_state_dict(torch.load("./models/resnet_sign_cnn.pt"))
model.eval()
model = model.cuda()

dataset = PatchDataset("./data/augmented", train=False)
dataloader = DataLoader(dataset, batch_size=32)

all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in dataloader:
        imgs = imgs.cuda()
        outputs = model(imgs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds))