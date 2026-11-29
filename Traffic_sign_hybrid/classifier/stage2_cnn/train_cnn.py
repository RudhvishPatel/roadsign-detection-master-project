import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision.models import resnet18
from classifier.stage2_cnn.cnn_dataset import PatchDataset

train_dataset = PatchDataset("./data/augmented", train=True)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

model = resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, train_dataset.num_classes)
model = model.cuda()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(10):
    model.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.cuda(), labels.cuda()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "./models/resnet_sign_cnn.pt")
print("CNN model saved.")