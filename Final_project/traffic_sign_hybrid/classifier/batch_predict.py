import os
from PIL import Image
import torch
from torchvision import transforms
from classifier.resnet_gtsrb import load_model  # assumes this loads the model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(weights_path="../resnet_weights/resnet18_gtsrb_trained.pth")
model.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, pred = output.max(1)
    return pred.item()

def batch_predict(cropped_folder):
    predictions = {}
    for file in os.listdir(cropped_folder):
        if file.endswith(".png"):
            path = os.path.join(cropped_folder, file)
            predictions[file] = predict_image(path)
    return predictions