# detect_and_classify.py

import os
import torch
from torchvision import models, transforms
from PIL import Image
import cv2
from ultralytics import YOLO

# Paths
YOLO_MODEL_PATH = 'yolov8_weights/yolov8n.pt'
RESNET_MODEL_PATH = 'resnet_weights/resnet50_traffic.pth'
IMAGE_FOLDER = 'road_sign_images'
OUTPUT_FOLDER = 'output'

# Make output directory
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load YOLOv8 model
yolo_model = YOLO(YOLO_MODEL_PATH)

# Load ResNet50 model
resnet = models.resnet50(pretrained=False)
resnet.fc = torch.nn.Linear(resnet.fc.in_features, NUM_CLASSES)  # Replace NUM_CLASSES
resnet.load_state_dict(torch.load(RESNET_MODEL_PATH))
resnet.eval()

# Image preprocessing for ResNet
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Replace with your label mapping
class_names = ['Speed Limit', 'Stop', 'Yield', 'No Entry', 'Pedestrian Crossing', 'Turn Left', 'Turn Right', ...]

def classify_sign(cropped_img):
    image = Image.fromarray(cropped_img)
    input_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        output = resnet(input_tensor)
        _, predicted = torch.max(output, 1)
    return class_names[predicted.item()]

def run_pipeline():
    for file_name in os.listdir(IMAGE_FOLDER):
        if not file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        img_path = os.path.join(IMAGE_FOLDER, file_name)
        img = cv2.imread(img_path)
        results = yolo_model(img_path)

        for box in results[0].boxes.xyxy:
            x1, y1, x2, y2 = map(int, box[:4])
            cropped = img[y1:y2, x1:x2]
            label = classify_sign(cropped)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        out_path = os.path.join(OUTPUT_FOLDER, file_name)
        cv2.imwrite(out_path, img)
        print(f"Processed: {file_name}")

if __name__ == '__main__':
    run_pipeline()