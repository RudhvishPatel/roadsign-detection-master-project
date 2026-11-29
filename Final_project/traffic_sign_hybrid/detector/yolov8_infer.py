from ultralytics import YOLO
import os

model_path = "../yolov8_weights/yolov8m.pt"
img_dir = "../data/test_images"  # put your test images here
output_dir = "../output/yolo_output"

os.makedirs(output_dir, exist_ok=True)

model = YOLO(model_path)
results = model(img_dir, save=True, save_txt=True, project=output_dir, name="results")

print("YOLOv8m inference completed.")