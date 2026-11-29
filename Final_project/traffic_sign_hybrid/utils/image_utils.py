from ultralytics import YOLO
import os

model_path = "yolov8m.pt"  # or give full path if needed
img_dir = "../data/images/"  # folder of test images
output_dir = "../data/yolo_output/"

os.makedirs(output_dir, exist_ok=True)
model = YOLO(model_path)

results = model(img_dir, save_txt=True, save_conf=True, project=output_dir, name="preds")
print("YOLOv8m detection completed.")