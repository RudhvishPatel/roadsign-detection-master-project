import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Comment this if GPU is confirmed to work

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
from tqdm import tqdm

# ─────────────────────────────────────────────
# STEP 1: Set paths and device
# ─────────────────────────────────────────────
INPUT_DIR = "/home/rpate311/cv/data/selected_image"
OUTPUT_DIR = "/home/rpate311/cv/output/detections"
YOLO_WEIGHTS = "yolov8n.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 2: Load YOLO model
# ─────────────────────────────────────────────
model_det = YOLO(YOLO_WEIGHTS)

# ─────────────────────────────────────────────
# STEP 3: Load TrOCR for OCR
# ─────────────────────────────────────────────
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed").to(DEVICE)

# ─────────────────────────────────────────────
# STEP 4: Define OCR function
# ─────────────────────────────────────────────
def perform_ocr(image):
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(DEVICE)
    generated_ids = trocr_model.generate(pixel_values)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return generated_text.strip()

# ─────────────────────────────────────────────
# STEP 5: Main detection and OCR pipeline
# ─────────────────────────────────────────────
def main():
    image_paths = sorted([
        os.path.join(INPUT_DIR, fname)
        for fname in os.listdir(INPUT_DIR)
        if fname.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if not image_paths:
        raise FileNotFoundError(f"No images found in {INPUT_DIR}.")

    for image_path in tqdm(image_paths, desc="Processing images"):
        image = cv2.imread(image_path)
        results = model_det.predict(source=image, imgsz=640, conf=0.3, verbose=False)[0]
        if results is None or results.boxes is None:
            continue

        for i, box in enumerate(results.boxes.xyxy.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            cropped = image[y1:y2, x1:x2]
            cropped_pil = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            text = perform_ocr(cropped_pil)

            base_name = os.path.splitext(os.path.basename(image_path))[0]
            save_path = os.path.join(OUTPUT_DIR, f"{base_name}_det{i}.png")
            cv2.imwrite(save_path, cropped)
            print(f"[{base_name}_det{i}] OCR: {text}")

# ─────────────────────────────────────────────
# STEP 6: Run
# ─────────────────────────────────────────────
main()