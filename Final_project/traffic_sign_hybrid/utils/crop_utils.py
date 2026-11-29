import os
import cv2

def yolo_to_xyxy(line, img_width, img_height):
    cls, x_center, y_center, w, h = map(float, line.strip().split())
    x1 = int((x_center - w / 2) * img_width)
    y1 = int((y_center - h / 2) * img_height)
    x2 = int((x_center + w / 2) * img_width)
    y2 = int((y_center + h / 2) * img_height)
    return x1, y1, x2, y2

def crop_and_save(img_path, label_path, save_dir, resize=(64, 64)):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    base = os.path.splitext(os.path.basename(img_path))[0]

    with open(label_path, 'r') as f:
        for i, line in enumerate(f.readlines()):
            x1, y1, x2, y2 = yolo_to_xyxy(line, w, h)
            cropped = img[y1:y2, x1:x2]
            resized = cv2.resize(cropped, resize)
            cv2.imwrite(os.path.join(save_dir, f"{base}_{i}.png"), resized)