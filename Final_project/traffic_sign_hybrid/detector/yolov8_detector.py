# traffic_sign_hybrid/detector/yolov8_detector.py

import cv2
import torch
from ultralytics import YOLO
import numpy as np

class YOLOv8Detector:
    def __init__(self, model_path: str, conf_threshold: float = 0.4):
        """
        Initialize YOLOv8 detector.
        model_path: path to .pt file (e.g., yolov8n.pt or your custom).
        conf_threshold: minimum confidence to keep a detection.
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect(self, image: np.ndarray) -> list:
        """
        Run inference on an image (np.ndarray).
        Returns a list of detections: each is (x1, y1, x2, y2, confidence, class_id).
        """
        # The YOLOv8 .predict() interface accepts file paths or numpy arrays.
        results = self.model(image)
        boxes = []
        # results[0].boxes.xyxy: tensor of shape [N, 4]
        # results[0].boxes.conf: tensor of shape [N]
        # results[0].boxes.cls: tensor of shape [N]
        for box, conf, cls in zip(results[0].boxes.xyxy, results[0].boxes.conf, results[0].boxes.cls):
            score = float(conf)
            if score < self.conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.tolist())
            class_id = int(cls.item())
            boxes.append((x1, y1, x2, y2, score, class_id))
        return boxes

if __name__ == "__main__":
    # Quick test
    import os
    from utils.visualize import draw_boxes

    detector = YOLOv8Detector(model_path="yolov8_weights/yolov8n.pt", conf_threshold=0.5)
    test_img = cv2.imread("road_sign_images/sample.jpg")
    dets = detector.detect(test_img)
    output = draw_boxes(test_img.copy(), dets, ["class0", "class1", "..."])
    cv2.imwrite("output/yolo_test.jpg", output)