# traffic_sign_hybrid/main.py

import os
import cv2
import yaml
import numpy as np
import torch
import joblib

from utils.logging import setup_logging, logger
from utils.nms import non_max_suppression
from utils.visualize import draw_boxes

from preprocessor.denoise import denoise_classical, denoise_with_model
from preprocessor.normalize import normalize_image

from detector.yolov8_detector import YOLOv8Detector
from classifier.resnet_gtsrb import ResNetGTSRB
from features.extract_hybrid import extract_hybrid_features


def load_config(config_path: str):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config("configs/params.yaml")
    setup_logging()

    os.makedirs(cfg['output_dir'], exist_ok=True)

    # Preprocessing config
    apply_hist_eq = cfg['normalize']['apply_hist_eq']
    apply_cs = cfg['normalize']['apply_contrast_stretch']
    denoise_method = cfg['denoise']['method']
    denoise_model_path = cfg['denoise']['model_path']

    denoiser_model = None
    if denoise_method == "model" and denoise_model_path:
        denoiser_model = torch.load(denoise_model_path)

    # Load hybrid-feature SVM filter
    svm_filter = joblib.load(cfg['classifier']['svm_hybrid']['pkl_path'])

    # Detection (YOLOv8)
    detector = YOLOv8Detector(
        model_path=cfg['detector']['yolov8']['model_path'],
        conf_threshold=cfg['detector']['yolov8']['conf_threshold']
    )

    # Classification (ResNet)
    classifier = ResNetGTSRB(
        checkpoint_path=cfg['classifier']['resnet_gtsrb']['checkpoint_path'],
        device=cfg['device']
    )
    with open(cfg['gtsrb_classes_file'], 'r') as f:
        class_names = [line.strip() for line in f]

    img_dir = cfg['input_images_dir']
    for img_name in os.listdir(img_dir):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(img_dir, img_name)
        image = cv2.imread(img_path)
        if image is None:
            logger.warning(f"Could not read {img_path}")
            continue

        logger.info(f"Processing {img_name}")

        # Step 1: Denoise
        if denoise_method == "classical":
            image_denoised = denoise_classical(image)
        elif denoise_method == "model":
            image_denoised = denoise_with_model(image, denoiser_model)
        else:
            image_denoised = image

        # Step 2: Normalize
        if apply_hist_eq or apply_cs:
            image_pre = normalize_image(image_denoised)
        else:
            image_pre = image_denoised

        # Step 3: Detect signs
        detections = detector.detect(image_pre)

        # Step 3.1: Filter by aspect-ratio and area
        filtered_detections = []
        h_img, w_img = image_pre.shape[:2]
        for det in detections:
            x1, y1, x2, y2, score, cls_id = det
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = width / height if height != 0 else 0

            if 0.6 <= aspect_ratio <= 1.5 and 500 <= area <= 15000:
                filtered_detections.append(det)
            else:
                logger.debug(f"Rejected box @ {x1,y1,x2,y2} — AR={aspect_ratio:.2f}, Area={area}")

        # Step 4: Apply NMS
        detections_nms = non_max_suppression(filtered_detections, iou_threshold=cfg['nms_iou_threshold'])

        # Step 5: Hybrid Feature Filtering + ResNet
        final_boxes = []
        for (x1, y1, x2, y2, score, _) in detections_nms:
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            crop = image_pre[y1:y2, x1:x2]

            if crop.size == 0:
                logger.warning(f"Invalid crop at {x1,y1,x2,y2}")
                continue

            try:
                hybrid_feat = extract_hybrid_features(crop)
                is_sign = svm_filter.predict([hybrid_feat])[0] != 'background'
            except Exception as e:
                logger.warning(f"Hybrid filtering failed: {e}")
                continue

            if not is_sign:
                logger.debug(f"Rejected by SVM at {x1,y1,x2,y2}")
                continue

            cls_id, cls_conf = classifier.classify(crop)
            if cls_conf >= cfg['classifier']['resnet_gtsrb']['conf_threshold']:
                final_boxes.append((x1, y1, x2, y2, cls_conf, cls_id))
            else:
                logger.debug(f"Low-conf ({cls_conf:.2f}) for crop at {x1,y1,x2,y2}")

        # Step 6: Annotate and save
        annotated = draw_boxes(image.copy(), final_boxes, class_names)
        out_path = os.path.join(cfg['output_dir'], img_name)
        cv2.imwrite(out_path, annotated)

        logger.info(f"Saved annotated image to {out_path}")


if __name__ == "__main__":
    main()