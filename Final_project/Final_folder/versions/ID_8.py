import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
from sklearn.multiclass import OneVsRestClassifier
import joblib
import json
from tqdm import tqdm
import math
import random

# ------------------------------
# Transfer Learning: Pre-trained CNN (VGG16)
# ------------------------------
# For further performance improvements, consider fine-tuning this model
# on a traffic sign dataset (e.g., using COCO or a specialized dataset).
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array

# Load VGG16 without the top fully connected layers.
base_model = VGG16(weights='imagenet', include_top=False)
# Use an intermediate layer (e.g., block5_pool) as feature extractor.
cnn_model = Model(inputs=base_model.input, outputs=base_model.get_layer('block5_pool').output)

def get_cnn_features(image):
    """
    Extract CNN features from a region by resizing to 224x224 (VGG16 input size).
    """
    image_resized = cv2.resize(image, (224, 224))
    image_array = img_to_array(image_resized)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)
    features = cnn_model.predict(image_array)
    return features.flatten()

# ------------------------------
# Hybrid Feature Extraction: HOG + CNN + LBP
# ------------------------------
def extract_hybrid_features(img):
    """
    Extract hybrid features from an image patch.
    - Resize to 32x32 for traditional features.
    - Compute HOG features from grayscale.
    - Compute CNN features from the original ROI.
    - Compute LBP histogram.
    Concatenate all features into one descriptor.
    """
    # Resize for traditional features extraction
    roi_resized = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
    # HOG features
    hog_features, _ = hog(gray, orientations=6, pixels_per_cell=(4, 4),
                          cells_per_block=(4, 4), visualize=True, transform_sqrt=True)
    # CNN features from the original ROI (using full resolution)
    cnn_features = get_cnn_features(img)
    # LBP features: compute a normalized histogram
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    n_bins = 8 + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins+1), density=True)
    # Concatenate features
    features = np.concatenate([hog_features, cnn_features, hist])
    return features

# ------------------------------
# Adaptive Thresholding & Morphological Operations
# ------------------------------
def adaptive_color_threshold(image):
    """
    Use adaptive thresholding on the V channel combined with fixed color ranges
    for blue/red/yellow. Then apply morphological opening/closing.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Adaptive thresholding on the V channel (adjusts to lighting variations)
    v = hsv[:, :, 2]
    thresh = cv2.adaptiveThreshold(v, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    # Fixed color masks for typical road sign colors.
    mask_blue = cv2.inRange(hsv, (90, 102, 0), (145, 255, 255))
    mask_red = cv2.inRange(hsv, (0, 50, 0), (10, 255, 255)) | cv2.inRange(hsv, (170, 50, 0), (180, 255, 255))
    mask_yellow = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))
    mask_color = mask_blue | mask_red | mask_yellow
    # Combine adaptive threshold and color mask
    mask = cv2.bitwise_and(thresh, mask_color)
    # Apply morphological operations to remove noise.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

# ------------------------------
# Multi-scale: Image Pyramid
# ------------------------------
def image_pyramid(image, scale=1.5, minSize=(64, 64)):
    """
    Generate an image pyramid for multi-scale detection.
    """
    yield image
    while True:
        w = int(image.shape[1] / scale)
        h = int(image.shape[0] / scale)
        if w < minSize[0] or h < minSize[1]:
            break
        image = cv2.resize(image, (w, h))
        yield image

# ------------------------------
# Two-Stage: Selective Search for Region Proposals
# ------------------------------
def selective_search_regions(image):
    """
    Use OpenCV's selective search to generate region proposals.
    """
    try:
        ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    except Exception as e:
        print("Selective search not available. Install opencv-contrib-python.")
        return []
    ss.setBaseImage(image)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()
    regions = []
    for (x, y, w, h) in rects:
        if w * h < 500:  # filter out very small regions
            continue
        regions.append((x, y, w, h))
    return regions

# ------------------------------
# Optional: Specialized Filter for Circular Signs
# ------------------------------
def refine_circular_regions(roi, existing_regions):
    """
    Optionally apply Hough transform to a region if it appears circular.
    This function is a placeholder to show where you could refine candidates.
    """
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_roi, 50, 150)
    circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                               param1=50, param2=30, minRadius=10, maxRadius=100)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for (cx, cy, r) in circles[0, :]:
            # Compute bounding box for the detected circle.
            x = cx - r
            y = cy - r
            w = 2 * r
            h = 2 * r
            existing_regions.append((x, y, w, h))
    return existing_regions

# ------------------------------
# Ensemble Candidate Generation
# ------------------------------
def generate_candidate_regions(image):
    """
    Generate candidate regions using both adaptive thresholding and selective search.
    Optionally, refine with a Hough transform for circular shapes.
    """
    # Candidates from adaptive thresholding & connected components.
    mask = adaptive_color_threshold(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions_mask = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 250 or area > 1500:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        regions_mask.append((x, y, w, h))
    # Candidates from selective search.
    regions_ss = selective_search_regions(image)
    # Optionally, for regions with near-circular aspect, refine using Hough transform.
    all_regions = regions_mask + regions_ss
    refined_regions = []
    for (x, y, w, h) in all_regions:
        aspect = w / float(h) if h != 0 else 0
        roi = image[y:y+h, x:x+w]
        if 0.8 < aspect < 1.2:  # nearly square regions could be circular signs
            refined = refine_circular_regions(roi, [(x, y, w, h)])
            refined_regions.extend(refined)
        else:
            refined_regions.append((x, y, w, h))
    return refined_regions, mask

# ------------------------------
# Non-Maximum Suppression
# ------------------------------
def non_max_suppression(detections, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression (NMS) to filter overlapping detections.
    Each detection is a dict with keys: "bbox" ([x, y, w, h]), "score", "label".
    """
    if len(detections) == 0:
        return []
    boxes = np.array([det["bbox"] for det in detections])
    scores = np.array([det["score"] for det in detections])
    indices = scores.argsort()[::-1]
    keep = []
    while len(indices) > 0:
        i = indices[0]
        keep.append(detections[i])
        ious = []
        boxA = boxes[i]
        for j in indices[1:]:
            boxB = boxes[j]
            xA = max(boxA[0], boxB[0])
            yA = max(boxA[1], boxB[1])
            xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
            yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
            interArea = max(0, xB - xA) * max(0, yB - yA)
            areaA = boxA[2] * boxA[3]
            areaB = boxB[2] * boxB[3]
            unionArea = areaA + areaB - interArea
            iou = interArea / unionArea if unionArea > 0 else 0
            ious.append(iou)
        ious = np.array(ious)
        indices = indices[1:][ious < iou_threshold]
    return keep

# ------------------------------
# Data Augmentation Function
# ------------------------------
def augment_image(image):
    """
    Apply random rotation, scaling, and brightness adjustment.
    """
    angle = random.uniform(-15, 15)
    scale = random.uniform(0.9, 1.1)
    brightness = random.uniform(0.8, 1.2)
    (h, w) = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    rotated = cv2.warpAffine(image, M, (w, h))
    # Adjust brightness in HSV space.
    hsv = cv2.cvtColor(rotated, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = hsv[:, :, 2] * brightness
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    adjusted = cv2.cvtColor(np.uint8(hsv), cv2.COLOR_HSV2BGR)
    return adjusted

# ------------------------------
# Candidate Classification (Testing/Validation)
# ------------------------------
def classify_test_image(image, classifier):
    """
    For each candidate region (from ensemble methods), extract hybrid features and classify.
    Combine classifier confidence with a texture (LBP) measure.
    Apply NMS and visualize the results.
    """
    print("Running candidate detection on test image (ensemble)...")
    candidate_regions, mask = generate_candidate_regions(image)
    print(f"Total candidate regions: {len(candidate_regions)}")
    detections = []
    img_h, img_w = image.shape[:2]
    for (x, y, w, h) in candidate_regions:
        # Ensure region is within image boundaries.
        x = max(0, x)
        y = max(0, y)
        if x + w > img_w:
            w = img_w - x
        if y + h > img_h:
            h = img_h - y
        roi = image[y:y + h, x:x + w]
        if roi.size == 0:
            continue
        # Extract hybrid features.
        feat = extract_hybrid_features(roi)
        feat = feat.reshape(1, -1)
        proba = classifier.predict_proba(feat)[0]
        max_idx = np.argmax(proba)
        pred_label = classifier.classes_[max_idx]
        svm_conf = proba[max_idx]
        # Compute texture confidence using LBP.
        roi_gray = cv2.cvtColor(cv2.resize(roi, (32, 32)), cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(roi_gray, P=8, R=1, method="uniform")
        n_bins = 8 + 2
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins+1), density=True)
        eps = 1e-7
        entropy = -np.sum(hist * np.log(hist + eps))
        norm_entropy = entropy / np.log(n_bins)
        final_confidence = svm_conf * norm_entropy
        detections.append({"bbox": [x, y, w, h], "label": pred_label, "score": final_confidence})
    print(f"Classifier produced {len(detections)} detections.")
    final_detections = non_max_suppression(detections, iou_threshold=0.5)
    print(f"After NMS, {len(final_detections)} detections remain.")
    
    if VISUALIZE:
        plt.figure(figsize=(12, 8))
        plt.subplot(1, 3, 1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Original Image")
        plt.axis('off')
        plt.subplot(1, 3, 2)
        plt.imshow(mask, cmap='gray')
        plt.title("Adaptive Mask")
        plt.axis('off')
        plt.subplot(1, 3, 3)
        vis_img = image.copy()
        for det in final_detections:
            x, y, w, h = det["bbox"]
            cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis_img, f"{det['label']}:{det['score']:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
        plt.title("Detections")
        plt.axis('off')
        plt.show()
    
    result_img = image.copy()
    for det in final_detections:
        x, y, w, h = det["bbox"]
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result_img, f"{det['label']}:{det['score']:.2f}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return result_img, final_detections

# ------------------------------
# Training Data Loading with Data Augmentation
# ------------------------------
def load_training_data_from_annotations(ann_folder, img_folder, annotations_folder, feature_method, augment=False):
    """
    For each annotation, load the image, crop the ROI, resize to 32x32, and extract features.
    Optionally generate additional augmented samples.
    """
    features = []
    labels = []
    ann_files = [f for f in os.listdir(ann_folder) if f.lower().endswith('.json')]
    ann_files.sort()
    total_loaded = 0
    for ann_file in tqdm(ann_files, desc="Loading training annotations"):
        key = os.path.splitext(ann_file)[0]
        annot_path = os.path.join(annotations_folder, ann_file)
        img_path = os.path.join(img_folder, key + '.jpg')
        if not os.path.exists(annot_path) or not os.path.exists(img_path):
            continue
        try:
            with open(annot_path, 'r') as f:
                annot = json.load(f)
        except Exception as e:
            continue
        if "objects" not in annot or len(annot["objects"]) == 0:
            continue
        obj = annot["objects"][0]
        bbox = obj.get("bbox", None)
        if bbox is None:
            continue
        xmin = int(bbox.get("xmin", 0))
        ymin = int(bbox.get("ymin", 0))
        xmax = int(bbox.get("xmax", 0))
        ymax = int(bbox.get("ymax", 0))
        if xmax <= xmin or ymax <= ymin:
            continue
        label = obj.get("label", None)
        if label is None:
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        crop = img[ymin:ymax, xmin:xmax]
        if crop.size == 0:
            continue
        try:
            crop_resized = cv2.resize(crop, (32, 32))
        except Exception as e:
            continue
        if augment:
            # Generate several augmented samples per image.
            for _ in range(3):
                aug_img = augment_image(crop_resized)
                feat = feature_method(aug_img)
                features.append(feat)
                labels.append(label)
                total_loaded += 1
        else:
            feat = feature_method(crop_resized)
            features.append(feat)
            labels.append(label)
            total_loaded += 1
    print(f"Total training objects loaded: {total_loaded}")
    return np.array(features), np.array(labels)

# ------------------------------
# Classifier Training (One-vs-Rest Linear SVM with GridSearch)
# ------------------------------
def train_classifier(X, y):
    """
    Train a classifier using OneVsRest strategy and GridSearch on C.
    """
    print("Starting GridSearch for classifier training...")
    base_svc = SVC(kernel='linear', probability=True, random_state=42)
    ovr_classifier = OneVsRestClassifier(base_svc)
    param_grid = {'estimator__C': [0.1, 1, 10]}
    clf = GridSearchCV(ovr_classifier, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=3)
    clf.fit(X, y)
    print("Best parameters:", clf.best_params_)
    print("Best CV score:", clf.best_score_)
    return clf

def train_classifier_main():
    # Update paths as needed.
    print("Loading training data with augmentation...")
    X_train, y_train = load_training_data_from_annotations(dest_train_ann, dest_train_img, dest_train_ann,
                                                           extract_hybrid_features, augment=True)
    print(f"Loaded {len(X_train)} training samples.")
    classifier = train_classifier(X_train, y_train)
    joblib.dump(classifier, "trained_classifier.pkl")
    return classifier

# ------------------------------
# Testing and Validation Functions
# ------------------------------
def test_classifier(classifier):
    classified_folder = os.path.join(dest_test_img, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    
    test_files = [os.path.splitext(f)[0] for f in os.listdir(dest_test_ann) if f.lower().endswith('.json')]
    for key in test_files:
        img_path = os.path.join(dest_test_img, key + '.jpg')
        image = cv2.imread(img_path)
        if image is None:
            continue
        print(f"Processing test image: {key}")
        result_img, detections = classify_test_image(image, classifier)
        output_path = os.path.join(classified_folder, key + '.jpg')
        cv2.imwrite(output_path, result_img)
        plt.figure()
        plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Test Results for {key}")
        plt.axis('off')
        plt.show()

def validate_classifier(classifier):
    classified_folder = os.path.join(dest_val_img, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    
    val_files = [os.path.splitext(f)[0] for f in os.listdir(dest_val_ann) if f.lower().endswith('.json')]
    for key in val_files:
        img_path = os.path.join(dest_val_img, key + '.jpg')
        image = cv2.imread(img_path)
        if image is None:
            continue
        print(f"Processing validation image: {key}")
        result_img, detections = classify_test_image(image, classifier)
        output_path = os.path.join(classified_folder, key + '.jpg')
        cv2.imwrite(output_path, result_img)
        plt.figure()
        plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Validation Results for {key}")
        plt.axis('off')
        plt.show()

def main():
    classifier = train_classifier_main()
    test_classifier(classifier)
    validate_classifier(classifier)
    print("Processing complete.")

if __name__ == "__main__":
    # Define your data paths before running main()
    # (Ensure these paths are correctly set for your dataset)
    dest_train_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/annotations'
    dest_train_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/images'
    dest_test_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/annotations'
    dest_test_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/images'
    dest_val_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/annotations'
    dest_val_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/images'
    VISUALIZE = True  # Enable visualization
    main()