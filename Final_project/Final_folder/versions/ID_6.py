import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
import joblib
import json
from tqdm import tqdm
import math

VISUALIZE = True  # Set to True to display intermediate visualizations

#############################################
# PART 1: Paths Setup
#############################################

# Training folders
dest_train_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/annotations'
dest_train_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/images'

# Testing folders
dest_test_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/annotations'
dest_test_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/images'

# Validation folders
dest_val_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/annotations'
dest_val_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/images'
#############################################
# PART 2: Preprocessing & Feature Extraction
#############################################

def preprocess_image(img):
    """
    Preprocess image: resize to 64x64, apply Gaussian and median filtering,
    and convert to HSV and enhanced grayscale (via CLAHE).
    Returns HSV, enhanced grayscale, and resized image.
    """
    img_resized = cv2.resize(img, (64, 64))
    img_blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_med = cv2.medianBlur(img_blur, 5)
    hsv = cv2.cvtColor(img_med, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_med, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_enh = clahe.apply(gray)
    return hsv, gray_enh, img_resized

def extract_features(img_hsv, img_gray):
    """
    Extract HOG features from the enhanced grayscale image.
    """
    features, _ = hog(img_gray, orientations=6, pixels_per_cell=(4,4),
                      cells_per_block=(4,4), visualize=True, transform_sqrt=True)
    return features

def compute_texture_confidence(gray):
    """
    Compute a texture-based confidence score using Local Binary Patterns (LBP).
    We compute the LBP image (with uniform patterns) and then calculate the normalized entropy
    of its histogram as a measure of texture richness. Higher entropy indicates richer texture.
    """
    P = 8
    R = 1
    METHOD = "uniform"
    lbp = local_binary_pattern(gray, P, R, method=METHOD)
    # Number of bins for uniform LBP is P + 2
    n_bins = P + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins+1), density=True)
    # Compute entropy; add a small epsilon to avoid log(0)
    eps = 1e-7
    entropy = -np.sum(hist * np.log(hist + eps))
    # Normalize entropy by maximum possible entropy log(n_bins)
    norm_entropy = entropy / np.log(n_bins)
    return norm_entropy

#############################################
# PART 3: Data Loading from Annotations (Training)
#############################################

def load_data_from_annotations(ann_folder, img_folder, feature_method):
    """
    For each annotation file in ann_folder, load the corresponding JSON,
    then load the matching image from img_folder (by base filename),
    crop the image using the bounding box from the annotation,
    preprocess the crop, and extract HOG features.
    Returns features and labels.
    """
    features = []
    labels = []
    ann_files = [f for f in os.listdir(ann_folder) if f.lower().endswith('.json')]
    ann_files.sort()  # Assumes the folder contains exactly the desired training files (e.g., 1000)
    total_loaded = 0
    for ann_file in tqdm(ann_files, desc="Loading training annotations"):
        key = os.path.splitext(ann_file)[0]
        annot_path = os.path.join(ann_folder, ann_file)
        img_path = os.path.join(img_folder, key + '.jpg')
        if not os.path.exists(img_path):
            print(f"Warning: Image {img_path} not found.")
            continue
        try:
            with open(annot_path, 'r') as f:
                annot = json.load(f)
        except Exception as e:
            print(f"Error reading {annot_path}: {e}")
            continue
        if "objects" not in annot or len(annot["objects"]) == 0:
            continue
        # Use the first object in the annotation for training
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
            crop_resized = cv2.resize(crop, (64, 64))
        except Exception as e:
            continue
        hsv_crop, gray_crop, _ = preprocess_image(crop_resized)
        feat = feature_method(hsv_crop, gray_crop)
        features.append(feat)
        labels.append(label)
        total_loaded += 1
    print(f"Total training objects loaded: {total_loaded}")
    return np.array(features), np.array(labels)

#############################################
# PART 4: Training Classifier (No Further Splitting)
#############################################

def train_classifier(X, y):
    """
    Train an SVM classifier using GridSearchCV for hyperparameter tuning.
    Uses the entire training dataset (cross-validation is performed internally).
    """
    print("Starting GridSearch for classifier training on the entire training set...")
    param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
    svc = SVC(probability=True, random_state=42)
    clf = GridSearchCV(svc, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=3)
    clf.fit(X, y)
    print("Best parameters found:", clf.best_params_)
    print("Best CV score:", clf.best_score_)
    return clf

#############################################
# PART 5: Detection Pipeline for Testing/Validation
#############################################

def detect_signs_paper1(image):
    """
    Detect candidate road sign ROIs using HSV-based color segmentation
    and Hough circle detection (as in Paper 1).
    Returns a list of candidate ROIs (bounding boxes) and intermediate images.
    """
    hsi = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask_blue = cv2.inRange(hsi, (90, 50, 0), (140, 255, 255))
    mask_red = cv2.inRange(hsi, (0, 50, 0), (10, 255, 255)) | cv2.inRange(hsi, (170, 50, 0), (180, 255, 255))
    mask_yellow = cv2.inRange(hsi, (20, 100, 100), (30, 255, 255))
    mask = mask_blue | mask_red | mask_yellow
    mask = cv2.medianBlur(mask, 3)
    edges = cv2.Canny(mask, 100, 200)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 250 < area < 1500:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / h if h != 0 else 0
            if 0.4 < aspect < 1.6:
                rois.append((x, y, w, h))
    circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                               param1=50, param2=30, minRadius=10, maxRadius=100)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for (x, y, r) in circles[0, :]:
            rois.append((x - r, y - r, 2 * r, 2 * r))
    intermediate = {'mask': mask, 'edges': edges}
    return rois, intermediate

def non_max_suppression(detections, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression (NMS) to a list of detections.
    Each detection is a dict with keys: "bbox" ([x,y,w,h]), "score", "label".
    Returns a list of filtered detections.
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

def classify_test_image(image, classifier):
    """
    For each candidate ROI in the test image, extract HOG features, classify it,
    and compute a final confidence score by combining the SVM probability with
    a texture-based confidence (using LBP entropy).
    Then apply Non-Maximum Suppression (NMS) to remove overlaps.
    Draw final bounding boxes with labels and confidence scores.
    """
    print("Running candidate detection on test image...")
    rois, intermediate = detect_signs_paper1(image)
    print(f"Detected {len(rois)} candidate regions.")
    detections = []
    img_h, img_w = image.shape[:2]
    for (x, y, w, h) in rois:
        # Ensure ROI coordinates are within image boundaries
        x = max(0, x)
        y = max(0, y)
        if x + w > img_w:
            w = img_w - x
        if y + h > img_h:
            h = img_h - y
        roi = image[y:y+h, x:x+w]
        if roi.size == 0:
            continue
        roi_resized = cv2.resize(roi, (64, 64))
        hsv, gray, _ = preprocess_image(roi_resized)
        feat = extract_features(hsv, gray)
        feat = feat.reshape(1, -1)
        # Get SVM probability
        proba = classifier.predict_proba(feat)[0]
        max_idx = np.argmax(proba)
        pred_label = classifier.classes_[max_idx]
        svm_conf = proba[max_idx]
        # Compute texture confidence using LBP entropy on the enhanced gray image
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        n_bins = 8 + 2
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins+1), density=True)
        eps = 1e-7
        entropy = -np.sum(hist * np.log(hist + eps))
        norm_entropy = entropy / np.log(n_bins)  # normalize entropy to [0, 1]
        # Combine SVM confidence with texture confidence (tuning factor can be adjusted)
        texture_factor = norm_entropy  # you might multiply by a factor if needed
        final_confidence = svm_conf * texture_factor
        detections.append({"bbox": [x, y, w, h], "label": pred_label, "score": final_confidence})
    print(f"Classification produced {len(detections)} detections.")
    final_detections = non_max_suppression(detections, iou_threshold=0.5)
    print(f"After NMS, {len(final_detections)} detections remain.")
    
    if VISUALIZE:
        plt.figure(figsize=(12, 8))
        plt.subplot(2,2,1)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Original Image")
        plt.axis('off')
        plt.subplot(2,2,2)
        plt.imshow(intermediate['mask'], cmap='gray')
        plt.title("Color Mask")
        plt.axis('off')
        plt.subplot(2,2,3)
        plt.imshow(intermediate['edges'], cmap='gray')
        plt.title("Edges")
        plt.axis('off')
        plt.subplot(2,2,4)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Detections")
        plt.axis('off')
        plt.show()
    
    result_img = image.copy()
    for det in final_detections:
        x, y, w, h = det["bbox"]
        label = det["label"]
        score = det["score"]
        cv2.rectangle(result_img, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(result_img, f"{label}: {score:.2f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
    return result_img, final_detections

def visualize_detection(image, detections, title):
    """Visualize detected regions on the image."""
    img_copy = image.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(img_copy, f"{det['label']}: {det['score']:.2f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
    plt.figure()
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

#############################################
# PART 6: Main Execution for Training, Testing, and Validation
#############################################

def load_training_data_from_annotations(ann_folder, img_folder, annotations_folder, feature_method):
    """
    For each annotation file in ann_folder, load the corresponding JSON,
    load the matching image from img_folder (based on base filename),
    crop the image using the bounding box from the annotation,
    preprocess the crop, and extract HOG features.
    Returns features and labels.
    """
    features = []
    labels = []
    ann_files = [f for f in os.listdir(ann_folder) if f.lower().endswith('.json')]
    ann_files.sort()  # Assumes the folder contains exactly the desired training files (e.g., 1000)
    total_loaded = 0
    for ann_file in tqdm(ann_files, desc="Loading training annotations"):
        key = os.path.splitext(ann_file)[0]
        annot_path = os.path.join(annotations_folder, ann_file)
        img_path = os.path.join(img_folder, key + '.jpg')
        if not os.path.exists(annot_path):
            print(f"Warning: Annotation {annot_path} not found.")
            continue
        if not os.path.exists(img_path):
            print(f"Warning: Image {img_path} not found.")
            continue
        try:
            with open(annot_path, 'r') as f:
                annot = json.load(f)
        except Exception as e:
            print(f"Error reading {annot_path}: {e}")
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
            crop_resized = cv2.resize(crop, (64, 64))
        except Exception as e:
            continue
        hsv, gray, _ = preprocess_image(crop_resized)
        feat = feature_method(hsv, gray)
        features.append(feat)
        labels.append(label)
        total_loaded += 1
    print(f"Total training objects loaded: {total_loaded}")
    return np.array(features), np.array(labels)

def train_classifier_main():
    # Training Phase: Load training data from the selected training folders.
    print("Loading training data from annotations...")
    X_train, y_train = load_training_data_from_annotations(dest_train_ann, dest_train_img, dest_train_ann, extract_features)
    print(f"Loaded {len(X_train)} training objects.")
    classifier = train_classifier(X_train, y_train)
    joblib.dump(classifier, "trained_classifier.pkl")
    return classifier

def test_classifier(classifier):
    # Testing Phase: Process each test image from the selected test images folder.
    classified_folder = os.path.join(dest_test_img, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    
    test_files = [os.path.splitext(f)[0] for f in os.listdir(dest_test_ann) if f.lower().endswith('.json')]
    for key in test_files:
        img_path = os.path.join(dest_test_img, key + '.jpg')
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not load {img_path}")
            continue
        print(f"Processing test image: {key}...")
        result_img, detections = classify_test_image(image, classifier)
        output_path = os.path.join(classified_folder, key + '.jpg')
        cv2.imwrite(output_path, result_img)
        visualize_detection(image, detections, f"Test Results for {key}")

def validate_classifier(classifier):
    # Validation Phase: Process each validation image from the selected validation images folder.
    classified_folder = os.path.join(dest_val_img, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    
    val_files = [os.path.splitext(f)[0] for f in os.listdir(dest_val_ann) if f.lower().endswith('.json')]
    for key in val_files:
        img_path = os.path.join(dest_val_img, key + '.jpg')
        image = cv2.imread(img_path)
        if image is None:
            print(f"Warning: Could not load {img_path}")
            continue
        print(f"Processing validation image: {key}...")
        result_img, detections = classify_test_image(image, classifier)
        output_path = os.path.join(classified_folder, key + '.jpg')
        cv2.imwrite(output_path, result_img)
        visualize_detection(image, detections, f"Validation Results for {key}")

def main():
    classifier = train_classifier_main()
    test_classifier(classifier)
    validate_classifier(classifier)
    print("Processing complete.")

if __name__ == "__main__":
    main()