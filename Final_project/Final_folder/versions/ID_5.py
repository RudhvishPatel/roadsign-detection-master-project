import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import random
from tqdm import tqdm

VISUALIZE = True

### ---------------- Preprocessing and Feature Extraction ---------------- ###

def preprocess_image(img):
    """
    Preprocess image: resize to 64x64, apply Gaussian and median blurs,
    and convert to HSV and grayscale (with CLAHE enhancement).
    """
    img_resized = cv2.resize(img, (64, 64))
    img_blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_med = cv2.medianBlur(img_blur, 5)
    hsv = cv2.cvtColor(img_med, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_med, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_enh = clahe.apply(gray)
    return hsv, gray_enh, img_resized

def extract_features(hsv, gray):
    """
    Extract HOG features from the enhanced grayscale image.
    """
    features, _ = hog(gray, orientations=6, pixels_per_cell=(4,4),
                      cells_per_block=(4,4), visualize=True, transform_sqrt=True)
    return features

### ---------------- Training Phase ---------------- ###

# Define your training and test folder paths (update these as needed)
train_folder = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/images'
test_folder  = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/images'

def load_training_data(folder, feature_method):
    """
    Load all training images from a single folder.
    Assumes that the filename encodes the label as the first part separated by an underscore.
    For example: "stop_01.jpg" will have label "stop".
    """
    features = []
    labels = []
    # Use glob to get all image files from the folder
    image_files = glob.glob(os.path.join(folder, "*.*"))
    print(f"Found {len(image_files)} images in training folder.")
    if len(image_files) == 0:
        print("Error: No training images found. Check your training folder path.")
        return np.array(features), np.array(labels)
    for image_file in tqdm(image_files, desc="Loading training images"):
        img = cv2.imread(image_file)
        if img is not None:
            hsv, gray, _ = preprocess_image(img)
            feat = feature_method(hsv, gray)
            features.append(feat)
            # Extract label from filename (adjust if needed)
            # For example, "stop_01.jpg" will yield label "stop"
            label = os.path.basename(image_file).split('_')[0]
            labels.append(label)
        else:
            print(f"Warning: Could not load {image_file}")
    print(f"Total training samples loaded: {len(features)}")
    return np.array(features), np.array(labels)

def train_classifier(X, y):
    """
    Train an SVM classifier using GridSearchCV on the entire training set.
    """
    param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
    svc = SVC(probability=True, random_state=42)
    print("Training classifier on entire training set...")
    clf = GridSearchCV(svc, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=3)
    clf.fit(X, y)
    print("Best parameters found:", clf.best_params_)
    y_pred = clf.predict(X)
    print("Training Classification Report:")
    print(classification_report(y, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y, y_pred))
    return clf

### ---------------- Detection Phase ---------------- ###

def detect_signs_paper1(image):
    """
    Detect candidate road sign ROIs using HSV color segmentation and circular Hough transform.
    Returns candidate bounding boxes and intermediate images.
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
            rois.append((x-r, y-r, 2*r, 2*r))
    intermediate = {'mask': mask, 'edges': edges}
    return rois, intermediate

def non_max_suppression(detections, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression (NMS) to detections.
    Each detection is a dict with keys: "bbox", "score", "label".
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
    Detect and classify candidate ROIs in the test image.
    For each candidate ROI, extract features, predict the label and confidence,
    then apply NMS to filter overlapping detections.
    Draw bounding boxes with labels and confidence scores.
    """
    print("Running candidate detection on test image...")
    rois, intermediate = detect_signs_paper1(image)
    print(f"Detected {len(rois)} candidate regions.")
    detections = []
    img_h, img_w = image.shape[:2]
    for (x, y, w, h) in rois:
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
        proba = classifier.predict_proba(feat)[0]
        max_idx = np.argmax(proba)
        pred_label = classifier.classes_[max_idx]
        confidence = proba[max_idx]
        detections.append({"bbox": [x, y, w, h], "label": pred_label, "score": confidence})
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

### ---------------- Main Execution ---------------- ###

def load_training_data(folder, feature_method):
    """
    Load all training images from a single folder.
    Assumes that the filename encodes the label as the first part separated by an underscore.
    For example, 'stop_01.jpg' will have label 'stop'.
    """
    features = []
    labels = []
    image_files = glob.glob(os.path.join(folder, "*.*"))
    print(f"Found {len(image_files)} images in training folder.")
    if len(image_files) == 0:
        print("Error: No training images found. Check your training folder path.")
        return np.array(features), np.array(labels)
    for image_file in tqdm(image_files, desc="Loading training images"):
        img = cv2.imread(image_file)
        if img is not None:
            hsv, gray, _ = preprocess_image(img)
            feat = feature_method(hsv, gray)
            features.append(feat)
            # Extract label from filename; adjust if necessary.
            label = os.path.basename(image_file).split('_')[0]
            labels.append(label)
        else:
            print(f"Warning: Could not load {image_file}")
    print(f"Total training samples loaded: {len(features)}")
    return np.array(features), np.array(labels)

def train_classifier(X, y):
    """
    Train an SVM classifier using GridSearchCV on all training data.
    """
    param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
    svc = SVC(probability=True, random_state=42)
    print("Training classifier on entire training set...")
    clf = GridSearchCV(svc, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=3)
    clf.fit(X, y)
    print("Best parameters found:", clf.best_params_)
    y_pred = clf.predict(X)
    print("Training Classification Report:")
    print(classification_report(y, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y, y_pred))
    return clf

def main():
    # Training Phase
    print("Loading training data...")
    X, y = load_training_data(train_folder, extract_features)
    if X.shape[0] == 0:
        print("No training samples loaded. Exiting.")
        return
    print(f"Loaded {len(X)} training samples.")
    classifier = train_classifier(X, y)
    joblib.dump(classifier, "trained_classifier.pkl")
    
    # Testing Phase
    classified_folder = os.path.join(test_folder, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    test_files = glob.glob(os.path.join(test_folder, "*.*"))
    if not test_files:
        print("No test images found.")
    for filename in test_files:
        image = cv2.imread(filename)
        if image is None:
            print(f"Warning: Could not load {filename}")
            continue
        print(f"Processing test image: {os.path.basename(filename)}...")
        result_img, detections = classify_test_image(image, classifier)
        output_path = os.path.join(classified_folder, os.path.basename(filename))
        cv2.imwrite(output_path, result_img)
        visualize_detection(image, detections, f"Results for {os.path.basename(filename)}")
    
    print("Processing complete.")

if __name__ == "__main__":
    main()