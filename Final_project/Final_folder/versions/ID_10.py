import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, average_precision_score
from sklearn.multiclass import OneVsRestClassifier
import joblib
import json
from tqdm import tqdm
import math
import random

VISUALIZE = True

### ------------------ Paths ------------------ ###
dest_train_ann = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/annotations'
dest_train_img = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_train/images'
dest_test_ann  = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/annotations'
dest_test_img  = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_test/images'
dest_val_ann   = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/annotations'
dest_val_img   = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/selected_val/images'

### ------------------ Preprocessing and Feature Extraction ------------------ ###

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

# --- Transfer Learning: Pre-trained CNN (VGG16) ---
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array

base_model = VGG16(weights='imagenet', include_top=False)
cnn_model = Model(inputs=base_model.input, outputs=base_model.get_layer('block5_pool').output)

def get_cnn_features(image):
    """
    Extract CNN features from a region by resizing to 224x224.
    """
    image_resized = cv2.resize(image, (224, 224))
    image_array = img_to_array(image_resized)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)
    features = cnn_model.predict(image_array)
    return features.flatten()

# --- Hybrid Feature Extraction (HOG + CNN + LBP) ---
def extract_hybrid_features(img):
    """
    Extract hybrid features from an image patch.
    Resize to 32x32, compute HOG (from grayscale), CNN features, and LBP histogram,
    then concatenate them.
    """
    roi_resized = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
    hog_features, _ = hog(gray, orientations=6, pixels_per_cell=(4, 4),
                          cells_per_block=(4, 4), visualize=True, transform_sqrt=True)
    cnn_features = get_cnn_features(img)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    n_bins = 8 + 2
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins+1), density=True)
    features = np.concatenate([hog_features, cnn_features, hist])
    return features

# --- Adaptive Thresholding & Morphological Operations (with White Mask) ---
def adaptive_color_threshold(image):
    """
    Convert image to HSV and apply adaptive thresholding on the V channel.
    Create masks for blue, red, yellow, and white.
    White mask: low saturation, high value.
    Combine these masks and apply morphological filtering.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    thresh = cv2.adaptiveThreshold(v, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    mask_blue = cv2.inRange(hsv, (90, 102, 0), (145, 255, 255))
    mask_red = cv2.inRange(hsv, (0, 50, 0), (10, 255, 255)) | cv2.inRange(hsv, (170, 50, 0), (180, 255, 255))
    mask_yellow = cv2.inRange(hsv, (15, 100, 100), (30, 255, 255))  # adjusted lower bound to 15
    mask_white = cv2.inRange(hsv, (0, 0, 200), (180, 50, 255))
    mask_color = mask_blue | mask_red | mask_yellow | mask_white
    mask = cv2.bitwise_and(thresh, mask_color)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

# --- Multi-scale: Image Pyramid & Candidate Generation ---
def image_pyramid_generator(image, scale=1.5, minSize=(64, 64)):
    yield image, 1.0
    current_scale = 1.0
    while True:
        current_scale *= scale
        w = int(image.shape[1] / current_scale)
        h = int(image.shape[0] / current_scale)
        if w < minSize[0] or h < minSize[1]:
            break
        scaled_img = cv2.resize(image, (w, h))
        yield scaled_img, current_scale

def selective_search_regions(image):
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
        if w * h < 500:
            continue
        regions.append((x, y, w, h))
    return regions

def generate_candidate_regions_multiscale(image):
    all_candidates = []
    for scaled_img, scale_factor in image_pyramid_generator(image, scale=1.5, minSize=(64, 64)):
        mask_scaled = adaptive_color_threshold(scaled_img)
        contours, _ = cv2.findContours(mask_scaled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 250 or area > 1500:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            all_candidates.append((int(x * scale_factor), int(y * scale_factor), 
                                   int(w * scale_factor), int(h * scale_factor)))
        regions_ss = selective_search_regions(scaled_img)
        for (x, y, w, h) in regions_ss:
            all_candidates.append((int(x * scale_factor), int(y * scale_factor), 
                                   int(w * scale_factor), int(h * scale_factor)))
    mask_orig = adaptive_color_threshold(image)
    return all_candidates, mask_orig

# --- Soft Non-Maximum Suppression (Soft NMS) ---
def non_max_suppression(detections, iou_threshold=0.5):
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

# --- Data Augmentation ---
def augment_image(image):
    angle = random.uniform(-15, 15)
    scale = random.uniform(0.9, 1.1)
    brightness = random.uniform(0.8, 1.2)
    (h, w) = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    rotated = cv2.warpAffine(image, M, (w, h))
    hsv = cv2.cvtColor(rotated, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = hsv[:, :, 2] * brightness
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    adjusted = cv2.cvtColor(np.uint8(hsv), cv2.COLOR_HSV2BGR)
    return adjusted

# --- Candidate Classification (Testing/Validation) ---
def classify_test_image(image, classifier):
    print("Running candidate detection on test image (ensemble + multi-scale)...")
    candidate_regions, mask = generate_candidate_regions_multiscale(image)
    print(f"Total candidate regions: {len(candidate_regions)}")
    detections = []
    img_h, img_w = image.shape[:2]
    for (x, y, w, h) in candidate_regions:
        x = max(0, x)
        y = max(0, y)
        if x + w > img_w:
            w = img_w - x
        if y + h > img_h:
            h = img_h - y
        roi = image[y:y+h, x:x+w]
        if roi.size == 0:
            continue
        feat = extract_hybrid_features(roi).reshape(1, -1)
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
        plt.imshow(mask, cmap='gray')
        plt.title("Adaptive Mask")
        plt.axis('off')
        plt.subplot(2,2,3)
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title("Detections")
        plt.axis('off')
        plt.subplot(2,2,4)
        vis_img = image.copy()
        for det in final_detections:
            x, y, w, h = det["bbox"]
            cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(vis_img, f"{det['label']}: {det['score']:.2f}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
        plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
        plt.title("Visualized Detections")
        plt.axis('off')
        plt.show()
    
    result_img = image.copy()
    for det in final_detections:
        x, y, w, h = det["bbox"]
        cv2.rectangle(result_img, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(result_img, f"{det['label']}: {det['score']:.2f}", (x, y-10),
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

### ------------------ Training Phase ------------------ ###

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
            feat = extract_hybrid_features(img)
            features.append(feat)
            label = os.path.basename(image_file).split('_')[0]
            labels.append(label)
        else:
            print(f"Warning: Could not load {image_file}")
    print(f"Total training samples loaded: {len(features)}")
    return np.array(features), np.array(labels)

def train_classifier(X, y):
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

def train_classifier_main():
    print("Loading training data...")
    X, y = load_training_data(dest_train_img, extract_hybrid_features)
    if X.shape[0] == 0:
        print("No training samples loaded. Exiting.")
        return None
    print(f"Loaded {len(X)} training samples.")
    classifier = train_classifier(X, y)
    joblib.dump(classifier, "trained_classifier.pkl")
    return classifier

### ------------------ Evaluation Functions ------------------ ###

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def evaluate_detections(test_ann_folder, test_img_folder, classifier, iou_threshold=0.5):
    y_true = []
    y_pred = []
    confidences = []
    for ann_file in os.listdir(test_ann_folder):
        if not ann_file.lower().endswith('.json'):
            continue
        key = os.path.splitext(ann_file)[0]
        ann_path = os.path.join(test_ann_folder, ann_file)
        img_path = os.path.join(test_img_folder, key + '.jpg')
        if not os.path.exists(img_path):
            continue
        try:
            with open(ann_path, 'r') as f:
                annot = json.load(f)
        except Exception as e:
            continue
        if "objects" not in annot or len(annot["objects"]) == 0:
            continue
        gt_obj = annot["objects"][0]
        gt_label = gt_obj.get("label", "N/A")
        gt_bbox = [int(gt_obj["bbox"].get(k, 0)) for k in ("xmin", "ymin", "xmax", "ymax")]
        gt_bbox = [gt_bbox[0], gt_bbox[1], gt_bbox[2]-gt_bbox[0], gt_bbox[3]-gt_bbox[1]]
        image = cv2.imread(img_path)
        if image is None:
            continue
        result_img, detections = classify_test_image(image, classifier)
        if detections:
            best_det = max(detections, key=lambda d: d["score"])
            pred_bbox = best_det["bbox"]
            pred_label = best_det["label"]
            pred_score = best_det["score"]
            iou = compute_iou(gt_bbox, pred_bbox)
            if iou >= iou_threshold:
                y_true.append(gt_label)
                y_pred.append(pred_label)
                confidences.append(pred_score)
            else:
                y_true.append(gt_label)
                y_pred.append("background")
                confidences.append(0.0)
        else:
            y_true.append(gt_label)
            y_pred.append("background")
            confidences.append(0.0)
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("Classification Report:")
    print(classification_report(y_true, y_pred))
    y_true_bin = [1 if label != "background" else 0 for label in y_true]
    precision, recall, pr_thresholds = precision_recall_curve(y_true_bin, confidences)
    avg_precision = average_precision_score(y_true_bin, confidences)
    plt.figure()
    plt.plot(recall, precision, marker='.', label=f'AP={avg_precision:.2f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.show()
    
    thresholds = np.linspace(0, 1, 100)
    precisions = []
    for thresh in thresholds:
        y_pred_thresh = [1 if conf >= thresh else 0 for conf in confidences]
        y_true_arr = np.array(y_true_bin)
        y_pred_arr = np.array(y_pred_thresh)
        TP = np.sum((y_true_arr == 1) & (y_pred_arr == 1))
        FP = np.sum((y_true_arr == 0) & (y_pred_arr == 1))
        prec = TP / (TP + FP) if (TP + FP) > 0 else 0
        precisions.append(prec)
    plt.figure()
    plt.plot(thresholds, precisions, marker='.')
    plt.xlabel("Confidence Threshold")
    plt.ylabel("Precision")
    plt.title("Precision-Confidence Curve")
    plt.show()

### ------------------ Testing and Validation ------------------ ###

def test_classifier(classifier):
    classified_folder = os.path.join(dest_test_img, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    test_files = glob.glob(os.path.join(dest_test_img, "*.*"))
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

def validate_classifier(classifier):
    classified_folder = os.path.join(dest_val_img, "classified_results")
    os.makedirs(classified_folder, exist_ok=True)
    val_files = glob.glob(os.path.join(dest_val_img, "*.*"))
    if not val_files:
        print("No validation images found.")
    for filename in val_files:
        image = cv2.imread(filename)
        if image is None:
            print(f"Warning: Could not load {filename}")
            continue
        print(f"Processing validation image: {os.path.basename(filename)}...")
        result_img, detections = classify_test_image(image, classifier)
        output_path = os.path.join(classified_folder, os.path.basename(filename))
        cv2.imwrite(output_path, result_img)
        visualize_detection(image, detections, f"Validation Results for {os.path.basename(filename)}")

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

def train_classifier_main():
    print("Loading training data...")
    X, y = load_training_data(dest_train_img, extract_hybrid_features)
    if X.shape[0] == 0:
        print("No training samples loaded. Exiting.")
        return None
    print(f"Loaded {len(X)} training samples.")
    classifier = train_classifier(X, y)
    joblib.dump(classifier, "trained_classifier.pkl")
    return classifier

def main():
    classifier = train_classifier_main()
    if classifier is None:
        return
    test_classifier(classifier)
    validate_classifier(classifier)
    print("Evaluating detections on test set:")
    evaluate_detections(dest_test_ann, dest_test_img, classifier)
    print("Processing complete.")

if __name__ == "__main__":
    main()