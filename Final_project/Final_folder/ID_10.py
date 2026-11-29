# Road Sign Detection, Classification, and Multilingual Text Recognition (Enhanced with OCR Accuracy Boost and NMS)
import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import pytesseract
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array
import joblib
import json
from tqdm import tqdm

# --- Configuration ---
VISUALIZE = True
LANGS = 'eng+deu+fra+hin+chi_sim'

# --- Paths ---
TRAIN_IMG_DIR = '/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Final_project/Final project copy/code/selected_train'
TEST_IMG_DIR = '/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Final_project/Final project copy/code/selected_test'
VAL_IMG_DIR = '/Users/rudhvishpatel/Documents/Depaul Work/Computer_vision/Final_project/Final project copy/code/selected_val'

# --- Feature Extraction Models ---
base_model = VGG16(weights='imagenet', include_top=False)
cnn_model = Model(inputs=base_model.input, outputs=base_model.get_layer('block5_pool').output)

def preprocess_image(img):
    img_resized = cv2.resize(img, (64, 64))
    img_blur = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_med = cv2.medianBlur(img_blur, 5)
    gray = cv2.cvtColor(img_med, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray_enh = clahe.apply(gray)
    return gray_enh

def get_cnn_features(image):
    image_resized = cv2.resize(image, (224, 224))
    image_array = preprocess_input(np.expand_dims(img_to_array(image_resized), axis=0))
    features = cnn_model.predict(image_array)
    return features.flatten()

def extract_hybrid_features(img):
    gray = cv2.cvtColor(cv2.resize(img, (32, 32)), cv2.COLOR_BGR2GRAY)
    hog_features, _ = hog(gray, orientations=6, pixels_per_cell=(4, 4),
                          cells_per_block=(4, 4), visualize=True, transform_sqrt=True)
    cnn_features = get_cnn_features(img)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(11), density=True)
    return np.concatenate([hog_features, cnn_features, hist])

# --- Bounding Box Refinement: Non-Maximum Suppression ---
def non_max_suppression_fast(boxes, scores, overlapThresh=0.5):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= overlapThresh)[0]
        order = order[inds + 1]
    return keep

# --- Deskewing ---
def deskew_image(gray_img):
    coords = np.column_stack(np.where(gray_img > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = gray_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def detect_and_classify_signs(image, classifier):
    gray = preprocess_image(image)
    thresh = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes, scores, labels, texts = [], [], [], []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w*h < 500 or w < 10 or h < 10:
            continue
        roi = image[y:y+h, x:x+w]
        feat = extract_hybrid_features(roi).reshape(1, -1)
        proba = classifier.predict_proba(feat)[0]
        max_idx = np.argmax(proba)
        boxes.append([x, y, w, h])
        scores.append(proba[max_idx])
        labels.append(classifier.classes_[max_idx])
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_deskew = deskew_image(roi_gray)
        text = pytesseract.image_to_string(roi_deskew, config='--psm 6', lang=LANGS).strip()
        texts.append(text)
    final_indices = non_max_suppression_fast(boxes, scores, overlapThresh=0.5)
    detections = []
    for idx in final_indices:
        detections.append({'bbox': boxes[idx], 'label': labels[idx], 'score': scores[idx], 'text': texts[idx]})
    return detections

def visualize_detections(image, detections, title='Detections'):
    vis_img = image.copy()
    for det in detections:
        x, y, w, h = det['bbox']
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(vis_img, f"{det['label']} ({det['score']:.2f})", (x, y-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(vis_img, det['text'], (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

def load_training_data(folder):
    features, labels = [], []
    for file in glob.glob(os.path.join(folder, '*.jpg')):
        img = cv2.imread(file)
        if img is None:
            continue
        feat = extract_hybrid_features(img)
        label = os.path.basename(file).split('_')[0]
        features.append(feat)
        labels.append(label)
    return np.array(features), np.array(labels)

def train_svm(X, y):
    grid = {'C': [1, 10], 'kernel': ['linear', 'rbf']}
    clf = GridSearchCV(SVC(probability=True), grid, cv=3, n_jobs=-1)
    clf.fit(X, y)
    print("Best Parameters:", clf.best_params_)
    print(classification_report(y, clf.predict(X)))
    return clf

def main():
    X, y = load_training_data(TRAIN_IMG_DIR)
    clf = train_svm(X, y)
    joblib.dump(clf, 'road_sign_classifier.pkl')

    for test_file in glob.glob(os.path.join(TEST_IMG_DIR, '*.jpg')):
        img = cv2.imread(test_file)
        detections = detect_and_classify_signs(img, clf)
        visualize_detections(img, detections, title=os.path.basename(test_file))
        result_json = test_file.replace('.jpg', '.json')
        with open(result_json, 'w') as f:
            json.dump(detections, f, indent=2)

if __name__ == '__main__':
    main()
