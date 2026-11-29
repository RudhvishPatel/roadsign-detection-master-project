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
import pandas as pd
import Levenshtein

# --- Configuration ---
VISUALIZE = True
LANGS = 'eng+deu+fra+hin+chi_sim+tha+ind'

# --- Updated Paths for AIScalar ---
BASE_DIR = '/home/rpate311/cv/data/dataset_split'
TRAIN_IMG_DIR = os.path.join(BASE_DIR, 'train/images')
TRAIN_ANN_DIR = os.path.join(BASE_DIR, 'train/annotations')
TEST_IMG_DIR = os.path.join(BASE_DIR, 'test/images')
TEST_ANN_DIR = os.path.join(BASE_DIR, 'test/annotations')
OUTPUT_CSV = 'ocr_eval_results.csv'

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

def detect_and_classify_signs(image, classifier):
    gray = preprocess_image(image)
    contours, _ = cv2.findContours(cv2.adaptiveThreshold(gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w*h < 500 or w < 10 or h < 10:
            continue
        roi = image[y:y+h, x:x+w]
        feat = extract_hybrid_features(roi).reshape(1, -1)
        proba = classifier.predict_proba(feat)[0]
        max_idx = np.argmax(proba)
        label = classifier.classes_[max_idx]
        score = proba[max_idx]
        text = pytesseract.image_to_string(roi, config='--psm 6', lang=LANGS).strip()
        detections.append({'bbox': [x, y, w, h], 'label': label, 'score': score, 'text': text})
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

def evaluate_ocr_vs_ground_truth(image_path, detections):
    base = os.path.basename(image_path).replace('.jpg', '.json')
    gt_path = os.path.join(TEST_ANN_DIR, base)
    results = []
    if not os.path.exists(gt_path):
        return results
    with open(gt_path, 'r') as f:
        gt_data = json.load(f)
    for pred, gt in zip(detections, gt_data.get('objects', [])):
        gt_text = gt.get('text', '').strip()
        pred_text = pred.get('text', '').strip()
        lev_dist = Levenshtein.distance(gt_text, pred_text)
        precision = 1.0 - (lev_dist / max(len(gt_text), 1))
        results.append({
            'image': base,
            'label': pred['label'],
            'score': pred['score'],
            'pred_text': pred_text,
            'gt_text': gt_text,
            'levenshtein_distance': lev_dist,
            'precision': round(precision, 2)
        })
    return results

def load_training_data(folder, ann_folder):
    features, labels = [], []
    for file in glob.glob(os.path.join(folder, '*.jpg')):
        img = cv2.imread(file)
        if img is None:
            continue
        feat = extract_hybrid_features(img)
        label = os.path.basename(file).split('_')[0]  # or load from annotation JSON if needed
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
    X, y = load_training_data(TRAIN_IMG_DIR, TRAIN_ANN_DIR)
    clf = train_svm(X, y)
    joblib.dump(clf, 'road_sign_classifier.pkl')

    all_results = []
    for test_file in glob.glob(os.path.join(TEST_IMG_DIR, '*.jpg')):
        img = cv2.imread(test_file)
        detections = detect_and_classify_signs(img, clf)
        if VISUALIZE:
            visualize_detections(img, detections, title=os.path.basename(test_file))
        ocr_eval = evaluate_ocr_vs_ground_truth(test_file, detections)
        all_results.extend(ocr_eval)
    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Evaluation results saved to {OUTPUT_CSV}")

if __name__ == '__main__':
    main()