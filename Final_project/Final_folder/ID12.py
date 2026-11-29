#!/usr/bin/env python3
import os
# ─── 1) FORCE GPU GROWTH and LIMIT CPU THREADS ─────────────────────────────────────────────────────────────────────────

# Prevent TensorFlow from grabbing 100% of GPU memory at startup:
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# If you have more than one GPU and only want to use GPU 0:
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Limit TF’s CPU threads (so that each Python worker doesn’t spawn 16 OpenMP threads, for example).
# Adjust these numbers based on how many physical CPU cores you actually want to devote to TF.
os.environ['OMP_NUM_THREADS']      = '2'
os.environ['MKL_NUM_THREADS']      = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['VECLIB_MAXIMUM_THREADS'] = '2'

# ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
import glob
import pytesseract
from skimage.feature import hog, local_binary_pattern
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import classification_report
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array
import joblib
import json
from joblib import Parallel, delayed
from tqdm import tqdm
import pandas as pd
import Levenshtein

# ─── 2) CONFIGURATION ───────────────────────────────────────────────────────────────────────────────────────────────────

VISUALIZE = False
LANGS     = 'eng+deu+fra+hin+chi_sim+tha+ind'

# ─── 3) PATHS (AIScalar) ─────────────────────────────────────────────────────────────────────────────────────────────────

BASE_DIR       = '/home/rpate311/cv/data/dataset_split'
TRAIN_IMG_DIR  = os.path.join(BASE_DIR, 'train/images')
TRAIN_ANN_DIR  = os.path.join(BASE_DIR, 'train/annotations')
VAL_IMG_DIR    = os.path.join(BASE_DIR, 'val/images')
VAL_ANN_DIR    = os.path.join(BASE_DIR, 'val/annotations')
TEST_IMG_DIR   = os.path.join(BASE_DIR, 'test/images')
TEST_ANN_DIR   = os.path.join(BASE_DIR, 'test/annotations')

OUTPUT_MODEL    = '/home/rpate311/cv/output/road_sign_classifier.pkl'
OUTPUT_VAL_CSV  = '/home/rpate311/cv/output/ocr_eval_val.csv'
OUTPUT_TEST_CSV = '/home/rpate311/cv/output/ocr_eval_test.csv'
OUTPUT_IMG_DIR  = '/home/rpate311/cv/output/detections'

# Ensure output directories exist
os.makedirs(os.path.dirname(OUTPUT_MODEL), exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_VAL_CSV), exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_TEST_CSV), exist_ok=True)
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)

# ─── 4) LOAD VGG16 (block5_pool) ─────────────────────────────────────────────────────────────────────────────────────

base_model = VGG16(weights='imagenet', include_top=False)
cnn_model  = Model(
    inputs=base_model.input,
    outputs=base_model.get_layer('block5_pool').output
)

# ─── 5) PREPROCESS + FEATURE FUNCTIONS ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(img):
    """
    1) Resize to 64×64
    2) Gaussian blur + median blur
    3) Grayscale + CLAHE
    """
    img_resized = cv2.resize(img, (64, 64))
    img_blur    = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_med     = cv2.medianBlur(img_blur, 5)
    gray        = cv2.cvtColor(img_med, cv2.COLOR_BGR2GRAY)
    clahe       = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)

def get_cnn_features(image):
    """
    Run VGG16 (block5_pool) on a single color ROI.
    Resizes ROI to 224×224, calls preprocess_input, then cnn_model.predict.
    Returned feature vector shape: (7×7×512) → flattened to (25088,).
    """
    resized = cv2.resize(image, (224, 224))
    arr     = img_to_array(resized)
    arr     = np.expand_dims(arr, axis=0)
    arr     = preprocess_input(arr)
    feats   = cnn_model.predict(arr, verbose=0)  # shape: (1,7,7,512)
    return feats.flatten()                       # → (25088,)

def extract_hybrid_features(img):
    """
    For a single ROI (color BGR):
      1) Resize to 32×32 → gray_small
      2) Compute HOG (6 orientations, 4×4 pixels_per_cell, 4×4 cells_per_block) → ~216 dims
      3) Compute LBP (P=8,R=1, 'uniform') → histogram (11 bins)
      4) Compute CNN features via get_cnn_features(img) → (25088 dims)
      5) Return concatenation [hog_feat(216), cnn_feat(25088), lbp_hist(11)] → shape ~ 25315
    """
    gray_small = cv2.cvtColor(cv2.resize(img, (32, 32)), cv2.COLOR_BGR2GRAY)

    hog_feat, _ = hog(
        gray_small,
        orientations=6,
        pixels_per_cell=(4, 4),
        cells_per_block=(4, 4),
        visualize=True,
        transform_sqrt=True
    )

    lbp   = local_binary_pattern(gray_small, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(11), density=True)

    cnn_feat = get_cnn_features(img)  # (25088,)

    return np.concatenate([hog_feat, cnn_feat, hist])


# ─── 6) DETECTION + CLASSIFICATION (Batched) ────────────────────────────────────────────────────────────────────

def detect_and_classify_signs(image, classifier):
    """
    1) preprocess_image → gray (64×64 + CLAHE)
    2) adaptiveThreshold(gray) → thresh
    3) findContours(thresh) → bounding boxes
    4) Filter out boxes with area < 500 or w < 10 or h < 10
    5) Crop all valid ROIs into a list (rois)
    6) For each ROI, compute HOG+LBP on CPU → hog_lbp_feats (list of length N)
    7) Stack all rois into a batch array (N,224,224,3) → run cnn_model.predict(batch) on GPU
    8) Flatten cnn_feats → (N,25088)
    9) For i in 0..N-1, final_feats[i] = concat([hog_lbp_feats[i], cnn_feats[i]])
    10) classifier.predict_proba(final_feats) → (N, n_classes)
    11) For each ROI, pick best class, do pytesseract on ROI, package detection dict
    → return list of detections
    """
    gray = preprocess_image(image)
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    bboxes = []
    rois   = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w*h < 500 or w < 10 or h < 10:
            continue
        bboxes.append((x, y, w, h))
        rois.append(image[y:y+h, x:x+w])

    if len(rois) == 0:
        return []

    # 6) Compute HOG+LBP for each ROI on CPU:
    hog_lbp_feats = []
    for roi in rois:
        gray_small = cv2.cvtColor(cv2.resize(roi, (32, 32)), cv2.COLOR_BGR2GRAY)
        hog_feat, _ = hog(
            gray_small,
            orientations=6,
            pixels_per_cell=(4, 4),
            cells_per_block=(4, 4),
            visualize=True,
            transform_sqrt=True
        )
        lbp   = local_binary_pattern(gray_small, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(11), density=True)
        hog_lbp_feats.append(np.concatenate([hog_feat, hist]))

    # 7) Build batch for CNN on GPU:
    batch = np.zeros((len(rois), 224, 224, 3), dtype=np.float32)
    for i, roi in enumerate(rois):
        resized = cv2.resize(roi, (224, 224))
        batch[i] = img_to_array(resized)

    batch = preprocess_input(batch)
    cnn_feats = cnn_model.predict(batch, verbose=0)  # shape: (N,7,7,512)
    cnn_feats = cnn_feats.reshape(len(rois), -1)      # shape: (N,25088)

    # 9) Concatenate features
    final_feats = np.zeros((len(rois), hog_lbp_feats[0].shape[0] + cnn_feats.shape[1]))
    for i in range(len(rois)):
        final_feats[i] = np.concatenate([hog_lbp_feats[i], cnn_feats[i]])

    # 10) SVM classification
    probas = classifier.predict_proba(final_feats)

    detections = []
    for i, (x, y, w, h) in enumerate(bboxes):
        proba   = probas[i]
        max_idx = np.argmax(proba)
        label   = classifier.classes_[max_idx]
        score   = float(proba[max_idx])

        roi = rois[i]
        text = pytesseract.image_to_string(
            roi,
            config='--psm 6',
            lang=LANGS
        ).strip()

        detections.append({
            'bbox':  [int(x), int(y), int(w), int(h)],
            'label': label,
            'score': score,
            'text':  text
        })

    return detections


# ─── 7) VISUALIZE + SAVE ANNOTATED IMAGE ─────────────────────────────────────────────────────────────────────────

def visualize_and_save(image, detections, out_path):
    """
    Draw bounding boxes, labels, scores, and OCR text onto the image.
    Then cv2.imwrite(out_path, vis_img).
    """
    vis_img = image.copy()
    for det in detections:
        x, y, w, h = det['bbox']
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label_text = f"{det['label']} ({det['score']:.2f})"
        cv2.putText(vis_img, label_text, (x, y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(vis_img, det['text'], (x, y + h + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.imwrite(out_path, vis_img)


# ─── 8) OCR↔GT EVALUATION ─────────────────────────────────────────────────────────────────────────────────────────────

def evaluate_ocr_vs_ground_truth(image_path, detections, ann_dir):
    """
    Given a single image_path and its list of detections, compare predicted OCR text
    vs. ground‐truth JSON in ann_dir. Return a list of:
      {'image', 'label', 'score', 'pred_text', 'gt_text', 'levenshtein_distance', 'precision'}
    If no JSON exists, return [].
    """
    base    = os.path.basename(image_path).replace('.jpg', '.json')
    gt_path = os.path.join(ann_dir, base)
    results = []
    if not os.path.exists(gt_path):
        return results

    with open(gt_path, 'r') as f:
        gt_data = json.load(f)

    for pred, gt in zip(detections, gt_data.get('objects', [])):
        gt_text   = gt.get('text', '').strip()
        pred_text = pred.get('text', '').strip()
        lev_dist  = Levenshtein.distance(gt_text, pred_text)
        precision = 1.0 - (lev_dist / max(len(gt_text), 1))

        results.append({
            'image':                os.path.basename(image_path),
            'label':                pred['label'],
            'score':                pred['score'],
            'pred_text':            pred_text,
            'gt_text':              gt_text,
            'levenshtein_distance': lev_dist,
            'precision':            round(precision, 2)
        })
    return results


# ─── 9) LOAD TRAIN DATA + TRAIN SVM ──────────────────────────────────────────────────────────────────────────────────

def load_training_data(folder):
    """
    Iterate all *.jpg in folder. For each image:
      img = cv2.imread(file)
      feat = extract_hybrid_features(img)
      label = filename_prefix (split on _)
    Return X (num_images × ~25315), y (num_images)
    """
    features, labels = [], []
    for file in glob.glob(os.path.join(folder, '*.jpg')):
        img = cv2.imread(file)
        if img is None:
            continue
        feat  = extract_hybrid_features(img)
        label = os.path.basename(file).split('_')[0]
        features.append(feat)
        labels.append(label)
    return np.array(features), np.array(labels)


def train_svm(X, y):
    """
    GridSearch over SVC(C=[1,10], kernel=['linear','rbf']), with 3‐fold KFold.
    Print best params + classification_report on train set. Return fitted clf.
    """
    param_grid = {'C': [1, 10], 'kernel': ['linear', 'rbf']}
    kf         = KFold(n_splits=3, shuffle=True, random_state=42)
    clf        = GridSearchCV(SVC(probability=True), param_grid, cv=kf, n_jobs=1)
    clf.fit(X, y)
    print("Best Parameters:", clf.best_params_)
    print(classification_report(y, clf.predict(X)))
    return clf


# ─── 10) SINGLE IMAGE WORKER (for Parallel) ───────────────────────────────────────────────────────────────────────

def process_one_image(split_name, img_path, ann_dir, classifier):
    """
    1) Read image
    2) detect_and_classify_signs
    3) evaluate_ocr_vs_ground_truth
    4) visualize_and_save
    5) return list of metrics
    """
    img = cv2.imread(img_path)
    if img is None:
        return []

    detections = detect_and_classify_signs(img, classifier)
    metrics    = evaluate_ocr_vs_ground_truth(img_path, detections, ann_dir)

    base_name = os.path.basename(img_path)
    out_fname = f"{split_name}_{base_name.replace('.jpg', '_detected.jpg')}"
    out_path  = os.path.join(OUTPUT_IMG_DIR, out_fname)
    visualize_and_save(img, detections, out_path)

    return metrics


# ─── 11) PROCESS A SPLIT (VAL or TEST) IN PARALLEL ──────────────────────────────────────────────────────────────────

def process_split(split_name, img_dir, ann_dir, classifier, output_csv, n_jobs=4):
    """
    Use joblib.Parallel to process each image in img_dir (up to n_jobs at once).
    Write CSV of OCR metrics to output_csv.
    """
    image_paths = glob.glob(os.path.join(img_dir, '*.jpg'))
    if len(image_paths) == 0:
        print(f"[{split_name}] No images found in {img_dir}")
        return

    # Launch up to n_jobs parallel processes
    all_metrics_lists = Parallel(n_jobs=n_jobs)(
        delayed(process_one_image)(split_name, img_path, ann_dir, classifier)
        for img_path in tqdm(image_paths, desc=f"Processing {split_name.upper()}")
    )

    # Flatten results
    all_results = [r for sublist in all_metrics_lists for r in sublist]

    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(output_csv, index=False)
        print(f"[{split_name.upper()}] OCR evaluation CSV → {output_csv}")
    else:
        print(f"[{split_name.upper()}] No OCR vs. GT results (perhaps JSONs are missing).")


# ─── 12) MAIN ────────────────────────────────────────────────────────────────────────────────────────────────────────

def main():
    # 1) Load train data, train SVM
    print("Loading training data from:", TRAIN_IMG_DIR)
    X_train, y_train = load_training_data(TRAIN_IMG_DIR)
    print(f"  Training samples: {len(y_train)}")

    svm_clf = train_svm(X_train, y_train)

    # 2) Save SVM model
    joblib.dump(svm_clf, OUTPUT_MODEL)
    print(f"SVM model saved → {OUTPUT_MODEL}")

    # 3) Process validation set (with n_jobs=4)
    print("\n=== RUNNING VALIDATION SET ===")
    process_split(
        split_name='val',
        img_dir=VAL_IMG_DIR,
        ann_dir=VAL_ANN_DIR,
        classifier=svm_clf,
        output_csv=OUTPUT_VAL_CSV,
        n_jobs=4  # use 4 CPU workers instead of “all”
    )

    # 4) Process test set (with n_jobs=4)
    print("\n=== RUNNING TEST SET ===")
    process_split(
        split_name='test',
        img_dir=TEST_IMG_DIR,
        ann_dir=TEST_ANN_DIR,
        classifier=svm_clf,
        output_csv=OUTPUT_TEST_CSV,
        n_jobs=4
    )


if __name__ == '__main__':
    main()