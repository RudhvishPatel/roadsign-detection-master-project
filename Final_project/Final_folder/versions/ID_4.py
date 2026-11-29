import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
import os

# Paths to image folders
base_path = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/Final_folder/versions/selected_image'
train_folder = os.path.join(base_path, 'archive', 'train')
test_folder = base_path  # Full images for testing

# Define the 8 sign classes based on your subfolder structure
sign_classes = [str(i) for i in range(1, 9)]  # ['1', '2', '3', '4', '5', '6', '7', '8']

# Ensure directories exist
os.makedirs(train_folder, exist_ok=True)
os.makedirs(test_folder, exist_ok=True)

### Preprocessing Function
def preprocess_image(img):
    """Preprocess image: standardize size and convert to required color spaces."""
    img_resized = cv2.resize(img, (64, 64))  # Standard size for consistency
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)  # For color segmentation
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)  # For shape processing
    equalized = cv2.equalizeHist(gray)  # Normalize brightness/contrast
    return hsv, gray, equalized

### Feature Extraction (Optional for Training)
def extract_features_paper1(img_hsv, img_gray):
    """Features from Paper 1 (ISPRS 2014): HOG Descriptors"""
    hog_features, _ = hog(img_gray, orientations=6, pixels_per_cell=(4, 4), cells_per_block=(4, 4),visualize=True, transform_sqrt=True)
    return hog_features

### Load Training Data (Optional)
def load_training_data(folder, feature_method):
    """Load cropped images from subfolders '1' to '8' for training."""
    features, labels = [], []
    for label in sign_classes:
        subdir = os.path.join(folder, label)
        if not os.path.isdir(subdir):
            print(f"Warning: Subfolder {subdir} not found, skipping.")
            continue
        for filename in os.listdir(subdir):
            img_path = os.path.join(subdir, filename)
            img = cv2.imread(img_path)
            if img is not None:
                hsv, gray, _ = preprocess_image(img)
                feat = feature_method(hsv, gray)
                features.append(feat)
                labels.append(label)
            else:
                print(f"Warning: Could not load {img_path}")
    return np.array(features), np.array(labels)

### Detection Method
def detect_signs_paper1(image):
    """Detection from Paper 1 (ISPRS 2014): HSI Color + Circular Hough"""
    hsi = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)  # HSI approximated as HSV
    # Color thresholds (adjust these for Russian signs if needed)
    mask_blue = cv2.inRange(hsi, (180//2, 102, 0), (290//2, 255, 255))  # Blue signs
    mask_red = cv2.inRange(hsi, (0, 38, 0), (22//2, 255, 255)) | cv2.inRange(hsi, (306//2, 38, 0), (360//2, 255, 255))  # Red signs
    mask_yellow = cv2.inRange(hsi, (18//2, 0.5*255, 0), (72//2, 204, 255))  # Yellow signs
    mask = mask_blue | mask_red | mask_yellow
    
    # Apply median filter to reduce noise
    mask = cv2.medianBlur(mask, 3)
    
    # Edge detection and contour finding
    edges = cv2.Canny(mask, 100, 200)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Circular Hough transform for circular signs
    circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=10, maxRadius=100)
    
    # Store intermediate results for visualization
    intermediate = {'mask': mask, 'edges': edges}
    rois = []
    
    # Filter contours based on area and aspect ratio
    for cnt in contours:
        if cv2.contourArea(cnt) > 250 and cv2.contourArea(cnt) < 1500:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / h
            if 0.4 < aspect < 1.6:  # Reasonable aspect ratio for signs
                rois.append((x, y, w, h))
    
    # Add detected circles as ROIs
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for (x, y, r) in circles[0, :]:
            rois.append((x-r, y-r, 2*r, 2*r))
    
    return rois, intermediate

### Visualization Functions
def visualize_intermediate(image, intermediate, title_prefix):
    """Visualize intermediate detection steps."""
    for key, img in intermediate.items():
        plt.figure()
        if len(img.shape) == 2:
            plt.imshow(img, cmap='gray')
        else:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(f"{title_prefix}: {key}")
        plt.axis('off')
        plt.show()

def visualize_detection(image, rois, title):
    """Visualize detected regions of interest (ROIs) on the image."""
    img_copy = image.copy()
    for (x, y, w, h) in rois:
        cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)  # Green rectangle
    plt.figure()
    plt.imshow(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

### Main Execution
if __name__ == "__main__":
    # Optional: Load training data (uncomment if you want to extract features)
    # print("Loading training data...")
    # features, labels = load_training_data(train_folder, extract_features_paper1)
    # print(f"Loaded {len(features)} training samples.")

    # Define detection method
    detection_methods = {
        'Paper1_HSI_Hough': detect_signs_paper1,
    }
    
    # Test on full images from test_folder
    for det_name, det_method in detection_methods.items():
        print(f"\nTesting with Detection Method: {det_name}")
        for filename in os.listdir(test_folder):
            img_path = os.path.join(test_folder, filename)
            image = cv2.imread(img_path)
            if image is None:
                print(f"Warning: Could not load {img_path}")
                continue
            
            # Perform detection
            rois, intermediate = det_method(image)
            
            # Visualize intermediate steps and detected ROIs
            visualize_intermediate(image, intermediate, f"{det_name} - {filename}")
            visualize_detection(image, rois, f"{det_name} - {filename}")