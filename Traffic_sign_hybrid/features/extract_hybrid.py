
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from keras.applications.vgg16 import VGG16, preprocess_input
from keras.preprocessing.image import img_to_array
from keras.models import Model

# Configuration constants
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5]
MIN_AREA = 200
MAX_AREA = 1500
SMALL_AREA_THRESHOLD = 500

# Initialize VGG16 block3_pool model
_vgg_base = VGG16(weights='imagenet', include_top=False)
vgg_model = Model(inputs=_vgg_base.input,
                  outputs=_vgg_base.get_layer('block3_pool').output)


def image_pyramid(image):
    """
    Yield (resized_image, scale_factor) for each scale.
    """
    for scale in SCALES:
        h, w = int(image.shape[0]*scale), int(image.shape[1]*scale)
        yield cv2.resize(image, (w, h)), scale


def adaptive_color_threshold(image):
    """
    Combine adaptive threshold on V channel with red/blue/yellow masks.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    thresh = cv2.adaptiveThreshold(v, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY,
                                   11, 2)
    mask_blue = cv2.inRange(hsv, (90, 102, 0), (145, 255, 255))
    mask_red = (cv2.inRange(hsv, (0, 50, 0), (10, 255, 255)) |
                cv2.inRange(hsv, (170, 50, 0), (180, 255, 255)))
    mask_yellow = cv2.inRange(hsv, (20, 100, 100), (30, 255, 255))
    mask = thresh & (mask_blue | mask_red | mask_yellow)

    # Morphological close with adaptive kernel size
    area = image.shape[0] * image.shape[1]
    k = 3 if area < SMALL_AREA_THRESHOLD**2 else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def generate_candidate_regions(image):
    """
    Return bounding boxes of connected components filtered by area.
    """
    mask = adaptive_color_threshold(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for cnt in contours:
        a = cv2.contourArea(cnt)
        if not (MIN_AREA < a < MAX_AREA):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        regions.append((x, y, w, h))
    return regions


def get_cnn_features(patch):
    """
    Resize to 224×224, preprocess, and extract block3_pool features.
    """
    img = cv2.resize(patch, (224, 224))
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feats = vgg_model.predict(arr)
    return feats.flatten()


def extract_hybrid_features(patch):
    """
    Concatenate HOG, LBP, and CNN-b3 features for a patch.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    # HOG
    hog_feats, _ = hog(gray,
                       orientations=6,
                       pixels_per_cell=(4, 4),
                       cells_per_block=(4, 4),
                       visualize=True,
                       transform_sqrt=True)
    # LBP
    lbp = local_binary_pattern(gray, P=8, R=0.5, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
    # CNN
    cnn_feats = get_cnn_features(patch)

    return np.concatenate([hog_feats, cnn_feats, hist])
