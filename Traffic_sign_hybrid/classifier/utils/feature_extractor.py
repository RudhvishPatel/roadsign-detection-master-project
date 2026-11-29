import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from keras.applications.vgg16 import VGG16, preprocess_input
from keras.preprocessing.image import img_to_array
from keras.models import Model

# HOG configuration
HOG_ORIENTATIONS = 6
HOG_PIXELS_PER_CELL = (4, 4)
HOG_CELLS_PER_BLOCK = (4, 4)
# Minimum patch dimensions for HOG
MIN_H = HOG_PIXELS_PER_CELL[0] * HOG_CELLS_PER_BLOCK[0]
MIN_W = HOG_PIXELS_PER_CELL[1] * HOG_CELLS_PER_BLOCK[1]

# Initialize VGG16 block3_pool model
_vgg_base = VGG16(weights='imagenet', include_top=False)
vgg_model = Model(inputs=_vgg_base.input,
                  outputs=_vgg_base.get_layer('block3_pool').output)


def extract_hybrid_features(img):
    """
    Extract combined HOG, CNN (block3_pool), and LBP features.
    Resizes small patches up to minimum HOG size.
    """
    # Ensure patch size meets HOG requirements
    h, w = img.shape[:2]
    if h < MIN_H or w < MIN_W:
        new_h = max(h, MIN_H)
        new_w = max(w, MIN_W)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_feats, _ = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        visualize=True,
        transform_sqrt=True,
        feature_vector=True
    )

    lbp = local_binary_pattern(gray, P=8, R=0.5, method="uniform")
    n_bins = int(8 + 2)
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1), density=True)

    # CNN features
    resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = img_to_array(resized)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    cnn_feats = vgg_model.predict(arr).flatten()

    return np.concatenate([hog_feats, cnn_feats, hist])