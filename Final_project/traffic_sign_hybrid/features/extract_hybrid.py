# features/extract_hybrid.py

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model

# HOG parameters
HOG_PARAMS = {
    'orientations': 9,
    'pixels_per_cell': (8, 8),
    'cells_per_block': (2, 2),
    'block_norm': 'L2-Hys',
    'transform_sqrt': True,
    'feature_vector': True
}

# LBP parameters
LBP_RADIUS = 1
LBP_POINTS = 8 * LBP_RADIUS
LBP_METHOD = 'uniform'

# Load pretrained VGG16 without the fully connected layers
vgg_base = VGG16(weights='imagenet', include_top=False)
vgg_model = Model(inputs=vgg_base.input, outputs=vgg_base.get_layer('block5_pool').output)

def extract_hybrid_features(img):
    # Resize image for HOG and LBP
    img_resized = cv2.resize(img, (64, 64))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # HOG feature
    hog_feat = hog(gray, **HOG_PARAMS)

    # LBP feature
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method=LBP_METHOD)
    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, LBP_POINTS + 3),
        range=(0, LBP_POINTS + 2),
        density=True
    )

    # CNN feature
    cnn_img = cv2.resize(img, (224, 224))
    cnn_input = np.expand_dims(preprocess_input(cnn_img.astype(np.float32)), axis=0)
    cnn_feat = vgg_model.predict(cnn_input, verbose=0).flatten()

    # Concatenate all
    hybrid_feat = np.concatenate([hog_feat, lbp_hist, cnn_feat])
    return hybrid_feat