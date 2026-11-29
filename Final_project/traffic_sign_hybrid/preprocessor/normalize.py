# traffic_sign_hybrid/preprocessor/normalize.py

import cv2
import numpy as np

def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Convert to YCrCb, equalize the Y channel, convert back.
    Helps improve contrast.
    """
    if len(image.shape) == 2 or image.shape[2] == 1:
        return cv2.equalizeHist(image)

    # Convert to YCrCb
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    equalized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return equalized

def contrast_stretch(image: np.ndarray) -> np.ndarray:
    """
    Simple contrast stretching: scale pixel intensities to full 0–255 range.
    """
    in_min = np.percentile(image, 2)
    in_max = np.percentile(image, 98)
    stretched = np.clip((image.astype(np.float32) - in_min) * (255.0 / (in_max - in_min)), 0, 255)
    return stretched.astype(np.uint8)

def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Full normalization pipeline: histogram equalization + contrast stretch.
    """
    img_eq = histogram_equalization(image)
    img_cs = contrast_stretch(img_eq)
    return img_cs