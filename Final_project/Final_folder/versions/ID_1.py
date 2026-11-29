import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

def detect_road_signs(image):
    """
    Detects potential road signs using color segmentation for red, blue, yellow,
    and optionally white (for red+white or blue+white signs), along with morphological filtering
    and contour detection.
    
    Returns the output image with highlighted regions and the binary mask.
    """
    # Convert image to HSV color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # --- Step 1: Color Segmentation ---
    # Red segmentation (needs two ranges due to hue wrap-around)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = cv2.bitwise_or(mask_red1, mask_red2)
    
    # Blue segmentation
    lower_blue = np.array([100, 150, 0])
    upper_blue = np.array([140, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Yellow segmentation
    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # White segmentation (optional; helps with red+white, blue+white signs)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 50, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    # Combine the masks
    # Basic combination: red, blue, and yellow are always included.
    combined_mask = cv2.bitwise_or(mask_red, mask_blue)
    combined_mask = cv2.bitwise_or(combined_mask, mask_yellow)
    # Optionally, if you want to include white regions:
    # combined_mask = cv2.bitwise_or(combined_mask, mask_white)
    
    # --- Step 2: Morphological Filtering ---
    # Use an elliptical kernel to preserve sign shapes.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_clean = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # --- Step 3: Contour Detection ---
    # Find contours in the cleaned mask.
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output_image = image.copy()
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:  # Filter out very small regions.
            continue
        
        # Optional: Approximate contour to filter shapes further.
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        # Filter if the shape has at least 3 vertices.
        if len(approx) >= 3:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    return output_image, mask_clean

if __name__ == "__main__":
    # Update the folder path to your absolute path
    images_folder = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/Final_folder/selected_image/*.*'
    image_files = glob.glob(images_folder)
    
    if not image_files:
        print("No images found in the specified folder.")
    else:
        for image_file in image_files:
            img = cv2.imread(image_file)
            if img is None:
                continue
            # Resize for consistent processing (optional)
            img_resized = cv2.resize(img, (640, 480))
            
            # Detect road signs
            output, mask = detect_road_signs(img_resized)
            
            # Display the results
            plt.figure(figsize=(12, 6))
            plt.subplot(1, 2, 1)
            plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
            plt.title("Detected Road Signs")
            plt.axis("off")
            
            plt.subplot(1, 2, 2)
            plt.imshow(mask, cmap="gray")
            plt.title("Color Segmentation Mask")
            plt.axis("off")
            
            plt.tight_layout()
            plt.show()