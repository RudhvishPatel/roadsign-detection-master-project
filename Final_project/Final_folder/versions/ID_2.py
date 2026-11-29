import cv2
import numpy as np
import os

def preprocess_image(image):
    """Applies preprocessing techniques: noise removal, contrast adjustment, and color space conversion."""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian filtering for noise reduction
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply histogram equalization for contrast enhancement
    equalized = cv2.equalizeHist(blurred)
    
    return equalized

def detect_edges(image):
    """
    Detects edges using Canny edge detection.
    Tweaked thresholds to reduce noise.
    """
    return cv2.Canny(image, 80, 200)  # Was (50, 150)

def morphological_processing(edges):
    """
    Applies morphological operations to refine edges.
    Larger kernel and more iterations to remove noise.
    """
    kernel = np.ones((5, 5), np.uint8)  # Was (3, 3)
    # Close small gaps
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Open to remove small specks
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened

def detect_shapes(image, original, min_area=500):
    """
    Detects common road sign shapes and highlights them.
    Now skips small contours to reduce noise.
    """
    contours, _ = cv2.findContours(image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        # Skip very small contours
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        
        approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        x, y, w, h = cv2.boundingRect(approx)
        
        if len(approx) == 3:  # Triangle (Yield sign)
            cv2.rectangle(original, (x, y), (x + w, y + h), (0, 255, 255), 3)
        elif len(approx) == 4:  # Rectangular or Square (Speed limit, guide signs)
            cv2.rectangle(original, (x, y), (x + w, y + h), (0, 255, 255), 3)
        elif len(approx) > 6:  # Circular (Speed limit, do not enter)
            cv2.rectangle(original, (x, y), (x + w, y + h), (0, 255, 255), 3)
    
    return original

def process_image(image_path, output_folder):
    """Loads an image, applies processing steps, and highlights detected road signs.
       The resulting image is saved to the output folder."""
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error loading image: {image_path}")
        return None
    
    preprocessed = preprocess_image(image)
    edges = detect_edges(preprocessed)
    morphed = morphological_processing(edges)
    result = detect_shapes(morphed, image)
    
    # Get the base filename and create a new filename for the output
    filename = os.path.basename(image_path)
    if filename.lower().endswith(".jpg"):
        new_filename = filename.replace(".jpg", "_highlighted.jpg")
    elif filename.lower().endswith(".jpeg"):
        new_filename = filename.replace(".jpeg", "_highlighted.jpeg")
    else:
        new_filename = "highlighted_" + filename
        
    output_path = os.path.join(output_folder, new_filename)
    cv2.imwrite(output_path, result)
    return output_path

if __name__ == "__main__":
    image_folder = "./selected_image"  # Folder containing input images
    output_folder = "./output"  # Folder to save highlighted images

    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    processed_images = []
    
    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg")):
            image_path = os.path.join(image_folder, filename)
            highlighted_image = process_image(image_path, output_folder)
            if highlighted_image is not None:
                processed_images.append(highlighted_image)
    
    print("Processing complete. Highlighted images saved in:", output_folder)