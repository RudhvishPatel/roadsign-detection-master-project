import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from enum import Enum

class SignType(Enum):
    REGULATORY = 1
    WARNING = 2
    GUIDE = 3

class RoadSignDetector:
    def __init__(self):
        # Color ranges for different sign types (in HSV space)
        self.color_ranges = {
            # Red signs (stop, yield, do not enter)
            "red": [
                {"lower": np.array([0, 100, 100]), "upper": np.array([10, 255, 255])},
                {"lower": np.array([160, 100, 100]), "upper": np.array([180, 255, 255])}
            ],
            # Yellow signs (warning)
            "yellow": [
                {"lower": np.array([20, 100, 100]), "upper": np.array([35, 255, 255])}
            ],
            # White signs (speed limit, regulatory)
            "white": [
                {"lower": np.array([0, 0, 200]), "upper": np.array([180, 30, 255])}
            ],
            # Blue signs (info, services)
            "blue": [
                {"lower": np.array([100, 100, 100]), "upper": np.array([130, 255, 255])}
            ],
            # Green signs (guide, direction)
            "green": [
                {"lower": np.array([40, 50, 50]), "upper": np.array([80, 255, 255])}
            ]
        }
        
        # Shape-based classification parameters
        self.shapes = {
            "octagon": {"sides": 8, "sign_type": SignType.REGULATORY, "examples": ["Stop"]},
            "triangle": {"sides": 3, "sign_type": SignType.WARNING, "examples": ["Yield", "Warning"]},
            "circle": {"sides": 0, "sign_type": SignType.REGULATORY, "examples": ["Speed Limit", "No Entry"]},
            "rectangle": {"sides": 4, "sign_type": SignType.GUIDE, "examples": ["Guide", "Information"]}
        }

    def preprocess_image(self, image):
        """
        Preprocess the image to enhance sign visibility.
        Applies Gaussian blur and histogram equalization (in YUV space).
        """
        processed = image.copy()
        processed = cv2.GaussianBlur(processed, (5, 5), 0)
        yuv_img = cv2.cvtColor(processed, cv2.COLOR_BGR2YUV)
        yuv_img[:,:,0] = cv2.equalizeHist(yuv_img[:,:,0])
        processed = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2BGR)
        return processed

    def detect_by_color(self, image):
        """
        Detect potential sign regions based on color.
        Returns both a combined mask and individual color masks.
        """
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        color_masks = {}
        
        for color, ranges in self.color_ranges.items():
            color_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
            for range_data in ranges:
                current_mask = cv2.inRange(hsv_image, range_data["lower"], range_data["upper"])
                color_mask = cv2.bitwise_or(color_mask, current_mask)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
            color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
            color_masks[color] = color_mask
        
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        for mask in color_masks.values():
            combined_mask = cv2.bitwise_or(combined_mask, mask)
            
        return combined_mask, color_masks

    def detect_edges(self, image):
        """
        Apply edge detection for shape analysis.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        kernel = np.ones((3, 3), np.uint8)
        dilated_edges = cv2.dilate(edges, kernel, iterations=1)
        return dilated_edges

    def analyze_shape(self, contour):
        """
        Analyze shape of a contour to determine the type of sign.
        Returns shape type, number of sides, aspect ratio, and extent.
        """
        perimeter = cv2.arcLength(contour, True)
        epsilon = 0.03 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        num_sides = len(approx)
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h != 0 else 0
        extent = float(area) / (w * h) if w * h != 0 else 0
        shape_type = None
        if num_sides > 8 or (num_sides >= 6 and extent > 0.7):
            shape_type = "circle"
        elif num_sides == 3:
            shape_type = "triangle"
        elif 7 <= num_sides <= 9:
            shape_type = "octagon"
        elif 4 <= num_sides <= 6:
            if 0.9 <= aspect_ratio <= 1.1:
                shape_type = "square"
            else:
                shape_type = "rectangle"
        return shape_type, num_sides, aspect_ratio, extent

    def determine_dominant_color(self, roi, color_masks, x, y, w, h):
        """
        Determine the dominant color in a region based on the precomputed color masks.
        """
        max_pixels = 0
        dominant_color = "unknown"
        for color, mask in color_masks.items():
            color_roi = mask[y:y+h, x:x+w]
            pixels = cv2.countNonZero(color_roi)
            if pixels > max_pixels:
                max_pixels = pixels
                dominant_color = color
        return dominant_color

    def detect_signs(self, image):
        """
        Main method to detect road signs in an image.
        Returns a list of detected signs with bounding boxes and labels.
        """
        processed_image = self.preprocess_image(image)
        color_mask, color_masks = self.detect_by_color(processed_image)
        edges = self.detect_edges(processed_image)
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        detected_signs = []
        
        for contour in contours:
            if cv2.contourArea(contour) < 500:
                continue
                
            x, y, w, h = cv2.boundingRect(contour)
            shape_type, num_sides, aspect_ratio, extent = self.analyze_shape(contour)
            roi = processed_image[y:y+h, x:x+w]
            color_name = self.determine_dominant_color(roi, color_masks, x, y, w, h)
            sign_type = None
            sign_name = "Unknown"
            
            if shape_type == "octagon" and color_name == "red":
                sign_type = SignType.REGULATORY
                sign_name = "Stop"
            elif shape_type == "triangle" and color_name == "red":
                sign_type = SignType.REGULATORY
                sign_name = "Yield"
            elif shape_type == "triangle" and color_name == "yellow":
                sign_type = SignType.WARNING
                sign_name = "Warning"
            elif shape_type == "circle" and (color_name == "red" or color_name == "white"):
                sign_type = SignType.REGULATORY
                sign_name = "Speed Limit/Regulatory"
            elif shape_type in ["rectangle", "square"] and color_name == "green":
                sign_type = SignType.GUIDE
                sign_name = "Guide/Direction"
            elif shape_type in ["rectangle", "square"] and color_name == "blue":
                sign_type = SignType.GUIDE
                sign_name = "Information/Services"
            elif shape_type in ["rectangle", "square"] and color_name == "white":
                sign_type = SignType.REGULATORY
                sign_name = "Regulatory"
            
            if sign_type is not None:
                detected_signs.append({
                    "bbox": (x, y, w, h),
                    "shape": shape_type,
                    "color": color_name,
                    "sign_type": sign_type,
                    "sign_name": sign_name,
                    "contour": contour
                })
                
        return detected_signs

    def highlight_signs(self, image, detected_signs):
        """
        Draw bounding boxes and labels for detected signs on the image.
        """
        result = image.copy()
        for sign in detected_signs:
            x, y, w, h = sign["bbox"]
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 255), 2)
            label = f"{sign['sign_name']} ({sign['shape']}, {sign['color']})"
            cv2.putText(result, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        return result

    def process_image(self, image_path):
        """
        Process a single image, detect road signs, and return the highlighted image and detection details.
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Cannot read image at {image_path}")
            return None, []
        detected_signs = self.detect_signs(image)
        result = self.highlight_signs(image, detected_signs)
        return result, detected_signs

def main():
    # Change folder_path to the folder containing your images.
    folder_path = '/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/Final_folder/versions/selected_image/'
    results_folder = "results"
    os.makedirs(results_folder, exist_ok=True)
    
    detector = RoadSignDetector()
    
    if not os.path.exists(folder_path):
        print(f"Directory '{folder_path}' not found. Please provide a valid folder path.")
        return
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(folder_path, filename)
            print(f"Processing {filename}...")
            result, detected_signs = detector.process_image(image_path)
            if result is not None:
                print(f"Found {len(detected_signs)} sign(s):")
                for i, sign in enumerate(detected_signs):
                    print(f"  Sign {i+1}: {sign['sign_name']} ({sign['shape']}, {sign['color']})")
                # Save result in the results folder
                output_path = os.path.join(results_folder, filename)
                cv2.imwrite(output_path, result)
                print(f"Saved result to {output_path}\n")
    
    print("Processing complete.")

def test_single_image(image_path):
    detector = RoadSignDetector()
    result, detected_signs = detector.process_image(image_path)
    if result is not None:
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title(f"Detected Signs in {os.path.basename(image_path)}")
        plt.axis('off')
        plt.show()
        print(f"Found {len(detected_signs)} sign(s):")
        for i, sign in enumerate(detected_signs):
            print(f"  Sign {i+1}: {sign['sign_name']} ({sign['shape']}, {sign['color']})")

if __name__ == "__main__":
    main()
    # Optionally, test a single image:
    # test_single_image('/Users/rudhvishpatel/Documents/Depaul Work/Image_Processing /Final project/code/images/LGuRjj59ZQ5uiCLJJisq_A.jpg')