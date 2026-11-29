# traffic_sign_hybrid/detector/faster_rcnn_detector.py

import torch
import torchvision
from torchvision.transforms import functional as F
import numpy as np

class FasterRCNNDetector:
    def __init__(self, num_classes: int, conf_threshold: float = 0.5, device: str = None):
        """
        Initialize a torchvision Faster R-CNN model (ResNet-50 FPN backbone).
        num_classes: number of object classes (including background).
        conf_threshold: keep boxes above this score.
        device: "cuda" or "cpu".
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load a pre-trained model for classification and return
        # only the features
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        # Replace the classifier head to num_classes
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
        self.model.to(self.device).eval()
        self.conf_threshold = conf_threshold

    def load_weights(self, checkpoint_path: str):
        """
        Load custom weights for Faster R-CNN.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device).eval()

    def detect(self, image: np.ndarray) -> list:
        """
        Detect objects in a numpy BGR image.
        Returns a list of detections: (x1, y1, x2, y2, score, class_id).
        """
        # Convert BGR to RGB and to tensor
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = F.to_tensor(img_rgb).to(self.device)

        with torch.no_grad():
            outputs = self.model([img_tensor])[0]

        boxes = []
        for box, score, cls in zip(outputs["boxes"], outputs["scores"], outputs["labels"]):
            s = float(score.item())
            if s < self.conf_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.tolist())
            class_id = int(cls.item())
            boxes.append((x1, y1, x2, y2, s, class_id))
        return boxes

if __name__ == "__main__":
    # Quick test
    import cv2
    from utils.visualize import draw_boxes

    detector = FasterRCNNDetector(num_classes=43, conf_threshold=0.5)
    # If you have custom weights:
    # detector.load_weights("faster_rcnn_weights.pth")

    test_img = cv2.imread("road_sign_images/sample.jpg")
    dets = detector.detect(test_img)
    output = draw_boxes(test_img.copy(), dets, ["class0", "class1", "..."])
    cv2.imwrite("output/fasterrcnn_test.jpg", output)