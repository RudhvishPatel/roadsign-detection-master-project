# traffic_sign_hybrid/classifier/resnet_gtsrb.py
import cv2
import torch
from torchvision import models, transforms
import numpy as np
from PIL import Image

class ResNetGTSRB:
    def __init__(self, checkpoint_path: str, device: str = None):
        """
        Initialize a ResNet-based classifier trained on GTSRB (43 classes).
        checkpoint_path: path to the .pth file for the model.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Use ResNet18 (or ResNet50) architecture
        self.model = models.resnet18(pretrained=False)
        num_features = self.model.fc.in_features
        self.model.fc = torch.nn.Linear(num_features, 43)  # GTSRB has 43 classes

        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
        self.model.to(self.device).eval()

        # Image preprocessing pipeline
        self.preprocess = transforms.Compose([
            transforms.Resize((32, 32)),    # GTSRB images are 32×32
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.3403, 0.3121, 0.3214],
                                 std=[0.2724, 0.2608, 0.2669])  # GTSRB mean/std
        ])

        # Load class names
        with open("configs/gtsrb_classes.txt", "r") as f:
            self.classes = [line.strip() for line in f]

    def classify(self, image: np.ndarray) -> (int, float):
        """
        Classify a cropped BGR image (np.ndarray).
        Returns (predicted_class_id, confidence_score).
        """
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        input_t = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(input_t)
            probs = torch.nn.functional.softmax(output[0], dim=0)
            conf, pred = torch.max(probs, 0)
        return int(pred.item()), float(conf.item())

if __name__ == "__main__":
    import cv2
    # Quick test
    classifier = ResNetGTSRB(checkpoint_path="resnet_weights/resnet18_gtsrb.pth")
    test_crop = cv2.imread("road_sign_images/crop_sample.jpg")
    cls_id, conf = classifier.classify(test_crop)
    print(f"Predicted class: {cls_id}, confidence: {conf:.4f}")