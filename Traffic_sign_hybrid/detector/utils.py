# detector/utils.py
import joblib
from sklearn.svm import SVC
import torch
from torchvision.models import resnet18


class DetectorUtils:
    """
    Utilities for loading SVM and CNN gating models and classifying patches.
    """
    def __init__(self, svm_path=None, cnn_path=None, cnn_num_classes=None, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.svm = None
        self.cnn = None
        self.label_map = None
        if svm_path:
            self.load_svm(svm_path)
        if cnn_path:
            self.load_cnn(cnn_path, cnn_num_classes)

    def load_svm(self, svm_path):
        """Load a pretrained SVM classifier."""
        self.svm = joblib.load(svm_path)
        print(f"Loaded SVM from {svm_path}")

    def load_cnn(self, cnn_path, num_classes):
        """Load a pretrained CNN classifier (ResNet18)."""
        model = resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(torch.load(cnn_path, map_location=self.device))
        model.to(self.device).eval()
        self.cnn = model
        print(f"Loaded CNN from {cnn_path}")

    def classify_patches(self, patches, small_threshold, feature_extractor):
        """
        Given list of patch images (BGR numpy arrays), perform SVM gating and CNN refinement.
        feature_extractor: function(img) -> feature vector
        small_threshold: area threshold to choose small vs large
        Returns list of (label, score) tuples per patch.
        """
        results = []
        for img in patches:
            h, w = img.shape[:2]
            feats = feature_extractor(img)
            if w*h < small_threshold and self.cnn:
                # CNN classification
                import torchvision.transforms as T
                from PIL import Image
                transform = T.Compose([T.Resize((64,64)), T.ToTensor()])
                tensor = transform(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                tensor = tensor.unsqueeze(0).to(self.device)
                with torch.no_grad():
                    out = self.cnn(tensor)
                    prob = torch.nn.functional.softmax(out, dim=1)
                    score, lbl = torch.max(prob, dim=1)
                results.append((lbl.item(), score.item()))
            else:
                # SVM gating
                score = self.svm.decision_function([feats])[0]
                lbl = self.svm.predict([feats])[0]
                results.append((lbl, max(score)))
        return results
