import joblib
import torch
from models.cnn_model import build_resnet18


def save_svm(model, path):
    """Save an SVM model to disk."""
    joblib.dump(model, path)


def load_svm(path):
    """Load an SVM model from disk."""
    return joblib.load(path)


def save_cnn(model, path):
    """Save a PyTorch CNN state dict."""
    torch.save(model.state_dict(), path)


def load_cnn(path, num_classes, device='cpu'):
    """
    Load a CNN model state dict into a fresh architecture.
    """
    model = build_resnet18(num_classes, pretrained=False)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
