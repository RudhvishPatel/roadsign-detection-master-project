import torch
from torchvision.models import resnet18

def build_resnet18(num_classes, pretrained=True):
    """
    Construct a ResNet18 model with a custom final layer.
    """
    model = resnet18(pretrained=pretrained)
    in_feats = model.fc.in_features
    model.fc = torch.nn.Linear(in_feats, num_classes)
    return model
