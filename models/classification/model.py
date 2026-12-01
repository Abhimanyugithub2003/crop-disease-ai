"""Classification model factory supporting EfficientNet-B0, MobileNetV3, and ResNet50."""
import torch.nn as nn
from torchvision import models


def build(num_classes: int, pretrained: bool = True, arch: str = "efficientnet_b0") -> nn.Module:
    """Build a transfer-learning classifier for the requested backbone architecture."""
    weights = "DEFAULT" if pretrained else None
    if arch == "mobilenet_v3":
        m = models.mobilenet_v3_small(weights=weights)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif arch == "resnet50":
        m = models.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        m = models.efficientnet_b0(weights=weights)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def target_layer(model: nn.Module, arch: str = "efficientnet_b0") -> nn.Module:
    """Return the final convolutional layer used for Grad-CAM visualization."""
    if arch == "resnet50":
        return model.layer4[-1]
    return model.features[-1]
