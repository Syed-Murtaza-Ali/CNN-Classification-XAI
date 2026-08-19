"""
ResNet-18 model setup for fine-tuning on Oxford-IIIT Pet.
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def build_model(num_classes=37, pretrained=True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_target_layer(model):
    """The single layer used by ALL THREE XAI methods, for fairness.

    layer4[-1] is the last residual block of the last stage -- the final
    layer with spatial resolution (7x7 @ 224 input) and the most
    class-discriminative features. Grad-CAM, Grad-CAM++, and Score-CAM
    must all read from this exact layer so differences in results reflect
    differences between the METHODS, not differences in WHERE they look.
    """
    return model.layer4[-1]


def freeze_backbone(model):
    """Optional: freeze all layers except the final FC head (stage-1 of two-stage fine-tuning)."""
    for name, param in model.named_parameters():
        param.requires_grad = "fc" in name
    return model


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True
    return model
