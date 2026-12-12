import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def create_mobilenet_v2(num_classes=8, pretrained=True):
    """
    Create a MobileNetV2 model for PCB defect classification.

    Args:
        num_classes: Number of PCB defect classes.
        pretrained: Whether to load ImageNet pretrained weights.

    Returns:
        Configured MobileNetV2 model.
    """

    weights = (
        MobileNet_V2_Weights.DEFAULT
        if pretrained
        else None
    )

    model = mobilenet_v2(weights=weights)

    model.freeze_backbone = True

    # Freeze the pretrained feature extractor.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Replace the original ImageNet classification layer.
    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        num_classes,
    )

    return model