import torchvision.models as models
from torch import nn
from torchvision.models import (
    alexnet,
    convnext_base,
    efficientnet_b0,
    mobilenet_v2,
    resnext50_32x4d,
    vit_b_16,
)

MODEL_NAMES = [
    "resnet101",
    "resnet50",
    "vit",
    "efficientnet",
    "resnext",
    "convnext",
    "mobilenet",
]


def model_factory(model_name: str, num_classes: int, pretrained: bool = True):
    # TODO: write a test for this
    assert model_name in MODEL_NAMES, f"Unknown model {model_name}"
    if model_name == "resnet101":
        model = models.resnet101(weights="DEFAULT" if pretrained else None)
        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        num_features = model.fc.in_features
        model.fc = nn.Linear(
            num_features, num_classes
        )  # flattened for the desired output
    elif model_name == "resnet50":
        model = models.resnet50(weights="DEFAULT" if pretrained else None)
        model.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        num_features = model.fc.in_features
        model.fc = nn.Linear(
            num_features, num_classes
        )  # flattened for the desired output
    elif model_name == "vit":
        model = vit_b_16(weights="DEFAULT" if pretrained else None)
        num_features = model.heads.head.in_features
        model.heads.head = nn.Linear(num_features, num_classes)
    elif model_name == "efficientnet":
        model = efficientnet_b0(weights="DEFAULT" if pretrained else None)
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)
    elif model_name == "resnext":
        model = resnext50_32x4d(weights="DEFAULT" if pretrained else None)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
    elif model_name == "convnext":
        model = convnext_base(weights="DEFAULT" if pretrained else None)
        num_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(num_features, num_classes)
    elif model_name == "alexnet":
        model = alexnet(weights="DEFAULT" if pretrained else None)
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, num_classes)
    elif model_name == "mobilenet":
        model = mobilenet_v2(weights="DEFAULT" if pretrained else None)
        num_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_features, num_classes)
    else:
        raise ValueError(f"Model {model_name} is not supported.")

    return model
