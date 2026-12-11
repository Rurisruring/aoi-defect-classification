"""Models: a small CNN trained from scratch (Part 2) and pretrained backbones (Part 3)."""
import torch.nn as nn

NUM_CLASSES = 6


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Baseline: 4 conv blocks (32-64-128-256), global average pooling, linear head.
    Input is 1-channel grayscale; no pretrained weights."""

    def __init__(self, num_classes=NUM_CLASSES, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 1
        for w in widths:
            layers.append(conv_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(name, pretrained=True):
    """name: 'baseline' or any timm model name (e.g. 'resnet18', 'efficientnet_b0').

    Grayscale input for pretrained models: timm's in_chans=1 sums the pretrained
    first-conv weights over the RGB channels. This is mathematically the same as
    feeding the grey image copied into 3 channels, but 3x cheaper for the first layer.
    The last layer is replaced by a new 6-class head (num_classes=6).
    """
    if name == "baseline":
        return SmallCNN()
    import timm

    return timm.create_model(name, pretrained=pretrained, num_classes=NUM_CLASSES, in_chans=1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
