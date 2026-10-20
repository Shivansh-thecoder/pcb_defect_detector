"""Small from-scratch CNN baseline for six independent defect labels."""

import torch.nn as nn

ARCHITECTURE = "pcb-cnn-multilabel-v2"


class PCBDefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = (3, 32, 64, 128)
        for incoming, outgoing in zip(channels, channels[1:]):
            layers.extend([nn.Conv2d(incoming, outgoing, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
