"""CNN on log-mel spectrograms: input (N,1,64,198) -> 3 logits (speech, music, noise)."""
import torch
import torch.nn as nn

CLASSES = ["speech", "music", "noise"]


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True), nn.MaxPool2d(2))


class AudioCNN(nn.Module):
    def __init__(self, n_classes=3, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.drop(x))
