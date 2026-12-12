"""Models. Input is always the log-mel array (N,1,64,198) from MATLAB; output is 3 logits.

BandMLP  (main model): mean and std of each mel band (128 numbers) -> 32 -> 3
AudioCNN (comparison): three small conv blocks on the whole spectrogram
"""
import torch
import torch.nn as nn


class BandMLP(nn.Module):
    def __init__(self, n_classes=3, hidden=32, dropout=0.3, n_mels=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * n_mels, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    @staticmethod
    def prepare(x):
        """(N,1,64,198) -> (N,128): per-band mean and std over time."""
        return torch.cat([x[:, 0].mean(dim=2), x[:, 0].std(dim=2)], dim=1)

    def forward(self, f):
        return self.net(f)


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class AudioCNN(nn.Module):
    def __init__(self, n_classes=3, dropout=0.3, widths=(16, 32, 64)):
        super().__init__()
        chans = (1,) + tuple(widths)
        self.features = nn.Sequential(*[_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], n_classes)

    @staticmethod
    def prepare(x):
        return x

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.features(x)).flatten(1)))


MODELS = {'mlp': BandMLP, 'cnn': AudioCNN}
