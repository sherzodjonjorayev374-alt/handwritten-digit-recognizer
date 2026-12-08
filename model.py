import torch
from torch import nn


class DigitCNN(nn.Module):
    """Compact CNN: 2 conv blocks + MLP head, with BatchNorm and Dropout."""

    def __init__(self):
        super().__init__()
        block = lambda i, o: nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25))
        self.features = nn.Sequential(block(1, 32), block(32, 64))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
                                  nn.Dropout(0.5), nn.Linear(256, 10))

    def forward(self, x):
        return self.head(self.features(x))


if __name__ == "__main__":
    print(DigitCNN()(torch.zeros(2, 1, 28, 28)).shape)
