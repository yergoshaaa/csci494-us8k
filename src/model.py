"""M2: the one CNN used in every condition (about 99K parameters).

Shapes for a batch of B log-mel inputs:
    [B, 1, 64, 173] -> block 1 -> [B, 16, 32, 86] -> block 2 -> [B, 32, 16, 43]
    -> block 3 -> [B, 64, 8, 21] -> block 4 -> [B, 128, 4, 10]
    -> global average pooling -> [B, 128] -> linear -> [B, 10] logits
No softmax here: nn.CrossEntropyLoss applies log-softmax itself.
"""
import torch.nn as nn


class SmallCNN(nn.Module):
    def __init__(self, n_classes=10, channels=(16, 32, 64, 128), dropout=0.0):
        super().__init__()
        if not channels or len(channels) > 6 or any(
                isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in channels):
            raise ValueError('channels must contain 1 to 6 positive integers')
        if not 0 <= dropout < 1:
            raise ValueError('dropout must be in [0, 1)')
        ch = [1, *channels]
        layers = []
        for cin, cout in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(cin, cout, kernel_size=3, padding=1),
                       nn.BatchNorm2d(cout),
                       nn.ReLU(),
                       nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(ch[-1], n_classes)

    def forward(self, x):                       # x: [B, 1, 64, 173]
        x = self.features(x).mean(dim=(2, 3))   # global average pooling -> [B, 128]
        return self.head(self.dropout(x))       # dropout after GAP, before classifier


def n_params(model):
    return sum(p.numel() for p in model.parameters())
