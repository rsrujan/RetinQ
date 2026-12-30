"""RetinQ experiment H. Shared severity score with ordered cutpoints."""
import torch
from torch import nn
from torch.nn import functional as F


class OrdinalHead(nn.Module):
    """Return raw logits for grade > 0, > 1, > 2 and > 3."""
    def __init__(self, channels=512):
        super().__init__()
        self.score = nn.Linear(channels, 1, bias=False)
        self.first = nn.Parameter(torch.tensor([-1.5]))
        # softplus(inverse_softplus(1)) initializes each gap to one.
        self.raw_gaps = nn.Parameter(torch.log(torch.expm1(torch.ones(3))))

    def cutpoints(self):
        offsets = F.softplus(self.raw_gaps).cumsum(dim=0)
        return torch.cat((self.first, self.first + offsets))

    def forward(self, features):
        return self.score(features) - self.cutpoints()


class OrdinalRetinQ(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        base = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(base.children())[:-2])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.25), OrdinalHead(base.fc.in_features))

    def forward(self, x):
        return self.head(self.features(x))


def predict_grade(logits):
    """Count thresholds with probability strictly above 0.5."""
    return (logits > 0).sum(dim=-1)
