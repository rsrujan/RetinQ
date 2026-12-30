import torch
from torch import nn
import numpy as np
from .prepare import enhance


def tensor(rgb, clahe=False):
    if clahe:
        rgb = enhance(rgb)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2,0,1).float()/255
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


class RetinQ(nn.Module):
    def __init__(self, arch='cnn', pretrained=False):
        super().__init__()
        if arch == 'cnn':
            blocks = []
            channels = 3
            for width in (16,32,64,128):
                blocks.extend([nn.Conv2d(channels,width,3,2,1,bias=False),
                               nn.BatchNorm2d(width),nn.ReLU()])
                channels = width
            self.features = nn.Sequential(*blocks)
        elif arch == 'resnet18':
            from torchvision.models import resnet18, ResNet18_Weights
            net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.features = nn.Sequential(*list(net.children())[:-2])
            channels = 512
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
                                  nn.Dropout(.25),nn.Linear(channels,5))

    def forward(self,x):
        return self.head(self.features(x))


def explain(model,x):
    features = model.features(x).detach().requires_grad_(True)
    scores = model.head(features)
    grade = int(scores.argmax(1).item())
    grad, = torch.autograd.grad(scores[0,grade],features)
    heat = (grad.mean((2,3),keepdim=True)*features).sum(1).relu()[0]
    heat = heat.detach().numpy()
    return scores.detach().softmax(1)[0].tolist(), heat/max(float(heat.max()),1e-10)
