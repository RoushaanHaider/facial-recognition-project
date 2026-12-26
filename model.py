import torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))
    def forward(self, x):
        return F.relu(self.f(x) + self.skip(x))

class FaceNet(nn.Module):
    def __init__(self, emb=128):
        super().__init__()
        self.net = nn.Sequential(Block(3, 32, 2), Block(32, 64, 2), Block(64, 128, 2),
                                 Block(128, 256, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(0.3), nn.Linear(256, emb))
    def forward(self, x):
        return F.normalize(self.net(x), dim=1)
