"""
ResNet-18 for continual learning on small images.

- nf=64: standard ResNet-18 (~11M parameters).
- nf=20: "reduced ResNet-18" used in GEM / A-GEM papers (~1.1M parameters),
  roughly 10x faster. Use it if you are short on GPU time or on a CPU.

The stem is a 3x3 convolution (no max-pool), as usual for CIFAR. For 64x64
Tiny ImageNet input it uses stride 2, so the cost per image matches CIFAR.
"""

import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, num_classes, nf=64, input_size=32):
        super().__init__()
        stem_stride = 1 if input_size <= 32 else 2
        self.conv1 = nn.Conv2d(3, nf, 3, stem_stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(nf)
        layers, in_planes = [], nf
        for planes, stride in [(nf, 1), (2 * nf, 2), (4 * nf, 2), (8 * nf, 2)]:
            layers += [BasicBlock(in_planes, planes, stride), BasicBlock(planes, planes, 1)]
            in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(8 * nf, num_classes)
        self.feature_dim = 8 * nf

    def features(self, x):
        """Penultimate-layer features (used for memory selection)."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        return F.adaptive_avg_pool2d(out, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))
