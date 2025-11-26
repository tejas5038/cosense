from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

class DummyVisionEncoder(nn.Module):
    """Simple conv-based encoder for toy experiments.

    Returns a spatial feature map and a global pooled embedding.
    """

    def __init__(self, in_channels: int = 3, dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, dim, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        x = self.norm(x)
        spatial = F.relu(x)     # [B, C, H', W']
        pooled = spatial.mean(dim=[2, 3])  # [B, C]
        return spatial, pooled
