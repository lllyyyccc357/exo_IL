import torch
from torch import nn


class LightweightVisionEncoder(nn.Module):
    """RGB [B,3,H,W], float [0,1] -> two geometry/context tokens [B,2,128]."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.GELU(),
                                 nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(64, 256)

    def forward(self, image, valid=None):
        if valid is not None:
            image = torch.where(valid[:, None, None, None].bool(), image, torch.zeros_like(image))
        out = self.head(self.net(image).flatten(1)).reshape(-1, 2, 128)
        return out if valid is None else out.masked_fill(~valid[:, None, None].bool(), 0)


class HandheldEncoder(nn.Module):
    """[enable, withdraw edge, age seconds, valid] -> one 128-D token."""
    def __init__(self, input_dim=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.GELU(), nn.Linear(64, 128))

    def forward(self, features):
        return self.net(features).unsqueeze(-2)
