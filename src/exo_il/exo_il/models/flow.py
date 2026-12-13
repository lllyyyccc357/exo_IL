import torch
from torch import nn


class ConditionalFlowMatchingHead(nn.Module):
    """Rectified flow over flattened bilateral candidate action blocks (64-D)."""
    def __init__(self, condition_dim=128, action_dim=64, steps=8):
        super().__init__()
        if steps <= 0:
            raise ValueError("positive Euler steps required")
        self.action_dim, self.steps = action_dim, steps
        self.net = nn.Sequential(nn.Linear(action_dim+condition_dim+1, 192), nn.SiLU(),
                                 nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, action_dim))

    @staticmethod
    def path(x0, x1, s):
        while s.ndim < x0.ndim:
            s = s.unsqueeze(-1)
        return (1-s)*x0+s*x1, x1-x0

    def forward(self, x, s, condition):
        s = torch.as_tensor(s, dtype=x.dtype, device=x.device)
        s = s.expand(x.shape[0]).reshape(-1, 1)
        return self.net(torch.cat((x.reshape(x.shape[0], -1), s, condition), -1)).reshape_as(x)

    def sample(self, condition, x0=None, steps=None, generator=None, active_mask=None):
        steps = self.steps if steps is None else steps
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError("positive integer steps required")
        x = torch.randn(condition.shape[0], self.action_dim, device=condition.device,
                        dtype=condition.dtype, generator=generator) if x0 is None else x0.clone()
        mask = None
        if active_mask is not None:
            mask = active_mask.to(device=x.device, dtype=torch.bool)
            while mask.ndim < x.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(x)
            x = torch.where(mask, x, torch.zeros_like(x))
        for i in range(steps):
            v = self(x, i/steps, condition)
            x = x + v/steps
            if mask is not None:
                x = torch.where(mask, x, torch.zeros_like(x))
        return x
