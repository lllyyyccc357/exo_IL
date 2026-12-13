import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.pad, 0)))
        return x + F.gelu(self.norm(y.transpose(1, 2))).transpose(1, 2)


class FastGaitTCN(nn.Module):
    """Shared leg TCN, receptive field 31 samples. No normalization across time.
    forward_sequence exposes all causal outputs for auditing; forward returns last.
    Ages are seconds; motion classes: flat/stair/stop/turn/pass.
    """
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(8, 64, 1)
        self.blocks = nn.Sequential(*(CausalBlock(64, d) for d in (1, 2, 4, 8)))
        self.phase = nn.Linear(64, 2)
        self.toe = nn.Linear(64, 1)
        self.motion = nn.Linear(128, 5)

    def forward_sequence(self, imu, valid=None, age=None):
        if imu.ndim != 4 or imu.shape[1] != 2 or imu.shape[-1] != 6:
            raise ValueError("IMU must be [B,2,T,6]")
        b, _, t, _ = imu.shape
        valid = torch.ones_like(imu[..., 0], dtype=torch.bool) if valid is None else valid.bool()
        age = torch.zeros_like(imu[..., 0]) if age is None else age
        if valid.shape != imu.shape[:-1] or age.shape != valid.shape:
            raise ValueError("mask/age shape mismatch")
        clean = torch.where(valid[..., None], imu, torch.zeros_like(imu))
        x = torch.cat((clean, valid[..., None].to(imu.dtype), age[..., None]), -1)
        h = self.blocks(self.input(x.reshape(b*2, t, 8).transpose(1, 2)))
        h = h.transpose(1, 2).reshape(b, 2, t, 64)
        raw = self.phase(h)
        norm = raw.norm(dim=-1, keepdim=True)
        fallback = torch.zeros_like(raw); fallback[..., 0] = 1
        phase = torch.where(norm > 1e-8, raw / norm.clamp_min(1e-8), fallback)
        return {'phase_unit': phase, 'toe_off_probability': self.toe(h).sigmoid().squeeze(-1),
                'motion_logits': self.motion(h.permute(0, 2, 1, 3).reshape(b, t, 128))}

    def forward(self, imu, valid=None, age=None):
        out = self.forward_sequence(imu, valid, age)
        return {'phase_unit': out['phase_unit'][:, :, -1],
                'toe_off_probability': out['toe_off_probability'][:, :, -1],
                'motion_logits': out['motion_logits'][:, -1]}
