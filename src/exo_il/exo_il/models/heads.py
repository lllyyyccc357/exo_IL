import torch
from torch import nn


class DualCandidateRegressionHead(nn.Module):
    """Output [B,lead,knots,joint,(w,a,d,r)]. a is N m, d cycles."""
    def __init__(self, input_dim=128, max_amplitude=10.0, max_phase_offset=0.25):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.GELU(), nn.Linear(128, 64))
        self.max_amplitude, self.max_phase_offset = max_amplitude, max_phase_offset

    def forward(self, context):
        raw = self.net(context).reshape(-1, 2, 4, 2, 4)
        return torch.stack((raw[..., 0].sigmoid(), raw[..., 1].sigmoid()*self.max_amplitude,
                            raw[..., 2].tanh()*self.max_phase_offset, raw[..., 3]), -1)


class ApplicabilityHeads(nn.Module):
    def __init__(self, input_dim=128):
        super().__init__()
        self.prob = nn.Linear(input_dim, 2)
        self.candidates = DualCandidateRegressionHead(input_dim)

    def forward(self, context):
        p = self.prob(context).sigmoid()
        return {'p_prepare': p[:, 0], 'p_applicable': p[:, 1], 'candidates': self.candidates(context)}
