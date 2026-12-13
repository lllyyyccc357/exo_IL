from pathlib import Path
import torch
from torch import nn


class IMUDINOTeacherAdapter(nn.Module):
    """External backend contract: forward(imu=[2B,128,6], patch_mask=[2B,8])
    -> finite patch tokens [2B,8,feature_dim]. True means observed.
    Backend must honor patch_mask as an attention key mask. Architecture and
    pretrained weights must be explicitly supplied; no random fallback exists.
    """
    def __init__(self, backend=None, weights_path=None, feature_dim=768):
        super().__init__()
        if weights_path is None:
            raise NotImplementedError("provide real IMUDINO weights and compatible backend")
        if not Path(weights_path).is_file():
            raise FileNotFoundError(weights_path)
        if backend is None:
            raise NotImplementedError("IMUDINO architecture/backend must be supplied")
        backend.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True), strict=True)
        self.backend = backend.eval()
        self.feature_dim = feature_dim
        self.requires_grad_(False)

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, imu, mask):
        if imu.shape[1:] != (2, 128, 6) or mask.shape != imu.shape[:-1]:
            raise ValueError("invalid teacher input shape")
        b = imu.shape[0]
        clean = torch.where(mask.bool()[..., None], imu, torch.zeros_like(imu)).reshape(b*2, 128, 6)
        valid = mask.bool().reshape(b*2, 8, 16).any(-1)
        # Never call external attention on a completely missing leg.
        present = valid.any(-1)
        tokens = imu.new_zeros(b*2, 8, self.feature_dim)
        if present.any():
            out = self.backend(clean[present], patch_mask=valid[present])
            if out.shape != (int(present.sum()), 8, self.feature_dim) or not torch.isfinite(out).all():
                raise ValueError("teacher backend violated token contract")
            tokens[present] = out.masked_fill(~valid[present, :, None], 0)
        return {'tokens': tokens.reshape(b, 2, 8, self.feature_dim),
                'patch_mask': valid.reshape(b, 2, 8)}
