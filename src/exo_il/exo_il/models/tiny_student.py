import torch
from torch import nn


class TinyIMUStudent(nn.Module):
    """Shared bilateral encoder. Partially observed patches retain valid samples;
    fully missing patches are excluded as keys and zeroed at output.
    """
    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(16*6, 192)
        self.position = nn.Parameter(torch.zeros(1, 8, 192))
        layer = nn.TransformerEncoderLayer(192, 4, 384, dropout=0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.project = nn.Linear(192, 128)

    def forward(self, imu, mask):
        if imu.shape[1:] != (2, 128, 6) or mask.shape != imu.shape[:-1]:
            raise ValueError("expected [B,2,128,6] and [B,2,128]")
        b = imu.shape[0]
        mask = mask.bool()
        clean = torch.where(mask[..., None], imu, torch.zeros_like(imu))
        valid = mask.reshape(b*2, 8, 16).any(-1)
        h = self.patch(clean.reshape(b*2, 8, 96)) + self.position
        safe = valid.clone()
        safe[~safe.any(-1), 0] = True  # sentinel only to avoid all-masked softmax
        h = self.encoder(h, src_key_padding_mask=~safe)
        h = h.masked_fill(~valid[..., None], 0)
        projected = self.project(h).masked_fill(~valid[..., None], 0)
        return {'tokens': h.reshape(b, 2, 8, 192),
                'projected': projected.reshape(b, 2, 8, 128),
                'patch_mask': valid.reshape(b, 2, 8)}
