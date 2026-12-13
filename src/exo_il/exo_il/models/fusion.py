import torch
from torch import nn


class CausalMultimodalFusion(nn.Module):
    """4 historical blocks of 19 tokens: 16 IMU + 2 vision + 1 handheld.
    A block attends to itself and older blocks, never a later block. Caller must
    assemble only readiness-approved features. Missing tokens never act as keys.
    """
    def __init__(self):
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, 76, 128))
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(128, 4, 256, dropout=0,
                                                               batch_first=True) for _ in range(2)])
        block = torch.arange(76) // 19
        self.register_buffer('causal_mask', block[None, :] > block[:, None])

    def forward(self, tokens, valid=None):
        if tokens.shape[1:] != (4, 19, 128):
            raise ValueError("fusion input must be [B,4,19,128]")
        b = tokens.shape[0]
        valid = torch.ones((b, 4, 19), device=tokens.device, dtype=torch.bool) if valid is None else valid.bool()
        if valid.shape != tokens.shape[:-1]:
            raise ValueError("invalid fusion mask")
        valid = valid.reshape(b, 76)
        x = tokens.reshape(b, 76, 128).masked_fill(~valid[..., None], 0) + self.position
        # For queries with no observed past, allow only their own dummy key.
        # Invalid queries are zeroed after every layer, so no dummy carries data.
        allowed = ~self.causal_mask[None] & valid[:, None, :]
        empty = ~allowed.any(-1)
        allowed = allowed | (empty[:, :, None] & torch.eye(76, device=x.device, dtype=torch.bool)[None])
        attn_mask = (~allowed).repeat_interleave(4, dim=0)
        for layer in self.layers:
            x = layer(x, src_mask=attn_mask).masked_fill(~valid[..., None], 0)
        return x.reshape(b, 4, 19, 128)
