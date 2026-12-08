"""Causal attention with learned per-head relative elapsed-time bias."""
import torch
from torch import nn

class RelativeTimeAttention(nn.Module):
    def __init__(self, dim, heads, dropout=0.1, scales=None):
        super().__init__()
        self.heads = heads
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.bias = nn.Sequential(nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, heads))
        if scales is not None and (len(scales) != heads or any(s <= 0 for s in scales)):
            raise ValueError("one positive scale per attention head required")
        self.register_buffer("scales", torch.tensor(scales or [1.] * heads, dtype=torch.float32))

    def forward(self, x, elapsed, valid):
        t = x.size(1)
        distance = (elapsed[:, :, None] - elapsed[:, None, :]).clamp_min(0)
        bias = self.bias(torch.log1p(distance).unsqueeze(-1)).permute(0, 3, 1, 2)
        bias = bias - torch.log1p(distance[:, None] / self.scales[None, :, None, None])
        forbidden = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
        forbidden = forbidden[None, None] | ~valid[:, None, None, :]
        mask = bias.masked_fill(forbidden, float("-inf")).to(x.dtype)
        out, _ = self.attention(x, x, x, attn_mask=mask.flatten(0, 1), need_weights=False)
        return out.masked_fill(~valid.unsqueeze(-1), 0)
