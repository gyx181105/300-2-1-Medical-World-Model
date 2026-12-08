"""Action-conditioned coupled residual dynamics with configurable time scales."""
import math
import torch
from torch import nn
from .structured_state import StructuredStateSpace

class MultiScaleDynamics(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=128, *, scales=(7.,30.,180.)):
        super().__init__()
        if not scales or any(not math.isfinite(s) or s <= 0 for s in scales):
            raise ValueError("scales must be positive finite days")
        self.partition = StructuredStateSpace(latent_dim, len(scales))
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float32))
        # Each group sees the full state and action, allowing cross-group coupling.
        self.fields = nn.ModuleList([
            nn.Sequential(nn.Linear(latent_dim + action_dim + 1, hidden_dim),
                          nn.SiLU(), nn.Linear(hidden_dim, size))
            for size in self.partition.sizes])

    def forward(self, z, treatment, delta_t):
        if delta_t.shape == z.shape[:-1] + (1,):
            delta_t = delta_t.squeeze(-1)
        if delta_t.shape != z.shape[:-1] or not torch.isfinite(delta_t).all() or (delta_t < 0).any():
            raise ValueError("invalid delta_t")
        dt = delta_t.to(z.dtype).unsqueeze(-1)
        context = torch.cat((z, treatment, torch.log1p(dt)), -1)
        parts = self.partition(z)
        return torch.cat([part + (-torch.expm1(-dt / scale)) * field(context)
                          for part, scale, field in zip(parts, self.scales, self.fields)], -1)
