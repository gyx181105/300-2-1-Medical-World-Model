"""Experimental diagonal Gaussian transition, not a complete RSSM.

Forward returns the mean for compatibility. Distribution training requires
an explicit likelihood objective; ordinary latent MSE does not fit variance.
"""
import torch
from torch import nn

class GaussianStateTransition(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim + action_dim + 1, hidden_dim),
                                 nn.SiLU(), nn.Linear(hidden_dim, 2 * latent_dim))

    def distribution(self, z, treatment, delta_t):
        if delta_t.shape == z.shape[:-1] + (1,):
            delta_t = delta_t.squeeze(-1)
        if delta_t.shape != z.shape[:-1] or not torch.isfinite(delta_t).all() or (delta_t < 0).any():
            raise ValueError("invalid delta_t")
        dt = delta_t.to(z.dtype).unsqueeze(-1)
        drift, raw = self.net(torch.cat((z, treatment, torch.log1p(dt)), -1)).chunk(2, -1)
        gate = -torch.expm1(-dt / 30.)
        mean = z + gate * drift
        std = (torch.nn.functional.softplus(raw) + 1e-4) * gate.clamp_min(1e-8).sqrt()
        return torch.distributions.Normal(mean, std)

    def forward(self, z, treatment, delta_t):
        return self.distribution(z, treatment, delta_t).mean

    def nll(self, z, treatment, delta_t, target):
        return -self.distribution(z, treatment, delta_t).log_prob(target).mean()
