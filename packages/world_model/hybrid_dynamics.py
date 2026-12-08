"""Continuous evolution plus explicit instantaneous event jumps.

An event vector is separate from the interval treatment vector. Ordinary
forward calls do not apply a jump: repeated treatment is not a new event.
"""
import torch
from torch import nn

class HybridDynamics(nn.Module):
    def __init__(self, latent_dim, action_dim, hidden_dim=128, *, step_days=30.):
        super().__init__()
        from .dynamics import NeuralODEDynamics
        self.flow = NeuralODEDynamics(latent_dim, action_dim, hidden_dim, step_days=step_days)
        self.jump = nn.Sequential(nn.Linear(latent_dim + action_dim, hidden_dim),
                                  nn.SiLU(), nn.Linear(hidden_dim, latent_dim))

    def forward(self, z, treatment, delta_t, *, event=None):
        if event is not None:
            if event.shape != treatment.shape:
                raise ValueError("event shape mismatch")
            active = event.ne(0).any(-1, keepdim=True)
            z = z + self.jump(torch.cat((z, event), -1)).masked_fill(~active, 0)
        return self.flow(z, treatment, delta_t)
