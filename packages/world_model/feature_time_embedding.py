"""Causal visit-derived feature age; never-observed is a separate indicator."""
import torch
from torch import nn

class FeatureTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(2, dim), nn.SiLU(), nn.Linear(dim, dim))

    @staticmethod
    def ages(missing, delta_t, valid):
        # [B,T,F]; delta_t is elapsed time since previous visit.
        elapsed = torch.cumsum(delta_t.masked_fill(~valid, 0), dim=1)
        observed = ~missing & valid.unsqueeze(-1)
        times = elapsed.unsqueeze(-1).expand_as(missing)
        last = torch.cummax(times.masked_fill(~observed, -1), dim=1).values
        seen = last >= 0
        age = (times - last).masked_fill(~seen | ~valid.unsqueeze(-1), 0)
        return age, seen & valid.unsqueeze(-1)

    def forward(self, missing, delta_t, valid):
        age, seen = self.ages(missing, delta_t, valid)
        return self.projection(torch.stack((torch.log1p(age), seen.to(age.dtype)), -1))
