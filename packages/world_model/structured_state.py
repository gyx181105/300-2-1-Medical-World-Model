"""Explicit latent partitions; clinical meaning requires auxiliary supervision."""
from torch import nn

class StructuredStateSpace(nn.Module):
    def __init__(self, latent_dim, groups=3):
        super().__init__()
        if not 1 <= groups <= latent_dim:
            raise ValueError("invalid group count")
        q, r = divmod(latent_dim, groups)
        self.sizes = tuple(q + (i < r) for i in range(groups))

    def forward(self, z):
        if z.shape[-1] != sum(self.sizes):
            raise ValueError("latent dimension mismatch")
        return z.split(self.sizes, dim=-1)
