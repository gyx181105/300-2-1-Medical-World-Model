"""Feature attention within visits, then causal attention across visits."""
import torch
from torch import nn
from .feature_time_embedding import FeatureTimeEmbedding
from .relative_time_attention import RelativeTimeAttention
from .temporal_transformer import ContinuousTimeEmbedding

class DualAxisTransformerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=128, dropout=0.1,
                 num_heads=4, num_layers=2, ffn_dim=256, feature_dim=None, scales=None):
        super().__init__()
        if not feature_dim or input_dim < 2 * feature_dim + 1:
            raise ValueError("feature_dim must match packed clinical input")
        self.feature_dim = feature_dim
        self.feature_ids = nn.Embedding(feature_dim, hidden_dim)
        self.values = nn.Linear(2, hidden_dim)
        self.age = FeatureTimeEmbedding(hidden_dim)
        self.feature_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.feature_norm = nn.LayerNorm(hidden_dim)
        self.context = nn.Linear(input_dim - 2 * feature_dim, hidden_dim)
        self.time = ContinuousTimeEmbedding(hidden_dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({"attention": RelativeTimeAttention(hidden_dim, num_heads, dropout, scales),
                           "norm1": nn.LayerNorm(hidden_dim), "norm2": nn.LayerNorm(hidden_dim),
                           "ffn": nn.Sequential(nn.Linear(hidden_dim, ffn_dim), nn.GELU(),
                                                nn.Dropout(dropout), nn.Linear(ffn_dim, hidden_dim))})
            for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, latent_dim), nn.Tanh())

    def forward(self, x_in, lengths=None, *, delta_t, pad_mask):
        b, t, _ = x_in.shape
        valid = pad_mask.bool()
        if valid.shape != (b,t) or delta_t.shape != (b,t) or not valid[:,0].all() or (valid[:,1:] & ~valid[:,:-1]).any():
            raise ValueError("expected nonempty right-padded visits")
        dt = delta_t.masked_fill(~valid, 0).to(x_in.dtype)
        if not torch.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("invalid elapsed time")
        f = self.feature_dim
        x = x_in.masked_fill(~valid.unsqueeze(-1), 0)
        missing = x[..., f:2*f].bool() | ~valid.unsqueeze(-1)
        values = x[..., :f].masked_fill(missing, 0)
        tokens = self.values(torch.stack((values, missing.to(x.dtype)), -1))
        tokens = tokens + self.feature_ids.weight + self.age(missing, dt, valid)
        # No cross-visit access in feature attention; missing tokens encode missingness.
        flat = tokens.reshape(b*t, f, -1)
        attended, _ = self.feature_attention(flat, flat, flat, need_weights=False)
        h = self.feature_norm(flat + self.dropout(attended)).mean(1).reshape(b,t,-1)
        h = h + self.context(x[..., 2*f:]) + self.time(dt, valid)
        elapsed = dt.cumsum(1)
        for layer in self.layers:
            h = h + self.dropout(layer["attention"](layer["norm1"](h), elapsed, valid))
            h = h + self.dropout(layer["ffn"](layer["norm2"](h)))
        return h.masked_fill(~valid.unsqueeze(-1), 0), self.to_latent(h).masked_fill(~valid.unsqueeze(-1), 0)
