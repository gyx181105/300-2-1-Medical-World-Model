"""概率/确定状态转移：z_t, a_t, Δt → z_{t+1}（MVP 先输出均值）。"""

from __future__ import annotations

import torch
from torch import nn


class LatentDynamics(nn.Module):
    """MLP 动力学（MVP）。

    后续可换成 probabilistic_gru：同时预测 mean/log_std 并做重参数采样。
    """

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        # 输入：z + treatment + log1p(delta_t)
        in_dim = latent_dim + action_dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        z: torch.Tensor,
        treatment: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        z: (B, T, D) 或 (B, D)
        treatment: (B, T, A) 或 (B, A)
        delta_t: (B, T) 或 (B,)  — 指向下一间隔的天数
        """
        if delta_t.ndim == z.ndim - 1:
            dt = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)
        else:
            dt = torch.log1p(torch.clamp(delta_t, min=0.0))
        inp = torch.cat([z, treatment, dt], dim=-1)
        return self.net(inp)


class ResidualDynamics(LatentDynamics):
    """在隐状态空间学习变化量，保持原有网络参数结构。"""

    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int = 128,
                 *, gate: str = "none", tau_days: float = 30.0):
        import math
        super().__init__(latent_dim, action_dim, hidden_dim)
        if gate not in ("none", "linear", "log", "exponential"):
            raise ValueError("unknown time gate")
        if not math.isfinite(tau_days) or tau_days <= 0:
            raise ValueError("tau_days must be finite and positive")
        self.gate = gate
        self.tau_days = float(tau_days)

    def forward(self, z, treatment, delta_t):
        if not torch.isfinite(delta_t).all() or (delta_t < 0).any():
            raise ValueError("delta_t must be finite and nonnegative")
        residual = super().forward(z, treatment, delta_t)
        if self.gate == "none":
            return z + residual
        t = delta_t.to(dtype=z.dtype) / self.tau_days
        if t.ndim == z.ndim - 1:
            t = t.unsqueeze(-1)
        if self.gate == "log":
            t = torch.log1p(t)
        elif self.gate == "exponential":
            t = -torch.expm1(-t)
        return z + t * residual


# 显式白名单：不执行配置文件中的任意代码。
DYNAMICS_REGISTRY = {
    "mlp": LatentDynamics,
    "residual": ResidualDynamics,
    "time_gated_residual": ResidualDynamics,
}


def build_dynamics(latent_dim: int, action_dim: int, hidden_dim: int = 128,
                   *, config: dict | None = None) -> nn.Module:
    """统一构建入口；旧配置缺省时保持 V0.1 行为及权重键名。"""
    options = dict(config or {})
    kind = options.pop("type", "mlp")
    if kind not in DYNAMICS_REGISTRY:
        raise ValueError(f"unknown dynamics algorithm: {kind}")
    if kind == "time_gated_residual":
        options.setdefault("gate", "exponential")
        if options["gate"] == "none":
            raise ValueError("time-gated dynamics requires a time gate")
    elif kind == "residual":
        if options.get("gate", "none") != "none":
            raise ValueError("use time_gated_residual for gated dynamics")
    return DYNAMICS_REGISTRY[kind](latent_dim, action_dim, hidden_dim, **options)
