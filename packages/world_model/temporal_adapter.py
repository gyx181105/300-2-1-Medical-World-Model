"""时间特征神经网络投影与门控融合（Temporal Feature Enhancement）。"""
from __future__ import annotations

import torch
from torch import nn


class TemporalFeatureAdapter(nn.Module):
    """将标准化时间特征 + 有效性掩码投影到投影维。

    输入:
      values: [B,T,K]
      valid:  [B,T,K]
    输出:
      [B,T,projection_dim]；Padding 位置必须为 0。
    """

    def __init__(self, feature_dim: int, projection_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        if feature_dim < 1:
            raise ValueError("TemporalFeatureAdapter 需要至少 1 维时间特征")
        if projection_dim < 1:
            raise ValueError("projection_dim 必须为正")
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
        self.net = nn.Sequential(
            nn.Linear(2 * feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim),
        )

    def forward(
        self,
        values: torch.Tensor,
        valid: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if values.shape != valid.shape:
            raise ValueError("values 与 valid 形状必须一致")
        if values.shape[-1] != self.feature_dim:
            raise ValueError(
                f"时间特征维数不匹配: {values.shape[-1]} vs {self.feature_dim}"
            )
        x = torch.cat([values, valid.to(dtype=values.dtype)], dim=-1)
        out = self.net(x)
        if pad_mask is not None:
            out = out.masked_fill(~pad_mask.bool().unsqueeze(-1), 0.0)
        return out


class GatedTemporalFusion(nn.Module):
    """hc / ht 门控融合：h = LayerNorm(hc + g * ht)。

    门控偏置初始化为负值，训练初期时间分支贡献较小。
    """

    def __init__(self, hidden_dim: int = 128, gate_bias: float = -2.0):
        super().__init__()
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias)
        self.norm = nn.LayerNorm(hidden_dim)
        self.last_gate: torch.Tensor | None = None

    def forward(self, clinical: torch.Tensor, temporal: torch.Tensor) -> torch.Tensor:
        if clinical.shape != temporal.shape:
            raise ValueError("clinical 与 temporal 嵌入形状必须一致")
        g = torch.sigmoid(self.gate(torch.cat([clinical, temporal], dim=-1)))
        # 供训练监控读取（不进入计算图持久化）。
        self.last_gate = g.detach()
        return self.norm(clinical + g * temporal)


def build_temporal_enhancement(
    *,
    temporal_dim: int,
    projection_dim: int = 128,
    dropout: float = 0.1,
    fusion: str = "gated",
    gate_bias: float = -2.0,
) -> tuple[TemporalFeatureAdapter, nn.Module]:
    adapter = TemporalFeatureAdapter(
        feature_dim=temporal_dim,
        projection_dim=projection_dim,
        dropout=dropout,
    )
    if fusion != "gated":
        raise ValueError(f"暂不支持的融合算法: {fusion}")
    return adapter, GatedTemporalFusion(hidden_dim=projection_dim, gate_bias=gate_bias)
