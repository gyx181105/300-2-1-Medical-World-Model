"""患者历史编码器：将逐步输入压成隐状态 / latent。"""

from __future__ import annotations

import torch
from torch import nn

from packages.world_model.temporal_transformer import (
    TemporalTransformerEncoder,
)


from .dual_axis_transformer import DualAxisTransformerEncoder
from .multiscale_transformer import MultiScaleTransformerEncoder


class StateEncoder(nn.Module):
    """GRU Encoder。

    输入 x_in: (B, T, input_dim) — 已拼好的观测/掩码/Δt/治疗
    输出：
      h: (B, T, hidden_dim) 逐步隐状态
      z: (B, T, latent_dim) 逐步 latent
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128, latent_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.to_latent = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )

    def forward(self, x_in: torch.Tensor, lengths: torch.Tensor | None = None):
        # pack 可略加速变长；MVP 直接跑，pad 步靠 loss mask 忽略
        h_seq, _ = self.gru(x_in)
        z_seq = self.to_latent(h_seq)
        return h_seq, z_seq


class VisitMLPEncoder(nn.Module):
    """Visit-local baseline; deliberately does not aggregate history."""
    def __init__(self, input_dim, hidden_dim=128, latent_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, latent_dim), nn.Tanh(), nn.Dropout(dropout))

    def forward(self, x_in, lengths=None):
        h = self.net(x_in)
        return h, self.to_latent(h)


class LSTMEncoder(nn.Module):
    """Causal recurrent alternative with the same tensor interface."""
    def __init__(self, input_dim, hidden_dim=128, latent_dim=128, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, latent_dim), nn.Tanh(), nn.Dropout(dropout))

    def forward(self, x_in, lengths=None):
        h, _ = self.lstm(x_in)
        return h, self.to_latent(h)


ENCODER_REGISTRY = {
    "gru": StateEncoder,
    "mlp": VisitMLPEncoder,
    "lstm": LSTMEncoder,
    "transformer": TemporalTransformerEncoder,
    "dual_axis_transformer": DualAxisTransformerEncoder,
    "multiscale_transformer": MultiScaleTransformerEncoder,
    }


def build_encoder(
    *,
    input_dim, # 输入维度
    hidden_dim=128, # 隐藏维度
    latent_dim=128, # 潜在维度
    dropout=0.1, #  dropout率
    config=None, # 配置
):

    config = config or {} # 配置

    kind = config.get("type", "gru") # 编码器类型

    if kind not in ENCODER_REGISTRY:
        raise ValueError(
            f"Unknown encoder: {kind}" # 未知编码器
        )

    encoder_class = ENCODER_REGISTRY[kind] # 编码器类

    # Transformer 独有的网络参数。
    if kind in {"transformer", "dual_axis_transformer", "multiscale_transformer"}:
        extra = {} if kind == "transformer" else {"feature_dim": config.get("feature_dim"), "scales": config.get("scales")}
        temporal = config.get("temporal_features") or {}
        if temporal.get("enabled"):
            if kind != "transformer":
                raise ValueError(
                    f"时间特征增强目前仅支持 transformer，当前 encoder={kind}"
                )
            temporal_dim = temporal.get("temporal_dim")
            if not temporal_dim:
                raise ValueError("temporal_features.enabled 时必须提供 temporal_dim")
            extra.update(
                {
                    "temporal_dim": int(temporal_dim),
                    "temporal_projection_dim": int(
                        temporal.get("projection_dim", hidden_dim)
                    ),
                    "temporal_fusion": temporal.get("fusion", "gated"),
                }
            )

        return encoder_class(
            input_dim=input_dim, # 输入维度 input_dim: int,
            hidden_dim=hidden_dim, # 隐藏维度 hidden_dim: int = 128,
            latent_dim=latent_dim, # 潜在维度 latent_dim: int = 128,    dropout: float = 0.1,
            dropout=dropout, #  dropout率
            num_heads=config.get("num_heads", 4), # 多头注意力机制的头数
            num_layers=config.get("num_layers", 2), # 层数 num_layers: int = 2,
            **extra,
            ffn_dim=config.get("ffn_dim", 256), # 前馈神经网络的维度 ffn_dim: int = 256,
        )

    temporal = (config or {}).get("temporal_features") or {}
    if temporal.get("enabled"):
        raise ValueError(
            f"时间特征增强目前仅支持 transformer，当前 encoder={kind}"
        )

    # 保留原有算法的构建方式。
    return encoder_class(
        input_dim, # 输入维度 input_dim: int,       
        hidden_dim, # 隐藏维度 hidden_dim: int = 128,
        latent_dim, # 潜在维度 latent_dim: int = 128,
        dropout, #  dropout率 dropout: float = 0.1,
    )
