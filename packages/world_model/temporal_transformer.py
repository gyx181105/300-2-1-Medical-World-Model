"""
Temporal Clinical Transformer Encoder
医疗世界模型时序临床编码器 V1

核心能力：
1. 临床特征投影
2. 连续时间编码
3. 多头自注意力
4. 因果注意力掩码
5. Padding 掩码
6. 患者潜在状态提取

输入：
    x_in: [B, T, input_dim]
    delta_t: [B, T]，原始时间间隔（天）
    pad_mask: [B, T]，True 表示有效访视

输出：
    h_seq: [B, T, hidden_dim]
    z_seq: [B, T, latent_dim]
"""

from __future__ import annotations

import torch
from torch import nn


# ============================================================
# 1. 连续时间编码
# ============================================================

class ContinuousTimeEmbedding(nn.Module):
    """
    将患者的真实时间信息转换为向量。

    普通 Transformer 通常使用序列位置编码：
        第1次、第2次、第3次访视

    医疗数据需要理解真实时间：
        第0天、第30天、第180天

    因此这里同时编码：
        1. 相邻访视时间间隔
        2. 距离序列起点的累计时间
    """

    def __init__(self, hidden_dim: int = 128):
        super().__init__() #

        self.projection = nn.Sequential(
            nn.Linear(2, hidden_dim), # 2是时间间隔和累计时间
            nn.SiLU(), # 使用SiLU作为激活函数
            nn.Linear(hidden_dim, hidden_dim), # 将时间间隔和累计时间投影到隐藏维度
        )

    def forward(
        self,
        delta_t: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> torch.Tensor:

        # 清除 Padding 位置的时间值。
        delta_t = delta_t.masked_fill(
            ~pad_mask,
            0.0,
        ).clamp_min(0.0)

        # 累计时间：从序列起点到当前访视。
        elapsed_time = torch.cumsum(
            delta_t,
            dim=1,
        )

        # log1p 降低长时间间隔造成的数值波动。
        time_features = torch.stack(
            [
                torch.log1p(delta_t),
                torch.log1p(elapsed_time),
            ],
            dim=-1,
        )

        return self.projection(time_features)


# ============================================================
# 2. Temporal Transformer Encoder
# ============================================================

class TemporalTransformerEncoder(nn.Module):
    """
    时序临床 Transformer 编码器。

    保持与现有 GRU / LSTM Encoder 相同的输出接口。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 128,
        dropout: float = 0.1,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 256,
        temporal_dim: int | None = None,
        temporal_projection_dim: int | None = None,
        temporal_fusion: str = "gated",
    ):
        super().__init__()

        if hidden_dim % num_heads != 0:
            raise ValueError(
                "hidden_dim 必须能被 num_heads 整除"
            )

        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.temporal_dim = temporal_dim

        # ----------------------------------------------------
        # Step 1：临床输入投影
        # ----------------------------------------------------

        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # ----------------------------------------------------
        # Step 1b：可选时间特征增强（复用 clinical projection，避免重复投影）
        # ----------------------------------------------------
        self.temporal_adapter = None
        self.temporal_fusion = None
        if temporal_dim is not None and temporal_dim > 0:
            from packages.world_model.temporal_adapter import (
                build_temporal_enhancement,
            )

            proj = temporal_projection_dim or hidden_dim
            if proj != hidden_dim:
                raise ValueError(
                    "时间投影维必须与 hidden_dim 一致以便门控融合"
                )
            self.temporal_adapter, self.temporal_fusion = build_temporal_enhancement(
                temporal_dim=temporal_dim,
                projection_dim=proj,
                dropout=dropout,
                fusion=temporal_fusion,
            )

        # ----------------------------------------------------
        # Step 2：连续时间编码
        # ----------------------------------------------------

        self.time_embedding = ContinuousTimeEmbedding(
            hidden_dim=hidden_dim,
        )

        # ----------------------------------------------------
        # Step 3：Transformer 网络
        # ----------------------------------------------------

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False,
        )

        # ----------------------------------------------------
        # Step 4：潜在状态投影
        # ----------------------------------------------------

        self.to_latent = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )

    # ========================================================
    # 3. 构建因果掩码
    # ========================================================

    @staticmethod
    def create_causal_mask(
        sequence_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        当前访视只能访问当前及历史访视。

        True 表示禁止注意力访问。
        """

        return torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )

    # ========================================================
    # 4. 前向传播
    # ========================================================

    def forward(
        self,
        x_in: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        delta_t: torch.Tensor,
        pad_mask: torch.Tensor,
        temporal_values: torch.Tensor | None = None,
        temporal_valid: torch.Tensor | None = None,
    ):

        batch_size, sequence_length, _ = x_in.shape

        expected_shape = (
            batch_size,
            sequence_length,
        )

        if delta_t.shape != expected_shape:
            raise ValueError("delta_t 维度不正确")

        if pad_mask.shape != expected_shape:
            raise ValueError("pad_mask 维度不正确")

        pad_mask = pad_mask.bool()

        # 当前数据集采用右侧 Padding。
        # 拒绝空序列及左侧/中间 Padding，
        # 避免注意力层出现全部位置被遮蔽的问题。
        if not pad_mask[:, 0].all():
            raise ValueError("患者序列必须包含有效起始访视")

        if (pad_mask[:, 1:] & ~pad_mask[:, :-1]).any():
            raise ValueError("仅支持右侧 Padding")

        # Step 1：清除无效访视并投影临床特征。
        x_in = x_in.masked_fill(
            ~pad_mask.unsqueeze(-1),
            0.0,
        )

        clinical_embedding = self.input_projection(
            x_in
        )

        # Step 1b：时间特征门控融合（若启用）。
        if self.temporal_adapter is not None:
            if temporal_values is None or temporal_valid is None:
                raise ValueError("时间增强已启用，必须提供 temporal_values / temporal_valid")
            temporal_embedding = self.temporal_adapter(
                temporal_values,
                temporal_valid,
                pad_mask,
            )
            clinical_embedding = self.temporal_fusion(
                clinical_embedding,
                temporal_embedding,
            )
        elif temporal_values is not None or temporal_valid is not None:
            raise ValueError("当前 Encoder 未启用时间增强，却收到了时间特征输入")

        # Step 2：构建时间向量。
        time_embedding = self.time_embedding(
            delta_t,
            pad_mask,
        )

        # Step 3：融合临床特征与时间信息。
        tokens = clinical_embedding + time_embedding

        # Step 4：禁止访问未来访视。
        causal_mask = self.create_causal_mask(
            sequence_length,
            x_in.device,
        )

        # PyTorch 的 Padding Mask 中，
        # True 表示需要忽略的位置。
        padding_mask = ~pad_mask

        # Step 5：多层 Transformer 编码。
        h_seq = self.transformer(
            tokens,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        # Step 6：转换为统一的患者潜在状态。
        z_seq = self.to_latent(h_seq)

        # Step 7：清除 Padding 位置输出。
        h_seq = h_seq.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0,
        )

        z_seq = z_seq.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0,
        )

        return h_seq, z_seq
