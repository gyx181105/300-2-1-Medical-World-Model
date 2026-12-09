
"""
MWM-O: Medical World Model Observation Model.

医疗世界模型观测模块。

训练目标：
    根据不完整的临床观测及历史信息，
    学习患者隐状态，并恢复人工遮蔽的临床特征。

设计原则：
    1. 复用现有 StateEncoder。
    2. 复用 FeatureDecoder 网络结构。
    3. 重建 Decoder 与未来预测 Decoder 独立。
    4. 原始缺失值不参与监督。
    5. Padding 不参与训练。
    6. GRU 只使用当前及历史信息。
    7. 时间衍生特征必须在人工遮蔽之后构造，禁止泄漏被遮蔽真值。
"""

from __future__ import annotations  # 未来兼容性注解

import torch #    
from torch import nn                # 导入 PyTorch 的神经网络模块

from packages.data.dataset import (
    FEATURE_DIM,                  # 特征维度
    TREATMENT_DIM,                # 治疗维度
)
from packages.data.temporal_features import (
    DEFAULT_TEMPORAL_GROUPS,
    build_temporal_features,
    enabled_temporal_dim,
)
from packages.data.temporal_normalizer import TemporalFeatureNormalizer

from packages.world_model.encoder import (
    build_encoder,
)

from packages.world_model.decoder import (
    build_decoder,  
)


def normalize_temporal_config(config: dict | None, feature_dim: int = FEATURE_DIM) -> dict:
    """规范化时间增强配置；默认关闭以兼容旧实验。"""
    raw = dict(config or {})
    enabled = bool(raw.get("enabled", False))
    groups = {**DEFAULT_TEMPORAL_GROUPS, **dict(raw.get("groups") or {})}
    unknown = set(groups) - set(DEFAULT_TEMPORAL_GROUPS)
    if unknown:
        raise ValueError(f"未知时间特征分组: {sorted(unknown)}")
    if enabled and not any(groups.values()):
        raise ValueError("时间增强已启用，但所有特征分组均关闭")
    temporal_dim = enabled_temporal_dim(feature_dim, groups) if enabled else 0
    return {
        "enabled": enabled,
        "groups": groups,
        "rolling_window": int(raw.get("rolling_window", 3)),
        "projection_dim": int(raw.get("projection_dim", 128)),
        "fusion": raw.get("fusion", "gated"),
        "normalization": raw.get("normalization", "train_zscore"),
        "use_validity_mask": bool(raw.get("use_validity_mask", True)),
        "temporal_dim": temporal_dim,
    }


class ObservationModel(nn.Module):       # 观测模型类，继承自 PyTorch 的 nn.Module 类

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,  # 特征维度
        treatment_dim: int = TREATMENT_DIM,  # 治疗维度
        hidden_dim: int = 128,            # 隐藏层维度
        latent_dim: int = 128,            # 潜在维度
        dropout: float = 0.1,
        encoder_config: dict | None = None,
        decoder_config: dict | None = None,
    ):                                # 初始化方法，接受特征维度、治疗维度、隐藏层维度、潜在维度、dropout率作为参数

        super().__init__()

        self.feature_dim = feature_dim  # 特征维度          
        self.treatment_dim = treatment_dim  # 治疗维度      
        self.hidden_dim = hidden_dim  # 隐藏层维度
        self.latent_dim = latent_dim  # 潜在维度

        # 输入结构与现有 HCCWorldModel 保持一致。
        #
        # 临床特征: 10
        # 缺失掩码: 10
        # 时间间隔: 1
        # 治疗向量: 10
        #
        # 合计: 31
        # 时间增强不改变该临床输入维，也不改变 128 维隐状态空间。

        self.input_dim = (
            feature_dim * 2  # 特征维度 * 2
            + treatment_dim  # 治疗维度
            + 1  # 时间间隔
        )  # 输入维度

        # 患者历史状态编码器。
        self.encoder_config = dict(encoder_config or {"type": "gru"})
        self.decoder_config = dict(decoder_config or {"type": "mlp"})
        temporal_cfg = normalize_temporal_config(
            self.encoder_config.get("temporal_features"),
            feature_dim=feature_dim,
        )
        self.temporal_config = temporal_cfg
        # 写回 encoder_config，保证 checkpoint / Dynamics 重建一致。
        self.encoder_config["temporal_features"] = temporal_cfg

        if temporal_cfg["enabled"]:
            if self.encoder_config.get("type") != "transformer":
                raise ValueError(
                    "时间特征增强目前仅支持 transformer encoder；"
                    f"当前为 {self.encoder_config.get('type')}"
                )
            if temporal_cfg["normalization"] != "train_zscore":
                raise ValueError(
                    f"暂不支持的时间标准化: {temporal_cfg['normalization']}"
                )
            if temporal_cfg["rolling_window"] < 2:
                raise ValueError("rolling_window 必须 >= 2")
            if temporal_cfg["projection_dim"] != hidden_dim:
                raise ValueError("projection_dim 必须等于 hidden_dim（128）")

        self.encoder = build_encoder(
            config={**self.encoder_config, "feature_dim": feature_dim},
            input_dim=self.input_dim,  # 输入维度
            hidden_dim=hidden_dim,    # 隐藏层维度
            latent_dim=latent_dim,    # 潜在维度
            dropout=dropout,
        )  # 状态编码器

        # 独立的临床观测重建网络。
        # 此处预测绝对标准化数值，而非未来残差。
        self.reconstructor = build_decoder(
            config=self.decoder_config,
            latent_dim=latent_dim,    # 潜在维度
            feature_dim=feature_dim,  # 特征维度
            hidden_dim=hidden_dim,    # 隐藏层维度
            zero_init_out=False,
        )  # 特征解码器

        self.temporal_normalizer: TemporalFeatureNormalizer | None = None
        if temporal_cfg["enabled"]:
            # 名称在首次 build_temporal_features 后绑定；训练前必须 fit。
            self.temporal_normalizer = TemporalFeatureNormalizer()

    # ========================================================
    # 1. 生成人工遮蔽掩码
    # ========================================================

    @staticmethod
    def create_mask(
        batch: dict,                # 批次数据
        mask_ratio: float = 0.2,  # 掩码比例
        generator: torch.Generator | None = None,  # 随机数生成器       
    ) -> torch.Tensor:                         # 返回人工遮蔽掩码

        if not 0 < mask_ratio < 1:  # 掩码比例必须在 0 和 1 之间
            raise ValueError(
                "mask_ratio 必须位于 (0, 1)"  # 掩码比例必须在 0 和 1 之间
            )

        missing = batch["missing"].bool()  # 缺失掩码

        valid = (
            batch["pad_mask"]  # 填充掩码
            .bool()  # 转换为布尔掩码
            .unsqueeze(-1)  # 增加一个维度
        )  # 有效掩码

        # 只有真实存在的观测才能被人工遮蔽。
        observed = (~missing) & valid  # 有效观测

        # 在 CPU 上生成随机数，
        # 兼容 CPU、MPS 和 CUDA。
        random_values = torch.rand(  # 生成随机数
            observed.shape,  # 观测形状
            generator=generator,  # 随机数生成器
            device="cpu",  # 设备
        ).to(observed.device)  # 转换为设备

        artificial_mask = (  # 人工遮蔽掩码
            random_values < mask_ratio  # 随机数小于掩码比例
        ) & observed  # 有效观测

        # 避免小批次没有任何监督目标。
        if (
            not artificial_mask.any()  # 人工遮蔽掩码中没有有效观测
            and observed.any()  # 有效观测中没有人工遮蔽掩码
        ):

            first = (  # 第一个有效观测
                observed.nonzero(
                    as_tuple=False
                )[0]
            )

            artificial_mask[  # 人工遮蔽掩码    
                first[0],  # 第一个有效观测的索引
                first[1],  # 第二个有效观测的索引
                first[2],  # 第三个有效观测的索引
            ] = True  # 设置为 True

        return artificial_mask  # 返回人工遮蔽掩码

    # ========================================================
    # 2. 构造 Encoder 输入
    # ========================================================

    def build_input(
        self,
        batch: dict,                # 批次数据  
        artificial_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:                         # 返回编码器输入

        features = batch["features"]  # 特征

        missing = (
            batch["missing"].bool()
            | (~batch["pad_mask"].bool())
            .unsqueeze(-1)
        )

        if artificial_mask is not None:  # 人工遮蔽掩码不为空

            missing = (  # 缺失掩码
                missing | artificial_mask  # 人工遮蔽掩码
            )  # 缺失掩码

        # 清除所有不可观测数值。
        observed_features = (  # 有效特征
            features.masked_fill(  # 特征
                missing,  # 缺失掩码
                0.0,  # 填充
            )  # 有效特征
        )  # 有效特征

        # 对不规则时间间隔进行 log1p 变换。
        delta_t = torch.log1p(  # 对不规则时间间隔进行 log1p 变换
            batch["delta_t"].clamp_min(0.0)  # 时间间隔
        ).unsqueeze(-1)  # 增加一个维度

        treatment = batch["treatment"]  # 治疗

        # 输入维度保持与原有世界模型一致。
        return torch.cat(  # 连接特征
            [  # 连接特征
                observed_features,  # 有效特征
                missing.float(),  # 缺失掩码
                delta_t,  # 时间间隔
                treatment,  # 治疗
            ],  # 连接特征
            dim=-1,  # 连接维度
        )  # 连接特征

    def _masked_batch(
        self,
        batch: dict,
        artificial_mask: torch.Tensor | None,
    ) -> dict:
        """合并真实缺失与人工遮蔽后的 batch，供时间特征使用。"""
        missing = batch["missing"].bool() | (~batch["pad_mask"].bool()).unsqueeze(-1)
        if artificial_mask is not None:
            missing = missing | artificial_mask.bool()
        features = batch["features"].masked_fill(missing, 0.0)
        return {
            **batch,
            "features": features,
            "missing": missing,
        }

    def build_temporal_input(
        self,
        batch: dict,
        artificial_mask: torch.Tensor | None = None,
    ) -> dict | None:
        """人工遮蔽后再构造时间特征，并应用训练集拟合的标准化。"""
        if not self.temporal_config["enabled"]:
            return None
        masked = self._masked_batch(batch, artificial_mask)
        payload = build_temporal_features(
            masked,
            window=self.temporal_config["rolling_window"],
            groups=self.temporal_config["groups"],
        )
        if self.temporal_normalizer is None or not self.temporal_normalizer.fitted:
            raise RuntimeError(
                "时间增强已启用，但 TemporalFeatureNormalizer 尚未拟合"
            )
        if list(payload["names"]) != list(self.temporal_normalizer.names):
            raise ValueError("时间特征名称与标准化器不一致")
        values = self.temporal_normalizer.transform(payload["values"], payload["valid"])
        if not self.temporal_config["use_validity_mask"]:
            valid = torch.ones_like(payload["valid"])
        else:
            valid = payload["valid"]
        n = max(1, int(valid.numel()))
        coverage = float(valid.float().sum().item()) / n
        return {
            "values": values,
            "valid": valid.float(),
            "names": payload["names"],
            "groups": payload["groups"],
            "coverage": coverage,
        }

    def set_temporal_normalizer(self, normalizer: TemporalFeatureNormalizer) -> None:
        if not self.temporal_config["enabled"]:
            raise RuntimeError("时间增强未启用，不能设置标准化器")
        if not normalizer.fitted:
            raise RuntimeError("标准化器尚未拟合")
        expected = enabled_temporal_dim(self.feature_dim, self.temporal_config["groups"])
        if len(normalizer.names) != expected:
            raise ValueError(
                f"标准化器维数 {len(normalizer.names)} 与配置期望 {expected} 不一致"
            )
        self.temporal_normalizer = normalizer

    # ========================================================
    # 3. 患者隐状态提取
    # ========================================================
    def encode(
        self,
        batch: dict,                # 批次数据  
        artificial_mask: torch.Tensor | None = None,
        temporal: dict | None = None,
    ) -> torch.Tensor:
        
        #统一构建临床输入
        #包含临床特征、缺失掩码、时间及治疗

        x_in = self.build_input(  # 构建输入
            batch,              # 批次数据
            artificial_mask,    # 人工遮蔽掩码
        )                      # 输入

        if temporal is None and self.temporal_config["enabled"]:
            temporal = self.build_temporal_input(batch, artificial_mask)

        #Transformer 需要额外的时间与 padding 信息
        if self.encoder_config.get("type") in {"transformer", "dual_axis_transformer", "multiscale_transformer"}:
            kwargs = {
                "delta_t": batch["delta_t"],
                "pad_mask": batch["pad_mask"],
            }
            if temporal is not None:
                kwargs["temporal_values"] = temporal["values"]
                kwargs["temporal_valid"] = temporal["valid"]
            _, z_seq = self.encoder(x_in, **kwargs)

        else:
            #原有 GRU、LSTM、MLP 接口保持不变
            if temporal is not None:
                raise ValueError("非 transformer encoder 不支持时间特征增强")
            _, z_seq = self.encoder(x_in)


        #清除无效序列位置的隐状态
        return z_seq.masked_fill(
            (~batch["pad_mask"].bool()).unsqueeze(-1), # 填充掩码
            0.0, # 填充
        )

    def gate_stats(self) -> dict | None:
        """读取最近一次前向的门控统计（若启用）。"""
        fusion = getattr(self.encoder, "temporal_fusion", None)
        if fusion is None or fusion.last_gate is None:
            return None
        g = fusion.last_gate
        return {
            "gate_mean": float(g.mean().item()),
            "gate_std": float(g.std(unbiased=False).item()),
        }

    # ========================================================
    # 4. 前向传播与掩码恢复
    # ========================================================

    def forward(
        self,
        batch: dict,                # 批次数据  
        mask_ratio: float = 0.2,
        generator: torch.Generator | None = None,  # 随机数生成器
        artificial_mask: torch.Tensor | None = None,  # 人工遮蔽掩码
    ) -> dict:                                 # 返回损失、隐状态、重建特征、人工遮蔽掩码、人工遮蔽数量、有效观测数量

        observed = (
            ~batch["missing"].bool()  # 缺失掩码
            & batch["pad_mask"].bool()  # 填充掩码
            .unsqueeze(-1)
        )  # 有效观测

        if artificial_mask is None:  # 人工遮蔽掩码为空

            artificial_mask = self.create_mask(  # 创建人工遮蔽掩码
                batch,  # 批次数据  
                mask_ratio=mask_ratio,  # 掩码比例
                generator=generator,  # 随机数生成器
            )  # 人工遮蔽掩码

        else:

            if (
                artificial_mask.shape  # 人工遮蔽掩码形状
                != observed.shape  # 有效观测形状不一致
            ):
                raise ValueError(
                    "人工掩码维度不一致"  # 人工掩码维度不一致
                )

            artificial_mask = (
                artificial_mask.bool()  # 转换为布尔掩码
                & observed
            )

        temporal = None
        if self.temporal_config["enabled"]:
            temporal = self.build_temporal_input(batch, artificial_mask)

        # 只使用遮蔽后的数据编码患者状态。
        z_seq = self.encode(
            batch,  # 批次数据
            artificial_mask,  # 人工遮蔽掩码
            temporal=temporal,
        )

        # 重建临床观测。
        reconstructed = self.reconstructor(
            z_seq  # 患者隐状态
        )

        target = batch["features"]  # 目标特征  

        # 仅人工遮蔽位置参与损失。
        error = (
            reconstructed - target
        ).masked_fill(
            ~artificial_mask,  # 人工遮蔽掩码
            0.0,  # 填充
        )

        squared_error = error.square()  # 平方误差

        loss = (
            squared_error.sum()  # 平方误差之和
            / artificial_mask.sum()
            .clamp_min(1)  # 最小值为 1
        )

        out = {
            "loss": loss,  # 损失   
            "z_seq": z_seq,  # 患者隐状态
            "reconstructed": reconstructed,  # 重建特征
            "artificial_mask": artificial_mask,  # 人工遮蔽掩码
            "masked_count": artificial_mask.sum(),  # 人工遮蔽数量
            "observed_count": observed.sum(),  # 有效观测数量           
        }
        stats = self.gate_stats()
        if stats is not None:
            out.update(stats)
        if temporal is not None:
            out["temporal_coverage"] = temporal["coverage"]
        return out
