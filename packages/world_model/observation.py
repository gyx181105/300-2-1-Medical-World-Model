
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
"""

from __future__ import annotations  # 未来兼容性注解

import torch #    
from torch import nn                # 导入 PyTorch 的神经网络模块

from packages.data.dataset import (
    FEATURE_DIM,                  # 特征维度
    TREATMENT_DIM,                # 治疗维度
)

from packages.world_model.encoder import (
    build_encoder,
)

from packages.world_model.decoder import (
    build_decoder,  
)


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

        self.input_dim = (
            feature_dim * 2  # 特征维度 * 2
            + treatment_dim  # 治疗维度
            + 1  # 时间间隔
        )  # 输入维度

        # 患者历史状态编码器。
        self.encoder_config = dict(encoder_config or {"type": "gru"})
        self.decoder_config = dict(decoder_config or {"type": "mlp"})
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

    # ========================================================
    # 3. 患者隐状态提取
    # ========================================================
    def encode(
        self,
        batch: dict,                # 批次数据  
        artificial_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        
        #统一构建临床输入
        #包含临床特征、缺失掩码、时间及治疗

        x_in = self.build_input(  # 构建输入
            batch,              # 批次数据
            artificial_mask,    # 人工遮蔽掩码
        )                      # 输入


        #Transformer 需要额外的时间与 padding 信息
        if self.encoder_config.get("type") in {"transformer", "dual_axis_transformer", "multiscale_transformer"}:
          _, z_seq = self.encoder(
            x_in,
            delta_t=batch["delta_t"],
            pad_mask=batch["pad_mask"],
            )  

        else:
            #原有 GRU、LSTM、MLP 接口保持不变
          _, z_seq = self.encoder(x_in)


        #清除无效序列位置的隐状态
        return z_seq.masked_fill(
            (~batch["pad_mask"].bool()).unsqueeze(-1), # 填充掩码
            0.0, # 填充
        ) 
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

        # 只使用遮蔽后的数据编码患者状态。
        z_seq = self.encode(
            batch,  # 批次数据
            artificial_mask,  # 人工遮蔽掩码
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

        return {
            "loss": loss,  # 损失   
            "z_seq": z_seq,  # 患者隐状态
            "reconstructed": reconstructed,  # 重建特征
            "artificial_mask": artificial_mask,  # 人工遮蔽掩码
            "masked_count": artificial_mask.sum(),  # 人工遮蔽数量
            "observed_count": observed.sum(),  # 有效观测数量           
        }  # 返回损失、隐状态、重建特征、人工遮蔽掩码、人工遮蔽数量、有效观测数量
