
"""
MWM-P 医疗世界模型临床预测模块。

设计原则：
1. 冻结已经训练好的 MWM-O 和 MWM-D。
2. 使用动力学模型预测的未来隐状态。
3. 将未来隐状态映射为临床指标。
4. 支持多步预测及缺失值掩码。
5. 不读取真实未来观测作为预测输入。

当前仅用于合成数据科研验证。
"""

from __future__ import annotations

import torch
from torch import nn

from packages.data.dataset import (
    FEATURE_DIM, # 特征维度
    TREATMENT_DIM, # 治疗维度
)

from packages.world_model.observation import (
    ObservationModel, # 观测模型
)

from packages.world_model.dynamics_model import (
    DynamicsModel, # 动力学模型
)

from packages.world_model.decoder import (
    FeatureDecoder, # 特征解码器
)


class PredictionModel(nn.Module): # 预测模型

    def __init__(
        self,
        dynamics: DynamicsModel,
        hidden_dim: int = 128, # 隐藏维度
        rollout_steps: int = 3, # 滚动步数
    ):

        super().__init__() # 初始化

        if rollout_steps < 1:
            raise ValueError(
                "rollout_steps 必须大于0"
            )

        self.dynamics = dynamics # 动力学模型

        self.latent_dim = dynamics.latent_dim # 隐状态维度

        self.rollout_steps = rollout_steps # 滚动步数

        # 冻结 O+D 模型。
        # 本阶段只训练临床预测头。
        self.dynamics.requires_grad_(False)

        self.dynamics.eval()

        self.predictor = FeatureDecoder( # 特征解码器
            latent_dim=self.latent_dim, # 隐状态维度
            feature_dim=FEATURE_DIM, # 特征维度
            hidden_dim=hidden_dim, # 隐藏维度
            zero_init_out=False, # 初始化输出
        )

    def train(self, mode: bool = True): # 训练模式

        super().train(mode) # 训练模式

        # 防止冻结模型重新启用 Dropout。
        self.dynamics.eval() # 评估模式

        return self # 返回模型

    # ==================================================
    # 1. 加载上游动力学模型
    # ==================================================

    @classmethod
    def from_dynamics_checkpoint(
        cls,
        checkpoint_path, # 检查点路径
        hidden_dim: int = 128, # 隐藏维度
        rollout_steps: int = 3, # 滚动步数
    ):

        checkpoint = torch.load( # 加载检查点   
            checkpoint_path,
            map_location="cpu", # 映射位置
            weights_only=True, # 只加载权重
        )

        config = checkpoint["config"] # 配置

        if config["model"] != "MWM-D": # 模型不兼容
            raise ValueError(
                "需要 MWM-D 模型权重"
            )

        if config.get(
            "treatment_alignment"
        ) != "previous_visit": # 治疗时间语义不兼容

            raise ValueError(
                "治疗时间语义不兼容" # 治疗时间语义不兼容
            )

        # 当前 MWM-O 使用128维隐藏层。
        # 从实际 GRU 权重推断隐藏层维度，
        # 避免依赖固定配置。
        state = checkpoint["model_state"]

        encoder_weight = state[
            "observation.encoder.gru.weight_hh_l0"
        ]

        observation_hidden_dim = (
            encoder_weight.shape[1] # 观察模型隐藏维度
        )

        observation = ObservationModel(
            feature_dim=FEATURE_DIM, # 特征维度
            treatment_dim=TREATMENT_DIM, # 治疗维度
            hidden_dim=observation_hidden_dim, # 观察模型隐藏维度
            latent_dim=config["latent_dim"], # 隐状态维度
        )

        dynamics = DynamicsModel( # 动力学模型
            observation=observation,
            hidden_dim=config["hidden_dim"], # 隐藏维度
            rollout_steps=config["rollout_steps"], # 滚动步数
            dynamics_config=config.get("algorithm"),
        )

        dynamics.load_state_dict(
            state, # 状态
            strict=True, # 严格加载
        ) # 严格加载

        return cls(
            dynamics=dynamics,
            hidden_dim=hidden_dim, # 隐藏维度
            rollout_steps=rollout_steps, # 滚动步数
        )

    # ==================================================
    # 2. 隐状态转化为临床指标
    # ==================================================

    def decode(
        self,
        latent: torch.Tensor, # 隐状态
    ) -> torch.Tensor:

        return self.predictor(latent) # 返回预测结果

    # ==================================================
    # 3. 多步预测窗口
    # ==================================================

    def predict_windows(
        self,
        batch: dict,
        states: torch.Tensor, # 状态
        horizon: int,
    ) -> dict: # 返回预测结果 

        # O+D 不参与梯度计算。
        with torch.no_grad():

            output = (
                self.dynamics.predict_windows(
                    batch,
                    states,
                    horizon,
                )
            )

            latent = output[
                "prediction"
            ].detach()

        # 只有 Prediction Head 参与训练。
        prediction = self.decode(latent) # 解码为临床指标               

        target = batch["features"][:, horizon:] # 目标

        observed = (output["valid"].unsqueeze(-1) & ~batch["missing"][:, horizon:].bool()) # 观测

        return {
            "prediction": prediction,
            "target": target,
            "observed": observed,
            "latent": latent,
        }

    # ==================================================
    # 4. 多步临床预测损失
    # ==================================================

    def forward(self, batch: dict) -> dict: # 前向传播

        states = self.dynamics.encode_states(batch) # 编码状态

        loss = states.new_zeros(()) # 损失

        step_losses = {} # 步长损失

        weight_sum = 0.0 # 权重和

        max_steps = min(
            self.rollout_steps, # 滚动步数
            states.shape[1] - 1, # 状态维度
        ) # 最小步数

        for horizon in range(
            1, # 起始步数
            max_steps + 1, # 最大步数
        ): # 遍历步数

            output = self.predict_windows(
                batch, # 批量数据
                states, # 状态
                horizon, # 步数
            )

            observed = output["observed"] # 观测

            count = observed.sum() # 计数

            if count.item() == 0:
                continue # 跳过

            # 先屏蔽无效位置，再计算平方误差。
            error = (
                (output["prediction"] - output["target"])
            ).masked_fill(~observed, 0.0) # 掩码填充

            step_loss = (
                error.square().sum()
                / count
            )

            weight = 0.5 ** (
                horizon - 1
            )

            loss = (
                loss + weight * step_loss
            )

            weight_sum += weight

            step_losses[
                f"step_{horizon}"
            ] = step_loss.detach()

        if weight_sum == 0:

            raise ValueError(
                "没有有效临床预测目标"
            )

        return {
            "loss": loss,
            "step_losses": step_losses,
        }

    # ==================================================
    # 5. 完整世界模型推演接口
    # ==================================================

    @torch.no_grad()
    def forecast(
        self,
        history: dict, # 历史数据
        actions: torch.Tensor, # 动作
        delta_t: torch.Tensor, # 时间间隔
    ) -> dict: # 返回预测结果
        """
        history:
            截止预测时点的患者历史数据。

        actions:
            [B, H, TREATMENT_DIM]

        delta_t:
            [B, H]

        返回：
            initial_state: [B, 128]
            latent:        [B, H, 128]
            features:      [B, H, 10]

        features 为标准化空间中的预测值。
        """

        self.eval()

        states = self.dynamics.encode_states(
            history # 历史数据
        )

        lengths = history[
            "pad_mask" # 填充掩码
        ].sum(dim=1).long() # 长度

        if (lengths < 1).any(): # 长度小于1     

            raise ValueError(
                "患者历史不能为空"
            )

        # 每名患者取最后一个有效历史状态。
        rows = torch.arange(
            states.shape[0],
            device=states.device,
        )

        initial = states[
            rows,
            lengths - 1,
        ]

        # 连续推演未来隐状态。
        latent = self.dynamics.rollout(
            initial,
            actions,
            delta_t,
        )

        # 解码为未来临床指标。
        features = self.decode(latent) # 解码为临床指标

        return {
            "initial_state": initial, # 初始状态
            "latent": latent, # 隐状态
            "features": features, # 临床指标
        } # 返回预测结果
