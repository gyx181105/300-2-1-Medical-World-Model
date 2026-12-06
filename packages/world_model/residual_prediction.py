
"""
MWM-P V0.2
Residual Clinical Prediction Model

核心思想：
未来临床指标 = 最近有效观测 + 模型预测变化量

1. 复用 V0.1 的 O+D 模型。
2. 冻结观测模型与动力学模型。
3. 仅训练残差预测头。
4. 输出层零初始化。
5. 训练和推理使用一致的残差基准。
6. 不读取预测起点之后的临床观测。

仅用于合成数据科研实验。
"""

from __future__ import annotations

import torch

from packages.data.dataset import FEATURE_DIM

from packages.world_model.decoder import FeatureDecoder

from packages.world_model.dynamics_model import DynamicsModel

from packages.world_model.prediction_model import PredictionModel

from packages.training.prediction_metrics import last_observed_values


class ResidualPredictionModel(PredictionModel):

    def __init__(
        self,
        dynamics: DynamicsModel,
        hidden_dim: int = 128,
        rollout_steps: int = 3,
    ):

        # 复用 V0.1 的初始化逻辑。
        # 包括 O+D 冻结、隐状态维度及多步训练配置。
        super().__init__(
            dynamics=dynamics,
            hidden_dim=hidden_dim,
            rollout_steps=rollout_steps,
        )

        # 替换原来的绝对值预测头。
        # 网络结构保持不变，仅改变输出层初始化。
        #
        # 初始残差为0，因此未训练时：
        # prediction = last_observed
        #
        # 即模型初始表现等价于持续性基线。
        self.predictor = FeatureDecoder(
            latent_dim=self.latent_dim, # 隐状态维度
            feature_dim=FEATURE_DIM, # 特征维度
            hidden_dim=hidden_dim, # 隐藏维度
            zero_init_out=True, # 零初始化输出
        ) # 特征解码器

    # ==================================================
    # 1. 残差解码
    # ==================================================

    def decode(
        self,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        """
        将隐状态转换为标准化空间中的变化量。

        注意：
        此处返回的是 delta，而不是绝对临床值。
        """

        return self.predictor(latent)

    # ==================================================
    # 2. 多步训练窗口
    # ==================================================

    def predict_windows(
        self,
        batch: dict,
        states: torch.Tensor,
        horizon: int,
    ) -> dict:
        """
        对每个历史起点预测未来第 horizon 步。

        假设：
        features.shape = [B, T, F]

        输出：
        prediction.shape = [B, T-H, F]
        """

        # O+D 冻结，不计算梯度。
        with torch.no_grad():

            output = self.dynamics.predict_windows(
                batch,
                states,
                horizon,
            )

            latent = output["prediction"].detach()

            # 每个时间点最近一次有效观测。
            # 只从当前及之前的访视获取。
            observed_history = last_observed_values(
                batch
            )

            # 与每个预测窗口的起点对齐。
            #
            # 例如 T=6，horizon=2：
            #
            # anchor: x0, x1, x2, x3
            # target: x2, x3, x4, x5
            #
            # 禁止使用目标时间点的真实值作为 anchor。
            anchor = observed_history[:, :-horizon]

        # 残差预测头参与梯度计算。
        delta = self.decode(latent)

        # 最终预测值。
        prediction = anchor + delta

        # 真实未来临床指标。
        target = batch["features"][:, horizon:]

        # 缺失值和填充位置不参与训练。
        observed = (
            output["valid"].unsqueeze(-1)
            & ~batch["missing"][:, horizon:].bool()
        )

        return {
            "prediction": prediction, # 预测
            "target": target, # 目标
            "observed": observed, # 观测
            "latent": latent, # 隐状态
            "anchor": anchor, # 锚点
            "delta": delta, # 残差
        } # 输出

    # ==================================================
    # 3. 完整患者病程推演
    # ==================================================

    @torch.no_grad() # 不计算梯度
    def forecast(
        self,
        history: dict, # 历史
        actions: torch.Tensor, # 动作
        delta_t: torch.Tensor, # 时间步长
    ) -> dict: # 输出
        """
        输入：
            history: 截止预测起点的患者历史
            actions: [B, H, A]
            delta_t: [B, H]

        输出：
            initial_state: [B, 128]
            latent: [B, H, 128]
            features: [B, H, 10]
            anchor: [B, 10]
            delta: [B, H, 10]

        所有临床指标均处于标准化空间。
        """

        self.eval()

        # 编码患者历史状态。
        states = self.dynamics.encode_states(
            history # 历史
        )

        lengths = (
            history["pad_mask"] # 填充掩码
            .sum(dim=1) # 求和
            .long()
        ) # 长度

        if (lengths < 1).any():
            raise ValueError("患者历史不能为空") # 异常

        rows = torch.arange(
            states.shape[0], # 状态维度
            device=states.device,
        ) # 行

        # 每名患者最后一个有效隐状态。
        initial = states[
            rows,
            lengths - 1, # 长度 - 1
        ] # 初始状态

        # 获取每个指标最近一次有效观测。
        observed_history = last_observed_values(
            history # 历史
        )

        anchor = observed_history[
            rows,
            lengths - 1,
        ] # 锚点

        # 动力学模型连续推演。
        latent = self.dynamics.rollout(
            initial, # 初始状态
            actions,
            delta_t, # 时间步长
        )

        # 解码每个未来时间点的累计变化量。
        delta = self.decode(latent) # 残差

        # 所有未来步数均以同一个预测起点为基准。
        #
        # 不是：
        # x1 = x0 + delta1
        # x2 = x1 + delta2
        #
        # 而是：
        # x1 = x0 + delta1
        # x2 = x0 + delta2
        #
        # 避免重复累加残差。
        features = anchor.unsqueeze(1) + delta # 特征

        return {
            "initial_state": initial, # 初始状态
            "latent": latent, # 隐状态
            "features": features, # 特征
            "anchor": anchor, # 锚点
            "delta": delta, # 残差
        } # 输出
