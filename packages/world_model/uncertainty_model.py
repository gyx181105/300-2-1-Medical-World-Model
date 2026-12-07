
"""
MWM-U V0.1
Medical World Model Uncertainty Model

设计目标：
1. 复用已经训练完成的 MWM-J。
2. 冻结 O、D、P 全部参数。
3. 保持原有点预测结果不变。
4. 独立学习每项临床指标的预测方差。
5. 支持未来 1～5 步概率预测。

注意：
当前为标准化空间中的条件高斯预测模型，
仅用于合成数据科研实验。
"""

from __future__ import annotations

import torch
from torch import nn #
from torch.nn import functional as F #

from packages.data.dataset import FEATURE_DIM

from packages.world_model.joint_model import (
    JointWorldModel,
)


class VarianceHead(nn.Module):
    """
    临床指标条件方差预测网络。

    输入：
        latent: 未来隐状态
        mean: 临床点预测值
        horizon: 预测步长
        elapsed_days: 累计预测时间

    输出：
        variance: 每个临床指标的预测方差
    """

    def __init__(
        self,
        latent_dim: int = 128,
        feature_dim: int = FEATURE_DIM,
        hidden_dim: int = 128,
        min_variance: float = 1e-5,
    ):
        super().__init__()

        if min_variance <= 0:
            raise ValueError(
                "min_variance 必须大于0"
            )

        self.min_variance = min_variance #

        self.input_dim = (
            latent_dim + feature_dim + 2
        )

        self.network = nn.Sequential(
            nn.Linear(
                self.input_dim,
                hidden_dim,
            ),
            nn.SiLU(), 

            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),
            nn.SiLU(),

            nn.Linear(
                hidden_dim // 2,
                feature_dim,
            ),
        )

        # 初始方差约为 0.1。
        # 只是优化初始化值，不是最终预测方差。
        nn.init.zeros_(
            self.network[-1].weight
        )

        nn.init.constant_(
            self.network[-1].bias,
            -2.252168,
        )

    def forward(
        self,
        latent: torch.Tensor,
        mean: torch.Tensor,
        horizon: torch.Tensor,
        elapsed_days: torch.Tensor,
    ) -> torch.Tensor:

        # 步长缩放到相对稳定的数值范围。
        step_feature = (
            horizon.to(latent.dtype) / 5.0
        )

        # 对时间进行对数变换。
        time_feature = torch.log1p(
            elapsed_days.clamp_min(0)
            / 30.0
        )

        inputs = torch.cat(
            [
                latent,
                mean,
                step_feature.unsqueeze(-1),
                time_feature.unsqueeze(-1),
            ],
            dim=-1,
        )

        raw_variance = self.network(
            inputs
        )

        # 保证方差始终为正。
        variance = (
            F.softplus(raw_variance)
            + self.min_variance
        )

        return variance


class UncertaintyModel(nn.Module):
    """
    MWM-U 完整概率预测模型。

    world_model:
        冻结的 MWM-J 点预测模型。

    variance_head:
        唯一参与训练的网络。
    """

    def __init__(
        self,
        world_model: JointWorldModel,
        hidden_dim: int = 128,
        max_horizon: int = 5,
        min_variance: float = 1e-5,
    ):
        super().__init__()

        if not 1 <= max_horizon <= 5:
            raise ValueError(
                "max_horizon 必须为1至5"
            )

        self.world_model = world_model

        self.max_horizon = max_horizon

        self.latent_dim = (
            world_model.latent_dim
        )

        # 冻结原有世界模型。
        self.world_model.requires_grad_(False)

        self.world_model.eval()

        self.variance_head = VarianceHead(
            latent_dim=self.latent_dim,
            feature_dim=FEATURE_DIM,
            hidden_dim=hidden_dim,
            min_variance=min_variance,
        )

    def train(self, mode: bool = True):
        """
        即使 MWM-U 进入训练模式，
        MWM-J 也必须保持 eval。

        避免 Dropout 影响原有预测结果。
        """

        super().train(mode)

        self.world_model.eval()

        return self

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path,
        **kwargs,
    ):
        """
        从已经训练完成的 MWM-J 加载权重。
        """

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        if checkpoint["config"]["model"] != "MWM-J":
            raise ValueError(
                "MWM-U 需要 MWM-J 权重"
            )

        world_model = (
            JointWorldModel.from_checkpoint(
                checkpoint_path
            )
        )

        return cls(
            world_model=world_model,
            **kwargs,
        )

    @staticmethod
    def window_elapsed_days(
        batch: dict,
        horizon: int,
    ) -> torch.Tensor:
        """
        计算每个预测窗口的累计时间。

        例如：
            delta_t = [0, 30, 60, 90]

        horizon=2 时：
            起点0 -> 目标2 = 90天
            起点1 -> 目标3 = 150天
        """

        cumulative = torch.cumsum(
            batch["delta_t"],
            dim=1,
        )

        return (
            cumulative[:, horizon:]
            - cumulative[:, :-horizon]
        )

    def predict_windows(
        self,
        batch: dict,
        states: torch.Tensor,
        horizon: int,
    ) -> dict:

        if not 1 <= horizon <= self.max_horizon:
            raise ValueError("预测步长超出范围")

        if horizon >= states.shape[1]:
            raise ValueError("历史序列长度不足")

        # 原始世界模型只执行推理，
        # 不保留反向传播计算图。
        with torch.no_grad():

            output = (
                self.world_model.predict_windows(
                    batch,
                    states,
                    horizon,
                )
            )

            mean = output["prediction"]

            latent = output["latent"]

        elapsed_days = (
            self.window_elapsed_days(
                batch,
                horizon,
            )
        )

        steps = torch.full_like(
            elapsed_days,
            float(horizon),
        )

        # 只有方差预测网络参与训练。
        variance = self.variance_head(
            latent=latent,
            mean=mean,
            horizon=steps,
            elapsed_days=elapsed_days,
        )

        return {
            "mean": mean,
            "variance": variance,
            "std": variance.sqrt(),

            "target": output["target"],
            "observed": output["observed"],

            "latent": latent,
            "elapsed_days": elapsed_days,
        }

    @staticmethod
    def gaussian_nll(
        mean: torch.Tensor,
        variance: torch.Tensor,
        target: torch.Tensor,
        observed: torch.Tensor,
    ) -> torch.Tensor:
        """
        只对有效临床观测计算 Gaussian NLL。

        先选择有效元素，
        避免缺失值中的 NaN 污染损失。
        """

        observed = observed.bool()

        if not observed.any():
            raise ValueError(
                "没有有效概率预测目标"
            )

        return F.gaussian_nll_loss(
            mean[observed],
            target[observed],
            variance[observed],
            full=True,
            eps=1e-6,
            reduction="mean",
        )

    def forward(
        self,
        batch: dict,
    ) -> dict:

        # 历史患者状态编码。
        with torch.no_grad():

            states = (
                self.world_model.dynamics
                .encode_states(batch)
            )

        total_loss = states.new_zeros(())

        total_weight = 0.0

        step_losses = {}

        max_steps = min(
            self.max_horizon,
            states.shape[1] - 1,
        )

        for horizon in range(
            1,
            max_steps + 1,
        ):

            output = self.predict_windows(
                batch,
                states,
                horizon,
            )

            if not output["observed"].any():
                continue

            loss = self.gaussian_nll(
                mean=output["mean"],
                variance=output["variance"],
                target=output["target"],
                observed=output["observed"],
            )

            # 第一版对各预测步长等权。
            # 避免过度偏向单步不确定性。
            weight = 1.0

            total_loss = (
                total_loss + weight * loss
            )

            total_weight += weight

            step_losses[
                f"step_{horizon}"
            ] = loss.detach()

        if total_weight == 0:
            raise ValueError(
                "没有有效训练窗口"
            )

        return {
            "loss": total_loss / total_weight,
            "step_losses": step_losses,
        }

    @torch.no_grad()
    def forecast(
        self,
        history: dict,
        actions: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> dict:
        """
        完整概率预测推理。

        返回标准化空间中的：
            features: 点预测
            mean: 高斯位置参数
            variance: 方差
            std: 标准差
            latent: 未来隐状态
        """

        self.eval()

        horizon = actions.shape[1]

        if not 1 <= horizon <= self.max_horizon:
            raise ValueError(
                "预测步长超出范围"
            )

        output = self.world_model.forecast(
            history,
            actions,
            delta_t,
        )

        mean = output["features"]

        latent = output["latent"]

        elapsed_days = torch.cumsum(
            delta_t,
            dim=1,
        )

        steps = torch.arange(
            1,
            horizon + 1,
            device=mean.device,
            dtype=mean.dtype,
        )

        steps = steps.unsqueeze(0).expand(
            mean.shape[0],
            -1,
        )

        variance = self.variance_head(
            latent=latent,
            mean=mean,
            horizon=steps,
            elapsed_days=elapsed_days,
        )

        return {
            **output,

            "mean": mean,
            "variance": variance,
            "std": variance.sqrt(),
            "elapsed_days": elapsed_days,
        }
