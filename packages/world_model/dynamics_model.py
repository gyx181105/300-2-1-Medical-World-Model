
"""
MWM-D 医疗世界模型动力学模块。

功能：
1. 加载已经训练好的 MWM-O。
2. 冻结观测模型参数。
3. 对齐历史治疗时间语义。
4. 学习单步及多步患者状态转移。
5. 支持不读取未来观测的闭环推演。

当前仅用于合成数据科研实验。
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

from packages.world_model.dynamics import (
    build_dynamics,
)


class DynamicsModel(nn.Module):

    def __init__(
        self,
        observation: ObservationModel,
        hidden_dim: int = 128,
        rollout_steps: int = 3,
        dynamics_config: dict | None = None,
    ):

        super().__init__()

        if rollout_steps < 1:
            raise ValueError("rollout_steps 必须大于0")

        self.observation = observation

        self.latent_dim = observation.latent_dim
        self.rollout_steps = rollout_steps

        # 冻结整个观测模型。
        # MWM-D 训练不得改变 MWM-O 的参数。
        self.observation.requires_grad_(False)
        self.observation.eval()

        # 复用已有动力学网络。
        self.dynamics_config = dict(dynamics_config or {"type": "mlp"})
        self.dynamics = build_dynamics(
            latent_dim=self.latent_dim,
            action_dim=TREATMENT_DIM,
            hidden_dim=hidden_dim,
            config=self.dynamics_config,
        )

    def train(self, mode: bool = True):

        super().train(mode)

        # 防止调用 model.train() 时，
        # 意外重新启用 Encoder 的 Dropout。
        self.observation.eval()

        return self

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path,
        hidden_dim: int = 128,
        rollout_steps: int = 3,
        dynamics_config: dict | None = None,
    ):

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        config = checkpoint["config"]

        observation = ObservationModel(
            feature_dim=FEATURE_DIM,
            treatment_dim=TREATMENT_DIM,
            hidden_dim=config["hidden_dim"],
            latent_dim=config["latent_dim"],
            encoder_config=config.get("encoder_config"),
            decoder_config=config.get("decoder_config"),
        )

        # MWM-O best.pt: model_state is ObservationModel weights only.
        # MWM-D best.pt must use checkpoint_io.load_mwm_d_best instead.
        if any(k.startswith("observation.") for k in checkpoint["model_state"]):
            raise ValueError(
                "检测到 MWM-D 完整权重（observation.*）。"
                "请使用 packages.world_model.checkpoint_io.load_mwm_d_best"
            )
        if "dynamics_state" in checkpoint and "model_state" not in checkpoint:
            raise ValueError(
                "dynamics.pt 仅含动力学权重，不能作为 Observation 入口；"
                "请加载同目录 best.pt"
            )

        observation.load_state_dict(
            checkpoint["model_state"]
        )

        from packages.world_model.checkpoint_io import attach_temporal_normalizer

        attach_temporal_normalizer(observation, checkpoint, config=config)

        return cls(
            observation=observation,
            hidden_dim=hidden_dim,
            rollout_steps=rollout_steps,
            dynamics_config=dynamics_config,
        )

    # ==================================================
    # 1. 时间语义对齐
    # ==================================================

    @staticmethod
    def align_history(batch: dict) -> dict:
        """
        原始治疗序列：

            A0, A1, A2, A3

        编码器使用：

            0, A0, A1, A2

        首次访视使用全零向量，
        表示没有已编码的历史治疗信息。

        原始治疗序列仍用于 Dynamics。
        """

        result = dict(batch)

        treatment = batch["treatment"]

        historical = torch.zeros_like(
            treatment
        )

        historical[:, 1:] = treatment[:, :-1]

        historical = historical.masked_fill(
            ~batch["pad_mask"].bool().unsqueeze(-1),
            0.0,
        )

        result["treatment"] = historical

        return result

    # ==================================================
    # 2. 提取冻结的患者状态
    # ==================================================

    
    @torch.no_grad()
    def encode_states(
        self,
        batch: dict,
    ) -> torch.Tensor:
        """
        提取冻结的患者潜在状态。

        如果 batch 包含预计算状态，
        则直接使用缓存。

        否则执行原有 Observation Encoder。
        """

        self.observation.eval()

        cached = batch.get("cached_states")

        if cached is not None:

            expected_shape = (
                batch["features"].shape[0],
                batch["features"].shape[1],
                self.latent_dim,
            )

            if tuple(cached.shape) != expected_shape:
                raise ValueError(
                    "Cached latent state shape mismatch"
                )

            if cached.device != batch["features"].device:
                raise ValueError(
                    "Cached latent state device mismatch"
                )

            return cached.detach()

        # 保留原有历史治疗时间语义。
        aligned = self.align_history(batch)

        return self.observation.encode(
            aligned
        ).detach()


    # ==================================================
    # 3. 多步状态推演
    # ==================================================

    def predict_step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:

        return self.dynamics(
            state,
            action,
            delta_t,
        )

    def rollout(
        self,
        initial_state: torch.Tensor,
        actions: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        initial_state: [B, 128]
        actions:       [B, H, 10]
        delta_t:       [B, H]

        返回：
            [B, H, 128]

        不使用真实未来观测。
        """

        if actions.ndim != 3:
            raise ValueError("actions 必须为三维张量")

        if delta_t.shape != actions.shape[:2]:
            raise ValueError("时间与治疗维度不一致")

        if actions.shape[1] == 0:
            raise ValueError("推演步数必须大于0")

        state = initial_state

        predictions = []

        for step in range(actions.shape[1]):

            state = self.predict_step(
                state,
                actions[:, step],
                delta_t[:, step],
            )

            predictions.append(state)

        return torch.stack(
            predictions,
            dim=1,
        )

    # ==================================================
    # 4. 多起点、多步预测
    # ==================================================

    def predict_windows(
        self,
        batch: dict,
        states: torch.Tensor,
        horizon: int,
    ) -> dict:
        """
        对患者序列中的每个有效起点，
        预测未来 horizon 个时间步。

        真实未来状态只用于监督和评估。
        """

        if horizon < 1:
            raise ValueError("horizon 必须大于0")

        length = states.shape[1]

        if horizon >= length:
            raise ValueError("序列长度不足")

        count = length - horizon

        # 每个预测窗口只使用起始真实状态。
        initial = states[:, :count]

        prediction = initial

        valid = batch["pad_mask"][:, :count].bool()

        for step in range(horizon):

            action = batch["treatment"][
                :, step:step + count
            ]

            dt = batch["delta_t"][
                :, step + 1:step + 1 + count
            ]

            prediction = self.predict_step(
                prediction,
                action,
                dt,
            )

            valid = valid & batch["pad_mask"][
                :, step + 1:step + 1 + count
            ].bool()

        target = states[
            :, horizon:horizon + count
        ]

        return {
            "prediction": prediction,
            "target": target,
            "initial": initial,
            "valid": valid,
        }

    # ==================================================
    # 5. 联合训练损失
    # ==================================================

    def forward(self, batch: dict) -> dict:

        states = self.encode_states(batch)

        loss = states.new_zeros(())

        step_losses = {}

        weight_sum = 0.0

        max_steps = min(
            self.rollout_steps,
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

            valid = output["valid"]

            if not valid.any():
                continue

            prediction = output["prediction"][valid]

            target = output["target"][valid]

            step_loss = (
                prediction - target
            ).square().mean()

            weight = 0.5 ** (horizon - 1)

            loss = loss + weight * step_loss

            weight_sum += weight

            step_losses[
                f"step_{horizon}"
            ] = step_loss.detach()

        if weight_sum == 0:
            raise ValueError("没有有效状态转移")

        return {
            "loss": loss,
            "step_losses": step_losses,
            "states": states,
        }
