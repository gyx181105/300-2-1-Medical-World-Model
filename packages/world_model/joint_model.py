
"""
MWM-J V0.1
Medical World Model Joint Training

目标：
1. 复用已经训练好的 O+D+P 权重。
2. 解除模型参数冻结。
3. 建立端到端可微分计算图。
4. 联合优化观测、动力学及临床预测。
5. 保持现有残差预测与推理架构。

当前仅用于合成数据科研实验。
"""

from __future__ import annotations

import torch
from torch import nn

from packages.data.dataset import (
    FEATURE_DIM,
    TREATMENT_DIM,
)

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.world_model.observation import (
    ObservationModel,
)

from packages.world_model.dynamics_model import (
    DynamicsModel,
)

from packages.world_model.residual_prediction import (
    ResidualPredictionModel,
)

from packages.training.prediction_metrics import (
    last_observed_values,
)


class JointDynamicsModel(DynamicsModel):
    """
    联合训练版本的动力学模块。

    原始 DynamicsModel.encode_states 使用
    no_grad 和 detach。

    此处重新建立可微分的编码路径，
    不改变任何神经网络结构。
    """

    def encode_states(
        self,
        batch: dict,
    ) -> torch.Tensor:

        # 保持原有治疗时间对齐规则。
        aligned = self.align_history(batch)

        # 不使用 no_grad。
        # 不使用 detach。
        return self.observation.encode(
            aligned
        )


class JointWorldModel(ResidualPredictionModel):

    def __init__(
        self,
        dynamics: JointDynamicsModel,
        hidden_dim: int = 128,
        rollout_steps: int = 3,
        lambda_obs: float = 0.2,
        lambda_dyn: float = 0.5,
        lambda_pred: float = 1.0,
        mask_ratio: float = 0.2,
    ):

        super().__init__(
            dynamics=dynamics,
            hidden_dim=hidden_dim,
            rollout_steps=rollout_steps,
        )

        if min(
            lambda_obs,
            lambda_dyn,
            lambda_pred,
        ) <= 0:

            raise ValueError(
                "联合损失权重必须大于0"
            )

        if not 0 < mask_ratio < 1:

            raise ValueError(
                "mask_ratio 必须位于(0,1)"
            )

        self.lambda_obs = lambda_obs

        self.lambda_dyn = lambda_dyn

        self.lambda_pred = lambda_pred

        self.mask_ratio = mask_ratio

        # 解除整个模型的参数冻结。
        self.requires_grad_(True)

    @property
    def observation(self):

        return self.dynamics.observation

    def train(self, mode: bool = True):
        """
        覆盖父类冻结训练行为。

        父类 train() 会强制 O+D 进入 eval。
        联合训练时必须恢复各模块训练状态。
        """

        nn.Module.train(self, mode)

        self.observation.train(mode)

        self.dynamics.dynamics.train(mode)

        self.predictor.train(mode)

        return self

    # ==================================================
    # 1. 从完整预测模型权重初始化
    # ==================================================

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path,
        **kwargs,
    ):

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        config = checkpoint["config"]

        if config["model"] not in (
            "MWM-P",
            "MWM-J",
        ):

            raise ValueError(
                "需要完整残差预测或联合模型权重"
            )

        if config.get(
            "prediction_mode"
        ) != "residual":

            raise ValueError(
                "需要残差预测模型"
            )

        if config["feature_keys"] != list(
            CLINICAL_FEATURE_KEYS
        ):

            raise ValueError(
                "临床字段顺序不一致"
            )

        dynamics_config = config[
            "dynamics_config"
        ]

        if dynamics_config.get(
            "treatment_alignment"
        ) != "previous_visit":

            raise ValueError(
                "治疗时间语义不兼容"
            )

        state = checkpoint["model_state"]
        encoder_config = config.get("encoder_config") or dynamics_config.get(
            "encoder_config"
        )
        decoder_config = config.get("decoder_config") or dynamics_config.get(
            "decoder_config"
        )
        observation_hidden = (
            dynamics_config.get("observation_hidden_dim")
            or dynamics_config.get("hidden_dim")
            or config.get("hidden_dim")
        )
        gru_key = "dynamics.observation.encoder.gru.weight_hh_l0"
        if observation_hidden is None and gru_key in state:
            # Legacy GRU checkpoints without observation_hidden_dim.
            observation_hidden = state[gru_key].shape[1]
        if observation_hidden is None:
            raise ValueError("无法确定 observation hidden_dim")

        observation = ObservationModel(
            feature_dim=FEATURE_DIM,
            treatment_dim=TREATMENT_DIM,
            hidden_dim=observation_hidden,
            latent_dim=config["latent_dim"],
            encoder_config=encoder_config,
            decoder_config=decoder_config,
        )

        from packages.world_model.checkpoint_io import (
            attach_temporal_normalizer,
            temporal_enabled,
        )
        from pathlib import Path

        obs_cfg = {"encoder_config": encoder_config or {}}
        if checkpoint.get("temporal_normalizer_state") is not None or temporal_enabled(
            obs_cfg
        ):
            if checkpoint.get("temporal_normalizer_state") is not None:
                attach_temporal_normalizer(observation, checkpoint, config=obs_cfg)
            else:
                # Older MWM-P saves may omit temporal_normalizer_state; reload from D.
                dyn_path = config.get("dynamics_checkpoint")
                if not dyn_path:
                    raise ValueError(
                        "时间增强已启用，但 checkpoint 缺少 temporal_normalizer_state"
                    )
                dyn_ck = torch.load(
                    Path(dyn_path),
                    map_location="cpu",
                    weights_only=True,
                )
                attach_temporal_normalizer(
                    observation,
                    dyn_ck,
                    config=dyn_ck.get("config") or dynamics_config,
                )

        dynamics = JointDynamicsModel(
            observation=observation,
            hidden_dim=dynamics_config[
                "hidden_dim"
            ],
            rollout_steps=dynamics_config[
                "rollout_steps"
            ],
            dynamics_config=dynamics_config.get("algorithm"),
        )

        options = {
            "hidden_dim": config["hidden_dim"],
            "rollout_steps": config[
                "rollout_steps"
            ],
        }

        # 支持重新加载联合模型自身的配置。
        for key in (
            "lambda_obs",
            "lambda_dyn",
            "lambda_pred",
            "mask_ratio",
        ):

            if key in config:

                options[key] = config[key]

        options.update(kwargs)

        model = cls(
            dynamics=dynamics,
            **options,
        )

        model.load_state_dict(
            state,
            strict=True,
        )

        model.requires_grad_(True)

        return model

    # ==================================================
    # 2. 可微分多步预测
    # ==================================================

    def predict_windows(
        self,
        batch: dict,
        states: torch.Tensor,
        horizon: int,
    ) -> dict:
        """
        保留 O -> D -> P 的完整计算图。

        未来真实状态只作为监督目标，
        不参与未来状态的预测过程。
        """

        output = self.dynamics.predict_windows(
            batch,
            states,
            horizon,
        )

        latent = output["prediction"]

        anchor = last_observed_values(
            batch
        )[:, :-horizon]

        delta = self.predictor(latent)

        prediction = anchor + delta

        target = batch["features"][
            :, horizon:
        ]

        observed = (
            output["valid"].unsqueeze(-1)
            & ~batch["missing"][
                :, horizon:
            ].bool()
        )

        return {
            "prediction": prediction,
            "target": target,
            "observed": observed,
            "latent": latent,

            # 未来真实隐状态只作为监督信号。
            # 阻断目标分支梯度，
            # 降低隐状态坍塌风险。
            "latent_target": (
                output["target"].detach()
            ),

            "valid": output["valid"],
            "anchor": anchor,
            "delta": delta,
        }

    # ==================================================
    # 3. 联合前向传播
    # ==================================================

    def forward(
        self,
        batch: dict,
        generator: torch.Generator | None = None,
    ) -> dict:

        # ----------------------------------------------
        # A. Observation Loss
        # ----------------------------------------------

        # 使用与动力学一致的治疗时间语义。
        aligned = self.dynamics.align_history(
            batch
        )

        observation_output = self.observation(
            aligned,
            mask_ratio=self.mask_ratio,
            generator=generator,
        )

        loss_obs = observation_output["loss"]

        # ----------------------------------------------
        # B. 未遮蔽的历史状态编码
        # ----------------------------------------------

        # 预测分支使用原始可用观测。
        # 不使用人工遮蔽后的隐状态，
        # 保持与实际推理输入一致。
        states = self.dynamics.encode_states(
            batch
        )

        loss_dyn = states.new_zeros(())

        loss_pred = states.new_zeros(())

        step_losses = {}

        valid_steps = 0

        max_steps = min(
            self.rollout_steps,
            states.shape[1] - 1,
        )

        # ----------------------------------------------
        # C. 多步动力学与临床预测
        # ----------------------------------------------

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

            observed = output["observed"]

            weight = 0.5 ** (
                horizon - 1
            )

            # 动力学隐状态损失。
            if valid.any():

                latent_error = (
                    output["latent"]
                    - output["latent_target"]
                )[valid]

                step_dyn = (
                    latent_error.square().mean()
                )

                loss_dyn = (
                    loss_dyn
                    + weight * step_dyn
                )

            # 临床预测损失。
            if observed.any():

                clinical_error = (
                    output["prediction"]
                    - output["target"]
                ).masked_fill(
                    ~observed,
                    0.0,
                )

                step_pred = (
                    clinical_error.square().sum()
                    / observed.sum()
                )

                loss_pred = (
                    loss_pred
                    + weight * step_pred
                )

                step_losses[
                    f"step_{horizon}"
                ] = step_pred.detach()

                valid_steps += 1

        if valid_steps == 0:

            raise ValueError(
                "没有有效临床预测目标"
            )

        # ----------------------------------------------
        # D. 联合损失
        # ----------------------------------------------

        loss = (
            self.lambda_obs * loss_obs
            + self.lambda_dyn * loss_dyn
            + self.lambda_pred * loss_pred
        )

        return {
            "loss": loss,
            "loss_obs": loss_obs,
            "loss_dyn": loss_dyn,
            "loss_pred": loss_pred,
            "step_losses": step_losses,
            "states": states,
        }
