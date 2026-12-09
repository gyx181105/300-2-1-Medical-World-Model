
"""
MWM Training Configuration
医疗世界模型训练配置管理

职责：
1. 读取 JSON 实验配置。
2. 校验模型算法及训练参数。
3. 将配置转换为现有训练脚本的 CLI 参数。
4. 不负责模型计算，也不负责执行训练。

设计原则：
只开放当前训练代码真正支持的参数。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


# ============================================================
# 1. 基础配置类
# ============================================================

class StrictConfig(BaseModel):
    """
    禁止未定义的配置字段。

    例如用户把 batch_size 错写成 batchsize，
    系统应该直接报错，而不是静默忽略。
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )


# ============================================================
# 2. 实验基本配置
# ============================================================

class ExperimentConfig(StrictConfig):

    # 实验名称，同时用于生成实验输出目录。
    name: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$",
    )

    # 随机种子，保证患者划分和训练初始化可复现。
    seed: int = Field(default=42, ge=0)

    # 当前系统仅允许科研实验。
    research_only: Literal[True] = True


# ============================================================
# 3. 数据集配置
# ============================================================

class DataConfig(StrictConfig):

    # MSP 数据集所在目录。
    path: Path = Path("artifacts/msp-v01")

    # 仅使用前 N 名患者（按 ID 排序后截断）；None 表示全量。
    max_patients: int | None = Field(default=None, ge=10)


# ============================================================
# 4. 模型架构配置
# ============================================================

class TemporalFeatureGroupsConfig(StrictConfig):

    elapsed_time: bool = True
    state_change: bool = True
    historical_trend: bool = True
    observation_age: bool = True
    treatment_history: bool = True


class TemporalFeaturesConfig(StrictConfig):

    enabled: bool = False
    groups: TemporalFeatureGroupsConfig = Field(
        default_factory=TemporalFeatureGroupsConfig
    )
    rolling_window: int = Field(default=3, ge=2)
    projection_dim: int = Field(default=128, ge=1)
    fusion: Literal["gated"] = "gated"
    normalization: Literal["train_zscore"] = "train_zscore"
    use_validity_mask: bool = True


class EncoderConfig(StrictConfig):

    type: Literal[
        "gru",
        "lstm",
        "mlp",
        "transformer",
    ] = "gru"

    num_heads: int = Field(default=4, ge=1)
    num_layers: int = Field(default=2, ge=1)
    ffn_dim: int = Field(default=256, ge=1)
    temporal_features: TemporalFeaturesConfig = Field(
        default_factory=TemporalFeaturesConfig
    )


class DecoderConfig(StrictConfig):

    type: Literal[
        "mlp",
        "linear",
    ] = "mlp"


class DynamicsAlgorithmConfig(StrictConfig):

    type: Literal[
        "mlp",
        "residual",
        "time_gated_residual",
        "neural_ode",
    ] = "residual"

    # 仅 time_gated_residual 使用。
    gate: Literal[
        "linear",
        "log",
        "exponential",
    ] = "exponential"

    # 时间门控的时间尺度，单位：天。
    tau_days: float = Field(
        default=30.0,
        gt=0,
    )

    # 仅 Neural ODE 使用。
    # RK4 数值积分的最大子步长，单位：天。
    step_days: float = Field(
        default=30.0,
        gt=0,
    )


class ModelConfig(StrictConfig):

    encoder: EncoderConfig = Field(
        default_factory=EncoderConfig
    )

    dynamics: DynamicsAlgorithmConfig = Field(
        default_factory=DynamicsAlgorithmConfig
    )

    decoder: DecoderConfig = Field(
        default_factory=DecoderConfig
    )


# ============================================================
# 5. 通用训练参数
# ============================================================

class TrainingConfig(StrictConfig):

    # 完整遍历训练数据集的最大次数。
    epochs: int = Field(
        default=100,
        ge=1,
    )

    # 每次参数更新使用的患者轨迹数量。
    batch_size: int = Field(
        default=32,
        ge=1,
    )

    # 优化器学习率。
    lr: float = Field(
        default=0.001,
        gt=0,
    )

    # 验证集连续多少轮没有改善后停止训练。
    patience: int = Field(
        default=15,
        ge=1,
    )


# ============================================================
# 6. MWM-O 观测模型训练配置
# ============================================================

class ObservationTrainingConfig(TrainingConfig):

    # 人工遮蔽比例。
    # 模型通过上下文恢复被遮蔽的临床观测。
    mask_ratio: float = Field(
        default=0.2,
        gt=0,
        lt=1,
    )


# ============================================================
# 7. MWM-D 动力学模型训练配置
# ============================================================

class DynamicsTrainingConfig(TrainingConfig):

    # 预计算冻结观测模型的状态；旧配置默认关闭。
    latent_cache: bool = False

    # 训练过程中连续推演的最大访视步数。
    # 注意：这里是访视步数，不是天数。
    rollout_steps: int = Field(
        default=3,
        ge=1,
    )

    # Early stopping / best.pt 选择指标。
    # composite = latent + clinical_weight * clinical（历史默认）
    selection_metric: Literal[
        "composite",
        "clinical",
        "latent",
    ] = "composite"

    # 复用已有 MWM-O 产物目录（含 best.pt）。
    # 为空时使用本实验 observation_dir。
    observation_checkpoint: Path | None = None


# ============================================================
# 8. 损失函数配置
# ============================================================

class LossConfig(StrictConfig):

    # 临床预测损失权重。
    clinical_weight: float = Field(
        default=1.0,
        ge=0,
    )

    # 临床监督的最大访视步长（T+1 … T+H）。
    clinical_horizon: int = Field(
        default=1,
        ge=1,
        le=5,
    )

    # 多步临床损失指数衰减底数：w(h) = decay^(h-1)。
    clinical_decay: float = Field(
        default=0.5,
        ge=0,
        le=1,
    )

    # 临床损失类型（标准化特征空间）。
    clinical_loss_type: Literal["mse", "huber"] = "mse"

    # Huber 损失 delta（仅 clinical_loss_type=huber 时生效）。
    huber_delta: float = Field(
        default=1.0,
        gt=0,
    )

    # 时间一致性损失权重。
    # 0 表示不启用该损失。
    time_weight: float = Field(
        default=0.0,
        ge=0,
    )


# ============================================================
# 9. 运行环境配置
# ============================================================

class RuntimeConfig(StrictConfig):

    # auto：由现有训练脚本自动选择设备。
    # cpu：中央处理器。
    # mps：Apple Silicon GPU。
    # cuda：NVIDIA GPU。
    device: Literal[
        "auto",
        "cpu",
        "mps",
        "cuda",
    ] = "auto"

    # 实验产物的根目录。
    output_root: Path = Path("artifacts")


# ============================================================
# 10. 完整实验配置
# ============================================================

class MWMTrainingConfig(StrictConfig):

    experiment: ExperimentConfig

    data: DataConfig = Field(
        default_factory=DataConfig
    )

    model: ModelConfig = Field(
        default_factory=ModelConfig
    )

    observation: ObservationTrainingConfig = Field(
        default_factory=ObservationTrainingConfig
    )

    dynamics: DynamicsTrainingConfig = Field(
        default_factory=DynamicsTrainingConfig
    )

    loss: LossConfig = Field(
        default_factory=LossConfig
    )

    runtime: RuntimeConfig = Field(
        default_factory=RuntimeConfig
    )

    @property
    def experiment_dir(self) -> Path:
        """Per-experiment bundle: observation / dynamics / meta."""

        return (
            self.runtime.output_root
            / "experiments"
            / self.experiment.name
        )

    @property
    def observation_dir(self) -> Path:
        """Observation weights live under experiments/{name}/observation.

        Logical id remains mwm-o-{name} for Studio / reports.
        """

        return self.experiment_dir / "observation"

    @property
    def resolved_observation_dir(self) -> Path:
        """MWM-O directory used for dynamics training (supports reuse)."""

        if self.dynamics.observation_checkpoint is not None:
            return Path(self.dynamics.observation_checkpoint)
        return self.observation_dir

    @property
    def dynamics_dir(self) -> Path:
        """Dynamics weights live under experiments/{name}/dynamics.

        Logical id remains mwm-d-{name} for Studio / reports.
        """

        return self.experiment_dir / "dynamics"

    @property
    def experiment_meta_dir(self) -> Path:
        """Training invocation metadata (status / resolved config)."""

        return self.experiment_dir / "meta"


# ============================================================
# 11. 加载配置文件
# ============================================================

def load_config(
    path: str | Path,
) -> MWMTrainingConfig:

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"训练配置文件不存在: {path}"
        )

    raw = json.loads(
        path.read_text(encoding="utf-8")
    )

    # Pydantic 自动完成类型检查、默认值填充
    # 以及参数范围校验。
    return MWMTrainingConfig.model_validate(raw)


# ============================================================
# 12. 生成 MWM-O 训练参数
# ============================================================

def build_observation_args(
    config: MWMTrainingConfig,
) -> list[str]:

    training = config.observation

    args = [
        "--data",
        str(config.data.path),

        "--out",
        str(config.observation_dir),

        "--encoder",
        config.model.encoder.type,

        "--decoder",
        config.model.decoder.type,

        "--epochs",
        str(training.epochs),

        "--batch-size",
        str(training.batch_size),

        "--lr",
        str(training.lr),

        "--patience",
        str(training.patience),

        "--mask-ratio",
        str(training.mask_ratio),

        "--seed",
        str(config.experiment.seed),

        "--device",
        config.runtime.device,
    ]
    if config.data.max_patients is not None:
        args.extend([
            "--max-patients",
            str(config.data.max_patients),
        ])
    if config.model.encoder.type == "transformer":
        encoder = config.model.encoder
        if 128 % encoder.num_heads:
            raise ValueError("128 must be divisible by num_heads")
        args.extend(["--num-heads", str(encoder.num_heads), "--num-layers", str(encoder.num_layers), "--ffn-dim", str(encoder.ffn_dim)])
    temporal = config.model.encoder.temporal_features
    if temporal.enabled:
        if config.model.encoder.type != "transformer":
            raise ValueError("temporal_features.enabled 仅支持 transformer encoder")
        if temporal.projection_dim != 128:
            raise ValueError("projection_dim 必须为 128")
        if not any(temporal.groups.model_dump().values()):
            raise ValueError("时间增强已启用，但所有特征分组均关闭")
        args.extend([
            "--temporal-features",
            "1",
            "--temporal-window",
            str(temporal.rolling_window),
            "--temporal-projection-dim",
            str(temporal.projection_dim),
            "--temporal-fusion",
            temporal.fusion,
            "--temporal-normalization",
            temporal.normalization,
            "--temporal-groups",
            json.dumps(temporal.groups.model_dump(), separators=(",", ":")),
        ])
        if temporal.use_validity_mask:
            args.append("--temporal-validity-mask")
        else:
            args.append("--no-temporal-validity-mask")
    return args


# ============================================================
# 13. 生成 MWM-D 训练参数
# ============================================================

def build_dynamics_args(
    config: MWMTrainingConfig,
) -> list[str]:

    training = config.dynamics
    algorithm = config.model.dynamics

    loss = config.loss

    args = [
        "--data",
        str(config.data.path),

        # 本实验或复用的观测模型产物。
        "--observation",
        str(config.resolved_observation_dir),

        "--out",
        str(config.dynamics_dir),

        "--dynamics",
        algorithm.type,

        "--epochs",
        str(training.epochs),

        "--batch-size",
        str(training.batch_size),

        "--lr",
        str(training.lr),

        "--patience",
        str(training.patience),

        "--rollout-steps",
        str(training.rollout_steps),

        "--clinical-weight",
        str(loss.clinical_weight),

        "--clinical-horizon",
        str(loss.clinical_horizon),

        "--clinical-decay",
        str(loss.clinical_decay),

        "--clinical-loss-type",
        loss.clinical_loss_type,

        "--huber-delta",
        str(loss.huber_delta),

        "--time-weight",
        str(loss.time_weight),

        "--selection-metric",
        training.selection_metric,

        "--device",
        config.runtime.device,
    ]
    if config.data.max_patients is not None:
        args.extend([
            "--max-patients",
            str(config.data.max_patients),
        ])

    # 只传入当前算法实际使用的专属参数。
    if algorithm.type == "time_gated_residual":

        args.extend([
            "--gate",
            algorithm.gate,

            "--tau-days",
            str(algorithm.tau_days),
        ])

    elif algorithm.type == "neural_ode":

        args.extend([
            "--step-days",
            str(algorithm.step_days),
        ])

    if training.latent_cache:
        args.append("--latent-cache")

    # MWM-D 从 MWM-O checkpoint 继承随机种子，
    # 因此这里不传入 --seed。

    return args
