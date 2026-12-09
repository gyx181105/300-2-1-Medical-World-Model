"""MWM checkpoint load/save protocol (research-only).

Artifact roles
--------------
- **MWM-O ``best.pt``**: full ``ObservationModel`` weights in ``model_state``,
  clinical ``normalizer``, ``config``, and ``temporal_normalizer_state`` when
  temporal features are enabled.
- **MWM-D ``best.pt``**: full ``DynamicsModel`` weights in ``model_state``
  (keys ``observation.*`` + ``dynamics.*``), clinical ``normalizer``, ``config``,
  and ``temporal_normalizer_state`` when the frozen observation uses temporal
  features. Prefer this file for inference, Benchmark, Simulation, and
  feature-importance.
- **MWM-D ``dynamics.pt``**: **dynamics-only** weights in ``dynamics_state``
  (no observation / no full ``model_state``), plus ``config``, clinical
  ``normalizer``, and ``temporal_normalizer_state`` for provenance. Not a
  standalone runnable world model — pair with an observation checkpoint or
  load ``best.pt`` instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from packages.data.dataset import FEATURE_DIM, TREATMENT_DIM
from packages.world_model.dynamics_model import DynamicsModel
from packages.world_model.observation import ObservationModel


def temporal_enabled(config: dict | None) -> bool:
    cfg = (config or {}).get("encoder_config") or {}
    temporal = cfg.get("temporal_features") or {}
    return bool(temporal.get("enabled"))


def dump_temporal_normalizer_state(observation: ObservationModel) -> dict | None:
    """Serialize fitted TemporalFeatureNormalizer, or None if unused."""
    normalizer = getattr(observation, "temporal_normalizer", None)
    if normalizer is None or not getattr(normalizer, "fitted", False):
        return None
    return normalizer.state_dict()


def attach_temporal_normalizer(
    observation: ObservationModel,
    checkpoint: dict,
    *,
    config: dict | None = None,
) -> None:
    """Restore temporal normalizer; enforce enabled ↔ state consistency."""
    cfg = config if config is not None else checkpoint.get("config") or {}
    enabled = temporal_enabled(cfg)
    state = checkpoint.get("temporal_normalizer_state")
    if enabled:
        if state is None:
            raise ValueError(
                "时间增强已启用，但 checkpoint 缺少 temporal_normalizer_state"
            )
        from packages.data.temporal_normalizer import TemporalFeatureNormalizer

        observation.set_temporal_normalizer(
            TemporalFeatureNormalizer.from_state_dict(state)
        )
    elif state is not None:
        raise ValueError(
            "checkpoint 含 temporal_normalizer_state，但配置未启用时间增强"
        )


def mwm_d_payload(
    model: DynamicsModel,
    *,
    config: dict,
    normalizer_state: dict,
    epoch: int | None = None,
    val_loss: float | None = None,
) -> dict[str, Any]:
    """Build MWM-D ``best.pt`` payload (full model)."""
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "normalizer": normalizer_state,
        "config": config,
        "checkpoint_kind": "mwm_d_best",
    }
    if epoch is not None:
        payload["epoch"] = epoch
    if val_loss is not None:
        payload["val_loss"] = val_loss
    temporal_state = dump_temporal_normalizer_state(model.observation)
    if temporal_state is not None:
        payload["temporal_normalizer_state"] = temporal_state
    elif temporal_enabled(config):
        raise ValueError(
            "时间增强已启用，但 Observation 未拟合 temporal_normalizer"
        )
    return payload


def mwm_d_dynamics_only_payload(
    model: DynamicsModel,
    *,
    config: dict,
    normalizer_state: dict,
) -> dict[str, Any]:
    """Build MWM-D ``dynamics.pt`` payload (dynamics weights only)."""
    payload: dict[str, Any] = {
        "dynamics_state": {
            key: value.detach().cpu()
            for key, value in model.dynamics.state_dict().items()
        },
        "config": config,
        "normalizer": normalizer_state,
        "checkpoint_kind": "mwm_d_dynamics_only",
    }
    temporal_state = dump_temporal_normalizer_state(model.observation)
    if temporal_state is not None:
        payload["temporal_normalizer_state"] = temporal_state
    elif temporal_enabled(config):
        raise ValueError(
            "时间增强已启用，但 Observation 未拟合 temporal_normalizer"
        )
    return payload


def load_mwm_o_best(checkpoint_path: str | Path) -> tuple[ObservationModel, dict]:
    """Load a full runnable MWM-O from ``best.pt`` (includes temporal normalizer)."""
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state" not in checkpoint:
        kind = checkpoint.get("checkpoint_kind") or "unknown"
        raise ValueError(
            "需要完整 MWM-O best.pt（含 model_state）。"
            f"当前文件 kind={kind!r}"
        )
    config = checkpoint["config"]
    if config.get("model") != "MWM-O":
        raise ValueError("需要 MWM-O best.pt")

    model = ObservationModel(
        feature_dim=FEATURE_DIM,
        treatment_dim=TREATMENT_DIM,
        hidden_dim=config["hidden_dim"],
        latent_dim=config["latent_dim"],
        encoder_config=config.get("encoder_config"),
        decoder_config=config.get("decoder_config"),
    )
    attach_temporal_normalizer(model, checkpoint, config=config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval(), checkpoint


def load_mwm_d_best(checkpoint_path: str | Path) -> tuple[DynamicsModel, dict]:
    """Load a full runnable MWM-D from ``best.pt`` (not ``dynamics.pt``)."""
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "model_state" not in checkpoint:
        kind = checkpoint.get("checkpoint_kind") or "unknown"
        raise ValueError(
            "需要完整 MWM-D best.pt（含 model_state）。"
            f"当前文件 kind={kind!r}；dynamics.pt 仅含动力学权重，"
            "请改用同目录 best.pt"
        )
    config = checkpoint["config"]
    if config.get("model") != "MWM-D":
        raise ValueError("需要 MWM-D best.pt")

    state = checkpoint["model_state"]
    obs_hidden = config.get("observation_hidden_dim")
    if obs_hidden is None:
        # Legacy GRU observation checkpoints.
        obs_hidden = state["observation.encoder.gru.weight_hh_l0"].shape[1]

    observation = ObservationModel(
        feature_dim=FEATURE_DIM,
        treatment_dim=TREATMENT_DIM,
        hidden_dim=obs_hidden,
        latent_dim=config["latent_dim"],
        encoder_config=config.get("encoder_config"),
        decoder_config=config.get("decoder_config"),
    )
    attach_temporal_normalizer(observation, checkpoint, config=config)

    model = DynamicsModel(
        observation=observation,
        hidden_dim=config["hidden_dim"],
        rollout_steps=config["rollout_steps"],
        dynamics_config=config.get("algorithm"),
    )
    model.load_state_dict(state, strict=True)
    return model.eval(), checkpoint


def inspect_checkpoint_kind(checkpoint: dict) -> str:
    """Return a stable kind label for logging / API validation."""
    if checkpoint.get("checkpoint_kind"):
        return str(checkpoint["checkpoint_kind"])
    if "dynamics_state" in checkpoint and "model_state" not in checkpoint:
        return "mwm_d_dynamics_only"
    model = (checkpoint.get("config") or {}).get("model")
    if model == "MWM-D" and "model_state" in checkpoint:
        return "mwm_d_best"
    if model == "MWM-O" and "model_state" in checkpoint:
        return "mwm_o_best"
    return "unknown"
