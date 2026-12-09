"""Config parsing and CLI wiring for MWM V0.2 loss fields."""

import pytest
from pydantic import ValidationError

from packages.training.config import (
    LossConfig,
    load_config,
    build_dynamics_args,
)


def test_v02_loss_defaults_and_cli():
    config = load_config("configs/v02/cl-01-weight-0.1.json")
    assert config.loss.clinical_weight == 0.1
    assert config.loss.clinical_horizon == 1
    assert config.loss.clinical_decay == 0.5
    assert config.loss.clinical_loss_type == "mse"
    assert config.loss.huber_delta == 1.0
    assert config.loss.time_weight == 0.0
    assert config.dynamics.selection_metric == "composite"
    assert config.dynamics.observation_checkpoint is not None
    assert config.resolved_observation_dir == config.dynamics.observation_checkpoint

    args = build_dynamics_args(config)
    joined = " ".join(args)
    assert "--clinical-weight 0.1" in joined
    assert "--clinical-horizon 1" in joined
    assert "--clinical-decay 0.5" in joined
    assert "--clinical-loss-type mse" in joined
    assert "--huber-delta 1.0" in joined
    assert "--selection-metric composite" in joined
    assert str(config.resolved_observation_dir) in joined


def test_legacy_partial_config_still_loads():
    config = load_config("configs/mwm-temporal-partial.json")
    assert config.loss.clinical_horizon == 1
    assert config.loss.clinical_decay == 0.5
    assert config.loss.clinical_loss_type == "mse"
    assert config.dynamics.selection_metric == "composite"
    assert config.dynamics.observation_checkpoint is None
    assert config.resolved_observation_dir == config.observation_dir


def test_multistep_config_horizon():
    config = load_config("configs/v02/ms-03-horizon-5.json")
    assert config.loss.clinical_horizon == 5
    assert config.dynamics.rollout_steps == 3
    args = " ".join(build_dynamics_args(config))
    assert "--clinical-horizon 5" in args
    assert "--rollout-steps 3" in args


def test_clinical_decay_config_bounds():
    LossConfig(clinical_decay=0.0)
    LossConfig(clinical_decay=1.0)
    with pytest.raises(ValidationError):
        LossConfig(clinical_decay=1.01)
    with pytest.raises(ValidationError):
        LossConfig(clinical_decay=-0.01)


def test_reuse_observation_checkpoint_wires_independent_mwm_d():
    """TEST-16: V0.2 CL/MS configs reuse Partial O for dynamics-only training."""
    for path in (
        "configs/v02/cl-01-weight-0.1.json",
        "configs/v02/cl-04-weight-1.0.json",
        "configs/v02/ms-02-horizon-3.json",
        "configs/v02/ms-03-horizon-5.json",
    ):
        config = load_config(path)
        assert config.dynamics.observation_checkpoint is not None
        args = build_dynamics_args(config)
        assert str(config.dynamics.observation_checkpoint) in args
        assert "--out" in args
        out = args[args.index("--out") + 1]
        assert out.endswith("/dynamics")
        assert config.experiment.name in out
