import copy
import tempfile
from pathlib import Path

import torch

from packages.data.temporal_features import build_temporal_features
from packages.data.temporal_normalizer import TemporalFeatureNormalizer
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.training.config import load_config, build_observation_args
from packages.world_model.dynamics_model import DynamicsModel
from packages.world_model.observation import ObservationModel


def _batch(B=4, T=5):
    F = len(CLINICAL_FEATURE_KEYS)
    g = torch.Generator().manual_seed(7)
    features = torch.randn(B, T, F, generator=g)
    missing = torch.zeros(B, T, F, dtype=torch.bool)
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[0, -1] = False
    treatment = torch.zeros(B, T, 10)
    treatment[:, 2, 1] = 1
    return {
        "features": features.masked_fill(~pad.unsqueeze(-1), 0),
        "missing": missing | ~pad.unsqueeze(-1),
        "delta_t": torch.full((B, T), 20.0),
        "treatment": treatment,
        "pad_mask": pad,
    }


TEMPORAL_CFG = {
    "enabled": True,
    "groups": {
        "elapsed_time": True,
        "state_change": True,
        "historical_trend": False,
        "observation_age": True,
        "treatment_history": True,
    },
    "rolling_window": 3,
    "projection_dim": 128,
    "fusion": "gated",
    "normalization": "train_zscore",
    "use_validity_mask": True,
}


def _model():
    model = ObservationModel(
        dropout=0.0,
        encoder_config={
            "type": "transformer",
            "num_heads": 4,
            "num_layers": 1,
            "ffn_dim": 128,
            "temporal_features": TEMPORAL_CFG,
        },
    )
    batch = DynamicsModel.align_history(_batch())
    payload = build_temporal_features(
        {
            **batch,
            "features": batch["features"].masked_fill(batch["missing"], 0),
        },
        window=3,
        groups=TEMPORAL_CFG["groups"],
    )
    model.set_temporal_normalizer(
        TemporalFeatureNormalizer(payload["names"]).fit(
            payload["values"], payload["valid"]
        )
    )
    return model


def test_adapter_receives_gradients():
    model = _model().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = DynamicsModel.align_history(_batch())
    out = model(batch, mask_ratio=0.3)
    out["loss"].backward()
    adapter = model.encoder.temporal_adapter
    grads = [p.grad for p in adapter.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    opt.step()


def test_disabled_behaves_like_plain_transformer():
    plain = ObservationModel(
        dropout=0.0,
        encoder_config={"type": "transformer", "num_heads": 4, "num_layers": 1, "ffn_dim": 128},
    )
    assert plain.encoder.temporal_adapter is None
    batch = DynamicsModel.align_history(_batch())
    z = plain.encode(batch)
    assert z.shape[-1] == 128
    assert torch.isfinite(z).all()


def test_dynamics_freezes_temporal_adapter():
    observation = _model()
    before = {
        k: v.detach().clone()
        for k, v in observation.encoder.temporal_adapter.state_dict().items()
    }
    dynamics = DynamicsModel(observation, rollout_steps=2)
    for p in dynamics.observation.parameters():
        assert not p.requires_grad
    batch = _batch()
    # 触发一次 encode（无梯度）。
    _ = dynamics.encode_states(batch)
    after = dynamics.observation.encoder.temporal_adapter.state_dict()
    for key in before:
        torch.testing.assert_close(before[key], after[key])


def test_checkpoint_roundtrip_prediction_stable(tmp_path):
    model = _model().eval()
    batch = DynamicsModel.align_history(_batch())
    with torch.no_grad():
        z0 = model.encode(batch)
    path = tmp_path / "best.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "hidden_dim": 128,
                "latent_dim": 128,
                "encoder_config": model.encoder_config,
                "decoder_config": model.decoder_config,
            },
            "temporal_normalizer_state": model.temporal_normalizer.state_dict(),
        },
        path,
    )
    loaded = DynamicsModel.from_checkpoint(path, rollout_steps=2)
    with torch.no_grad():
        z1 = loaded.observation.encode(batch)
    torch.testing.assert_close(z0, z1)


def test_mwm_o_best_restores_temporal_normalizer(tmp_path):
    from packages.world_model.checkpoint_io import load_mwm_o_best

    model = _model().eval()
    batch = DynamicsModel.align_history(_batch())
    with torch.no_grad():
        out0 = model(batch, mask_ratio=0.2, generator=torch.Generator().manual_seed(0))

    path = tmp_path / "obs_best.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "normalizer": {
                "mean": torch.zeros(len(CLINICAL_FEATURE_KEYS)),
                "std": torch.ones(len(CLINICAL_FEATURE_KEYS)),
                "log_afp": True,
            },
            "config": {
                "model": "MWM-O",
                "hidden_dim": 128,
                "latent_dim": 128,
                "encoder_config": model.encoder_config,
                "decoder_config": model.decoder_config,
            },
            "temporal_normalizer_state": model.temporal_normalizer.state_dict(),
            "epoch": 1,
            "val_loss": 0.1,
        },
        path,
    )

    restored, _ = load_mwm_o_best(path)
    assert restored.temporal_normalizer is not None
    assert restored.temporal_normalizer.fitted
    with torch.no_grad():
        out1 = restored(batch, mask_ratio=0.2, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(out0["loss"], out1["loss"])
    torch.testing.assert_close(out0["reconstructed"], out1["reconstructed"])


def test_mwm_d_best_persists_temporal_normalizer(tmp_path):
    from packages.world_model.checkpoint_io import (
        load_mwm_d_best,
        mwm_d_dynamics_only_payload,
        mwm_d_payload,
    )

    observation = _model().eval()
    dynamics = DynamicsModel(observation, rollout_steps=2, dynamics_config={"type": "mlp"})
    batch = _batch()
    with torch.no_grad():
        z0 = dynamics.encode_states(batch)
        step0 = dynamics.predict_step(
            z0[:, 0], batch["treatment"][:, 0], batch["delta_t"][:, 1]
        )

    config = {
        "model": "MWM-D",
        "hidden_dim": 128,
        "latent_dim": 128,
        "rollout_steps": 2,
        "observation_hidden_dim": 128,
        "encoder_config": observation.encoder_config,
        "decoder_config": observation.decoder_config,
        "algorithm": {"type": "mlp"},
        "feature_keys": list(CLINICAL_FEATURE_KEYS),
    }
    normalizer = {
        "mean": torch.zeros(len(CLINICAL_FEATURE_KEYS)),
        "std": torch.ones(len(CLINICAL_FEATURE_KEYS)),
        "log_afp": True,
    }
    best_path = tmp_path / "best.pt"
    dyn_path = tmp_path / "dynamics.pt"
    torch.save(
        mwm_d_payload(dynamics, config=config, normalizer_state=normalizer, epoch=1, val_loss=0.1),
        best_path,
    )
    torch.save(
        mwm_d_dynamics_only_payload(dynamics, config=config, normalizer_state=normalizer),
        dyn_path,
    )

    best_ck = torch.load(best_path, map_location="cpu", weights_only=True)
    dyn_ck = torch.load(dyn_path, map_location="cpu", weights_only=True)
    assert "temporal_normalizer_state" in best_ck
    assert "temporal_normalizer_state" in dyn_ck
    assert "model_state" in best_ck and "dynamics_state" in dyn_ck
    assert "model_state" not in dyn_ck

    restored, _ = load_mwm_d_best(best_path)
    with torch.no_grad():
        z1 = restored.encode_states(batch)
        step1 = restored.predict_step(
            z1[:, 0], batch["treatment"][:, 0], batch["delta_t"][:, 1]
        )
    torch.testing.assert_close(z0, z1)
    torch.testing.assert_close(step0, step1)

    try:
        load_mwm_d_best(dyn_path)
        assert False, "dynamics.pt must not load as full model"
    except ValueError as exc:
        assert "dynamics.pt" in str(exc) or "model_state" in str(exc)


def test_old_checkpoint_loads_without_temporal(tmp_path):
    model = ObservationModel(
        dropout=0.0,
        encoder_config={"type": "transformer", "num_heads": 4, "num_layers": 1, "ffn_dim": 128},
    )
    path = tmp_path / "old.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "hidden_dim": 128,
                "latent_dim": 128,
                "encoder_config": {"type": "transformer", "num_heads": 4, "num_layers": 1, "ffn_dim": 128},
                "decoder_config": {"type": "mlp"},
            },
        },
        path,
    )
    loaded = DynamicsModel.from_checkpoint(path, rollout_steps=2)
    assert not loaded.observation.temporal_config["enabled"]


def test_config_files_parse_and_emit_cli():
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in (
        "mwm-temporal-smoke.json",
        "mwm-temporal-baseline.json",
        "mwm-temporal-partial.json",
        "mwm-temporal-full.json",
    ):
        cfg = load_config(root / name)
        args = build_observation_args(cfg)
        enabled = cfg.model.encoder.temporal_features.enabled
        assert (("--temporal-features" in args) is enabled)


def test_cpu_forward_backward_optimizer_step():
    model = _model().train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = DynamicsModel.align_history(_batch(B=2, T=4))
    loss0 = model(batch, mask_ratio=0.25)["loss"]
    loss0.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss1 = model(batch, mask_ratio=0.25)["loss"]
    assert torch.isfinite(loss0) and torch.isfinite(loss1)
