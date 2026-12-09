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
