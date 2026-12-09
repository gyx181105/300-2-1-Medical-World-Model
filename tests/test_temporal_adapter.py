import torch

from packages.world_model.temporal_adapter import (
    GatedTemporalFusion,
    TemporalFeatureAdapter,
)
from packages.world_model.observation import ObservationModel


def test_adapter_padding_zero_and_shapes():
    adapter = TemporalFeatureAdapter(feature_dim=4, projection_dim=128)
    values = torch.randn(2, 5, 4)
    valid = torch.ones(2, 5, 4)
    pad = torch.ones(2, 5, dtype=torch.bool)
    pad[:, -1] = False
    out = adapter(values, valid, pad)
    assert out.shape == (2, 5, 128)
    assert (out[:, -1] == 0).all()


def test_gate_bias_negative_init():
    fusion = GatedTemporalFusion(hidden_dim=8, gate_bias=-2.0)
    assert torch.allclose(fusion.gate.bias, torch.full((8,), -2.0))


def test_disabled_matches_baseline_architecture():
    a = ObservationModel(encoder_config={"type": "transformer", "num_heads": 4})
    b = ObservationModel(
        encoder_config={
            "type": "transformer",
            "num_heads": 4,
            "temporal_features": {"enabled": False},
        }
    )
    assert a.temporal_config["enabled"] is False
    assert b.temporal_config["enabled"] is False
    assert getattr(a.encoder, "temporal_adapter", None) is None
    assert getattr(b.encoder, "temporal_adapter", None) is None


def test_enabled_builds_adapter_params():
    model = ObservationModel(
        encoder_config={
            "type": "transformer",
            "num_heads": 4,
            "temporal_features": {
                "enabled": True,
                "groups": {
                    "elapsed_time": True,
                    "state_change": False,
                    "historical_trend": False,
                    "observation_age": False,
                    "treatment_history": False,
                },
            },
        }
    )
    assert model.encoder.temporal_adapter is not None
    assert model.temporal_config["temporal_dim"] == 1
    n = sum(p.numel() for p in model.encoder.temporal_adapter.parameters())
    assert n > 0


def test_unsupported_encoder_errors():
    try:
        ObservationModel(
            encoder_config={
                "type": "gru",
                "temporal_features": {"enabled": True},
            }
        )
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "transformer" in str(exc)
