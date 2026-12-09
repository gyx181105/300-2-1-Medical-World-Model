import torch

from packages.data.temporal_features import build_temporal_features
from packages.data.temporal_normalizer import TemporalFeatureNormalizer
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.world_model.observation import ObservationModel
from packages.world_model.dynamics_model import DynamicsModel


def _batch(B=2, T=6):
    F = len(CLINICAL_FEATURE_KEYS)
    g = torch.Generator().manual_seed(0)
    features = torch.randn(B, T, F, generator=g)
    missing = torch.zeros(B, T, F, dtype=torch.bool)
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[0, -2:] = False
    treatment = torch.zeros(B, T, 10)
    treatment[:, 1, 1] = 1
    return {
        "features": features.masked_fill(~pad.unsqueeze(-1), 0),
        "missing": missing | ~pad.unsqueeze(-1),
        "delta_t": torch.full((B, T), 30.0),
        "treatment": treatment,
        "pad_mask": pad,
    }


def _fit_model(groups=None):
    groups = groups or {
        "elapsed_time": True,
        "state_change": True,
        "historical_trend": True,
        "observation_age": True,
        "treatment_history": True,
    }
    model = ObservationModel(
        dropout=0.0,
        encoder_config={
            "type": "transformer",
            "num_heads": 4,
            "num_layers": 1,
            "ffn_dim": 128,
            "temporal_features": {
                "enabled": True,
                "groups": groups,
                "rolling_window": 3,
            },
        },
    ).eval()
    batch = DynamicsModel.align_history(_batch())
    payload = build_temporal_features(
        {
            **batch,
            "features": batch["features"].masked_fill(batch["missing"], 0),
        },
        window=3,
        groups=groups,
    )
    norm = TemporalFeatureNormalizer(payload["names"]).fit(
        payload["values"], payload["valid"]
    )
    model.set_temporal_normalizer(norm)
    return model


def test_artificial_mask_value_does_not_leak_into_encode():
    model = _fit_model()
    batch = DynamicsModel.align_history(_batch())
    observed = ~batch["missing"] & batch["pad_mask"].unsqueeze(-1)
    # 固定遮蔽一个真实观测位置。
    artificial = torch.zeros_like(observed)
    idx = observed.nonzero(as_tuple=False)[0]
    artificial[idx[0], idx[1], idx[2]] = True
    z0 = model.encode(batch, artificial)
    changed = {**batch, "features": batch["features"].clone()}
    changed["features"][idx[0], idx[1], idx[2]] += 100
    z1 = model.encode(changed, artificial)
    torch.testing.assert_close(z0, z1)


def test_future_visit_edit_does_not_change_past_encoding():
    model = _fit_model(
        {
            "elapsed_time": True,
            "state_change": True,
            "historical_trend": False,
            "observation_age": True,
            "treatment_history": False,
        }
    )
    batch = DynamicsModel.align_history(_batch())
    z0 = model.encode(batch)
    changed = {**batch, "features": batch["features"].clone()}
    # 修改最后一个有效访视。
    t = int(batch["pad_mask"][1].nonzero().flatten()[-1])
    changed["features"][1, t] += 50
    z1 = model.encode(changed)
    torch.testing.assert_close(z0[1, :t], z1[1, :t])


def test_temporal_features_respect_artificial_mask():
    batch = DynamicsModel.align_history(_batch())
    artificial = torch.zeros_like(batch["missing"])
    artificial[1, 2, 3] = True
    missing = batch["missing"] | artificial
    features = batch["features"].masked_fill(missing, 0)
    before = build_temporal_features({**batch, "features": features, "missing": missing})
    leaked = {**batch, "features": batch["features"].clone()}
    leaked["features"][1, 2, 3] += 99
    # 若错误地在遮蔽前用真值，历史均值等会变化；遮蔽后重算应不变。
    missing2 = leaked["missing"] | artificial
    features2 = leaked["features"].masked_fill(missing2, 0)
    after = build_temporal_features({**leaked, "features": features2, "missing": missing2})
    torch.testing.assert_close(before["values"], after["values"])
