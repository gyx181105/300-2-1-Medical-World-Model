import torch

from packages.data.temporal_features import build_temporal_features
from packages.data.temporal_normalizer import (
    TEMPORAL_NORMALIZER_VERSION,
    TemporalFeatureNormalizer,
    _infer_transform,
)
from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.world_model.dynamics_model import DynamicsModel
from packages.world_model.observation import ObservationModel


def test_transform_mapping():
    assert _infer_transform("elapsed_days") == "log1p"
    assert _infer_transform("delta:afp") == "identity"
    assert _infer_transform("rate_per_day:afp") == "signed_log1p"
    assert _infer_transform("rolling_mean:afp") == "identity"
    assert _infer_transform("rolling_std:afp") == "log1p"
    assert _infer_transform("observation_age_days:afp") == "log1p"
    assert _infer_transform("treatment_age_days") == "log1p"
    assert _infer_transform("cumulative_dose_intensity") == "log1p"


def test_unknown_feature_type_errors():
    try:
        _infer_transform("mystery:afp")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "未知时间特征类型" in str(exc)


def test_negative_rolling_mean_not_truncated():
    names = ["rolling_mean:afp"]
    values = torch.tensor([[[-2.0], [3.0]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    assert norm.transforms == ["identity"]
    out = norm.transform(values, valid)
    # 负均值参与 Z-Score，不得被 clamp 成非负。
    assert out[0, 0, 0] < out[0, 1, 0]


def test_signed_log1p_keeps_sign():
    names = ["rate_per_day:afp"]
    values = torch.tensor([[[-10.0], [10.0]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    assert norm.transforms == ["signed_log1p"]
    out = norm.transform(values, valid)
    assert out[0, 0, 0] < 0
    assert out[0, 1, 0] > 0


def test_zero_and_extreme_values_finite():
    names = ["elapsed_days", "rate_per_day:afp", "delta:afp"]
    values = torch.tensor(
        [[[0.0, 0.0, 0.0], [1e6, -1e6, 1e6]]],
    )
    valid = torch.ones_like(values, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    out = norm.transform(values, valid)
    assert torch.isfinite(out).all()


def test_forward_backward_no_nan_inf():
    names = ["elapsed_days", "delta:afp", "rate_per_day:afp", "rolling_mean:afp"]
    values = torch.tensor(
        [[[1.0, -2.0, -0.5, -1.0], [4.0, 3.0, 0.5, 2.0]]],
        requires_grad=True,
    )
    valid = torch.ones(1, 2, 4, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values.detach(), valid)
    out = norm.transform(values, valid)
    loss = out.square().sum()
    loss.backward()
    assert torch.isfinite(out).all()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_invalid_outputs_zero():
    names = ["elapsed_days", "delta:afp"]
    values = torch.tensor([[[10.0, -2.0], [20.0, 4.0]]])
    valid = torch.tensor([[[True, False], [False, True]]])
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    out = norm.transform(values, valid)
    assert (out[~valid] == 0).all()
    assert torch.isfinite(out).all()


def test_train_stats_fit_correct():
    names = ["delta:afp"]
    values = torch.tensor([[[1.0], [3.0], [5.0]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    # identity 后 mean=3, std=sqrt(((1-3)^2+(3-3)^2+(5-3)^2)/3)=sqrt(8/3)
    assert abs(float(norm.mean[0]) - 3.0) < 1e-5
    expected_std = (8 / 3) ** 0.5
    assert abs(float(norm.std[0]) - expected_std) < 1e-5
    out = norm.transform(values, valid)
    torch.testing.assert_close(out[0, 1, 0], torch.tensor(0.0), atol=1e-5, rtol=0)


def test_checkpoint_roundtrip_consistent():
    names = ["elapsed_days", "rate_per_day:afp", "rolling_mean:afp"]
    values = torch.tensor([[[2.0, -1.0, -3.0], [8.0, 2.0, 1.0]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    assert norm.version == TEMPORAL_NORMALIZER_VERSION
    out = norm.transform(values, valid)
    restored = TemporalFeatureNormalizer.from_state_dict(norm.state_dict())
    assert restored.transforms == norm.transforms
    assert restored.version == TEMPORAL_NORMALIZER_VERSION
    torch.testing.assert_close(restored.transform(values, valid), out)


def test_legacy_checkpoint_keeps_saved_transforms():
    # 旧 checkpoint：rate_per_day 曾保存为 identity，不得被静默改成 signed_log1p。
    state = {
        "names": ["rate_per_day:afp", "rolling_mean:afp"],
        "transforms": ["identity", "log1p"],
        "mean": torch.zeros(2),
        "std": torch.ones(2),
        "count": torch.tensor([10, 10]),
        "fitted": True,
    }
    restored = TemporalFeatureNormalizer.from_state_dict(state)
    assert restored.transforms == ["identity", "log1p"]
    assert restored.version == "legacy_pre_v2"
    values = torch.tensor([[[-4.0, 2.0]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    # identity 路径允许负 rate；旧 log1p(rolling_mean) 对正值可运行。
    out = restored.transform(values, valid)
    assert torch.isfinite(out).all()
    # 确认未改成当前默认推断。
    assert _infer_transform("rate_per_day:afp") == "signed_log1p"
    assert restored.transforms[0] == "identity"


def test_nonnegative_negative_diagnosed():
    names = ["elapsed_days"]
    values = torch.tensor([[[-1.0], [2.0]]])
    valid = torch.ones_like(values, dtype=torch.bool)
    try:
        TemporalFeatureNormalizer(names).fit(values, valid)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "异常负值" in str(exc)
        assert "elapsed_days" in str(exc)


def test_artificial_mask_does_not_leak_into_normalized_features():
    F = len(CLINICAL_FEATURE_KEYS)
    B, T = 2, 5
    g = torch.Generator().manual_seed(1)
    features = torch.randn(B, T, F, generator=g)
    missing = torch.zeros(B, T, F, dtype=torch.bool)
    pad = torch.ones(B, T, dtype=torch.bool)
    treatment = torch.zeros(B, T, 10)
    treatment = torch.cat([torch.zeros_like(treatment[:, :1]), treatment[:, :-1]], 1)
    batch = {
        "features": features,
        "missing": missing,
        "delta_t": torch.full((B, T), 30.0),
        "treatment": treatment,
        "pad_mask": pad,
    }
    artificial = torch.zeros_like(missing)
    artificial[0, 2, 1] = True
    missing1 = missing | artificial
    feat1 = features.masked_fill(missing1, 0)
    before = build_temporal_features({**batch, "features": feat1, "missing": missing1})
    leaked = features.clone()
    leaked[0, 2, 1] += 50
    missing2 = missing | artificial
    feat2 = leaked.masked_fill(missing2, 0)
    after = build_temporal_features({**batch, "features": feat2, "missing": missing2})
    torch.testing.assert_close(before["values"], after["values"])
    norm = TemporalFeatureNormalizer(before["names"]).fit(before["values"], before["valid"])
    torch.testing.assert_close(
        norm.transform(before["values"], before["valid"]),
        norm.transform(after["values"], after["valid"]),
    )


def test_fit_transform_ignores_invalid_and_handles_zero_variance():
    names = ["elapsed_days", "delta:afp", "observation_age_days:afp"]
    values = torch.tensor(
        [
            [[10.0, -2.0, 5.0], [20.0, 4.0, 0.0]],
            [[30.0, 0.0, 7.0], [40.0, 1.0, 9.0]],
        ]
    )
    valid = torch.tensor(
        [
            [[True, True, True], [True, False, True]],
            [[True, True, False], [False, True, True]],
        ]
    )
    values[..., 2] = 3.0
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    out = norm.transform(values, valid)
    assert torch.isfinite(out).all()
    assert (out[~valid] == 0).all()
    restored = TemporalFeatureNormalizer.from_state_dict(norm.state_dict())
    torch.testing.assert_close(restored.transform(values, valid), out)


def test_all_missing_feature_no_nan():
    names = ["elapsed_days"]
    values = torch.zeros(2, 3, 1)
    valid = torch.zeros(2, 3, 1, dtype=torch.bool)
    norm = TemporalFeatureNormalizer(names).fit(values, valid)
    out = norm.transform(values, valid)
    assert torch.isfinite(out).all()
    assert (out == 0).all()


def test_integrated_gradients_path_finite():
    """时间增强路径上的 IG 风格反传不得出现 NaN/Inf 梯度。"""
    groups = {
        "elapsed_time": True,
        "state_change": True,
        "historical_trend": True,
        "observation_age": False,
        "treatment_history": False,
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
    )
    F = len(CLINICAL_FEATURE_KEYS)
    B, T = 2, 4
    g = torch.Generator().manual_seed(0)
    base = {
        "features": torch.randn(B, T, F, generator=g),
        "missing": torch.zeros(B, T, F, dtype=torch.bool),
        "delta_t": torch.full((B, T), 30.0),
        "treatment": torch.zeros(B, T, 10),
        "pad_mask": torch.ones(B, T, dtype=torch.bool),
    }
    aligned = DynamicsModel.align_history(base)
    payload = build_temporal_features(
        {
            **aligned,
            "features": aligned["features"].masked_fill(aligned["missing"], 0),
        },
        window=3,
        groups=groups,
    )
    model.set_temporal_normalizer(
        TemporalFeatureNormalizer(payload["names"]).fit(
            payload["values"], payload["valid"]
        )
    )
    x = aligned["features"].detach().clone().requires_grad_(True)
    batch = {**aligned, "features": x}
    # 简化 IG：对 encode 后隐状态范数求导。
    z = model.encode(batch)
    loss = z.square().mean()
    grad = torch.autograd.grad(loss, x)[0]
    assert torch.isfinite(grad).all()
    assert not torch.isnan(grad).any()
