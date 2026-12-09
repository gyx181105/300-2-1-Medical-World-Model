import torch

from packages.data.temporal_features import (
    build_temporal_features,
    enabled_temporal_dim,
    select_temporal_columns,
)
from packages.data.schemas import CLINICAL_FEATURE_KEYS


def _batch(B=2, T=5, F=None):
    F = F or len(CLINICAL_FEATURE_KEYS)
    features = torch.randn(B, T, F)
    missing = torch.zeros(B, T, F, dtype=torch.bool)
    missing[:, :, 0] = True
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[0, -1] = False
    features = features.masked_fill(missing | ~pad.unsqueeze(-1), 0)
    treatment = torch.zeros(B, T, 10)
    treatment[:, 2, 1] = 1.0
    treatment[:, 2, -1] = 0.5
    # previous_visit 对齐：首行全零。
    treatment = torch.cat([torch.zeros_like(treatment[:, :1]), treatment[:, :-1]], 1)
    return {
        "features": features,
        "missing": missing | ~pad.unsqueeze(-1),
        "delta_t": torch.full((B, T), 30.0),
        "treatment": treatment,
        "pad_mask": pad,
    }


def test_enabled_dim_dynamic_not_hardcoded_53():
    n = len(CLINICAL_FEATURE_KEYS)
    assert enabled_temporal_dim(n) == 1 + 5 * n + 2
    assert enabled_temporal_dim(n) == 53  # 当前 10 特征时恰为 53，但实现不得写死
    assert enabled_temporal_dim(3) == 1 + 5 * 3 + 2


def test_group_selection_changes_dim():
    out = build_temporal_features(
        _batch(),
        groups={
            "elapsed_time": True,
            "state_change": False,
            "historical_trend": False,
            "observation_age": False,
            "treatment_history": True,
        },
    )
    assert out["values"].shape[-1] == 3
    assert out["valid"].shape == out["values"].shape
    assert "groups" in out and "names" in out


def test_future_edit_does_not_change_past_features():
    batch = _batch()
    before = build_temporal_features(batch)
    changed = {**batch, "features": batch["features"].clone()}
    # 患者 1 全有效；只改最后一次访视。
    changed["features"][1, -1] += 10
    after = build_temporal_features(changed)
    torch.testing.assert_close(
        before["values"][1, :-1],
        after["values"][1, :-1],
    )


def test_zero_gap_no_inf():
    batch = _batch()
    batch["delta_t"][:, 2] = 0
    out = build_temporal_features(batch)
    assert torch.isfinite(out["values"]).all()


def test_padding_cleared():
    batch = _batch()
    out = build_temporal_features(batch)
    assert (out["values"][0, -1] == 0).all()
    assert (out["valid"][0, -1] == False).all()


def test_select_columns_roundtrip():
    full = build_temporal_features(_batch())
    idx, selected, groups = select_temporal_columns(full["names"], None)
    assert selected == full["names"]
    assert sum(len(v) for v in groups.values()) == len(selected)


def test_rolling_std_zero_variance_finite_grad():
    """零方差 rolling_std 输出为 0，且对输入梯度有限。"""
    batch = _batch(B=1, T=3)
    # 三次访视同一观测值 → 窗口方差为 0。
    batch["features"] = torch.ones_like(batch["features"])
    batch["missing"] = torch.zeros_like(batch["missing"], dtype=torch.bool)
    batch["pad_mask"] = torch.ones(1, 3, dtype=torch.bool)
    batch["features"] = batch["features"].detach().requires_grad_(True)
    out = build_temporal_features(
        batch,
        window=3,
        groups={
            "elapsed_time": False,
            "state_change": False,
            "historical_trend": True,
            "observation_age": False,
            "treatment_history": False,
        },
    )
    # rolling_std 列在 rolling_mean 之后。
    n = len(CLINICAL_FEATURE_KEYS)
    std_cols = out["values"][..., n : 2 * n]
    assert torch.allclose(std_cols, torch.zeros_like(std_cols))
    loss = out["values"].square().sum()
    grad = torch.autograd.grad(loss, batch["features"])[0]
    assert torch.isfinite(grad).all()
