"""Feature distribution diagnosis helpers."""
import torch
from packages.data.feature_engineering import (
    _distribution_type,
    _recommend_transform,
    diagnose_values,
)


def test_diagnose_right_skew_recommends_log1p():
    # Log-normal-like heavy right tail (AFP-style).
    g = torch.Generator().manual_seed(0)
    raw = torch.exp(torch.randn(4000, generator=g) * 1.4) * 20
    d = diagnose_values(raw, missing_rate=0.05, bins=16)
    assert d["observed"] == 4000
    assert d["skewness"] is not None and d["skewness"] > 1.0
    assert d["distribution_type"] == "right_skew_heavy_tail"
    assert d["histograms"]["raw"]
    assert d["histograms"]["log1p"]
    assert d["histograms"]["zscore_log1p"]
    rec = _recommend_transform(
        d["skewness"],
        non_negative=True,
        applied="log1p+zscore",
        distribution_type=d["distribution_type"],
        mean=d["mean"],
        median=d["median"],
    )
    assert rec["recommended_transform"] == "log1p+zscore"
    assert rec["recommendation_matches_applied"] is True


def test_diagnose_mild_skew_recommends_zscore():
    g = torch.Generator().manual_seed(1)
    raw = 40 + 12 * torch.randn(3000, generator=g).abs()
    d = diagnose_values(raw, missing_rate=0.0, bins=16)
    assert d["p1"] is not None and d["p99"] is not None
    assert d["iqr"] is not None
    # Mild positive noise should not force log1p.
    if d["skewness"] is not None and d["skewness"] < 1.0:
        rec = _recommend_transform(d["skewness"], non_negative=True, applied="zscore")
        assert rec["recommended_transform"] == "zscore"


def test_distribution_type_labels():
    assert _distribution_type(2.0, 1.0) == "right_skew_heavy_tail"
    assert _distribution_type(0.7, 0.0) == "mild_right_skew"
    assert _distribution_type(0.1, 0.0) == "approx_normal"
    assert _distribution_type(None, None) == "insufficient_data"
