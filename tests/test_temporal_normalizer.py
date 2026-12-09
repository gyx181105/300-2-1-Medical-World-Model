import torch

from packages.data.temporal_normalizer import TemporalFeatureNormalizer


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
    # 人为制造零方差列：全部有效值相同。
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


def test_log1p_for_nonnegative_identity_for_delta():
    names = ["elapsed_days", "delta:afp"]
    norm = TemporalFeatureNormalizer(names)
    assert norm.transforms == ["log1p", "identity"]
