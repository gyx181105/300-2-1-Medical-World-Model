
import pytest
import torch

from packages.training.calibration import (
    conformal_quantile,
    patient_max_scores,
    PatientConformalCalibrator,
    FEATURE_DIM,
)


def make_batch(n=100, windows=3):

    mean = torch.zeros(
        n, windows, FEATURE_DIM
    )

    std = torch.ones_like(mean)

    target = torch.linspace(
        0.1, 3.0, n
    ).reshape(n, 1, 1)

    target = target.expand_as(mean).clone()

    observed = torch.ones_like(
        mean,
        dtype=torch.bool,
    )

    ids = [
        f"SYNCAL-{i:04d}"
        for i in range(n)
    ]

    return {
        "patient_ids": ids,
        "mean": mean,
        "std": std,
        "target": target,
        "observed": observed,
    }


def make_calibrator():

    calibrator = PatientConformalCalibrator(
        min_patients=30
    )

    for h in range(1, 6):

        batch = make_batch()

        batch["target"] *= h

        calibrator.update(
            horizon=h,
            **batch,
        )

    calibrator.fit()

    return calibrator


def test_finite_sample_quantile():

    scores = torch.arange(
        1, 101,
        dtype=torch.float64,
    )

    # ceil(101 * 0.9) = 91
    assert conformal_quantile(
        scores, 0.9
    ) == 91


def test_insufficient_sample_rejected():

    with pytest.raises(ValueError):

        conformal_quantile(
            torch.arange(1, 11).float(),
            0.95,
        )


def test_invalid_scores_rejected():

    with pytest.raises(ValueError):

        conformal_quantile(
            torch.tensor([1.0, float("nan")]),
            0.9,
        )


def test_patient_max_aggregation():

    mean = torch.zeros(1, 3, 1)
    std = torch.ones_like(mean)

    target = torch.tensor(
        [[[1.0], [3.0], [2.0]]]
    )

    observed = torch.ones_like(
        mean,
        dtype=torch.bool,
    )

    scores = patient_max_scores(
        mean, std, target, observed
    )

    assert scores.shape == (1, 1)
    assert scores.item() == 3.0


def test_standardized_residual():

    mean = torch.zeros(1, 2, 1)
    std = torch.full_like(mean, 2.0)
    target = torch.full_like(mean, 6.0)

    observed = torch.ones_like(
        mean,
        dtype=torch.bool,
    )

    scores = patient_max_scores(
        mean, std, target, observed
    )

    assert scores.item() == 3.0


def test_missing_values_ignored():

    mean = torch.zeros(1, 3, 1)
    std = torch.ones_like(mean)

    target = torch.tensor(
        [[[1.0], [2.0], [float("nan")]]]
    )

    observed = torch.tensor(
        [[[True], [True], [False]]]
    )

    scores = patient_max_scores(
        mean, std, target, observed
    )

    assert scores.item() == 2.0


def test_all_missing_patient():

    mean = torch.zeros(1, 3, 1)

    scores = patient_max_scores(
        mean=mean,
        std=torch.ones_like(mean),
        target=mean,
        observed=torch.zeros_like(
            mean,
            dtype=torch.bool,
        ),
    )

    assert torch.isnan(scores).all()


def test_invalid_std_rejected():

    mean = torch.zeros(1, 3, 1)

    with pytest.raises(ValueError):

        patient_max_scores(
            mean=mean,
            std=torch.zeros_like(mean),
            target=mean,
            observed=torch.ones_like(
                mean,
                dtype=torch.bool,
            ),
        )


def test_duplicate_patients_not_counted_twice():

    calibrator = PatientConformalCalibrator(
        max_horizon=1,
        min_patients=30,
    )

    batch = make_batch()

    calibrator.update(1, **batch)

    # 同一批患者再次进入，
    # 最大残差增大，但患者数量不增加。
    batch["target"] *= 2

    calibrator.update(1, **batch)

    result = calibrator.fit()

    assert all(
        n == 100
        for n in result[
            "patient_counts"
        ]["1"].values()
    )

    expected = conformal_quantile(
        batch["target"][:, 0, 0],
        0.9,
    )

    assert calibrator.get_coefficients(
        1, 90
    )[0].item() == pytest.approx(expected)


def test_coefficient_count():

    calibrator = make_calibrator()

    result = calibrator.to_dict()

    count = sum(
        len(features)
        for horizons in result[
            "coefficients"
        ].values()
        for features in horizons.values()
    )

    assert count == 150


def test_nested_intervals():

    calibrator = make_calibrator()

    q80 = calibrator.get_coefficients(1, 80)
    q90 = calibrator.get_coefficients(1, 90)
    q95 = calibrator.get_coefficients(1, 95)

    assert (q80 <= q90).all()
    assert (q90 <= q95).all()


def test_point_prediction_unchanged():

    calibrator = make_calibrator()

    mean = torch.randn(4, FEATURE_DIM)
    original = mean.clone()

    std = torch.ones_like(mean)

    result = calibrator.interval(
        mean, std, horizon=1
    )

    assert torch.equal(mean, original)

    assert torch.equal(
        result["mean"],
        original,
    )

    assert (
        result["lower"] <= mean
    ).all()

    assert (
        result["upper"] >= mean
    ).all()


def test_forecast_shape():

    calibrator = make_calibrator()

    mean = torch.randn(
        4, 5, FEATURE_DIM
    )

    std = torch.ones_like(mean)

    result = calibrator.forecast_intervals(
        mean, std, level=90
    )

    assert result["lower"].shape == mean.shape
    assert result["upper"].shape == mean.shape

    assert torch.equal(
        result["mean"],
        mean,
    )


def test_unfitted_calibrator_rejected():

    calibrator = PatientConformalCalibrator()

    with pytest.raises(RuntimeError):

        calibrator.get_coefficients(1, 90)


def test_update_after_fit_rejected():

    calibrator = make_calibrator()

    with pytest.raises(RuntimeError):

        calibrator.update(
            1,
            **make_batch(),
        )
