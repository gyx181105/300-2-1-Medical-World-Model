import pytest
import torch

from packages.training.probability_baseline import (
    FixedVarianceBaseline,
    compare_probability_models,
)


def make_predictions():

    result = {}

    for horizon in range(1, 6):

        mean = torch.zeros(20, 10)

        target = torch.full(
            (20, 10),
            float(horizon),
        )

        result[horizon] = {
            "mean": mean,
            "target": target,
            "observed": torch.ones_like(
                mean,
                dtype=torch.bool,
            ),
            "variance": torch.ones_like(mean),
        }

    return result


def test_global_variance():

    baseline = FixedVarianceBaseline("global")
    baseline.fit(make_predictions())

    # (1² + 2² + 3² + 4² + 5²) / 5 = 11
    for variance in baseline.variances.values():
        assert torch.allclose(
            variance,
            torch.full(
                (10,),
                11.0,
                dtype=torch.float64,
            ),
        )


def test_horizon_variance():

    baseline = FixedVarianceBaseline()
    baseline.fit(make_predictions())

    for horizon in range(1, 6):

        assert torch.allclose(
            baseline.variances[horizon],
            torch.full(
                (10,),
                float(horizon ** 2),
                dtype=torch.float64,
            ),
        )


def test_feature_variance():

    data = make_predictions()
    data[1]["target"][:, 0] = 3.0

    baseline = FixedVarianceBaseline()
    baseline.fit(data)

    assert baseline.variances[1][0].item() == 9.0
    assert baseline.variances[1][1].item() == 1.0


def test_missing_values_ignored():

    data = make_predictions()

    data[1]["target"][0, 0] = float("nan")
    data[1]["observed"][0, 0] = False

    baseline = FixedVarianceBaseline()
    baseline.fit(data)

    assert baseline.variances[1][0].item() == 1.0
    assert baseline.counts[1][0].item() == 19


def test_minimum_variance():

    data = make_predictions()
    data[1]["target"].zero_()

    baseline = FixedVarianceBaseline()
    baseline.fit(data)

    assert torch.all(
        baseline.variances[1] >= 1e-5
    )


def test_point_prediction_unchanged():

    data = make_predictions()

    baseline = FixedVarianceBaseline()
    baseline.fit(data)

    result = baseline.predict(data)

    for horizon in data:

        assert torch.equal(
            result[horizon]["mean"],
            data[horizon]["mean"],
        )

        assert torch.equal(
            result[horizon]["target"],
            data[horizon]["target"],
        )

        assert torch.equal(
            result[horizon]["observed"],
            data[horizon]["observed"],
        )


def test_unfitted_model_rejected():

    baseline = FixedVarianceBaseline()

    with pytest.raises(RuntimeError):
        baseline.predict(make_predictions())


def test_refit_rejected():

    baseline = FixedVarianceBaseline()
    baseline.fit(make_predictions())

    with pytest.raises(RuntimeError):
        baseline.fit(make_predictions())


def test_empty_feature_rejected():

    data = make_predictions()
    data[1]["observed"][:, 0] = False

    with pytest.raises(ValueError):
        FixedVarianceBaseline().fit(data)


def test_invalid_target_rejected():

    data = make_predictions()
    data[1]["target"][0, 0] = float("inf")

    with pytest.raises(ValueError):
        FixedVarianceBaseline().fit(data)


def test_comparison():

    fit_data = make_predictions()
    test_data = make_predictions()

    report = compare_probability_models(
        fit_data,
        test_data,
    )

    assert report["point_prediction_unchanged"]

    assert len(report["models"]) == 3

    for model in report["models"].values():

        assert len(model["rollout"]) == 5

        assert "nll" in model["overall"]
        assert "crps" in model["overall"]


def test_serialization():

    import json

    baseline = FixedVarianceBaseline()
    baseline.fit(make_predictions())

    json.dumps(
        baseline.to_dict(),
        allow_nan=False,
    )