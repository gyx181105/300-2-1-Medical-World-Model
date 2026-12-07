
import math

import pytest
import torch

from packages.training.uncertainty_metrics import (
    gaussian_crps,
    probability_metrics,
    summarize_predictions,
)


def test_crps_at_mean():

    mean = torch.zeros(1)
    std = torch.ones(1)
    target = torch.zeros(1)

    result = gaussian_crps(
        mean,
        std,
        target,
    )

    expected = (
        math.sqrt(2 / math.pi)
        - 1 / math.sqrt(math.pi)
    )

    assert result.item() == pytest.approx(
        expected,
        abs=1e-6,
    )


def test_gaussian_nll():

    result = probability_metrics(
        mean=torch.zeros(10),
        variance=torch.ones(10),
        target=torch.zeros(10),
        observed=torch.ones(
            10,
            dtype=torch.bool,
        ),
    )

    assert result["nll"] == pytest.approx(
        0.5 * math.log(2 * math.pi)
    )


def test_perfect_coverage():

    result = probability_metrics(
        mean=torch.zeros(10),
        variance=torch.ones(10),
        target=torch.zeros(10),
        observed=torch.ones(
            10,
            dtype=torch.bool,
        ),
    )

    assert result["intervals"]["90"]["picp"] == 1.0


def test_zero_coverage():

    result = probability_metrics(
        mean=torch.zeros(10),
        variance=torch.ones(10),
        target=torch.full(
            (10,),
            10.0,
        ),
        observed=torch.ones(
            10,
            dtype=torch.bool,
        ),
    )

    assert result["intervals"]["90"]["picp"] == 0.0


def test_interval_width():

    result = probability_metrics(
        mean=torch.zeros(10),
        variance=torch.ones(10),
        target=torch.zeros(10),
        observed=torch.ones(
            10,
            dtype=torch.bool,
        ),
    )

    intervals = result["intervals"]

    assert (
        intervals["80"]["mpiw"]
        < intervals["90"]["mpiw"]
        < intervals["95"]["mpiw"]
    )


def test_missing_excluded():

    result = probability_metrics(
        mean=torch.tensor(
            [0.0, 0.0]
        ),
        variance=torch.ones(2),
        target=torch.tensor(
            [1.0, float("nan")]
        ),
        observed=torch.tensor(
            [True, False]
        ),
    )

    assert result["count"] == 1

    assert result["mse"] == 1.0


def test_invalid_variance():

    with pytest.raises(RuntimeError):

        probability_metrics(
            mean=torch.zeros(2),
            variance=torch.zeros(2),
            target=torch.zeros(2),
            observed=torch.ones(
                2,
                dtype=torch.bool,
            ),
        )


def test_empty_targets():

    result = probability_metrics(
        mean=torch.zeros(2),
        variance=torch.ones(2),
        target=torch.zeros(2),
        observed=torch.zeros(
            2,
            dtype=torch.bool,
        ),
    )

    assert result["count"] == 0


def test_gaussian_coverage():

    generator = torch.Generator().manual_seed(
        42
    )

    n = 20000

    result = probability_metrics(
        mean=torch.zeros(n),
        variance=torch.ones(n),
        target=torch.randn(
            n,
            generator=generator,
        ),
        observed=torch.ones(
            n,
            dtype=torch.bool,
        ),
    )

    assert abs(
        result["intervals"]["90"]["picp"]
        - 0.90
    ) < 0.015


def test_crps_increases_with_error():

    near = gaussian_crps(
        torch.zeros(1),
        torch.ones(1),
        torch.zeros(1),
    )

    far = gaussian_crps(
        torch.zeros(1),
        torch.ones(1),
        torch.full((1,), 3.0),
    )

    assert far.item() > near.item()


def test_horizon_summary():

    predictions = {}

    for horizon in (1, 2, 3):

        predictions[horizon] = {
            "mean": torch.zeros(20, 10),
            "variance": torch.ones(20, 10),
            "target": torch.zeros(20, 10),
            "observed": torch.ones(
                20, 10,
                dtype=torch.bool,
            ),
        }

    report = summarize_predictions(
        predictions
    )

    assert len(report["rollout"]) == 3

    assert report["overall"]["count"] == 600

    assert len(
        report["rollout"][0]["per_feature"]
    ) == 10
