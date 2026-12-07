
import pytest
import torch

from packages.training.independent_benchmark import (
    verify_shared_normalizer,
    verify_comparable_reports,
    summarize_point_report,
)


class MockNormalizer:

    def __init__(self, mean=0.0):

        self.mean = torch.full(
            (10,),
            mean,
        )

    def state_dict(self):

        return {
            "mean": self.mean,
            "std": torch.ones(10),
            "log_afp": True,
        }


def make_report():

    return {
        "metric_space": "clinical_normalized",
        "baseline_type": "last_observed",
        "rollout": [
            {
                "horizon": 1,
                "count": 100,
                "mse": 0.1,
                "baseline_mse": 0.2,
            },
            {
                "horizon": 2,
                "count": 50,
                "mse": 0.4,
                "baseline_mse": 0.8,
            },
        ],
    }


def test_shared_normalizer():

    verify_shared_normalizer(
        MockNormalizer(),
        MockNormalizer(),
    )


def test_different_normalizer():

    with pytest.raises(ValueError):

        verify_shared_normalizer(
            MockNormalizer(),
            MockNormalizer(mean=1.0),
        )


def test_comparable_reports():

    verify_comparable_reports(
        make_report(),
        make_report(),
    )


def test_different_target_count():

    a = make_report()
    b = make_report()

    b["rollout"][0]["count"] = 99

    with pytest.raises(ValueError):

        verify_comparable_reports(a, b)


def test_different_baseline():

    a = make_report()
    b = make_report()

    b["rollout"][0]["baseline_mse"] = 0.3

    with pytest.raises(ValueError):

        verify_comparable_reports(a, b)


def test_different_horizon():

    a = make_report()
    b = make_report()

    b["rollout"].pop()

    with pytest.raises(ValueError):

        verify_comparable_reports(a, b)


def test_different_metric_space():

    a = make_report()
    b = make_report()

    b["metric_space"] = "latent"

    with pytest.raises(ValueError):

        verify_comparable_reports(a, b)


def test_weighted_mse():

    result = summarize_point_report(
        make_report()
    )

    assert result["count"] == 150

    assert result["mse"] == pytest.approx(
        0.2
    )

    assert result["baseline_mse"] == (
        pytest.approx(0.4)
    )

    assert result["improvement"] == (
        pytest.approx(0.5)
    )


def test_empty_report():

    with pytest.raises(ValueError):

        summarize_point_report(
            {"rollout": []}
        )


def test_nonfinite_metric():

    report = make_report()

    report["rollout"][0]["mse"] = float("nan")

    with pytest.raises(ValueError):

        summarize_point_report(report)


def test_zero_baseline():

    report = make_report()

    for row in report["rollout"]:

        row["baseline_mse"] = 0.0

    result = summarize_point_report(report)

    assert result["improvement"] is None
