
import json

import pytest
import torch

from packages.training.calibration import (
    PatientConformalCalibrator,
    FEATURE_DIM,
)

from packages.training.calibration_metrics import (
    interval_score,
    IntervalAccumulator,
    CalibrationEvaluator,
    aggregate_groups,
    metric_delta,
)


def make_calibrator():

    calibrator = PatientConformalCalibrator(
        max_horizon=1,
        min_patients=30,
    )

    mean = torch.zeros(
        100, 3, FEATURE_DIM
    )

    std = torch.ones_like(mean)

    target = torch.full_like(mean, 2.0)

    observed = torch.ones_like(
        mean,
        dtype=torch.bool,
    )

    calibrator.update(
        horizon=1,

        patient_ids=[
            f"CAL-{i}" for i in range(100)
        ],

        mean=mean,
        std=std,
        target=target,
        observed=observed,
    )

    calibrator.fit()

    return calibrator


def make_output():

    mean = torch.zeros(
        5, 3, FEATURE_DIM
    )

    std = torch.ones_like(mean)

    target = torch.full_like(
        mean, 1.8
    )

    observed = torch.ones_like(
        mean,
        dtype=torch.bool,
    )

    return {
        "mean": mean,
        "std": std,
        "target": target,
        "observed": observed,
    }


def test_interval_score_inside():

    result = interval_score(
        lower=torch.tensor([0.0]),
        upper=torch.tensor([2.0]),
        target=torch.tensor([1.0]),
        level=90,
    )

    assert result.item() == 2.0


def test_interval_score_outside():

    result = interval_score(
        lower=torch.tensor([0.0]),
        upper=torch.tensor([2.0]),
        target=torch.tensor([3.0]),
        level=90,
    )

    assert result.item() == pytest.approx(22.0)


def test_invalid_bounds():

    with pytest.raises(ValueError):

        interval_score(
            torch.tensor([2.0]),
            torch.tensor([0.0]),
            torch.tensor([1.0]),
            90,
        )


def test_window_and_patient_coverage():

    accumulator = IntervalAccumulator(90)

    target = torch.tensor([
        [1.0, 1.0, 1.0],
        [1.0, 3.0, 1.0],
    ])

    accumulator.update(
        patient_ids=["A", "B"],
        lower=torch.zeros_like(target),
        upper=torch.full_like(target, 2.0),
        target=target,

        observed=torch.ones_like(
            target,
            dtype=torch.bool,
        ),
    )

    result = accumulator.result()

    assert result["window_picp"] == (
        pytest.approx(5 / 6)
    )

    assert result["patient_picp"] == 0.5


def test_missing_values_ignored():

    accumulator = IntervalAccumulator(90)

    target = torch.tensor([
        [1.0, float("nan")]
    ])

    accumulator.update(
        patient_ids=["A"],

        lower=torch.zeros_like(target),

        upper=torch.full_like(target, 2.0),

        target=target,

        observed=torch.tensor([
            [True, False]
        ]),
    )

    result = accumulator.result()

    assert result["window_count"] == 1
    assert result["patient_count"] == 1
    assert result["patient_picp"] == 1.0


def test_empty_group():

    accumulator = IntervalAccumulator(90)

    result = accumulator.result()

    assert result["window_count"] == 0
    assert result["window_picp"] is None
    assert result["patient_picp"] is None
    assert result["mpiw"] is None


def test_patient_merge():

    accumulator = IntervalAccumulator(90)

    for value in [1.0, 3.0]:

        accumulator.update(
            patient_ids=["A"],
            lower=torch.tensor([[0.0]]),
            upper=torch.tensor([[2.0]]),
            target=torch.tensor([[value]]),
            observed=torch.tensor([[True]]),
        )

    result = accumulator.result()

    assert result["patient_count"] == 1
    assert result["patient_picp"] == 0.0
    assert result["window_count"] == 2


def test_calibration_comparison():

    evaluator = CalibrationEvaluator(
        make_calibrator()
    )

    evaluator.update(
        horizon=1,

        patient_ids=[
            f"TEST-{i}" for i in range(5)
        ],

        output=make_output(),
    )

    result = evaluator.result()

    metrics = result["overall"]["90"]

    assert metrics["before"][
        "patient_picp"
    ] == 0.0

    assert metrics["after"][
        "patient_picp"
    ] == 1.0

    assert metrics["after"]["mpiw"] > (
        metrics["before"]["mpiw"]
    )


def test_point_prediction_unchanged():

    evaluator = CalibrationEvaluator(
        make_calibrator()
    )

    output = make_output()

    original = output["mean"].clone()

    evaluator.update(
        1,
        [f"TEST-{i}" for i in range(5)],
        output,
    )

    result = evaluator.result()

    assert torch.equal(
        original,
        output["mean"],
    )

    assert result["point_prediction_unchanged"]

    assert result["point_mse"] == (
        pytest.approx(1.8 ** 2)
    )


def test_duplicate_patient_rejected():

    evaluator = CalibrationEvaluator(
        make_calibrator()
    )

    ids = [
        f"TEST-{i}" for i in range(5)
    ]

    evaluator.update(
        1, ids, make_output()
    )

    with pytest.raises(ValueError):

        evaluator.update(
            1, ids, make_output()
        )


def test_macro_aggregation():

    groups = [
        {
            "window_count": 100,
            "window_covered": 90,
            "patient_picp": 0.8,
            "mpiw": 2.0,
            "interval_score": 3.0,
        },
        {
            "window_count": 10,
            "window_covered": 10,
            "patient_picp": 1.0,
            "mpiw": 4.0,
            "interval_score": 5.0,
        },
    ]

    result = aggregate_groups(
        groups,
        level=90,
    )

    assert result["window_picp"] == (
        pytest.approx(100 / 110)
    )

    assert result["patient_picp"] == (
        pytest.approx(0.9)
    )

    assert result["mpiw"] == (
        pytest.approx(240 / 110)
    )


def test_json_serialization():

    evaluator = CalibrationEvaluator(
        make_calibrator()
    )

    evaluator.update(
        1,
        [f"TEST-{i}" for i in range(5)],
        make_output(),
    )

    report = evaluator.result()

    # 禁止 JSON 中出现 NaN 或 Infinity。
    encoded = json.dumps(
        report,
        allow_nan=False,
    )

    assert encoded
