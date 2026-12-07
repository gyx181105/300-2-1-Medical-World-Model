import pytest
from pydantic import ValidationError
from apps.back.routes.algorithm_jobs import JobConfig
from apps.back.routes.training_runs import experiment_fingerprints


def test_weight_validation():
    assert JobConfig().time_weight == 0
    assert JobConfig(time_weight=.1).model_dump()["time_weight"] == .1
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            JobConfig(time_weight=value)


def test_weight_controls():
    algorithm = {"type": "time_gated_residual"}
    old = experiment_fingerprints({}, {}, algorithm)
    zero = experiment_fingerprints({"time_weight": 0.0}, {}, algorithm)
    active = experiment_fingerprints({"time_weight": .1}, {}, algorithm)
    assert old["protocol_id"] == zero["protocol_id"] == active["protocol_id"]
    assert old["control_id"] == zero["control_id"]
    assert active["control_id"] != zero["control_id"]
    assert active["config_id"] != zero["config_id"]
