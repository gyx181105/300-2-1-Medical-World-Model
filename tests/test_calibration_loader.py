
"""
MWM-C-06
Calibration Loader Tests
"""

import json
from copy import deepcopy

import pytest
import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.world_model.calibration_loader import (
    restore_calibrator,
    load_calibration,
    sha256_file,
    COVERAGE_SCOPE,
)


FEATURE_DIM = len(CLINICAL_FEATURE_KEYS)


@pytest.fixture
def payload():

    levels = (80, 90, 95)

    coefficients = {
        str(level): {
            str(h): {
                feature: level / 50 + h * 0.1
                for feature in CLINICAL_FEATURE_KEYS
            }
            for h in range(1, 6)
        }
        for level in levels
    }

    return {
        "model": "MWM-C",
        "version": "0.1.0",
        "method": "patient_max_split_conformal",
        "coverage_scope": COVERAGE_SCOPE,
        "metric_space": "clinical_normalized",
        "research_only": True,
        "max_horizon": 5,
        "levels": list(levels),
        "feature_keys": list(CLINICAL_FEATURE_KEYS),
        "min_patients": 30,
        "coefficient_count": 150,
        "coefficients": coefficients,
        "patient_counts": {
            str(h): {
                feature: 500
                for feature in CLINICAL_FEATURE_KEYS
            }
            for h in range(1, 6)
        },
    }


@pytest.fixture
def artifacts(tmp_path, payload):

    checkpoint = tmp_path / "best.pt"

    checkpoint.write_bytes(
        b"MWM-U test checkpoint"
    )

    payload["source_model"] = "MWM-U"

    payload["source_epoch"] = 98

    payload["source_checkpoint_sha256"] = (
        sha256_file(checkpoint)
    )

    calibration = tmp_path / "calibration.json"

    calibration.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    return calibration, checkpoint


# ==========================================
# 1. 正常加载
# ==========================================

def test_restore_calibrator(payload):

    calibrator = restore_calibrator(payload)

    assert calibrator.fitted is True

    assert calibrator.max_horizon == 5

    assert calibrator.levels == (80, 90, 95)

    assert (
        calibrator.coefficients
        == payload["coefficients"]
    )


def test_load_bound_checkpoint(artifacts):

    calibration, checkpoint = artifacts

    calibrator = load_calibration(
        calibration,
        checkpoint,
        expected_epoch=98,
    )

    assert calibrator.fitted


def test_restored_interval_formula(payload):

    calibrator = restore_calibrator(payload)

    mean = torch.zeros(
        2, 5, FEATURE_DIM
    )

    std = torch.ones_like(mean) * 0.5

    result = calibrator.forecast_intervals(
        mean,
        std,
        level=90,
    )

    for h in range(1, 6):

        q = calibrator.get_coefficients(
            horizon=h,
            level=90,
        )

        expected = q * 0.5

        torch.testing.assert_close(
            result["upper"][:, h - 1],
            expected.expand(2, -1),
        )

        torch.testing.assert_close(
            result["lower"][:, h - 1],
            -expected.expand(2, -1),
        )

    assert torch.equal(
        result["mean"], mean
    )


def test_payload_mutation_isolated(payload):

    calibrator = restore_calibrator(payload)

    original = deepcopy(
        calibrator.coefficients
    )

    payload["coefficients"]["90"]["1"]["afp"] = 999

    assert (
        calibrator.coefficients
        == original
    )


# ==========================================
# 2. 模型绑定验证
# ==========================================

def test_checkpoint_mismatch_rejected(artifacts):

    calibration, checkpoint = artifacts

    checkpoint.write_bytes(
        b"different checkpoint"
    )

    with pytest.raises(
        ValueError,
        match="指纹",
    ):

        load_calibration(
            calibration,
            checkpoint,
        )


def test_epoch_mismatch_rejected(artifacts):

    calibration, checkpoint = artifacts

    with pytest.raises(
        ValueError,
        match="轮次",
    ):

        load_calibration(
            calibration,
            checkpoint,
            expected_epoch=99,
        )


# ==========================================
# 3. 元数据验证
# ==========================================

def test_version_mismatch_rejected(payload):

    payload["version"] = "9.0.0"

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_feature_order_mismatch(payload):

    payload["feature_keys"].reverse()

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_horizon_mismatch(payload):

    with pytest.raises(ValueError):

        restore_calibrator(
            payload,
            expected_horizon=3,
        )


# ==========================================
# 4. 参数完整性验证
# ==========================================

def test_missing_coefficient_rejected(payload):

    del payload["coefficients"]["90"]["1"]["afp"]

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_negative_coefficient_rejected(payload):

    payload["coefficients"]["80"]["1"]["afp"] = -1

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_nonfinite_coefficient_rejected(payload):

    payload["coefficients"]["90"]["1"]["afp"] = (
        float("nan")
    )

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_non_nested_interval_rejected(payload):

    payload["coefficients"]["80"]["1"]["afp"] = 100

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_insufficient_patients_rejected(payload):

    payload["patient_counts"]["1"]["afp"] = 10

    with pytest.raises(ValueError):

        restore_calibrator(payload)


def test_coefficient_count_mismatch(payload):

    payload["coefficient_count"] = 149

    with pytest.raises(ValueError):

        restore_calibrator(payload)
