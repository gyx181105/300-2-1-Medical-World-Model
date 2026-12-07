
"""
MWM-C-05
Calibration Integration & Regression Tests

测试目标：
1. 校准结果不受患者批次顺序影响。
2. 校准参数与预测步长正确对应。
3. 校准前后点预测保持一致。
4. 模型权重与标准化参数保持冻结。
5. 数据文件变化能够被检测。
6. 校准产物能够完整序列化。
7. 独立测试不改变已拟合的校准参数。

本文件不依赖本地正式训练权重，
不使用正式独立测试队列。
"""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
import torch
from torch import nn

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.data.dataset import (
    FeatureNormalizer,
)

from packages.training.calibration import (
    PatientConformalCalibrator,
    collect_calibration_scores,
)

from packages.training.calibration_metrics import (
    evaluate_calibration,
)

from scripts.calibrate_uncertainty import (
    snapshot_weights,
    verify_weights,
    verify_normalizer,
    sha256_file,
    cohort_fingerprint,
)


FEATURE_DIM = len(CLINICAL_FEATURE_KEYS)


# ==============================================
# 1. 构造可重复的集成测试数据
# ==============================================

def make_batch(
    n=100,
    prefix="CAL",
    seed=42,
):

    generator = torch.Generator()
    generator.manual_seed(seed)

    features = torch.randn(
        n,
        8,
        FEATURE_DIM,
        generator=generator,
    )

    return {
        "features": features,

        "patient_ids": [
            f"{prefix}-{i:05d}"
            for i in range(n)
        ],
    }


def slice_batch(batch, indices):

    return {
        "features": batch["features"][indices],

        "patient_ids": [
            batch["patient_ids"][i]
            for i in indices
        ],
    }


# ==============================================
# 2. 轻量模型测试替身
# ==============================================

class MockDynamics(nn.Module):

    def encode_states(self, batch):

        return batch["features"]


class MockWorldModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.dynamics = MockDynamics()


class MockUncertaintyModel(nn.Module):
    """
    模拟 MWM-U 的接口。

    只用于验证模块之间的连接，
    不用于评价真实神经网络预测性能。
    """

    def __init__(self):

        super().__init__()

        self.max_horizon = 5

        self.world_model = MockWorldModel()

        self.scale = nn.Parameter(
            torch.tensor(0.5),
            requires_grad=False,
        )

    def predict_windows(
        self,
        batch,
        states,
        horizon,
    ):

        mean = (
            states[:, :-horizon]
            * self.scale
        )

        target = states[:, horizon:]

        std = torch.full_like(
            mean,
            0.5 + horizon * 0.1,
        )

        observed = torch.ones_like(
            target,
            dtype=torch.bool,
        )

        return {
            "mean": mean,
            "std": std,
            "target": target,
            "observed": observed,
        }


def fit_calibrator(loader):

    model = MockUncertaintyModel()

    calibrator = PatientConformalCalibrator(
        max_horizon=5,
        min_patients=30,
    )

    collect_calibration_scores(
        model=model,
        loader=loader,
        device=torch.device("cpu"),
        calibrator=calibrator,
    )

    calibrator.fit()

    return model, calibrator


@pytest.fixture
def fitted():

    batch = make_batch()

    return fit_calibrator([batch])


@pytest.fixture
def test_loader():

    return [
        make_batch(
            n=100,
            prefix="TEST",
            seed=2026,
        )
    ]


# ==============================================
# 3. 集成测试
# ==============================================

def test_full_calibration_pipeline(
    fitted,
    test_loader,
):
    """测试完整拟合及评估流程。"""

    model, calibrator = fitted

    report = evaluate_calibration(
        model=model,
        loader=test_loader,
        calibrator=calibrator,
        device=torch.device("cpu"),
    )

    assert report["model"] == "MWM-C"

    assert report["research_only"] is True

    assert report["point_prediction_unchanged"]

    assert len(report["rollout"]) == 5

    assert set(report["overall"]) == {
        "80", "90", "95"
    }

    assert report["point_mse"] >= 0


def test_batch_partition_invariance():
    """同一队列不同 batch 划分，结果应一致。"""

    batch = make_batch()

    _, full = fit_calibrator([batch])

    partitions = [
        slice_batch(
            batch,
            list(range(i, min(i + 17, 100))),
        )
        for i in range(0, 100, 17)
    ]

    _, divided = fit_calibrator(partitions)

    assert full.to_dict() == divided.to_dict()


def test_patient_order_invariance():
    """患者输入顺序不应影响分位数。"""

    batch = make_batch()

    _, original = fit_calibrator([batch])

    reversed_batch = slice_batch(
        batch,
        list(reversed(range(100))),
    )

    _, reordered = fit_calibrator(
        [reversed_batch]
    )

    assert (
        original.to_dict()
        == reordered.to_dict()
    )


def test_all_150_coefficients(fitted):
    """校准产物必须包含全部150个系数。"""

    _, calibrator = fitted

    payload = calibrator.to_dict()

    count = sum(
        len(features)
        for horizons
        in payload["coefficients"].values()
        for features in horizons.values()
    )

    assert count == 150

    assert payload["feature_keys"] == list(
        CLINICAL_FEATURE_KEYS
    )

    assert payload["max_horizon"] == 5

    for horizon in range(1, 6):

        counts = payload["patient_counts"][
            str(horizon)
        ]

        assert all(
            n == 100
            for n in counts.values()
        )


def test_forecast_interval_step_alignment(
    fitted,
):
    """每个预测步长必须使用对应的校准系数。"""

    _, calibrator = fitted

    mean = torch.randn(
        3, 5, FEATURE_DIM
    )

    std = torch.full_like(mean, 0.5)

    result = calibrator.forecast_intervals(
        mean,
        std,
        level=90,
    )

    for h in range(1, 6):

        expected = calibrator.interval(
            mean=mean[:, h - 1],
            std=std[:, h - 1],
            horizon=h,
            level=90,
        )

        torch.testing.assert_close(
            result["lower"][:, h - 1],
            expected["lower"],
        )

        torch.testing.assert_close(
            result["upper"][:, h - 1],
            expected["upper"],
        )


def test_nested_forecast_intervals(fitted):
    """验证完整五步预测的多层区间嵌套。"""

    _, calibrator = fitted

    mean = torch.randn(
        4, 5, FEATURE_DIM
    )

    std = torch.full_like(mean, 0.8)

    intervals = {
        level: calibrator.forecast_intervals(
            mean,
            std,
            level=level,
        )
        for level in (80, 90, 95)
    }

    assert (
        intervals[95]["lower"]
        <= intervals[90]["lower"]
    ).all()

    assert (
        intervals[90]["lower"]
        <= intervals[80]["lower"]
    ).all()

    assert (
        intervals[80]["upper"]
        <= intervals[90]["upper"]
    ).all()

    assert (
        intervals[90]["upper"]
        <= intervals[95]["upper"]
    ).all()

    for result in intervals.values():

        assert torch.equal(
            result["mean"], mean
        )


def test_evaluation_does_not_modify_calibration(
    fitted,
    test_loader,
):
    """独立测试不得改变已经拟合的系数。"""

    model, calibrator = fitted

    before = deepcopy(
        calibrator.to_dict()
    )

    evaluate_calibration(
        model=model,
        loader=test_loader,
        calibrator=calibrator,
        device=torch.device("cpu"),
    )

    assert before == calibrator.to_dict()


def test_model_weights_remain_frozen(
    fitted,
    test_loader,
):
    """评估前后所有权重和 buffer 保持不变。"""

    model, calibrator = fitted

    original = snapshot_weights(model)

    evaluate_calibration(
        model=model,
        loader=test_loader,
        calibrator=calibrator,
        device=torch.device("cpu"),
    )

    verify_weights(
        model,
        original,
    )


def test_weight_mutation_detected():

    model = MockUncertaintyModel()

    original = snapshot_weights(model)

    with torch.no_grad():

        model.scale.add_(1.0)

    with pytest.raises(RuntimeError):

        verify_weights(
            model,
            original,
        )


def test_unfrozen_model_detected():

    model = MockUncertaintyModel()

    original = snapshot_weights(model)

    model.requires_grad_(True)

    with pytest.raises(RuntimeError):

        verify_weights(
            model,
            original,
        )


def test_normalizer_integrity():

    normalizer = FeatureNormalizer(
        mean=torch.zeros(FEATURE_DIM),
        std=torch.ones(FEATURE_DIM),
        log_afp=True,
    )

    original = deepcopy(
        normalizer.state_dict()
    )

    verify_normalizer(
        normalizer,
        original,
    )

    # 模拟标准化参数被意外修改。
    normalizer.mean.add_(1.0)

    with pytest.raises(RuntimeError):

        verify_normalizer(
            normalizer,
            original,
        )


def test_checkpoint_fingerprint_changes(
    tmp_path,
):
    """模型文件变化必须产生不同指纹。"""

    checkpoint = tmp_path / "best.pt"

    checkpoint.write_bytes(
        b"original checkpoint"
    )

    original = sha256_file(checkpoint)

    checkpoint.write_bytes(
        b"modified checkpoint"
    )

    modified = sha256_file(checkpoint)

    assert original != modified

    assert len(original) == 64
    assert len(modified) == 64


def test_cohort_fingerprint_changes(
    tmp_path,
):
    """患者文件改变，即使 manifest 不变，也应被检测。"""

    manifest = {
        "patient_ids": ["SYN00000"]
    }

    manifest_file = (
        tmp_path / "manifest.json"
    )

    manifest_file.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    patient_file = (
        tmp_path / "SYN00000.json"
    )

    patient_file.write_text(
        '{"value": 1}',
        encoding="utf-8",
    )

    original = cohort_fingerprint(
        tmp_path,
        manifest,
    )

    patient_file.write_text(
        '{"value": 2}',
        encoding="utf-8",
    )

    modified = cohort_fingerprint(
        tmp_path,
        manifest,
    )

    assert original != modified


def test_artifact_json_roundtrip(
    fitted,
    test_loader,
    tmp_path,
):
    """校准参数和评估报告能够完整保存及读取。"""

    model, calibrator = fitted

    report = evaluate_calibration(
        model=model,
        loader=test_loader,
        calibrator=calibrator,
        device=torch.device("cpu"),
    )

    artifacts = {
        "calibration.json": (
            calibrator.to_dict()
        ),

        "evaluation.json": report,
    }

    for filename, payload in artifacts.items():

        path = tmp_path / filename

        path.write_text(
            json.dumps(
                payload,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        restored = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        assert restored == payload


def test_evaluation_report_consistency(
    fitted,
    test_loader,
):
    """验证 Studio 所依赖的评估报告结构。"""

    model, calibrator = fitted

    report = evaluate_calibration(
        model=model,
        loader=test_loader,
        calibrator=calibrator,
        device=torch.device("cpu"),
    )

    for horizon in report["rollout"]:

        assert set(
            horizon["per_feature"]
        ) == set(CLINICAL_FEATURE_KEYS)

        for level in ("80", "90", "95"):

            pair = horizon["intervals"][level]

            before = pair["before"]
            after = pair["after"]

            # 校准前后必须使用相同测试样本。
            assert (
                before["window_count"]
                == after["window_count"]
            )

            for metrics in (before, after):

                assert (
                    0 <= metrics["window_picp"] <= 1
                )

                assert (
                    0 <= metrics["patient_picp"] <= 1
                )

                assert metrics["mpiw"] >= 0

                assert metrics["interval_score"] >= 0

            assert pair["delta"][
                "patient_picp"
            ] == pytest.approx(
                after["patient_picp"]
                - before["patient_picp"]
            )
