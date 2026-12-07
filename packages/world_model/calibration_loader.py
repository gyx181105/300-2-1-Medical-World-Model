
"""
MWM-C-06
Calibration Artifact Loader

加载已完成的患者级 Conformal 校准产物。

不重新拟合，不修改模型权重。
严格校验模型指纹、特征顺序、预测步长、
患者数量、校准系数及区间嵌套关系。
"""

from __future__ import annotations

import hashlib
import json
import math

from copy import deepcopy
from pathlib import Path

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.training.calibration import (
    PatientConformalCalibrator,
)


COVERAGE_SCOPE = (
    "patient_all_observed_windows_"
    "per_horizon_feature"
)

LEVELS = (80, 90, 95)


def sha256_file(path: str | Path) -> str:
    """计算模型文件 SHA256 指纹。"""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require_keys(value, expected, name):
    """严格校验字典键集合。"""

    if (
        not isinstance(value, dict)
        or set(value) != set(expected)
    ):
        raise ValueError(
            f"{name} 字段不完整或包含未知字段"
        )


def restore_calibrator(
    payload: dict,
    expected_horizon: int = 5,
) -> PatientConformalCalibrator:
    """
    从 JSON 数据恢复校准器。

    只恢复已经拟合完成的参数，
    不恢复原始患者残差。
    """

    if not isinstance(payload, dict):
        raise ValueError("非法校准产物")

    required_metadata = {
        "model": "MWM-C",
        "version": "0.1.0",
        "method": "patient_max_split_conformal",
        "coverage_scope": COVERAGE_SCOPE,
        "metric_space": "clinical_normalized",
        "research_only": True,
        "feature_keys": list(CLINICAL_FEATURE_KEYS),
        "levels": list(LEVELS),
    }

    for key, expected in required_metadata.items():

        if payload.get(key) != expected:
            raise ValueError(
                f"校准元数据不匹配: {key}"
            )

    if payload.get("research_only") is not True:
        raise ValueError("缺少科研用途标记")

    max_horizon = payload.get("max_horizon")

    if (
        type(max_horizon) is not int
        or not 1 <= max_horizon <= 5
        or max_horizon != expected_horizon
    ):
        raise ValueError("校准预测步长不匹配")

    min_patients = payload.get("min_patients")

    if (
        type(min_patients) is not int
        or min_patients < 1
    ):
        raise ValueError("非法最小患者数")

    coefficients = payload.get("coefficients")
    patient_counts = payload.get("patient_counts")

    horizon_keys = [
        str(h)
        for h in range(1, max_horizon + 1)
    ]

    level_keys = [
        str(level)
        for level in LEVELS
    ]

    require_keys(
        coefficients,
        level_keys,
        "coefficients",
    )

    require_keys(
        patient_counts,
        horizon_keys,
        "patient_counts",
    )

    for level in level_keys:

        require_keys(
            coefficients[level],
            horizon_keys,
            f"coverage={level}",
        )

    for h in horizon_keys:

        require_keys(
            patient_counts[h],
            CLINICAL_FEATURE_KEYS,
            f"patient_counts/{h}",
        )

        for level in level_keys:

            require_keys(
                coefficients[level][h],
                CLINICAL_FEATURE_KEYS,
                f"coefficients/{level}/{h}",
            )

        for feature in CLINICAL_FEATURE_KEYS:

            n = patient_counts[h][feature]

            if (
                type(n) is not int
                or n < min_patients
            ):
                raise ValueError(
                    f"有效患者数不足: {h}/{feature}"
                )

            previous = -1.0

            for level in LEVELS:

                # 使用整数计算有限样本分位数秩。
                rank = (
                    (n + 1) * level + 99
                ) // 100

                if rank > n:
                    raise ValueError(
                        "患者数量不足以支持覆盖水平"
                    )

                q = coefficients[
                    str(level)
                ][h][feature]

                if (
                    type(q) not in (int, float)
                    or not math.isfinite(q)
                    or q < 0
                ):
                    raise ValueError(
                        f"非法校准系数: "
                        f"{level}/{h}/{feature}"
                    )

                # 80% <= 90% <= 95%
                if q < previous:
                    raise ValueError(
                        f"预测区间嵌套异常: "
                        f"{h}/{feature}"
                    )

                previous = q

    expected_count = (
        len(LEVELS)
        * max_horizon
        * len(CLINICAL_FEATURE_KEYS)
    )

    if (
        "coefficient_count" in payload
        and payload["coefficient_count"]
        != expected_count
    ):
        raise ValueError("校准系数数量不一致")

    calibrator = PatientConformalCalibrator(
        max_horizon=max_horizon,
        levels=LEVELS,
        min_patients=min_patients,
    )

    # 深拷贝，避免外部 JSON 对象被修改时
    # 影响已经加载的推理参数。
    calibrator.coefficients = deepcopy(
        coefficients
    )

    calibrator.patient_counts = deepcopy(
        patient_counts
    )

    calibrator.fitted = True

    return calibrator


def load_calibration(
    calibration_path: str | Path,
    checkpoint_path: str | Path,
    expected_horizon: int = 5,
    expected_epoch: int | None = None,
) -> PatientConformalCalibrator:
    """
    加载校准产物，并绑定指定 MWM-U checkpoint。

    不依赖 checkpoint 原来的存储路径，
    只验证实际文件内容的 SHA256。
    """

    calibration_path = Path(calibration_path)

    checkpoint_path = Path(checkpoint_path)

    payload = json.loads(
        calibration_path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(payload, dict):
        raise ValueError("非法校准产物")

    if payload.get("source_model") != "MWM-U":
        raise ValueError("校准源模型必须为 MWM-U")

    if payload.get(
        "source_checkpoint_sha256"
    ) != sha256_file(checkpoint_path):

        raise ValueError(
            "校准产物与模型 checkpoint 指纹不匹配"
        )

    if (
        expected_epoch is not None
        and payload.get("source_epoch")
        != expected_epoch
    ):
        raise ValueError("源模型训练轮次不匹配")

    return restore_calibrator(
        payload,
        expected_horizon=expected_horizon,
    )
