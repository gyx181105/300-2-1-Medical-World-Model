
"""
MWM-Dataset V0.1 数据质量检查。

职责：
1. 统计患者、观测、治疗和状态转移样本数量。
2. 统计临床字段缺失率。
3. 检查时间语义与预测截止时间。
4. 生成可供前端展示的 JSON 质量报告。

本模块不修改原始数据，不参与模型训练。
"""

from __future__ import annotations

from collections import Counter
from statistics import mean, median
from typing import Sequence

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
    PatientTrajectory,
)

from packages.data.temporal import (
    build_transition_samples,
)


def _distribution(values: list[int]) -> dict:
    """计算简单的数值分布。"""

    if not values:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
        }

    return {
        "min": min(values),
        "max": max(values),
        "mean": round(mean(values), 4),
        "median": median(values),
    }


def inspect_dataset(
    trajectories: Sequence[PatientTrajectory],
) -> dict:
    """检查一组合成或真实患者轨迹。"""

    patient_ids = set()

    errors: list[str] = []

    observation_count = 0
    treatment_count = 0
    transition_count = 0

    unknown_observation_time = 0
    unknown_treatment_time = 0

    temporal_leakage_count = 0

    missing_counts = Counter()
    treatment_counts = Counter()
    source_counts = Counter()

    visits_per_patient: list[int] = []
    followup_days: list[int] = []
    transition_days: list[int] = []

    for trajectory in trajectories:

        patient = trajectory.patient
        patient_id = patient.patient_id

        # ----------------------------------------------------
        # 1. 患者唯一性
        # ----------------------------------------------------

        if patient_id in patient_ids:
            errors.append(
                f"{patient_id}: 重复患者 ID"
            )

        patient_ids.add(patient_id)

        source_counts[patient.data_source] += 1

        visits = trajectory.visits

        visits_per_patient.append(len(visits))

        if not visits:
            errors.append(
                f"{patient_id}: 没有观测记录"
            )
            continue

        followup_days.append(
            visits[-1].observation.days_from_index
            - visits[0].observation.days_from_index
        )

        previous_day = None

        # ----------------------------------------------------
        # 2. 临床观测与治疗事件检查
        # ----------------------------------------------------

        for visit in visits:

            obs = visit.observation
            day = obs.days_from_index

            observation_count += 1

            if previous_day is not None:

                if day < previous_day:
                    errors.append(
                        f"{patient_id}: 观测时间倒序"
                    )

                expected_delta = day - previous_day

                if abs(
                    obs.delta_t_days - expected_delta
                ) > 1e-6:
                    errors.append(
                        f"{patient_id}: 时间间隔不一致"
                    )

            previous_day = day

            if obs.available_day is None:

                unknown_observation_time += 1

            elif obs.available_day < day:

                errors.append(
                    f"{patient_id}: 观测可用时间非法"
                )

            # 统计每个临床字段的缺失情况。
            for key in CLINICAL_FEATURE_KEYS:

                if obs.missing_mask[key]:
                    missing_counts[key] += 1

            # 治疗事件独立统计。
            for treatment in visit.treatments:

                treatment_count += 1

                treatment_counts[
                    treatment.modality.value
                ] += 1

                if treatment.available_day is None:

                    unknown_treatment_time += 1

                elif (
                    treatment.available_day
                    < treatment.days_from_index
                ):

                    errors.append(
                        f"{patient_id}: 治疗可用时间非法"
                    )

        # ----------------------------------------------------
        # 3. 状态转移样本检查
        # ----------------------------------------------------

        samples = build_transition_samples(
            trajectory,
            assume_same_day=False,
        )

        transition_count += len(samples)

        for sample in samples:

            cutoff = sample.history.cutoff_day

            transition_days.append(
                sample.delta_days
            )

            # 未来目标必须晚于预测截止时间。
            if sample.target.days_from_index <= cutoff:
                temporal_leakage_count += 1

            # 历史观测必须已经发生且已经可用。
            for obs in sample.history.observations:

                if (
                    obs.days_from_index > cutoff
                    or obs.available_day is None
                    or obs.available_day > cutoff
                ):
                    temporal_leakage_count += 1

            # 历史治疗也必须遵守相同时间边界。
            for treatment in sample.history.treatments:

                if (
                    treatment.days_from_index > cutoff
                    or treatment.available_day is None
                    or treatment.available_day > cutoff
                ):
                    temporal_leakage_count += 1

            # 检查预测时间跨度。
            expected_delta = (
                sample.target.days_from_index - cutoff
            )

            if sample.delta_days != expected_delta:

                errors.append(
                    f"{patient_id}: 转移时间跨度错误"
                )

    # --------------------------------------------------------
    # 4. 统计字段缺失率
    # --------------------------------------------------------

    missing_rates = {
        key: (
            round(
                missing_counts[key]
                / observation_count,
                6,
            )
            if observation_count
            else None
        )
        for key in CLINICAL_FEATURE_KEYS
    }

    total_feature_slots = (
        observation_count * len(CLINICAL_FEATURE_KEYS)
    )

    total_missing = sum(missing_counts.values())

    overall_missing_rate = (
        round(
            total_missing / total_feature_slots,
            6,
        )
        if total_feature_slots
        else None
    )

    # --------------------------------------------------------
    # 5. 最小训练数据集验收
    # --------------------------------------------------------

    if not trajectories:
        errors.append("数据集为空")

    if transition_count == 0:
        errors.append("没有有效状态转移样本")

    if unknown_observation_time:
        errors.append("存在可用时间未知的观测")

    if unknown_treatment_time:
        errors.append("存在可用时间未知的治疗")

    if temporal_leakage_count:
        errors.append("检测到时间泄漏")

    return {
        "protocol_version": "0.1.0",
        "research_only": True,

        "summary": {
            "patient_count": len(patient_ids),
            "observation_count": observation_count,
            "treatment_count": treatment_count,
            "transition_count": transition_count,
            "feature_count": len(
                CLINICAL_FEATURE_KEYS
            ),
            "data_sources": dict(source_counts),
        },

        "distribution": {
            "visits_per_patient": _distribution(
                visits_per_patient
            ),
            "followup_days": _distribution(
                followup_days
            ),
            "transition_days": _distribution(
                transition_days
            ),
            "treatments": dict(treatment_counts),
        },

        "completeness": {
            "overall_missing_rate": (
                overall_missing_rate
            ),
            "feature_missing_rates": missing_rates,
        },

        "temporal": {
            "unknown_observation_time": (
                unknown_observation_time
            ),
            "unknown_treatment_time": (
                unknown_treatment_time
            ),
            "temporal_leakage_count": (
                temporal_leakage_count
            ),
        },

        "validation": {
            "passed": len(errors) == 0,
            "error_count": len(errors),
            "errors": errors,
        },
    }
