
"""
MSP V0.1 - 医疗时间语义处理模块。

核心职责：
1. 区分事件发生时间与数据可用时间。
2. 根据预测截止时间提取患者历史信息。
3. 生成单步状态转移训练样本。
4. 防止未来观测进入历史输入。

本模块不依赖 PyTorch，也不负责模型训练。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from packages.data.schemas import (
    Observation,
    Treatment,
    PatientTrajectory,
)


# ============================================================
# 1. 时间可用性判断
# ============================================================

def resolve_available_day(
    event_day: int,
    available_day: Optional[int],
    *,
    assume_same_day: bool = False,
) -> Optional[int]:
    """
    获取事件实际可用时间。

    严格模式：
        如果可用时间未知，则返回 None。

    兼容模式：
        可以显式假设事件当天可用。

    注意：
        兼容模式只建议用于明确满足当天可用假设的
        合成数据，不应直接用于真实医院数据。
    """

    if available_day is not None:
        if available_day < event_day:
            raise ValueError(
                "数据可用时间不能早于事件发生时间"
            )

        return available_day

    if assume_same_day:
        return event_day

    return None


def is_available(
    event_day: int,
    available_day: Optional[int],
    cutoff_day: int,
    *,
    assume_same_day: bool = False,
) -> bool:
    """
    判断一条记录在预测截止时间是否已经可用。
    """

    if cutoff_day < 0:
        raise ValueError("cutoff_day 不能小于 0")

    resolved_day = resolve_available_day(
        event_day,
        available_day,
        assume_same_day=assume_same_day,
    )

    if resolved_day is None:
        return False

    return (
        event_day <= cutoff_day
        and resolved_day <= cutoff_day
    )


# ============================================================
# 2. 患者历史快照
# ============================================================

@dataclass
class PatientHistory:
    """
    某个预测时点能够获取的患者历史信息。

    注意：
        不包含未来观测和未来治疗记录。
    """

    patient_id: str

    cutoff_day: int

    observations: list[Observation]

    treatments: list[Treatment]


def build_patient_history(
    trajectory: PatientTrajectory,
    cutoff_day: int,
    *,
    assume_same_day: bool = False,
) -> PatientHistory:
    """
    从完整患者轨迹中提取指定时点的历史数据。

    治疗事件独立按照实际发生时间和可用时间过滤，
    不直接使用访视时间作为治疗时间。
    """

    if cutoff_day < 0:
        raise ValueError("cutoff_day 不能小于 0")

    observations: list[Observation] = []
    treatments: list[Treatment] = []

    for visit in trajectory.visits:

        obs = visit.observation

        # 只保留截止时间之前已经可用的观测。
        if is_available(
            event_day=obs.days_from_index,
            available_day=obs.available_day,
            cutoff_day=cutoff_day,
            assume_same_day=assume_same_day,
        ):
            observations.append(
                obs.model_copy(deep=True)
            )

        # 治疗记录与观测记录独立判断。
        for treatment in visit.treatments:

            if is_available(
                event_day=treatment.days_from_index,
                available_day=treatment.available_day,
                cutoff_day=cutoff_day,
                assume_same_day=assume_same_day,
            ):
                treatments.append(
                    treatment.model_copy(deep=True)
                )

    # 保证事件按照病程时间排列。
    observations.sort(
        key=lambda item: item.days_from_index
    )

    treatments.sort(
        key=lambda item: item.days_from_index
    )

    return PatientHistory(
        patient_id=trajectory.patient.patient_id,
        cutoff_day=cutoff_day,
        observations=observations,
        treatments=treatments,
    )


# ============================================================
# 3. 状态转移样本
# ============================================================

@dataclass
class TransitionSample:
    """
    世界模型单步状态转移训练样本。

    history:
        预测时点已经可用的历史信息。

    target:
        未来真实观测，仅作为监督标签。

    interval_treatments:
        预测区间内实际发生的治疗。

        这是回顾性条件信息，不代表预测时已经知道。
        前瞻预测不得自动使用该字段。

    delta_days:
        从预测截止日到目标观测日的时间间隔。
    """

    patient_id: str

    history: PatientHistory

    target: Observation

    interval_treatments: list[Treatment]

    delta_days: int


def build_transition_samples(
    trajectory: PatientTrajectory,
    *,
    assume_same_day: bool = False,
) -> list[TransitionSample]:
    """
    从一条患者轨迹生成单步状态转移样本。

    第一版采用相邻访视构建样本。

    例如：

        Day 0 采血
        Day 1 报告可用
        Day 14 手术
        Day 30 复查

    则：

        cutoff_day = 1
        target_day = 30
        delta_days = 29
    """

    samples: list[TransitionSample] = []

    visits = sorted(
        trajectory.visits,
        key=lambda item: (
            item.observation.days_from_index
        ),
    )

    # 汇总所有治疗事件。
    all_treatments = [
        treatment
        for visit in visits
        for treatment in visit.treatments
    ]

    for index in range(len(visits) - 1):

        current = visits[index].observation

        target = visits[index + 1].observation

        # 预测起点是当前观测真正可用的时间。
        cutoff_day = resolve_available_day(
            current.days_from_index,
            current.available_day,
            assume_same_day=assume_same_day,
        )

        if cutoff_day is None:
            continue

        target_day = target.days_from_index

        # 目标必须发生在预测截止时间之后。
        if target_day <= cutoff_day:
            continue

        history = build_patient_history(
            trajectory,
            cutoff_day,
            assume_same_day=assume_same_day,
        )

        if not history.observations:
            continue

        # 区间内真实治疗仅作为回顾性条件。
        interval_treatments = [
            treatment.model_copy(deep=True)
            for treatment in all_treatments
            if (
                cutoff_day
                < treatment.days_from_index
                <= target_day
            )
        ]

        interval_treatments.sort(
            key=lambda item: item.days_from_index
        )

        samples.append(
            TransitionSample(
                patient_id=(
                    trajectory.patient.patient_id
                ),
                history=history,
                target=target.model_copy(deep=True),
                interval_treatments=interval_treatments,
                delta_days=target_day - cutoff_day,
            )
        )

    return samples
