
"""
MSP V0.1 时间语义单元测试。

使用虚构患者验证协议行为，
不用于验证医学模型的临床准确性。
"""

from datetime import date

import pytest

from packages.data.schemas import (
    Patient,
    Observation,
    Treatment,
    Visit,
    PatientTrajectory,
    Sex,
    TreatmentModality,
    CLINICAL_FEATURE_KEYS,
)

from packages.data.temporal import (
    is_available,
    build_patient_history,
    build_transition_samples,
)


def make_observation(
    index: int,
    day: int,
    available_day: int | None,
    delta: float,
    afp: float,
) -> Observation:
    """构造符合现有十字段 Schema 的测试观测。"""

    features = {
        key: 0.0
        for key in CLINICAL_FEATURE_KEYS
    }

    missing_mask = {
        key: True
        for key in CLINICAL_FEATURE_KEYS
    }

    features["afp"] = afp
    missing_mask["afp"] = False

    return Observation(
        visit_index=index,
        days_from_index=day,
        available_day=available_day,
        delta_t_days=delta,
        features=features,
        missing_mask=missing_mask,
    )


@pytest.fixture
def trajectory() -> PatientTrajectory:
    """构造包含三次观测和一次手术的虚构患者。"""

    patient = Patient(
        patient_id="SYN-MSP-001",
        sex=Sex.MALE,
        age_at_index=58,
        diagnosis_date=date(2026, 1, 1),
    )

    obs0 = make_observation(
        index=0,
        day=0,
        available_day=1,
        delta=0,
        afp=680,
    )

    obs1 = make_observation(
        index=1,
        day=30,
        available_day=31,
        delta=30,
        afp=120,
    )

    obs2 = make_observation(
        index=2,
        day=90,
        available_day=91,
        delta=60,
        afp=18,
    )

    surgery = Treatment(
        days_from_index=14,
        available_day=14,
        modality=TreatmentModality.RESECTION,
    )

    return PatientTrajectory(
        patient=patient,
        visits=[
            Visit(
                observation=obs0,
                treatments=[surgery],
                delta_t_days=0,
            ),
            Visit(
                observation=obs1,
                delta_t_days=30,
            ),
            Visit(
                observation=obs2,
                delta_t_days=60,
            ),
        ],
    )


# ============================================================
# 测试一：数据可用时间
# ============================================================

def test_observation_not_available_before_report():
    assert not is_available(
        event_day=0,
        available_day=1,
        cutoff_day=0,
    )


def test_observation_available_on_report_day():
    assert is_available(
        event_day=0,
        available_day=1,
        cutoff_day=1,
    )


def test_unknown_available_day_strict_mode():
    assert not is_available(
        event_day=0,
        available_day=None,
        cutoff_day=10,
    )


def test_legacy_synthetic_compatibility():
    assert is_available(
        event_day=0,
        available_day=None,
        cutoff_day=0,
        assume_same_day=True,
    )


# ============================================================
# 测试二：协议校验
# ============================================================

def test_invalid_observation_available_day():

    with pytest.raises(ValueError):
        make_observation(
            index=0,
            day=10,
            available_day=9,
            delta=0,
            afp=100,
        )


def test_invalid_treatment_available_day():

    with pytest.raises(ValueError):
        Treatment(
            days_from_index=14,
            available_day=13,
            modality=TreatmentModality.RESECTION,
        )


# ============================================================
# 测试三：历史数据截断
# ============================================================

def test_history_before_report(trajectory):

    history = build_patient_history(
        trajectory,
        cutoff_day=0,
    )

    assert len(history.observations) == 0
    assert len(history.treatments) == 0


def test_history_after_report(trajectory):

    history = build_patient_history(
        trajectory,
        cutoff_day=1,
    )

    assert len(history.observations) == 1

    assert history.observations[0].features["afp"] == 680

    # Day 14 的手术不能进入 Day 1 的历史。
    assert len(history.treatments) == 0


def test_history_after_surgery(trajectory):

    history = build_patient_history(
        trajectory,
        cutoff_day=14,
    )

    assert len(history.observations) == 1
    assert len(history.treatments) == 1


def test_future_observation_not_leaked(trajectory):

    history = build_patient_history(
        trajectory,
        cutoff_day=30,
    )

    # Day 30 的复查报告要到 Day 31 才可用。
    assert len(history.observations) == 1


# ============================================================
# 测试四：状态转移样本
# ============================================================

def test_transition_sample_count(trajectory):

    samples = build_transition_samples(trajectory)

    assert len(samples) == 2


def test_transition_time_interval(trajectory):

    samples = build_transition_samples(trajectory)

    assert samples[0].history.cutoff_day == 1
    assert samples[0].target.days_from_index == 30
    assert samples[0].delta_days == 29

    assert samples[1].delta_days == 59


def test_transition_treatment_alignment(trajectory):

    samples = build_transition_samples(trajectory)

    first = samples[0]

    assert len(first.history.treatments) == 0

    assert len(first.interval_treatments) == 1

    assert (
        first.interval_treatments[0].modality
        == TreatmentModality.RESECTION
    )


def test_transition_target_not_in_history(trajectory):

    samples = build_transition_samples(trajectory)

    for sample in samples:

        assert (
            sample.target.days_from_index
            > sample.history.cutoff_day
        )

        for obs in sample.history.observations:

            assert (
                obs.available_day
                <= sample.history.cutoff_day
            )


def test_history_does_not_modify_source(trajectory):

    history = build_patient_history(
        trajectory,
        cutoff_day=1,
    )

    history.observations[0].features["afp"] = 999

    assert (
        trajectory.visits[0]
        .observation.features["afp"]
        == 680
    )


# ============================================================
# 测试五：JSON 序列化
# ============================================================

def test_json_roundtrip(trajectory):

    payload = trajectory.model_dump_json()

    restored = PatientTrajectory.model_validate_json(
        payload
    )

    assert restored == trajectory
