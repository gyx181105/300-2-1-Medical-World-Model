
"""
MSP V0.1 合成训练数据集测试。
"""

import pytest

from packages.data.synthetic_generator import (
    generate_cohort,
)

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
    PatientTrajectory,
)

from packages.data.temporal import (
    build_transition_samples,
)

from packages.data.quality import (
    inspect_dataset,
)


@pytest.fixture(scope="module")
def cohort():

    return generate_cohort(
        n_patients=100,
        seed=42,
        max_visits=12,
    )


def test_patient_count(cohort):

    assert len(cohort) == 100


def test_unique_patient_ids(cohort):

    ids = [
        item.patient.patient_id
        for item in cohort
    ]

    assert len(set(ids)) == 100


def test_synthetic_metadata(cohort):

    for item in cohort:

        assert item.patient.data_source == "synthetic"
        assert item.patient.research_only is True


def test_observation_available_day(cohort):

    for item in cohort:

        for visit in item.visits:

            obs = visit.observation

            assert (
                obs.available_day
                == obs.days_from_index
            )


def test_treatment_available_day(cohort):

    for item in cohort:

        for visit in item.visits:

            for treatment in visit.treatments:

                assert (
                    treatment.available_day
                    == treatment.days_from_index
                )


def test_feature_schema(cohort):

    expected = set(CLINICAL_FEATURE_KEYS)

    for item in cohort:

        for visit in item.visits:

            obs = visit.observation

            assert set(obs.features) == expected
            assert set(obs.missing_mask) == expected


def test_transition_samples(cohort):

    count = 0

    for item in cohort:

        samples = build_transition_samples(item)

        # 合成数据当天可用，访视严格递增，
        # 每两个相邻访视构成一个转移样本。
        assert len(samples) == max(
            0, len(item.visits) - 1
        )

        count += len(samples)

    assert count > 0


def test_no_future_observation_leakage(cohort):

    for item in cohort:

        for sample in build_transition_samples(item):

            cutoff = sample.history.cutoff_day

            assert (
                sample.target.days_from_index
                > cutoff
            )

            for obs in sample.history.observations:

                assert obs.days_from_index <= cutoff
                assert obs.available_day <= cutoff

            for treatment in sample.history.treatments:

                assert treatment.days_from_index <= cutoff
                assert treatment.available_day <= cutoff


def test_quality_report(cohort):

    report = inspect_dataset(cohort)

    assert report["validation"]["passed"]

    assert report["summary"]["patient_count"] == 100

    assert (
        report["summary"]["feature_count"]
        == len(CLINICAL_FEATURE_KEYS)
    )

    assert (
        report["temporal"]["temporal_leakage_count"]
        == 0
    )

    assert (
        report["temporal"]["unknown_observation_time"]
        == 0
    )


def test_missing_rates(cohort):

    report = inspect_dataset(cohort)

    rates = report["completeness"][
        "feature_missing_rates"
    ]

    assert set(rates) == set(CLINICAL_FEATURE_KEYS)

    for rate in rates.values():

        assert 0 <= rate <= 1


def test_duplicate_patient_detection(cohort):

    report = inspect_dataset([
        cohort[0],
        cohort[0],
    ])

    assert not report["validation"]["passed"]

    assert report["validation"]["error_count"] > 0


def test_unknown_available_day_detection(cohort):

    item = cohort[0].model_copy(deep=True)

    item.visits[0].observation.available_day = None

    report = inspect_dataset([item])

    assert not report["validation"]["passed"]

    assert (
        report["temporal"]["unknown_observation_time"]
        == 1
    )


def test_reproducibility(cohort):

    regenerated = generate_cohort(
        n_patients=1,
        seed=42,
        max_visits=12,
    )

    assert regenerated[0] == cohort[0]


def test_serialization(cohort):

    original = cohort[0]

    restored = (
        PatientTrajectory.model_validate_json(
            original.model_dump_json()
        )
    )

    assert restored == original
