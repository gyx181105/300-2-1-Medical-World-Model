
import json

import pytest
import torch

from packages.data.calibration_dataset import (
    generate_independent_cohort,
    validate_seed_isolation,
    validate_patient_isolation,
    save_cohort,
    create_calibration_loader,
    SEED_STRIDE,
)

from packages.data.dataset import FeatureNormalizer

from packages.data.msp_dataset import (
    load_msp_trajectories,
)


def make_cohort(role="calibration", seed=202601):

    return generate_independent_cohort(
        n=5,
        seed=seed,
        role=role,
        max_visits=6,
    )


def test_cohort_size():

    assert len(make_cohort()) == 5


def test_reproducibility():

    a = make_cohort()
    b = make_cohort()

    assert [
        t.model_dump_json() for t in a
    ] == [
        t.model_dump_json() for t in b
    ]


def test_patient_ids_are_unique():

    ids = [
        t.patient.patient_id
        for t in make_cohort()
    ]

    assert len(ids) == len(set(ids))

    assert all(
        i.startswith("SYNCAL-")
        for i in ids
    )


def test_seed_isolation():

    validate_seed_isolation(
        42, 100,
        202601, 500,
        202602, 500,
    )


def test_derived_seed_collision():

    with pytest.raises(ValueError):

        validate_seed_isolation(
            42, 100,
            42 + SEED_STRIDE, 5,
            202602, 5,
        )


def test_patient_overlap_rejected():

    with pytest.raises(ValueError):

        validate_patient_isolation(
            ["A"],
            ["B"],
            ["A"],
        )


def test_save_and_reload(tmp_path):

    cohort = make_cohort()

    save_cohort(
        cohort,
        tmp_path,
        role="calibration",
        seed=202601,
        max_visits=6,
    )

    loaded = load_msp_trajectories(tmp_path)

    assert len(loaded) == len(cohort)

    assert [
        t.model_dump_json() for t in loaded
    ] == [
        t.model_dump_json() for t in cohort
    ]

    manifest = json.loads(
        (tmp_path / "manifest.json").read_text()
    )

    assert manifest["role"] == "calibration"


def test_overwrite_rejected(tmp_path):

    cohort = make_cohort()

    save_cohort(
        cohort,
        tmp_path,
        "calibration",
        202601,
        6,
    )

    with pytest.raises(FileExistsError):

        save_cohort(
            cohort,
            tmp_path,
            "calibration",
            202601,
            6,
        )


def test_wrong_role_rejected(tmp_path):

    save_cohort(
        make_cohort(),
        tmp_path,
        "calibration",
        202601,
        6,
    )

    normalizer = FeatureNormalizer(
        mean=torch.zeros(10),
        std=torch.ones(10),
        log_afp=True,
    )

    with pytest.raises(ValueError):

        create_calibration_loader(
            tmp_path,
            normalizer,
            expected_role="test",
        )


def test_frozen_normalizer(tmp_path):

    save_cohort(
        make_cohort(),
        tmp_path,
        "calibration",
        202601,
        6,
    )

    normalizer = FeatureNormalizer(
        mean=torch.ones(10),
        std=torch.full((10,), 2.0),
        log_afp=True,
    )

    original_mean = normalizer.mean.clone()
    original_std = normalizer.std.clone()

    loader = create_calibration_loader(
        tmp_path,
        normalizer,
        expected_role="calibration",
        batch_size=2,
    )

    batch = next(iter(loader))

    assert torch.equal(
        normalizer.mean,
        original_mean,
    )

    assert torch.equal(
        normalizer.std,
        original_std,
    )

    assert torch.isfinite(
        batch["features"]
    ).all()

    assert (
        batch["features"][batch["missing"]] == 0
    ).all()

    assert batch["features"].shape[-1] == 10
