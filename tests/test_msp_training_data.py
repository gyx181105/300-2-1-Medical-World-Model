
"""
MSP 训练数据接口测试。

验证患者划分、张量接口、缺失值屏蔽、
模型前向传播和反向传播。
"""

import json

import pytest
import torch

from packages.data.synthetic_generator import (
    generate_cohort,
)

from packages.data.msp_dataset import (
    MSPDataset,
    create_msp_loaders,
    split_patients,
)

from packages.world_model.model import (
    HCCWorldModel,
)


@pytest.fixture(scope="module")
def cohort():

    return generate_cohort(
        n_patients=100,
        seed=42,
        max_visits=12,
    )


@pytest.fixture(scope="module")
def bundle(cohort, tmp_path_factory):

    root = tmp_path_factory.mktemp(
        "msp_training"
    )

    ids = []

    for trajectory in cohort:

        patient_id = (
            trajectory.patient.patient_id
        )

        ids.append(patient_id)

        path = root / f"{patient_id}.json"

        path.write_text(
            trajectory.model_dump_json(),
            encoding="utf-8",
        )

    (root / "manifest.json").write_text(
        json.dumps({
            "n": len(ids),
            "patient_ids": ids,
        }),
        encoding="utf-8",
    )

    return create_msp_loaders(
        root,
        batch_size=16,
        seed=42,
    )


# ============================================================
# 患者划分测试
# ============================================================

def test_patient_split_count(cohort):

    splits = split_patients(cohort)

    assert len(splits["train"]) == 70
    assert len(splits["val"]) == 15
    assert len(splits["test"]) == 15


def test_no_patient_leakage(bundle):

    ids = bundle["split_ids"]

    train = set(ids["train"])
    val = set(ids["val"])
    test = set(ids["test"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_split_reproducibility(cohort):

    first = split_patients(
        cohort,
        seed=42,
    )

    second = split_patients(
        cohort,
        seed=42,
    )

    assert first == second


# ============================================================
# 数据协议测试
# ============================================================

def test_reject_delayed_observation(cohort):

    item = cohort[0].model_copy(
        deep=True
    )

    obs = item.visits[0].observation

    obs.available_day = (
        obs.days_from_index + 1
    )

    with pytest.raises(ValueError):

        MSPDataset([item])


def test_reject_real_data_in_mvp(cohort):

    item = cohort[0].model_copy(
        deep=True
    )

    item.patient.data_source = "hospital"

    with pytest.raises(ValueError):

        MSPDataset([item])


# ============================================================
# 张量接口测试
# ============================================================

def test_batch_shapes(bundle):

    batch = next(
        iter(bundle["loaders"]["train"])
    )

    B, T, F = batch["features"].shape

    assert F == 10

    assert batch["missing"].shape == (
        B, T, F
    )

    assert batch["delta_t"].shape == (
        B, T
    )

    assert batch["treatment"].shape == (
        B, T, 10
    )

    assert batch["pad_mask"].shape == (
        B, T
    )


def test_missing_values_are_zero(bundle):

    for name in ("train", "val", "test"):

        batch = next(
            iter(bundle["loaders"][name])
        )

        assert torch.all(
            batch["features"][
                batch["missing"]
            ] == 0
        )


def test_padding_is_zero(bundle):

    batch = next(
        iter(bundle["loaders"]["train"])
    )

    padding = ~batch["pad_mask"]

    assert torch.all(
        batch["features"][padding] == 0
    )

    assert torch.all(
        batch["missing"][padding]
    )


def test_finite_features(bundle):

    for name in ("train", "val", "test"):

        batch = next(
            iter(bundle["loaders"][name])
        )

        assert torch.isfinite(
            batch["features"]
        ).all()


# ============================================================
# 世界模型计算测试
# ============================================================

def test_model_forward(bundle):

    batch = next(
        iter(bundle["loaders"]["train"])
    )

    model = HCCWorldModel()

    output = model(batch)

    B, T, F = batch["features"].shape

    assert output["z_seq"].shape == (
        B, T, 128
    )

    assert output["pred_features"].shape == (
        B, T - 1, F
    )

    assert torch.isfinite(
        output["loss"]
    )


def test_model_backward(bundle):

    batch = next(
        iter(bundle["loaders"]["train"])
    )

    model = HCCWorldModel()

    output = model(batch)

    output["loss"].backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.grad is not None
    ]

    assert gradients

    for grad in gradients:

        assert torch.isfinite(grad).all()


def test_missing_value_no_prediction_leakage(
    bundle,
):

    batch = next(
        iter(bundle["loaders"]["train"])
    )

    model = HCCWorldModel()
    model.eval()

    modified = dict(batch)

    # 故意将缺失位置替换为极端数值。
    # 正确的模型预测不应受到影响。
    modified["features"] = (
        batch["features"].masked_fill(
            batch["missing"],
            99999.0,
        )
    )

    with torch.no_grad():

        # 固定随机种子，排除潜在随机采样影响。
        torch.manual_seed(42)
        first = model(batch)

        torch.manual_seed(42)
        second = model(modified)

    assert torch.allclose(
        first["pred_features"],
        second["pred_features"],
        atol=1e-6,
        rtol=1e-5,
    )


def test_rollout_missing_value_invariance(
    bundle,
):

    batch = next(
        iter(bundle["loaders"]["train"])
    )

    model = HCCWorldModel()
    model.eval()

    modified = dict(batch)

    modified["features"] = (
        batch["features"].masked_fill(
            batch["missing"],
            99999.0,
        )
    )

    with torch.no_grad():

        torch.manual_seed(42)

        first = model.rollout(
            batch,
            horizon=2,
            context_len=1,
        )

        torch.manual_seed(42)

        second = model.rollout(
            modified,
            horizon=2,
            context_len=1,
        )

    assert torch.allclose(
        first,
        second,
        atol=1e-6,
        rtol=1e-5,
    )
