
"""
MWM-P V0.2 残差模型测试。

重点验证：
1. 零初始化等价于持续性基线。
2. 不发生未来观测泄漏。
3. 正确处理缺失值和 Padding。
4. 训练和推理结果一致。
"""

import pytest
import torch

from packages.data.dataset import (
    FEATURE_DIM,
    TREATMENT_DIM,
)

from packages.world_model.observation import (
    ObservationModel,
)

from packages.world_model.dynamics_model import (
    DynamicsModel,
)

from packages.world_model.residual_prediction import (
    ResidualPredictionModel,
)

from packages.training.prediction_metrics import (
    last_observed_values,
)


@pytest.fixture
def model():

    torch.manual_seed(42)

    return ResidualPredictionModel(
        dynamics=DynamicsModel(
            observation=ObservationModel()
        )
    )


@pytest.fixture
def batch():

    torch.manual_seed(42)

    return {
        "features": torch.randn(
            4, 6, FEATURE_DIM
        ),
        "missing": torch.zeros(
            4, 6, FEATURE_DIM,
            dtype=torch.bool,
        ),
        "pad_mask": torch.ones(
            4, 6,
            dtype=torch.bool,
        ),
        "treatment": torch.randn(
            4, 6, TREATMENT_DIM
        ),
        "delta_t": torch.full(
            (4, 6),
            30.0,
        ),
        "lengths": torch.full(
            (4,),
            6,
            dtype=torch.long,
        ),
    }


def test_parameter_count(model):

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 34314


def test_zero_initialized_delta(model):

    latent = torch.randn(4, 5, 128)

    delta = model.decode(latent)

    assert torch.count_nonzero(delta) == 0


@pytest.mark.parametrize(
    "horizon",
    [1, 2, 3, 4, 5],
)
def test_initial_prediction_equals_baseline(
    model,
    batch,
    horizon,
):

    states = model.dynamics.encode_states(
        batch
    )

    output = model.predict_windows(
        batch,
        states,
        horizon,
    )

    baseline = last_observed_values(
        batch
    )[:, :-horizon]

    assert torch.equal(
        output["prediction"],
        baseline,
    )


def test_missing_anchor(model, batch):

    # 第二次访视 AFP 缺失。
    batch["missing"][:, 1, 0] = True

    # 模拟缺失位置包含异常值。
    batch["features"][:, 1, 0] = 9999

    states = model.dynamics.encode_states(
        batch
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=1,
    )

    # 应使用第一次访视 AFP，
    # 而不是缺失位置的异常值。
    assert torch.equal(
        output["anchor"][:, 1, 0],
        batch["features"][:, 0, 0],
    )


def test_never_observed_anchor(model, batch):

    # 第一个指标历史上从未被观测。
    batch["missing"][:, :, 0] = True

    states = model.dynamics.encode_states(
        batch
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=1,
    )

    # 标准化空间中使用训练集均值0。
    assert torch.count_nonzero(
        output["anchor"][:, :, 0]
    ) == 0


def test_no_future_leakage(model, batch):

    model.eval()

    # 使残差头不再是全零，
    # 避免零初始化掩盖隐状态泄漏问题。
    with torch.no_grad():

        for parameter in model.predictor.parameters():

            parameter.add_(
                torch.randn_like(parameter) * 0.01
            )

    original_states = (
        model.dynamics.encode_states(batch)
    )

    original = model.predict_windows(
        batch,
        original_states,
        horizon=3,
    )

    modified = dict(batch)

    modified["features"] = (
        batch["features"].clone()
    )

    # 修改预测起点之后的所有观测。
    modified["features"][:, 1:] += 100

    modified_states = (
        model.dynamics.encode_states(modified)
    )

    changed = model.predict_windows(
        modified,
        modified_states,
        horizon=3,
    )

    # 从第0次访视开始的预测不能改变。
    assert torch.allclose(
        original["prediction"][:, 0],
        changed["prediction"][:, 0],
    )


def test_padding_excluded(model, batch):

    batch["pad_mask"][0, 4:] = False

    states = model.dynamics.encode_states(
        batch
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=1,
    )

    assert not output[
        "observed"
    ][0, 3:].any()


def test_backward(model, batch):

    loss = model(batch)["loss"]

    assert torch.isfinite(loss)

    loss.backward()

    # O+D 不允许产生梯度。
    assert all(
        p.grad is None
        for p in model.dynamics.parameters()
    )

    gradients = [
        p.grad
        for p in model.predictor.parameters()
        if p.grad is not None
    ]

    assert gradients

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    assert any(
        g.abs().sum() > 0
        for g in gradients
    )


def test_optimizer_updates_predictor(
    model,
    batch,
):

    optimizer = torch.optim.AdamW(
        model.predictor.parameters(),
        lr=0.001,
    )

    before = [
        p.detach().clone()
        for p in model.predictor.parameters()
    ]

    optimizer.zero_grad()

    model(batch)["loss"].backward()

    optimizer.step()

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.predictor.parameters(),
        )
    )


def test_forecast_shape(model, batch):

    result = model.forecast(
        history=batch,
        actions=batch["treatment"][:, :3],
        delta_t=batch["delta_t"][:, :3],
    )

    assert result["features"].shape == (
        4, 3, FEATURE_DIM
    )

    assert result["latent"].shape == (
        4, 3, 128
    )

    assert result["anchor"].shape == (
        4, FEATURE_DIM
    )


def test_forecast_uses_fixed_anchor(
    model,
    batch,
):

    result = model.forecast(
        history=batch,
        actions=batch["treatment"][:, :5],
        delta_t=batch["delta_t"][:, :5],
    )

    anchor = last_observed_values(
        batch
    )[:, -1]

    expected = anchor.unsqueeze(1).expand(
        -1, 5, -1
    )

    assert torch.equal(
        result["features"],
        expected,
    )


def test_forecast_window_consistency(
    model,
    batch,
):

    model.eval()

    # 使用非零残差头验证训练和推理一致性。
    with torch.no_grad():

        for parameter in model.predictor.parameters():

            parameter.add_(
                torch.randn_like(parameter) * 0.01
            )

    states = model.dynamics.encode_states(
        batch
    )

    windows = model.predict_windows(
        batch,
        states,
        horizon=3,
    )

    # 从第2次访视开始推演。
    start = 1

    history = {
        key: value[:, :start + 1]
        for key, value in batch.items()
        if key != "lengths"
    }

    history["lengths"] = torch.full(
        (4,),
        start + 1,
        dtype=torch.long,
    )

    result = model.forecast(
        history=history,
        actions=batch["treatment"][
            :, start:start + 3
        ],
        delta_t=batch["delta_t"][
            :, start + 1:start + 4
        ],
    )

    assert torch.allclose(
        result["features"][:, -1],
        windows["prediction"][:, start],
        atol=1e-6,
    )
