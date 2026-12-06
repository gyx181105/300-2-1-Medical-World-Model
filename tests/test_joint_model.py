
"""
MWM-J 联合训练单元测试。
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

from packages.world_model.joint_model import (
    JointDynamicsModel,
    JointWorldModel,
)

from packages.world_model.residual_prediction import (
    ResidualPredictionModel,
)


@pytest.fixture
def batch():

    torch.manual_seed(42)

    return {
        "features": torch.randn(
            4, 8, FEATURE_DIM
        ),

        "missing": torch.zeros(
            4, 8, FEATURE_DIM,
            dtype=torch.bool,
        ),

        "pad_mask": torch.ones(
            4, 8,
            dtype=torch.bool,
        ),

        "treatment": torch.randn(
            4, 8, TREATMENT_DIM
        ),

        "delta_t": torch.full(
            (4, 8), 30.0
        ),

        "lengths": torch.full(
            (4,), 8,
            dtype=torch.long,
        ),
    }


@pytest.fixture
def model():

    torch.manual_seed(42)

    model = JointWorldModel(
        dynamics=JointDynamicsModel(
            observation=ObservationModel()
        )
    )

    # 模拟已训练好的 P。
    # 默认残差预测头最后一层为零初始化，
    # 初始临床损失无法立即向上游传播。
    with torch.no_grad():

        for parameter in (
            model.predictor.parameters()
        ):

            parameter.add_(
                torch.randn_like(parameter)
                * 0.01
            )

    return model


def has_gradient(module):

    return any(
        p.grad is not None
        and p.grad.abs().sum().item() > 0
        for p in module.parameters()
    )


def test_all_parameters_trainable(model):

    assert all(
        p.requires_grad
        for p in model.parameters()
    )


def test_training_mode(model):

    model.train()

    assert model.observation.training

    assert model.dynamics.dynamics.training

    assert model.predictor.training


def test_evaluation_mode(model):

    model.eval()

    assert not model.observation.training

    assert not model.dynamics.dynamics.training

    assert not model.predictor.training


def test_encoder_differentiable(
    model,
    batch,
):

    states = model.dynamics.encode_states(
        batch
    )

    assert states.requires_grad

    assert states.shape == (4, 8, 128)


def test_forward_finite(
    model,
    batch,
):

    output = model(batch)

    for key in (
        "loss",
        "loss_obs",
        "loss_dyn",
        "loss_pred",
    ):

        assert torch.isfinite(
            output[key]
        )


def test_joint_loss_formula(
    model,
    batch,
):

    output = model(batch)

    expected = (
        model.lambda_obs
        * output["loss_obs"]

        + model.lambda_dyn
        * output["loss_dyn"]

        + model.lambda_pred
        * output["loss_pred"]
    )

    assert torch.allclose(
        output["loss"],
        expected,
    )


def test_joint_gradient(
    model,
    batch,
):

    output = model(batch)

    output["loss"].backward()

    assert has_gradient(
        model.observation
    )

    assert has_gradient(
        model.dynamics.dynamics
    )

    assert has_gradient(
        model.predictor
    )


def test_prediction_gradient_reaches_encoder(
    model,
    batch,
):
    """
    核心测试。

    只对临床预测损失执行 backward。
    验证预测误差能够独立更新 O/D/P。
    """

    model.zero_grad(
        set_to_none=True
    )

    output = model(batch)

    output["loss_pred"].backward()

    assert has_gradient(
        model.observation.encoder
    )

    assert has_gradient(
        model.dynamics.dynamics
    )

    assert has_gradient(
        model.predictor
    )


def test_latent_target_detached(
    model,
    batch,
):

    states = model.dynamics.encode_states(
        batch
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=2,
    )

    assert output["latent"].requires_grad

    assert not (
        output["latent_target"].requires_grad
    )


def test_optimizer_updates_all_modules(
    model,
    batch,
):

    modules = [
        model.observation,
        model.dynamics.dynamics,
        model.predictor,
    ]

    before = [
        [
            p.detach().clone()
            for p in module.parameters()
        ]
        for module in modules
    ]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    optimizer.zero_grad()

    model(batch)["loss"].backward()

    optimizer.step()

    for module, previous in zip(
        modules,
        before,
    ):

        assert any(
            not torch.equal(old, new)
            for old, new in zip(
                previous,
                module.parameters(),
            )
        )


def test_future_observation_isolation(
    model,
    batch,
):

    model.eval()

    with torch.no_grad():

        states = model.dynamics.encode_states(
            batch
        )

        before = model.predict_windows(
            batch,
            states,
            horizon=3,
        )["prediction"][:, 0]

        changed = dict(batch)

        changed["features"] = (
            batch["features"].clone()
        )

        changed["features"][:, 1:] += 100

        changed_states = (
            model.dynamics.encode_states(
                changed
            )
        )

        after = model.predict_windows(
            changed,
            changed_states,
            horizon=3,
        )["prediction"][:, 0]

    assert torch.allclose(
        before,
        after,
        atol=1e-6,
    )


def test_padding_excluded(
    model,
    batch,
):

    batch["pad_mask"][0, 4:] = False

    states = model.dynamics.encode_states(
        batch
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=2,
    )

    assert not (
        output["observed"][0, 2:].any()
    )


def test_forecast_shape(
    model,
    batch,
):

    output = model.forecast(
        history=batch,

        actions=torch.zeros(
            4, 5, TREATMENT_DIM
        ),

        delta_t=torch.full(
            (4, 5), 30.0
        ),
    )

    assert output["latent"].shape == (
        4, 5, 128
    )

    assert output["features"].shape == (
        4, 5, FEATURE_DIM
    )

    assert torch.isfinite(
        output["features"]
    ).all()


def test_checkpoint_compatible_with_residual(
    model,
    batch,
):
    """
    联合训练模型仍保持原有网络权重结构。
    """

    original = ResidualPredictionModel(
        dynamics=JointDynamicsModel(
            observation=ObservationModel()
        )
    )

    original.load_state_dict(
        model.state_dict(),
        strict=True,
    )

    original.eval()

    model.eval()

    actions = torch.zeros(
        4, 3, TREATMENT_DIM
    )

    dt = torch.full(
        (4, 3), 30.0
    )

    before = model.forecast(
        batch,
        actions,
        dt,
    )

    after = original.forecast(
        batch,
        actions,
        dt,
    )

    assert torch.allclose(
        before["features"],
        after["features"],
        atol=1e-6,
    )


def test_checkpoint_reload(
    model,
    batch,
    tmp_path,
):

    from packages.data.schemas import (
        CLINICAL_FEATURE_KEYS,
    )

    path = tmp_path / "best.pt"

    torch.save(
        {
            "model_state": model.state_dict(),

            "config": {
                "model": "MWM-J",
                "prediction_mode": "residual",

                "feature_keys": list(
                    CLINICAL_FEATURE_KEYS
                ),

                "latent_dim": 128,
                "hidden_dim": 128,
                "rollout_steps": 3,

                "dynamics_config": {
                    "hidden_dim": 128,
                    "rollout_steps": 3,
                    "treatment_alignment": (
                        "previous_visit"
                    ),
                },
            },
        },
        path,
    )

    restored = (
        JointWorldModel.from_checkpoint(
            path
        )
    )

    model.eval()

    restored.eval()

    with torch.no_grad():

        before = model.dynamics.encode_states(
            batch
        )

        after = restored.dynamics.encode_states(
            batch
        )

    assert torch.allclose(
        before,
        after,
        atol=1e-6,
    )
