
import pytest
import torch

from packages.world_model.observation import (
    ObservationModel,
)

from packages.world_model.dynamics_model import (
    DynamicsModel,
)


@pytest.fixture
def model():

    torch.manual_seed(42)

    return DynamicsModel(
        observation=ObservationModel(),
        rollout_steps=3,
    )


@pytest.fixture
def batch():

    torch.manual_seed(42)

    B, T, F = 4, 6, 10

    pad = torch.ones(
        B, T,
        dtype=torch.bool,
    )

    pad[0, 4:] = False

    missing = torch.zeros(
        B, T, F,
        dtype=torch.bool,
    )

    missing |= (~pad).unsqueeze(-1)

    return {
        "features": torch.randn(
            B, T, F
        ).masked_fill(missing, 0.0),

        "missing": missing,

        "pad_mask": pad,

        "delta_t": torch.full(
            (B, T),
            30.0,
        ),

        "treatment": torch.randn(
            B, T, 10
        ),
    }


def test_observation_frozen(model):

    assert all(
        not parameter.requires_grad
        for parameter in
        model.observation.parameters()
    )


def test_encoder_eval_mode(model):

    model.train()

    assert model.training

    assert not model.observation.training


def test_treatment_alignment(model, batch):

    aligned = model.align_history(batch)

    assert torch.all(
        aligned["treatment"][:, 0] == 0
    )

    assert torch.equal(
        aligned["treatment"][1:, 1:],
        batch["treatment"][1:, :-1],
    )


def test_latent_shape(model, batch):

    states = model.encode_states(batch)

    assert states.shape == (4, 6, 128)

    assert not states.requires_grad


def test_single_step_shape(model, batch):

    states = model.encode_states(batch)

    output = model.predict_windows(
        batch,
        states,
        horizon=1,
    )

    assert output["prediction"].shape == (
        4, 5, 128
    )


def test_rollout_shape(model, batch):

    states = model.encode_states(batch)

    output = model.rollout(
        states[:, 0],
        batch["treatment"][:, :3],
        batch["delta_t"][:, 1:4],
    )

    assert output.shape == (4, 3, 128)


def test_padding_excluded(model, batch):

    states = model.encode_states(batch)

    output = model.predict_windows(
        batch,
        states,
        horizon=3,
    )

    assert output["valid"][0].sum() == 1


def test_loss_finite(model, batch):

    output = model(batch)

    assert torch.isfinite(
        output["loss"]
    )


def test_backward(model, batch):

    model(batch)["loss"].backward()

    assert all(
        p.grad is None
        for p in model.observation.parameters()
    )

    gradients = [
        p.grad
        for p in model.dynamics.parameters()
        if p.grad is not None
    ]

    assert gradients

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )


def test_optimizer_updates_dynamics(
    model,
    batch,
):

    before = [
        p.detach().clone()
        for p in model.dynamics.parameters()
    ]

    optimizer = torch.optim.AdamW(
        model.dynamics.parameters(),
        lr=1e-3,
    )

    optimizer.zero_grad()

    model(batch)["loss"].backward()

    optimizer.step()

    assert any(
        not torch.equal(old, new)
        for old, new in zip(
            before,
            model.dynamics.parameters(),
        )
    )


def test_no_future_observation_leakage(
    model,
    batch,
):

    first = model.encode_states(batch)

    modified = dict(batch)

    modified["features"] = (
        batch["features"].clone()
    )

    modified["features"][:, 3:] += 100

    second = model.encode_states(
        modified
    )

    assert torch.allclose(
        first[:, :3],
        second[:, :3],
    )


def test_no_current_treatment_in_state(
    model,
    batch,
):

    first = model.encode_states(batch)

    modified = dict(batch)

    modified["treatment"] = (
        batch["treatment"].clone()
    )

    modified["treatment"][:, 2] += 100

    second = model.encode_states(
        modified
    )

    # A2 不得改变 Z2 及之前的状态。
    assert torch.allclose(
        first[:, :3],
        second[:, :3],
    )


def test_rollout_no_future_observation(
    model,
    batch,
):

    first = model.encode_states(batch)

    modified = dict(batch)

    modified["features"] = (
        batch["features"].clone()
    )

    modified["features"][:, 1:] += 100

    second = model.encode_states(
        modified
    )

    actions = batch["treatment"][:, :3]

    dt = batch["delta_t"][:, 1:4]

    pred1 = model.rollout(
        first[:, 0],
        actions,
        dt,
    )

    pred2 = model.rollout(
        second[:, 0],
        actions,
        dt,
    )

    assert torch.allclose(
        pred1,
        pred2,
    )
