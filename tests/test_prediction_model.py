
import pytest
import torch

from packages.world_model.observation import (
    ObservationModel,
)

from packages.world_model.dynamics_model import (
    DynamicsModel,
)

from packages.world_model.prediction_model import (
    PredictionModel,
)

from packages.training.prediction_metrics import (
    last_observed_values,
)


@pytest.fixture
def model():

    torch.manual_seed(42)

    observation = ObservationModel()

    dynamics = DynamicsModel(
        observation=observation
    )

    return PredictionModel(
        dynamics=dynamics
    )


@pytest.fixture
def batch():

    torch.manual_seed(42)

    return {
        "features": torch.randn(
            4, 6, 10
        ),
        "missing": torch.zeros(
            4, 6, 10,
            dtype=torch.bool,
        ),
        "pad_mask": torch.ones(
            4, 6,
            dtype=torch.bool,
        ),
        "treatment": torch.randn(
            4, 6, 10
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


def test_frozen_dynamics(model):

    assert all(
        not p.requires_grad
        for p in model.dynamics.parameters()
    )


def test_predictor_trainable(model):

    assert all(
        p.requires_grad
        for p in model.predictor.parameters()
    )


def test_eval_mode(model):

    model.train()

    assert not model.dynamics.training

    assert model.predictor.training


def test_parameter_count(model):

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 34314


def test_decode_shape(model):

    latent = torch.randn(
        4, 5, 128
    )

    assert model.decode(latent).shape == (
        4, 5, 10
    )


def test_forward(model, batch):

    output = model(batch)

    assert torch.isfinite(
        output["loss"]
    )


def test_backward(model, batch):

    model(batch)["loss"].backward()

    assert all(
        p.grad is None
        for p in model.dynamics.parameters()
    )

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in model.predictor.parameters()
    )


def test_forecast_shape(model, batch):

    output = model.forecast(
        batch,
        batch["treatment"][:, :5],
        batch["delta_t"][:, :5],
    )

    assert output["features"].shape == (
        4, 5, 10
    )

    assert output["latent"].shape == (
        4, 5, 128
    )


def test_missing_targets_excluded(
    model,
    batch,
):

    batch["missing"][:, 3, 0] = True

    states = (
        model.dynamics.encode_states(batch)
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=1,
    )

    assert not output[
        "observed"
    ][:, 2, 0].any()


def test_future_observation_isolation(
    model,
    batch,
):

    model.eval()

    first = model.dynamics.encode_states(
        batch
    )

    modified = dict(batch)

    modified["features"] = (
        batch["features"].clone()
    )

    modified["features"][:, 1:] += 100

    second = model.dynamics.encode_states(
        modified
    )

    p1 = model.predict_windows(
        batch,
        first,
        horizon=3,
    )

    p2 = model.predict_windows(
        modified,
        second,
        horizon=3,
    )

    assert torch.allclose(
        p1["prediction"][:, 0],
        p2["prediction"][:, 0],
    )


def test_persistence_no_future_leakage(
    batch,
):

    batch["missing"][:, 1, 0] = True

    result = last_observed_values(
        batch
    )

    assert torch.equal(
        result[:, 1, 0],
        batch["features"][:, 0, 0],
    )


def test_padding_context(model, batch):

    batch["pad_mask"][0, 4:] = False

    output = model.forecast(
        batch,
        batch["treatment"][:, :2],
        batch["delta_t"][:, :2],
    )

    states = (
        model.dynamics.encode_states(batch)
    )

    assert torch.allclose(
        output["initial_state"][0],
        states[0, 3],
    )
