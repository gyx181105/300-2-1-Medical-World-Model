import math

import torch
from torch import nn

from packages.training.clinical_loss import (
    clinical_prediction_loss,
    clinical_prediction_loss_details,
    pool_clinical_horizon_stats,
)
from apps.back.routes.training_runs import experiment_fingerprints


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.observation = nn.Module()
        self.observation.reconstructor = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.observation.reconstructor.weight.copy_(torch.eye(2))
        self.observation.requires_grad_(False)
        self.scale = nn.Parameter(torch.tensor(2.0))

    def predict_step(self, state, action, dt):
        return state * self.scale

    def predict_windows(self, batch, states, horizon):
        count = states.shape[1] - horizon
        prediction = states[:, :count]
        valid = batch["pad_mask"][:, :count].bool()
        for step in range(horizon):
            prediction = self.predict_step(
                prediction,
                batch["treatment"][:, step : step + count],
                batch["delta_t"][:, step + 1 : step + 1 + count],
            )
            valid = valid & batch["pad_mask"][:, step + 1 : step + 1 + count].bool()
        return {
            "prediction": prediction,
            "valid": valid,
        }


def _batch_states():
    states = torch.ones(1, 3, 2)
    batch = {
        "pad_mask": torch.tensor([[True, True, False]]),
        "features": torch.tensor(
            [[[0.0, 0.0], [1.0, float("nan")], [999.0, 999.0]]]
        ),
        "missing": torch.tensor(
            [[[False, False], [False, True], [False, False]]]
        ),
        "treatment": torch.zeros(1, 3, 1),
        "delta_t": torch.ones(1, 3),
    }
    return batch, states


def test_mask_and_gradient():
    model = Toy()
    batch, states = _batch_states()
    loss = clinical_prediction_loss(model, batch, states)
    assert loss.item() == 1.0
    loss.backward()
    assert model.scale.grad.item() == 2.0
    assert model.observation.reconstructor.weight.grad is None
    batch["missing"][:] = True
    assert clinical_prediction_loss(model, batch, states).item() == 0.0


def test_horizon1_matches_legacy_predict_windows():
    """TEST-01: Horizon=1 equals legacy single-step MSE."""
    model = Toy()
    batch, states = _batch_states()
    legacy = model.predict_windows(batch, states, 1)
    valid = legacy["valid"]
    observed = ~batch["missing"][:, 1:][valid].bool()
    predicted = model.observation.reconstructor(legacy["prediction"][valid])
    target = batch["features"][:, 1:][valid]
    expected = (predicted[observed] - target[observed]).square().mean()
    got = clinical_prediction_loss(model, batch, states, horizon=1)
    assert torch.allclose(got, expected)


def test_multistep_decay_weights():
    """TEST-02: Exponential decay weighting."""
    model = Toy()
    # Long enough sequence for T+1..T+3; identity decoder; scale=1 after reset.
    model.scale = nn.Parameter(torch.tensor(1.0))
    states = torch.zeros(1, 4, 2)
    states[0, 0] = torch.tensor([0.0, 0.0])
    states[0, 1] = torch.tensor([1.0, 1.0])
    states[0, 2] = torch.tensor([2.0, 2.0])
    states[0, 3] = torch.tensor([3.0, 3.0])
    # With scale=1, prediction stays at origin state.
    # T+1 from t0: pred=[0,0] target=[1,1] mse=1
    # T+2 from t0: pred=[0,0] target=[2,2] mse=4
    # T+3 from t0: pred=[0,0] target=[3,3] mse=9
    batch = {
        "pad_mask": torch.tensor([[True, True, True, True]]),
        "features": states.clone(),
        "missing": torch.zeros(1, 4, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 4, 1),
        "delta_t": torch.ones(1, 4),
    }
    stats = clinical_prediction_loss_details(
        model, batch, states, horizon=3, decay=0.5
    )
    assert math.isclose(stats["per_horizon_loss"][1], 1.0, rel_tol=1e-5)
    assert math.isclose(stats["per_horizon_loss"][2], 4.0, rel_tol=1e-5)
    assert math.isclose(stats["per_horizon_loss"][3], 9.0, rel_tol=1e-5)
    # weights 1, 0.5, 0.25 → (1 + 2 + 2.25) / 1.75 = 5.25/1.75 = 3
    expected = (1.0 * 1.0 + 0.5 * 4.0 + 0.25 * 9.0) / (1.0 + 0.5 + 0.25)
    assert math.isclose(stats["total_loss"].item(), expected, rel_tol=1e-5)
    assert stats["effective_weights"] == {1: 1.0, 2: 0.5, 3: 0.25}


def test_padding_excluded():
    """TEST-04: Padding visits do not enter clinical loss."""
    model = Toy()
    model.scale = nn.Parameter(torch.tensor(1.0))
    states = torch.tensor([[[0.0, 0.0], [10.0, 10.0], [99.0, 99.0]]])
    batch = {
        "pad_mask": torch.tensor([[True, True, False]]),
        "features": torch.tensor([[[0.0, 0.0], [1.0, 1.0], [99.0, 99.0]]]),
        "missing": torch.zeros(1, 3, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 3, 1),
        "delta_t": torch.ones(1, 3),
    }
    # Only origin t0 → t1 is valid; mse = (0-1)^2 = 1
    loss = clinical_prediction_loss(model, batch, states, horizon=1)
    assert math.isclose(loss.item(), 1.0, rel_tol=1e-5)


def test_short_sequence_no_targets():
    """TEST-05: Short / empty targets yield zero loss."""
    model = Toy()
    states = torch.ones(1, 1, 2)
    batch = {
        "pad_mask": torch.tensor([[True]]),
        "features": torch.ones(1, 1, 2),
        "missing": torch.zeros(1, 1, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 1, 1),
        "delta_t": torch.ones(1, 1),
    }
    loss = clinical_prediction_loss(model, batch, states, horizon=3)
    assert loss.item() == 0.0


def test_huber_differs_from_mse():
    """TEST-07: Huber vs MSE diverge on large residuals."""
    model = Toy()
    model.scale = nn.Parameter(torch.tensor(1.0))
    states = torch.zeros(1, 2, 2)
    batch = {
        "pad_mask": torch.tensor([[True, True]]),
        "features": torch.tensor([[[0.0, 0.0], [5.0, 5.0]]]),
        "missing": torch.zeros(1, 2, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 2, 1),
        "delta_t": torch.ones(1, 2),
    }
    mse = clinical_prediction_loss(
        model, batch, states, horizon=1, loss_type="mse"
    )
    huber = clinical_prediction_loss(
        model,
        batch,
        states,
        horizon=1,
        loss_type="huber",
        huber_delta=1.0,
    )
    assert mse.item() > huber.item()


def test_observation_stays_frozen():
    """TEST-09: Observation params receive no gradients."""
    model = Toy()
    batch, states = _batch_states()
    for p in model.observation.parameters():
        p.requires_grad_(False)
    loss = clinical_prediction_loss(model, batch, states, horizon=1)
    loss.backward()
    assert model.observation.reconstructor.weight.grad is None
    assert model.scale.grad is not None


def test_finite_loss():
    """TEST-10: Loss remains finite."""
    model = Toy()
    batch, states = _batch_states()
    loss = clinical_prediction_loss(model, batch, states, horizon=2)
    assert torch.isfinite(loss)


def test_pool_independent_of_batching():
    """TEST-12: Pooled validation equals concatenating batches."""
    stats_a = {
        "per_horizon_sse": {1: 4.0, 2: 0.0},
        "per_horizon_count": {1: 2, 2: 0},
    }
    stats_b = {
        "per_horizon_sse": {1: 12.0, 2: 8.0},
        "per_horizon_count": {1: 2, 2: 2},
    }
    pooled = pool_clinical_horizon_stats(
        [stats_a, stats_b], horizon=2, decay=0.5
    )
    # H1 mean=16/4=4; H2 mean=8/2=4; weighted (4 + 0.5*4)/1.5 = 4
    assert math.isclose(pooled["total_loss"], 4.0, rel_tol=1e-6)
    assert pooled["per_horizon_count"][1] == 4
    assert pooled["per_horizon_count"][2] == 2


def test_clinical_decay_rejects_above_one():
    model = Toy()
    batch, states = _batch_states()
    try:
        clinical_prediction_loss(model, batch, states, horizon=2, decay=1.5)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "clinical decay" in str(exc).lower()


def test_clinical_decay_zero_keeps_only_t1():
    """decay=0 → w(1)=1, w(h>1)=0; only T+1 enters the average."""
    model = Toy()
    model.scale = nn.Parameter(torch.tensor(1.0))
    states = torch.zeros(1, 4, 2)
    states[0, 0] = torch.tensor([0.0, 0.0])
    states[0, 1] = torch.tensor([1.0, 1.0])
    states[0, 2] = torch.tensor([2.0, 2.0])
    states[0, 3] = torch.tensor([3.0, 3.0])
    batch = {
        "pad_mask": torch.tensor([[True, True, True, True]]),
        "features": states.clone(),
        "missing": torch.zeros(1, 4, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 4, 1),
        "delta_t": torch.ones(1, 4),
    }
    stats = clinical_prediction_loss_details(
        model, batch, states, horizon=3, decay=0.0
    )
    assert stats["effective_horizons"] == [1]
    assert stats["effective_weights"] == {1: 1.0}
    assert stats["per_horizon_loss"][2] is None
    assert math.isclose(stats["total_loss"].item(), 1.0, rel_tol=1e-5)


def test_clinical_decay_one_equal_weights():
    model = Toy()
    model.scale = nn.Parameter(torch.tensor(1.0))
    states = torch.zeros(1, 4, 2)
    states[0, 0] = torch.tensor([0.0, 0.0])
    states[0, 1] = torch.tensor([1.0, 1.0])
    states[0, 2] = torch.tensor([2.0, 2.0])
    states[0, 3] = torch.tensor([3.0, 3.0])
    batch = {
        "pad_mask": torch.tensor([[True, True, True, True]]),
        "features": states.clone(),
        "missing": torch.zeros(1, 4, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 4, 1),
        "delta_t": torch.ones(1, 4),
    }
    stats = clinical_prediction_loss_details(
        model, batch, states, horizon=3, decay=1.0
    )
    assert stats["effective_weights"] == {1: 1.0, 2: 1.0, 3: 1.0}
    expected = (1.0 + 4.0 + 9.0) / 3.0
    assert math.isclose(stats["total_loss"].item(), expected, rel_tol=1e-5)


def test_clinical_control():
    algorithm = {"type": "mlp"}
    a = experiment_fingerprints({}, {}, algorithm)
    b = experiment_fingerprints({"clinical_weight": 0.0}, {}, algorithm)
    c = experiment_fingerprints({"clinical_weight": 0.1}, {}, algorithm)
    assert a["control_id"] == b["control_id"] != c["control_id"]
    assert a["protocol_id"] == c["protocol_id"]
