import pytest
import torch

from packages.data.dataset import FEATURE_DIM, TREATMENT_DIM
from packages.training.clinical_loss import clinical_prediction_loss
from packages.world_model.observation import ObservationModel
from packages.world_model.dynamics_model import DynamicsModel


def make_case():
    torch.manual_seed(42)
    model = DynamicsModel(
        ObservationModel(hidden_dim=16, latent_dim=8, dropout=0.0),
        hidden_dim=16, dynamics_config={"type": "residual"},
    )
    model.train()
    batch = {
        "features": torch.randn(2, 3, FEATURE_DIM),
        "missing": torch.zeros(2, 3, FEATURE_DIM, dtype=torch.bool),
        "pad_mask": torch.tensor([[True, True, True], [True, True, False]]),
        "delta_t": torch.tensor([[0., 30., 45.], [0., 20., 0.]]),
        "treatment": torch.zeros(2, 3, TREATMENT_DIM),
    }
    return model, batch


def test_clinical_loss_updates_only_dynamics():
    model, batch = make_case()
    states = model.encode_states(batch)
    assert not states.requires_grad
    assert not model.observation.training
    before = [p.detach().clone() for p in model.observation.parameters()]
    optimizer = torch.optim.SGD(model.dynamics.parameters(), lr=0.01)
    loss = clinical_prediction_loss(model, batch, states)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.dynamics.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    assert all(p.grad is None for p in model.observation.parameters())
    dynamics_before = [p.detach().clone() for p in model.dynamics.parameters()]
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(model.dynamics.parameters(), dynamics_before))
    for p, old in zip(model.observation.parameters(), before):
        torch.testing.assert_close(p, old, rtol=0, atol=0)


def test_missing_and_padding_targets_do_not_affect_loss():
    model, batch = make_case()
    batch["missing"][0, 1, 0] = True
    states = model.encode_states(batch)
    original = clinical_prediction_loss(model, batch, states)
    changed = dict(batch, features=batch["features"].clone())
    changed["features"][0, 1, 0] = float("nan")
    changed["features"][1, 2] = float("nan")
    torch.testing.assert_close(clinical_prediction_loss(model, changed, states), original)


def test_no_observed_targets_returns_differentiable_zero():
    model, batch = make_case()
    states = model.encode_states(batch)
    batch["missing"][:, 1:] = True
    loss = clinical_prediction_loss(model, batch, states)
    assert loss.item() == 0.0
    loss.backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0
               for p in model.dynamics.parameters())
