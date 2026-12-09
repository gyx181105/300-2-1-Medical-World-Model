"""TEST-06: Future clinical observations must not enter dynamics inputs."""

import torch
from torch import nn

from packages.training.clinical_loss import clinical_prediction_loss


class RecordingToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.observation = nn.Module()
        self.observation.reconstructor = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.observation.reconstructor.weight.copy_(torch.eye(2))
        self.observation.requires_grad_(False)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.seen_states = []

    def predict_step(self, state, action, dt):
        self.seen_states.append(state.detach().clone())
        return state * self.scale


def test_no_future_observation_leak_into_rollout():
    model = RecordingToy()
    # Poison future clinical features with extreme values.
    features = torch.tensor(
        [[[0.0, 0.0], [1.0, 1.0], [1e6, 1e6], [1e6, 1e6]]]
    )
    states = torch.tensor(
        [[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]
    )
    batch = {
        "pad_mask": torch.tensor([[True, True, True, True]]),
        "features": features,
        "missing": torch.zeros(1, 4, 2, dtype=torch.bool),
        "treatment": torch.zeros(1, 4, 1),
        "delta_t": torch.ones(1, 4),
    }
    loss = clinical_prediction_loss(model, batch, states, horizon=3, decay=0.5)
    assert torch.isfinite(loss)
    # Rollout inputs are latent states / treatment / dt only — never features.
    # Predicted states remain finite and not equal to poisoned feature magnitudes.
    for seen in model.seen_states:
        assert torch.isfinite(seen).all()
        assert seen.abs().max().item() < 100.0
