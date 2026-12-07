import torch
from torch import nn
from packages.training.clinical_loss import clinical_prediction_loss
from apps.back.routes.training_runs import experiment_fingerprints


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.observation = nn.Module()
        self.observation.reconstructor = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.observation.reconstructor.weight.copy_(torch.eye(2))
        self.observation.requires_grad_(False)
        self.scale = nn.Parameter(torch.tensor(2.))

    def predict_windows(self, batch, states, horizon):
        return {"prediction": states[:, :-1] * self.scale,
                "valid": batch["pad_mask"][:, :-1] & batch["pad_mask"][:, 1:]}


def test_mask_and_gradient():
    model = Toy()
    states = torch.ones(1, 3, 2)
    batch = {"pad_mask": torch.tensor([[True, True, False]]),
             "features": torch.tensor([[[0., 0.], [1., float("nan")], [999., 999.]]]),
             "missing": torch.tensor([[[False, False], [False, True], [False, False]]])}
    loss = clinical_prediction_loss(model, batch, states)
    assert loss.item() == 1.
    loss.backward()
    assert model.scale.grad.item() == 2.
    assert model.observation.reconstructor.weight.grad is None
    batch["missing"][:] = True
    assert clinical_prediction_loss(model, batch, states).item() == 0.


def test_clinical_control():
    algorithm = {"type": "mlp"}
    a = experiment_fingerprints({}, {}, algorithm)
    b = experiment_fingerprints({"clinical_weight": 0.0}, {}, algorithm)
    c = experiment_fingerprints({"clinical_weight": .1}, {}, algorithm)
    assert a["control_id"] == b["control_id"] != c["control_id"]
    assert a["protocol_id"] == c["protocol_id"]
