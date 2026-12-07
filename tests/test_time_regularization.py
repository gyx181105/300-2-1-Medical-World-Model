import torch
from packages.training.time_regularization import time_regularization


class Toy(torch.nn.Module):
    def __init__(self, power):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.power = power

    def predict_step(self, z, a, dt):
        return z + self.scale * a * (dt[:, None] / 30) ** self.power


def test_temporal_composition_and_gradient():
    states = torch.zeros(1, 3, 1)
    batch = {"pad_mask": torch.tensor([[True, True, False]]),
             "treatment": torch.ones(1, 3, 1),
             "delta_t": torch.tensor([[0., 30., 999.]])}
    assert time_regularization(Toy(1), batch, states).item() == 0
    model = Toy(2)
    loss = time_regularization(model, batch, states)
    assert loss.item() == .25
    loss.backward()
    assert model.scale.grad.item() == .5
