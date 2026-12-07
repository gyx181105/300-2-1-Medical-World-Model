import pytest
import torch
from torch import nn
from packages.world_model.dynamics import build_dynamics


def test_rk4_linear_field():
    model = build_dynamics(1, 1, config={"type": "neural_ode", "step_days": 3})
    model.net = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.net.weight.copy_(torch.tensor([[1., 0.]]))
    z = torch.ones(2, 2, 1)
    a = torch.zeros_like(z)
    dt = torch.tensor([[0., 30.], [15., 60.]])
    result = model(z, a, dt)
    torch.testing.assert_close(result.squeeze(-1), torch.exp(dt / 30), rtol=2e-5, atol=2e-5)
    assert result[0, 0].item() == 1.
    result.sum().backward()
    assert torch.isfinite(model.net.weight.grad).all()
    assert model.net.weight.grad.abs().sum() > 0


def test_invalid_intervals():
    model = build_dynamics(2, 1, config={"type": "neural_ode"})
    for days in (-1., float("nan"), float("inf"), 30.*513):
        with pytest.raises(ValueError):
            model(torch.ones(1, 2), torch.zeros(1, 1), torch.tensor([days]))
    with pytest.raises(ValueError):
        build_dynamics(2, 1, config={"type": "neural_ode", "step_days": 0})


def test_checkpoint_roundtrip():
    config = {"type": "neural_ode", "step_days": 15}
    a = build_dynamics(4, 2, config=config)
    b = build_dynamics(4, 2, config=config)
    b.load_state_dict(a.state_dict(), strict=True)
    z, action, dt = torch.randn(3, 4), torch.randn(3, 2), torch.tensor([0., 15., 90.])
    torch.testing.assert_close(a(z, action, dt), b(z, action, dt))
