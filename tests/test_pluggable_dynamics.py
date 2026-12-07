import pytest
import torch

from packages.world_model.dynamics import LatentDynamics, build_dynamics


def test_legacy_compatibility():
    old = LatentDynamics(8, 3)
    new = build_dynamics(8, 3)
    new.load_state_dict(old.state_dict(), strict=True)
    z, a, t = torch.randn(2, 8), torch.randn(2, 3), torch.ones(2)
    torch.testing.assert_close(old(z, a, t), new(z, a, t))


@pytest.mark.parametrize("gate", ["linear", "log", "exponential"])
@pytest.mark.parametrize("shape", [(2,), (2, 4)])
def test_zero_time_and_gradient(gate, shape):
    model = build_dynamics(8, 3, config={"type": "time_gated_residual", "gate": gate})
    z = torch.randn(*shape, 8)
    a = torch.randn(*shape, 3)
    torch.testing.assert_close(model(z, a, torch.zeros(shape)), z, rtol=0, atol=0)
    out = model(z, a, torch.full(shape, 30.0))
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_residual():
    model = build_dynamics(8, 3, config={"type": "residual"})
    z, a, t = torch.randn(2, 8), torch.randn(2, 3), torch.ones(2)
    direct = LatentDynamics(8, 3)
    direct.load_state_dict(model.state_dict())
    torch.testing.assert_close(model(z, a, t), z + direct(z, a, t))


@pytest.mark.parametrize("config", [{"type": "unknown"}, {"type": "time_gated_residual", "tau_days": 0}, {"type": "time_gated_residual", "gate": "none"}])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        build_dynamics(8, 3, config=config)
