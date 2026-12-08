import torch
from packages.world_model.dynamics import build_dynamics
from packages.world_model.hybrid_dynamics import HybridDynamics
from packages.world_model.probabilistic_state import GaussianStateTransition

def test_multiscale():
    model = build_dynamics(8, 2, 16, config={"type":"multiscale"})
    z = torch.randn(2,3,8)
    a = torch.randn(2,3,2)
    dt = torch.tensor([[0.,7.,30.],[1.,0.,180.]])
    out = model(z,a,dt)
    assert out.shape == z.shape
    torch.testing.assert_close(out[dt==0],z[dt==0])
    out.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_hybrid_explicit_event():
    model = HybridDynamics(8,2,16)
    z,a = torch.randn(2,8),torch.zeros(2,2)
    dt = torch.zeros(2)
    torch.testing.assert_close(model(z,a,dt,event=a),z)
    assert model(z,a,dt,event=torch.ones_like(a)).shape == z.shape

def test_gaussian_likelihood():
    model = GaussianStateTransition(8,2,16)
    z,a = torch.randn(2,8),torch.zeros(2,2)
    dt = torch.ones(2)*30
    dist = model.distribution(z,a,dt)
    assert (dist.scale > 0).all()
    loss = model.nll(z,a,dt,z)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
