import pytest
import torch
from packages.world_model.observation import ObservationModel
from packages.world_model.feature_time_embedding import FeatureTimeEmbedding

@pytest.mark.parametrize("kind", ["dual_axis_transformer", "multiscale_transformer"])
def test_causal_and_padding(kind):
    torch.manual_seed(7)
    model = ObservationModel(feature_dim=3, treatment_dim=2, hidden_dim=16,
                             latent_dim=8, dropout=0, encoder_config={"type": kind}).eval()
    batch = {"features": torch.randn(2,4,3), "missing": torch.zeros(2,4,3,dtype=torch.bool),
             "delta_t": torch.tensor([[0.,7.,30.,90.],[0.,3.,0.,0.]]),
             "pad_mask": torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.bool),
             "treatment": torch.zeros(2,4,2)}
    z = model.encode(batch)
    assert z.shape == (2,4,8)
    assert torch.isfinite(z).all()
    assert torch.count_nonzero(z[1,2:]) == 0
    changed = {**batch, "features": batch["features"].clone(), "delta_t": batch["delta_t"].clone()}
    changed["features"][:,2:] += 100
    changed["delta_t"][0,2:] += 100
    torch.testing.assert_close(z[:,:2], model.encode(changed)[:,:2])
    z.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

def test_feature_age():
    missing = torch.tensor([[[True,False],[False,True],[True,True]]])
    age, seen = FeatureTimeEmbedding.ages(missing, torch.tensor([[0.,3.,7.]]),
                                         torch.ones(1,3,dtype=torch.bool))
    torch.testing.assert_close(age, torch.tensor([[[0.,0.],[0.,3.],[7.,10.]]]))
    assert not seen[0,0,0]
