import pytest
import torch
from packages.training.gap_robustness import mask_trailing, evaluate_gaps

def batch():
    return dict(features=torch.ones(2,8,10),missing=torch.zeros(2,8,10,dtype=torch.bool),
                pad_mask=torch.ones(2,8,dtype=torch.bool), treatment=torch.zeros(2,8,10),
                delta_t=torch.ones(2,8)*30,patient_ids=["a","b"])

def test_mask_preserves_time_and_source():
    b=batch()
    c=mask_trailing(b,3)
    assert c["missing"][:,-3:].all()
    assert not c["missing"][:,:-3].any()
    assert c["features"][:,-3:].eq(0).all()
    assert b["features"].eq(1).all()
    assert torch.equal(c["delta_t"],b["delta_t"])
    assert torch.equal(c["treatment"],b["treatment"])

def test_invalid_gap():
    with pytest.raises(ValueError):
        mask_trailing(batch(),8)

class Fake:
    max_horizon=2
    def eval(self): return self
    def forecast(self,history,actions,dt):
        mean=history["features"][:,-1:].expand(-1,actions.shape[1],-1)
        return dict(mean=mean,variance=torch.ones_like(mean))

def test_paired_targets():
    report=evaluate_gaps(Fake(),[batch()],"cpu")
    assert report["eligible_origins"]==4
    assert report["eligible_patients"]==2
    for row in report["scenarios"]:
        assert row["metrics"]["overall"]["count"]==60
        assert row["metrics"]["overall"]["mse"]==(0 if row["gap_visits"]==0 else 1)
        assert row["persistence_mse"]==0

def test_no_earlier_observation():
    b=batch()
    b["missing"][:,:2]=True
    with pytest.raises(RuntimeError):
        evaluate_gaps(Fake(),[b],"cpu")
