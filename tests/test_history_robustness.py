import torch
import pytest
from packages.training.history_robustness import truncate_history,evaluate_history

def batch():
    return dict(features=torch.ones(2,10,10),missing=torch.zeros(2,10,10,dtype=torch.bool),
                pad_mask=torch.ones(2,10,dtype=torch.bool),treatment=torch.zeros(2,10,10),
                delta_t=torch.ones(2,10)*30,patient_ids=["a","b"])

def test_truncate():
    b=batch()
    c=truncate_history(b,3)
    assert c["features"].shape==(2,3,10)
    assert c["delta_t"][:,0].eq(0).all()
    assert c["delta_t"][:,1:].eq(30).all()
    assert b["delta_t"].eq(30).all()

def test_invalid_length():
    with pytest.raises(ValueError):
        truncate_history(batch(),0)

class Fake:
    max_horizon=2
    def eval(self): return self
    def forecast(self,history,actions,dt):
        mean=history["features"][:,-1:].expand(-1,actions.shape[1],-1)
        return dict(mean=mean,variance=torch.ones_like(mean))

def test_paired():
    r=evaluate_history(Fake(),[batch()],"cpu")
    assert r["eligible_origins"]==4
    assert [x["history_visits"] for x in r["scenarios"]]==[1,2,3,5,8]
    assert all(x["metrics"]["overall"]["count"]==60 for x in r["scenarios"])
    assert all(x["metrics"]["overall"]["mse"]==0 for x in r["scenarios"])
