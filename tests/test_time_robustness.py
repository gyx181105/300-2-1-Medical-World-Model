import torch
import pytest
from types import SimpleNamespace
from packages.training.time_robustness import elapsed_days,time_groups,evaluate_time

def test_elapsed():
    dt=torch.tensor([[0.,30.,60.,120.]])
    assert elapsed_days(dt,2).tolist()==[[90.,180.]]

def test_boundaries():
    assert time_groups(torch.tensor([1.,30.,31.,90.,91.,180.,181.,365.,366.])).tolist()==[0,0,1,1,2,2,3,3,4]

def test_invalid_horizon():
    with pytest.raises(ValueError):
        elapsed_days(torch.zeros(1,2),2)

class Fake:
    max_horizon=2
    world_model=SimpleNamespace(dynamics=SimpleNamespace(encode_states=lambda b:b["features"]))
    def eval(self): return self
    def predict_windows(self,b,states,h):
        target=b["features"][:,h:]
        return dict(mean=target+1,variance=torch.ones_like(target),target=target,
                    observed=~b["missing"][:,h:] & b["pad_mask"][:,h:].unsqueeze(-1))

def test_partition_and_empty_groups():
    b=dict(features=torch.ones(1,4,10),missing=torch.zeros(1,4,10,dtype=torch.bool),
           pad_mask=torch.ones(1,4,dtype=torch.bool),delta_t=torch.tensor([[0.,30.,60.,120.]]),
           patient_ids=["a"])
    report=evaluate_time(Fake(),[b],"cpu")
    assert report["total_targets"]==50
    rows=report["scenarios"]
    assert [r["windows"] for r in rows]==[1,2,2,0,0]
    assert rows[3]["metrics"] is None
    assert rows[0]["metrics"]["overall"]["mse"]==1
    assert rows[0]["persistence_mse"]==0
    assert sum(r["metrics"]["overall"]["count"] for r in rows if r["metrics"])==50
