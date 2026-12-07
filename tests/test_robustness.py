import pytest
import torch
from packages.training.robustness import corrupt_batch, evaluate_missingness

def batch():
    return dict(features=torch.ones(2,4,10),missing=torch.zeros(2,4,10,dtype=torch.bool),
                pad_mask=torch.tensor([[1,1,1,1],[1,1,1,0]],dtype=torch.bool),
                patient_ids=["a","b"])

def test_zero():
    b=batch()
    c,n,d=corrupt_batch(b,0)
    assert n==0 and d==70
    assert torch.equal(c["features"],b["features"])

def test_full_and_immutable():
    b=batch()
    c,n,d=corrupt_batch(b,1)
    assert n==d==70
    assert c["missing"][0].all()
    assert not c["missing"][1,-1].any()
    assert b["features"].eq(1).all() and not b["missing"].any()

def test_nested():
    b=batch()
    a,_,_=corrupt_batch(b,.2)
    c,_,_=corrupt_batch(b,.7)
    assert not (a["missing"] & ~c["missing"]).any()

def test_existing_missing():
    b=batch()
    b["missing"][0,0,0]=True
    _,n,d=corrupt_batch(b,1)
    assert n==d==69

def test_invalid_rate():
    with pytest.raises(ValueError):
        corrupt_batch(batch(),1.1)

def test_patient_order():
    b=batch()
    c,_,_=corrupt_batch(b,.5)
    rev={k:v.flip(0) if isinstance(v,torch.Tensor) else v[::-1] for k,v in b.items()}
    d,_,_=corrupt_batch(rev,.5)
    assert torch.equal(c["missing"],d["missing"].flip(0))

class Fake:
    max_horizon=2
    def __init__(self):
        self.world_model=self
        self.dynamics=self
    def eval(self): return self
    def encode_states(self,b): return b["features"]
    def predict_windows(self,b,s,h):
        mean=s[:,:-h]
        return dict(mean=mean,variance=torch.ones_like(mean))

def test_original_targets_retained():
    report=evaluate_missingness(Fake(),[batch()],"cpu",rates=(0,1))
    a,b=report["scenarios"]
    assert a["metrics"]["overall"]["count"]==b["metrics"]["overall"]["count"]==80
    assert a["metrics"]["overall"]["mse"]==0
    assert b["metrics"]["overall"]["mse"]==1

def test_feature_mask():
    from packages.training.robustness import mask_feature
    b=batch()
    c,n,d=mask_feature(b,"afp")
    assert n==7 and d==70
    assert c["features"][0,:,0].eq(0).all()
    assert c["features"][...,1:].eq(1).all()
    assert not b["missing"].any()

def test_feature_matrix():
    report=evaluate_missingness(Fake(),[batch()],"cpu",features=True)
    assert len(report["scenarios"])==11
    assert report["task"]=="MWM-B-05B"
    row=report["scenarios"][1]
    assert row["masked_feature"]=="afp"
    assert row["metrics"]["overall"]["count"]==80
    assert row["feature_mse_delta"]["afp"]==1
    assert row["feature_mse_delta"]["alt"]==0
