import pytest
import torch
from torch import nn

from packages.training.time_consistency import evaluate_time_consistency


class ToyDynamics(nn.Module):
    def __init__(self, nonlinear=False):
        super().__init__()
        self.nonlinear = nonlinear

    def encode_states(self, batch):
        return batch["features"]

    def predict_step(self, z, a, dt):
        return z + a * (dt.unsqueeze(-1) / 30) ** (2 if self.nonlinear else 1)


def batch():
    return {"features": torch.zeros(1, 4, 2),
            "treatment": torch.ones(1, 4, 2),
            "pad_mask": torch.tensor([[True, True, True, False]])}


def test_consistent_linear_flow():
    result = evaluate_time_consistency(ToyDynamics(), [batch()], "cpu")
    assert result["origins"] == 2
    assert result["zero_time_mse"] == 0
    assert all(s["mse"] < 1e-12 for s in result["scenarios"])


def test_inconsistent_flow():
    result = evaluate_time_consistency(ToyDynamics(True), [batch()], "cpu")
    assert result["zero_time_mse"] == 0
    assert result["scenarios"][1]["mse"] == pytest.approx(36)


def test_empty_origins():
    b = batch()
    b["pad_mask"].zero_()
    with pytest.raises(ValueError):
        evaluate_time_consistency(ToyDynamics(), [b], "cpu")
