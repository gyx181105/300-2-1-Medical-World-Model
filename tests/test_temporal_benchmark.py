import pytest
import torch

from packages.training.time_consistency import evaluate_time_consistency


class Flow:
    def eval(self):
        return self

    def encode_states(self, batch):
        return batch["states"]

    def predict_step(self, z, a, dt):
        return z + dt.unsqueeze(-1) * a


class NonIdentity(Flow):
    def predict_step(self, z, a, dt):
        return super().predict_step(z, a, dt) + 1


def batch():
    return {"states": torch.zeros(1, 3, 2),
            "treatment": torch.ones(1, 3, 2),
            "pad_mask": torch.tensor([[True, True, False]])}


def test_exact_flow():
    result = evaluate_time_consistency(Flow(), [batch()], "cpu")
    assert result["origins"] == 1
    assert result["zero_time_mse"] == 0
    assert all(s["mse"] == 0 for s in result["scenarios"])


def test_nonidentity_detected():
    result = evaluate_time_consistency(NonIdentity(), [batch()], "cpu")
    assert result["zero_time_mse"] == 1
    assert all(s["mse"] == 4 for s in result["scenarios"])


def test_invalid_substeps():
    with pytest.raises(ValueError):
        evaluate_time_consistency(Flow(), [batch()], "cpu", steps=1)
