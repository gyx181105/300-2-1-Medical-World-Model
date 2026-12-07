import torch
from packages.world_model.dynamics_model import DynamicsModel
from packages.world_model.observation import ObservationModel


def test_alignment_preserves_actions_and_masks_padding():
    actions = torch.arange(80, dtype=torch.float32).reshape(2, 4, 10)
    batch = {"treatment": actions.clone(),
             "pad_mask": torch.tensor([[True, True, True, True],
                                       [True, True, False, False]])}
    aligned = DynamicsModel.align_history(batch)
    assert torch.equal(batch["treatment"], actions)
    assert torch.equal(aligned["treatment"][:, 0], torch.zeros(2, 10))
    assert torch.equal(aligned["treatment"][0, 1:], actions[0, :-1])
    assert torch.equal(aligned["treatment"][1, 1], actions[1, 0])
    assert not aligned["treatment"][1, 2:].any()


def test_current_action_cannot_change_current_encoded_state():
    model = ObservationModel(dropout=0.0).eval()
    batch = {"features": torch.randn(1, 3, 10),
             "missing": torch.zeros(1, 3, 10, dtype=torch.bool),
             "pad_mask": torch.ones(1, 3, dtype=torch.bool),
             "delta_t": torch.tensor([[0., 30., 45.]]),
             "treatment": torch.zeros(1, 3, 10)}
    changed = dict(batch, treatment=batch["treatment"].clone())
    changed["treatment"][:, 1, :] = 1.
    with torch.no_grad():
        first = model.encode(DynamicsModel.align_history(batch))
        second = model.encode(DynamicsModel.align_history(changed))
    torch.testing.assert_close(first[:, :2], second[:, :2])
