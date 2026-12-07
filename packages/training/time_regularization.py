"""Research-only fixed-action temporal composition regularization."""
import torch


def time_regularization(model, batch, states):
    """Compare one observed interval with two half intervals, without future observations.

    Both branches retain gradients. The supervised rollout objective remains
    necessary: a constant-state predictor also satisfies this constraint.
    """
    valid = batch["pad_mask"][:, :-1].bool() & batch["pad_mask"][:, 1:].bool()
    z = states[:, :-1][valid]
    a = batch["treatment"][:, :-1][valid]
    dt = batch["delta_t"][:, 1:][valid]
    if not z.numel():
        raise ValueError("no valid temporal transitions")
    direct = model.predict_step(z, a, dt)
    half = model.predict_step(z, a, dt / 2)
    composed = model.predict_step(half, a, dt / 2)
    return (direct - composed).square().mean()
