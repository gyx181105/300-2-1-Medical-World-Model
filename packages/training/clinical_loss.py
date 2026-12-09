"""Multi-step clinical supervision through the frozen observation decoder.

Prediction horizons are visit counts (T+1 … T+H), not calendar days.
Future clinical observations are supervision targets only — never model inputs.
Future treatment and Δt follow the existing conditional rollout protocol.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _elementwise_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str,
    huber_delta: float,
) -> torch.Tensor:
    if loss_type == "mse":
        return (predicted - target).square()
    if loss_type == "huber":
        return F.huber_loss(
            predicted,
            target,
            delta=huber_delta,
            reduction="none",
        )
    raise ValueError(f"unsupported clinical_loss_type: {loss_type}")


def clinical_prediction_loss_details(
    model,
    batch,
    states,
    *,
    horizon: int = 1,
    decay: float = 0.5,
    loss_type: str = "mse",
    huber_delta: float = 1.0,
) -> dict[str, Any]:
    """Multi-step clinical loss with per-horizon statistics.

    Returns a differentiable ``total_loss`` plus detached bookkeeping fields.
    Horizons without observed targets (or with non-positive weight) are excluded
    from the weighted average denominator.
    """
    if horizon < 1:
        raise ValueError("clinical horizon must be >= 1")
    if not torch.isfinite(torch.as_tensor(decay)) or decay < 0:
        raise ValueError("clinical decay must be finite and nonnegative")
    if loss_type not in {"mse", "huber"}:
        raise ValueError(f"unsupported clinical_loss_type: {loss_type}")
    if not torch.isfinite(torch.as_tensor(huber_delta)) or huber_delta <= 0:
        raise ValueError("huber_delta must be finite and positive")

    length = states.shape[1]
    available = min(horizon, max(0, length - 1))
    zero = states.new_zeros(())

    per_horizon_loss: dict[int, float | None] = {
        h: None for h in range(1, horizon + 1)
    }
    per_horizon_count: dict[int, int] = {h: 0 for h in range(1, horizon + 1)}
    per_horizon_sse: dict[int, float] = {h: 0.0 for h in range(1, horizon + 1)}
    effective_horizons: list[int] = []
    effective_weights: dict[int, float] = {}

    if available < 1:
        return {
            "total_loss": zero,
            "per_horizon_loss": per_horizon_loss,
            "per_horizon_count": per_horizon_count,
            "per_horizon_sse": per_horizon_sse,
            "effective_horizons": effective_horizons,
            "effective_weights": effective_weights,
        }

    # Progressive rollout: reuse T+h prediction when advancing to T+(h+1).
    count = length - 1
    prediction = states[:, :count]
    pad = batch["pad_mask"].bool()
    valid = pad[:, :count]

    weighted_sum = zero
    weight_sum = 0.0
    graph_anchor = zero

    for step in range(1, available + 1):
        n = length - step
        prediction = prediction[:, :n]
        valid = valid[:, :n]

        action = batch["treatment"][:, step - 1 : step - 1 + n]
        dt = batch["delta_t"][:, step : step + n]
        prediction = model.predict_step(prediction, action, dt)
        valid = valid & pad[:, step : step + n]
        graph_anchor = graph_anchor + prediction.sum() * 0.0

        weight = float(decay ** (step - 1))
        if weight <= 0 or not valid.any():
            continue

        if not valid.any():
            continue

        # Index valid windows first so padded / missing NaNs never enter the graph.
        decoded = model.observation.reconstructor(prediction[valid])
        target = batch["features"][:, step : step + n][valid]
        observed = ~batch["missing"][:, step : step + n][valid].bool()
        if not observed.any():
            continue

        selected = _elementwise_loss(
            decoded[observed],
            target[observed],
            loss_type=loss_type,
            huber_delta=huber_delta,
        )
        step_loss = selected.mean()
        step_count = int(observed.sum().item())
        step_sse = float(selected.detach().sum().item())

        per_horizon_loss[step] = float(step_loss.detach().item())
        per_horizon_count[step] = step_count
        per_horizon_sse[step] = step_sse
        effective_horizons.append(step)
        effective_weights[step] = weight

        weighted_sum = weighted_sum + weight * step_loss
        weight_sum += weight

    if weight_sum <= 0:
        total_loss = graph_anchor
    else:
        total_loss = weighted_sum / weight_sum

    return {
        "total_loss": total_loss,
        "per_horizon_loss": per_horizon_loss,
        "per_horizon_count": per_horizon_count,
        "per_horizon_sse": per_horizon_sse,
        "effective_horizons": effective_horizons,
        "effective_weights": effective_weights,
    }


def clinical_prediction_loss(
    model,
    batch,
    states,
    horizon: int = 1,
    decay: float = 0.5,
    loss_type: str = "mse",
    huber_delta: float = 1.0,
):
    """Backward-compatible clinical loss (returns a scalar Tensor)."""
    return clinical_prediction_loss_details(
        model,
        batch,
        states,
        horizon=horizon,
        decay=decay,
        loss_type=loss_type,
        huber_delta=huber_delta,
    )["total_loss"]


def pool_clinical_horizon_stats(
    batch_stats: list[dict[str, Any]],
    *,
    horizon: int,
    decay: float,
) -> dict[str, Any]:
    """Pool per-batch clinical stats into a dataset-level multi-step loss.

    Uses global SSE / count per horizon so validation is independent of batching.
    """
    sse = {h: 0.0 for h in range(1, horizon + 1)}
    count = {h: 0 for h in range(1, horizon + 1)}
    for stats in batch_stats:
        for h in range(1, horizon + 1):
            sse[h] += float(stats["per_horizon_sse"].get(h, 0.0))
            count[h] += int(stats["per_horizon_count"].get(h, 0))

    per_horizon_loss: dict[int, float | None] = {}
    effective_horizons: list[int] = []
    effective_weights: dict[int, float] = {}
    weighted_sum = 0.0
    weight_sum = 0.0

    for h in range(1, horizon + 1):
        weight = float(decay ** (h - 1))
        if count[h] > 0 and weight > 0:
            loss_h = sse[h] / count[h]
            per_horizon_loss[h] = loss_h
            effective_horizons.append(h)
            effective_weights[h] = weight
            weighted_sum += weight * loss_h
            weight_sum += weight
        else:
            per_horizon_loss[h] = None

    total = weighted_sum / weight_sum if weight_sum > 0 else 0.0
    return {
        "total_loss": total,
        "per_horizon_loss": per_horizon_loss,
        "per_horizon_count": count,
        "per_horizon_sse": sse,
        "effective_horizons": effective_horizons,
        "effective_weights": effective_weights,
    }
