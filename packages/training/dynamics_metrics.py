
"""
MWM-D 独立评估。

Persistence Baseline:
    假设未来隐状态保持不变。

评估每个有效起点的连续多步预测，
按有效预测窗口数量进行加权。
"""

import math

import torch
import torch.nn.functional as F

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)


@torch.no_grad()
def evaluate_dynamics(
    model,
    loader,
    device,
    normalizer,
    max_horizon=5,
):

    model.eval()

    statistics = {
        horizon: {
            "squared_error": 0.0,
            "baseline_error": 0.0,
            "cosine_sum": 0.0,
            "count": 0,
        }
        for horizon in range(
            1,
            max_horizon + 1,
        )
    }

    feature_dim = len(
        CLINICAL_FEATURE_KEYS
    )

    clinical = {}
    for horizon in statistics:
        clinical_squared = torch.zeros(
            feature_dim,
            dtype=torch.float64,
        )
    
        clinical_absolute = torch.zeros_like(
            clinical_squared
        )
    
        clinical_raw_squared = torch.zeros_like(
            clinical_squared
        )
    
        clinical_baseline = torch.zeros_like(
            clinical_squared
        )
    
        clinical_count = torch.zeros_like(
            clinical_squared
        )
    
        raw_baseline_absolute = torch.zeros_like(clinical_squared)
        raw_bias = torch.zeros_like(clinical_squared)
        target_mean = torch.zeros_like(clinical_squared)
        target_m2 = torch.zeros_like(clinical_squared)
        clinical[horizon] = (clinical_squared, clinical_absolute, clinical_raw_squared, clinical_baseline, clinical_count, raw_baseline_absolute, raw_bias, target_mean, target_m2)

    persistence = {h: torch.zeros((5, feature_dim), dtype=torch.float64) for h in statistics}

    for batch in loader:

        batch = {
            key: (
                value.to(device)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in batch.items()
        }

        # Carry forward only observations available at each forecast origin.
        x = batch['features'].cpu()
        seen = (~batch['missing'].bool() & batch['pad_mask'].bool().unsqueeze(-1)).cpu()
        last = torch.zeros_like(x[:, 0])
        known = torch.zeros_like(seen[:, 0])
        values, masks = [], []
        for t in range(x.shape[1]):
            last = torch.where(seen[:, t], x[:, t], last)
            known = known | seen[:, t]
            values.append(last)
            masks.append(known)
        carried = torch.stack(values, dim=1)
        available = torch.stack(masks, dim=1)
        states = model.encode_states(batch)

        available_steps = min(
            max_horizon,
            states.shape[1] - 1,
        )

        for horizon in range(
            1,
            available_steps + 1,
        ):

            output = model.predict_windows(
                batch,
                states,
                horizon,
            )

            valid = output["valid"]

            if not valid.any():
                continue

            pred = output["prediction"][valid]
            target = output["target"][valid]
            initial = output["initial"][valid]

            count = int(valid.sum().item())

            stat = statistics[horizon]

            stat["squared_error"] += (
                (pred - target)
                .square()
                .mean(dim=-1)
                .sum()
                .item()
            )

            stat["baseline_error"] += (
                (initial - target)
                .square()
                .mean(dim=-1)
                .sum()
                .item()
            )

            stat["cosine_sum"] += (
                F.cosine_similarity(
                    pred,
                    target,
                    dim=-1,
                ).sum().item()
            )

            stat["count"] += count

            (clinical_squared, clinical_absolute, clinical_raw_squared, clinical_baseline, clinical_count, raw_baseline_absolute, raw_bias, target_mean, target_m2) = clinical[horizon]

            decoded = model.observation.reconstructor(
                output["prediction"]
            ).cpu()

            baseline_decoded = (
                model.observation.reconstructor(
                    output["initial"]
                ).cpu()
            )

            clinical_target = batch[
                "features"
            ][:, horizon:].cpu()

            observed = (
                valid.unsqueeze(-1)
                & ~batch["missing"][:, horizon:]
            ).cpu()

            difference = (
                decoded - clinical_target
            ).masked_fill(
                ~observed,
                0.0,
            ).double()

            clinical_squared += (
                difference.square()
                .sum(dim=(0, 1))
            )

            baseline_diff = (
                baseline_decoded - clinical_target
            ).masked_fill(
                ~observed,
                0.0,
            ).double()

            clinical_baseline += (
                baseline_diff.square()
                .sum(dim=(0, 1))
            )

            raw_prediction = (
                normalizer.inverse_transform(
                    decoded
                )
            )

            raw_target = (
                normalizer.inverse_transform(
                    clinical_target
                )
            )

            raw_difference = (
                raw_prediction - raw_target
            ).masked_fill(
                ~observed,
                0.0,
            ).double()

            clinical_absolute += (
                raw_difference.abs()
                .sum(dim=(0, 1))
            )

            clinical_raw_squared += (
                raw_difference.square()
                .sum(dim=(0, 1))
            )

            paired = observed & available[:, :-horizon]
            raw_carried = normalizer.inverse_transform(carried[:, :-horizon])
            base_error = (raw_carried - raw_target).masked_fill(~paired, 0).double()
            model_error = raw_difference.masked_fill(~paired, 0)
            persistence[horizon] += torch.stack([
                paired.sum(dim=(0, 1)).double(),
                base_error.abs().sum(dim=(0, 1)),
                model_error.abs().sum(dim=(0, 1)),
                base_error.square().sum(dim=(0, 1)),
                model_error.square().sum(dim=(0, 1)),
            ])
            raw_baseline = normalizer.inverse_transform(baseline_decoded)
            raw_baseline_absolute += (raw_baseline - raw_target).masked_fill(
                ~observed, 0.0).double().abs().sum(dim=(0, 1))
            raw_bias += raw_difference.sum(dim=(0, 1))
            # Stable pooled variance (Chan's parallel variance formula).
            for j in range(feature_dim):
                values = raw_target[..., j][observed[..., j]].double()
                n = values.numel()
                if n:
                    mean = values.mean()
                    old = clinical_count[j]
                    delta = mean - target_mean[j]
                    target_m2[j] += (values - mean).square().sum() + delta.square() * old * n / (old + n)
                    target_mean[j] += delta * n / (old + n)

            clinical_count += (
                observed.sum(dim=(0, 1))
                .double()
            )

    rollout = []

    for horizon, stat in statistics.items():

        count = stat["count"]

        if count == 0:
            continue

        mse = stat["squared_error"] / count

        baseline = (
            stat["baseline_error"] / count
        )

        rollout.append({
            "horizon": horizon,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "baseline_mse": baseline,
            "baseline_rmse": math.sqrt(baseline),
            "cosine_similarity": (
                stat["cosine_sum"] / count
            ),
            "improvement": (
                1 - mse / baseline
                if baseline > 0
                else None
            ),
            "count": count,
        })

    if not rollout:
        raise RuntimeError("没有有效评估样本")

    per_horizon_feature = {}
    for horizon in statistics:
        (clinical_squared, clinical_absolute, clinical_raw_squared, clinical_baseline, clinical_count, raw_baseline_absolute, raw_bias, target_mean, target_m2) = clinical[horizon]
        per_feature = {}
    
        for index, key in enumerate(
            CLINICAL_FEATURE_KEYS
        ):
    
            count = int(
                clinical_count[index].item()
            )
    
            n, base_abs, model_abs, base_sq, model_sq = persistence[horizon][:, index].tolist()
            per_feature[key] = {
                "persistence_count": int(n),
                "persistence_mae": base_abs / n if n else None,
                "paired_model_mae": model_abs / n if n else None,
                "persistence_rmse": math.sqrt(base_sq / n) if n else None,
                "paired_model_rmse": math.sqrt(model_sq / n) if n else None,
                "persistence_mae_improvement": 1 - model_abs / base_abs if n and base_abs > 0 else None,
                "count": count,
                "baseline_mae": raw_baseline_absolute[index].item() / count if count else None,
                "mae_improvement": 1 - clinical_absolute[index].item() / raw_baseline_absolute[index].item() if count and raw_baseline_absolute[index].item() > 0 else None,
                "bias": raw_bias[index].item() / count if count else None,
                "r2": 1 - clinical_raw_squared[index].item() / target_m2[index].item() if count > 1 and target_m2[index].item() > 0 else None,
                "normalized_rmse": (
                    math.sqrt(
                        clinical_squared[index].item()
                        / count
                    )
                    if count else None
                ),
                "baseline_rmse": (
                    math.sqrt(
                        clinical_baseline[index].item()
                        / count
                    )
                    if count else None
                ),
                "mae": (
                    clinical_absolute[index].item()
                    / count
                    if count else None
                ),
                "rmse": (
                    math.sqrt(
                        clinical_raw_squared[index].item()
                        / count
                    )
                    if count else None
                ),
            }
        per_horizon_feature[str(horizon)] = per_feature

    return {
        **rollout[0],
        "rollout": rollout,
        "per_feature": per_horizon_feature["1"],
        "per_horizon_feature": per_horizon_feature,
    }
