
"""
MWM-U V0.1 概率预测评估。

所有指标默认在标准化空间计算。
缺失值及 padding 不参与统计。

支持：
1. 整体概率预测指标。
2. 不同预测步长指标。
3. 不同临床特征指标。
4. 80%、90%、95% 区间覆盖率。


评估指标包括：
指标	含义	目标
MSE	点预测误差	与 MWM-J 一致
NLL	高斯负对数似然	越低越好
CRPS	概率分布预测误差	越低越好
PICP	预测区间实际覆盖率	接近名义覆盖率
MPIW	平均预测区间宽度	合理覆盖下尽量窄
ACE	绝对校准误差	接近0
Mean STD	平均预测标准差	诊断指标


"""

from __future__ import annotations

import math
from statistics import NormalDist

import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)


LEVELS = (0.80, 0.90, 0.95) #这是什么意思？


def gaussian_crps(
    mean: torch.Tensor, #均值
    std: torch.Tensor, #标准差
    target: torch.Tensor, #目标值
) -> torch.Tensor: #返回值是CRPS
    """
    高斯分布 CRPS 的解析计算。

    不需要进行随机采样。
    同时评价预测位置及分布宽度。
    """

    std = std.clamp_min(1e-8) #防止标准差为0

    z = (target - mean) / std #标准化

    pdf = (
        torch.exp(-0.5 * z.square())
        / math.sqrt(2.0 * math.pi)
    )

    cdf = 0.5 * (
        1.0 + torch.erf(
            z / math.sqrt(2.0)
        )
    )

    return std * (
        z * (2.0 * cdf - 1.0)
        + 2.0 * pdf
        - 1.0 / math.sqrt(math.pi)
    )


def probability_metrics(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
    observed: torch.Tensor,
) -> dict:
    """
    计算一组有效预测目标的概率指标。
    """

    observed = observed.bool() #布尔值

    # 转到 CPU float64 进行精确统计。
    mean = mean[observed].detach().cpu().double() #转成float64
    variance = variance[observed].detach().cpu().double() #转成float64
    target = target[observed].detach().cpu().double() #转成float64

    count = mean.numel() #数量

    if count == 0:
        return {"count": 0}

    if not all(
        torch.isfinite(x).all()
        for x in (mean, variance, target)
    ):
        raise RuntimeError("概率预测存在非有限值")

    if (variance <= 0).any():
        raise RuntimeError("预测方差必须为正")

    std = variance.sqrt()

    error = target - mean

    mse = error.square().mean().item()

    # 完整 Gaussian NLL，包含常数项。
    nll = 0.5 * (
        math.log(2.0 * math.pi)
        + variance.log()
        + error.square() / variance
    )

    crps = gaussian_crps(
        mean,
        std,
        target,
    )

    result = {
        "count": count,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "nll": nll.mean().item(),
        "crps": crps.mean().item(),
        "mean_std": std.mean().item(),
        "intervals": {},
    }

    # 分别计算三个名义覆盖率。
    for level in LEVELS:

        quantile = NormalDist().inv_cdf(
            (1.0 + level) / 2.0
        )

        radius = quantile * std

        lower = mean - radius
        upper = mean + radius

        covered = (
            (target >= lower)
            & (target <= upper)
        )

        picp = covered.double().mean().item()

        mpiw = (
            upper - lower
        ).mean().item()

        result["intervals"][
            str(int(level * 100))
        ] = {
            "nominal_coverage": level,
            "picp": picp,
            "mpiw": mpiw,
            "ace": abs(picp - level),
            "covered_count": int(
                covered.sum().item()
            ),
        }

    result["mean_calibration_error"] = (
        sum(
            item["ace"]
            for item in result["intervals"].values()
        )
        / len(LEVELS)
    )

    return result


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    device,
) -> dict:
    """
    收集各预测步长的概率预测结果。

    保留原始特征维度，便于后续：
    1. 分指标评价。
    2. 预测区间校准。
    3. 覆盖率分析。
    """

    model.eval()

    buckets = {
        h: {
            "mean": [],
            "variance": [],
            "target": [],
            "observed": [],
        }
        for h in range(
            1,
            model.max_horizon + 1,
        )
    }

    for batch in loader:

        batch = {
            key: (
                value.to(device)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in batch.items()
        }

        states = (
            model.world_model.dynamics
            .encode_states(batch)
        )

        max_horizon = min(
            model.max_horizon,
            states.shape[1] - 1,
        )

        for horizon in range(
            1,
            max_horizon + 1,
        ):

            output = model.predict_windows(
                batch,
                states,
                horizon,
            )

            if not output["observed"].any():
                continue

            for key in buckets[horizon]:

                value = output[key]

                # [B, T-H, F] -> [N, F]
                value = value.reshape(
                    -1,
                    value.shape[-1],
                )

                buckets[horizon][key].append(
                    value.detach().cpu()
                )

    collected = {}

    for horizon, bucket in buckets.items():

        if not bucket["mean"]:
            continue

        collected[horizon] = {
            key: torch.cat(values, dim=0)
            for key, values in bucket.items()
        }

    if not collected:
        raise RuntimeError(
            "没有有效概率预测结果"
        )

    return collected


def summarize_predictions(
    predictions: dict,
) -> dict:
    """
    生成概率预测评估报告。
    """

    rollout = []

    for horizon, output in sorted(
        predictions.items()
    ):

        metrics = probability_metrics(
            **output
        )

        metrics["horizon"] = horizon

        # 每个预测步长分别统计10项指标。
        metrics["per_feature"] = {}

        for index, feature in enumerate(
            CLINICAL_FEATURE_KEYS
        ):

            feature_output = {
                key: value[:, index]
                for key, value in output.items()
            }

            metrics["per_feature"][feature] = (
                probability_metrics(
                    **feature_output
                )
            )

        rollout.append(metrics)

    # 汇总全部预测步长。
    merged = {
        key: torch.cat(
            [
                output[key]
                for output in predictions.values()
            ],
            dim=0,
        )
        for key in (
            "mean",
            "variance",
            "target",
            "observed",
        )
    }

    overall = probability_metrics(
        **merged
    )

    # 与训练目标一致：
    # 各预测步长的 NLL 等权。
    selection_nll = (
        sum(item["nll"] for item in rollout)
        / len(rollout)
    )

    return {
        "metric_space": "clinical_normalized",
        "calibrated": False,
        "selection_nll": selection_nll,
        "overall": overall,
        "rollout": rollout,
    }


def evaluate_uncertainty(
    model,
    loader,
    device,
) -> dict:

    predictions = collect_predictions(
        model,
        loader,
        device,
    )

    return summarize_predictions(
        predictions
    )
