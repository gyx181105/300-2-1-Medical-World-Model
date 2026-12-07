
"""
MWM-B-04 独立队列综合评估。

本模块负责：
1. 验证不同模型使用相同的标准化参数。
2. 验证预测目标数量和基线误差一致。
3. 统一评估不同版本的临床预测模型。
4. 计算相对于持久性基线的改善率。

不修改模型权重，不重新训练模型。
"""

from __future__ import annotations

import math

import torch

from packages.training.prediction_metrics import (
    evaluate_prediction,
)


def verify_shared_normalizer(reference, candidate):
    """确保所有模型处于相同的标准化空间。"""

    left = reference.state_dict()
    right = candidate.state_dict()

    if set(left) != set(right):
        raise ValueError("标准化参数结构不一致")

    for key in left:

        a = left[key]
        b = right[key]

        if isinstance(a, torch.Tensor):

            if not isinstance(b, torch.Tensor):
                raise ValueError(
                    f"标准化参数类型不一致: {key}"
                )

            if not torch.equal(
                a.detach().cpu(),
                b.detach().cpu(),
            ):
                raise ValueError(
                    f"标准化参数不一致: {key}"
                )

        elif a != b:

            raise ValueError(
                f"标准化配置不一致: {key}"
            )


def verify_comparable_reports(
    reference: dict,
    candidate: dict,
):
    """
    检查预测步长、有效目标数量、
    持久性基线是否一致。

    队列身份由调用方通过统一 loader
    和数据指纹进一步保证。
    """

    if (
        reference["metric_space"]
        != candidate["metric_space"]
    ):
        raise ValueError("指标空间不一致")

    if (
        reference["baseline_type"]
        != candidate["baseline_type"]
    ):
        raise ValueError("基线类型不一致")

    ref = {
        row["horizon"]: row
        for row in reference["rollout"]
    }

    other = {
        row["horizon"]: row
        for row in candidate["rollout"]
    }

    if set(ref) != set(other):
        raise ValueError("预测步长不一致")

    for h in ref:

        a = ref[h]
        b = other[h]

        if a["count"] != b["count"]:

            raise ValueError(
                f"T+{h} 有效目标数量不一致"
            )

        if not math.isclose(
            a["baseline_mse"],
            b["baseline_mse"],
            rel_tol=1e-8,
            abs_tol=1e-10,
        ):
            raise ValueError(
                f"T+{h} 持久性基线不一致"
            )


def summarize_point_report(report: dict) -> dict:
    """
    计算总体临床预测误差。

    按各步长有效目标数量加权，
    而不是简单平均五个步长的 MSE。
    """

    rows = report["rollout"]

    if not rows:
        raise ValueError("评估结果为空")

    count = sum(
        row["count"]
        for row in rows
    )

    if count <= 0:
        raise ValueError("没有有效预测目标")

    for row in rows:

        if row["count"] <= 0:
            raise ValueError("非法目标数量")

        for key in ("mse", "baseline_mse"):

            value = row[key]

            if (
                not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"非法评估指标: {key}"
                )

    mse = sum(
        row["mse"] * row["count"]
        for row in rows
    ) / count

    baseline = sum(
        row["baseline_mse"] * row["count"]
        for row in rows
    ) / count

    return {
        "count": count,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "baseline_mse": baseline,
        "baseline_rmse": math.sqrt(baseline),
        "improvement": (
            1.0 - mse / baseline
            if baseline > 0
            else None
        ),
    }


@torch.no_grad()
def evaluate_independent_models(
    models: dict,
    loader,
    normalizer,
    device,
    max_horizon: int = 5,
) -> dict:
    """
    models:
        {
            "mwm-p-v01": model,
            "mwm-p-v02": model,
            "mwm-j-v01": model,
            "mwm-u-v01": uncertainty.world_model,
        }

    MWM-U 的点预测使用内部冻结的世界模型，
    概率指标另行评估。
    """

    if not models:
        raise ValueError("没有待评估模型")

    if max_horizon < 1:
        raise ValueError("非法预测步长")

    reports = {}
    reference = None

    for name, model in models.items():

        model.eval()
        model.requires_grad_(False)

        report = evaluate_prediction(
            model=model,
            loader=loader,
            device=device,
            normalizer=normalizer,
            max_horizon=max_horizon,
        )

        expected = set(
            range(1, max_horizon + 1)
        )

        actual = {
            row["horizon"]
            for row in report["rollout"]
        }

        if actual != expected:

            raise RuntimeError(
                f"{name} 预测步长不完整"
            )

        if reference is None:

            reference = report

        else:

            verify_comparable_reports(
                reference,
                report,
            )

        reports[name] = {
            **report,
            "overall": summarize_point_report(
                report
            ),
        }

    return {
        "model": "MWM-B",
        "version": "0.1.0",
        "task": "MWM-B-04",
        "research_only": True,
        "metric_space": "clinical_normalized",
        "max_horizon": max_horizon,
        "shared_evaluation_protocol": True,
        "models": reports,
    }
