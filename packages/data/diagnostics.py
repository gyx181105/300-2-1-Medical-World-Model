
"""
Clinical Dataset Diagnostics
临床训练数据分布诊断

主要功能：
1. 统计每个临床特征的数据分布。
2. 排除缺失值及 padding。
3. 检测非有限数值。
4. 分析极端值对数据分布的影响。
5. 检查标准化和逆标准化过程。

本模块只负责诊断，不修改原始数据。
"""

from __future__ import annotations

import torch

from packages.data.dataset import (
    collate_trajectories,
)


# ============================================================
# 1. 单个临床特征的统计分析
# ============================================================

def describe_feature(
    values: torch.Tensor,
) -> dict:

    # 使用 float64 提高统计计算精度。
    values = values.detach().cpu().double().flatten()

    total = values.numel()

    finite_mask = torch.isfinite(values)

    nonfinite_count = int(
        (~finite_mask).sum().item()
    )

    values = values[finite_mask]

    n = values.numel()

    if n == 0:

        return {
            "count": 0,
            "nonfinite_count": nonfinite_count,
        }

    # 计算分位数。
    quantiles = torch.quantile(
        values,
        torch.tensor(
            [
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99,
            ],
            dtype=torch.float64,
        ),
    )

    p01, p05, p25, p50, p75, p95, p99 = (
        quantiles.tolist()
    )

    # 四分位距：Interquartile Range。
    iqr = p75 - p25

    # Tukey 异常值检测。
    # 注意：统计异常值不等于临床错误数据。
    lower = p25 - 1.5 * iqr
    upper = p75 + 1.5 * iqr

    outliers = (
        (values < lower)
        | (values > upper)
    )

    # 计算绝对数值最大的1%样本，
    # 占全部绝对数值总和的比例。
    # 用于识别重尾分布。
    top_k = max(
        1,
        int(n * 0.01),
    )

    abs_values = values.abs()

    abs_sum = abs_values.sum().item()

    top_sum = (
        torch.topk(
            abs_values,
            top_k,
        )
        .values.sum().item()
    )

    return {
        "count": n,
        "nonfinite_count": nonfinite_count,

        "min": values.min().item(),
        "max": values.max().item(),

        "mean": values.mean().item(),
        "median": p50,

        "std": values.std(
            unbiased=False
        ).item(),

        "p01": p01,
        "p05": p05,
        "p25": p25,
        "p75": p75,
        "p95": p95,
        "p99": p99,

        "iqr": iqr,

        "zero_rate": (
            (values == 0)
            .double().mean().item()
        ),

        "negative_rate": (
            (values < 0)
            .double().mean().item()
        ),

        "outlier_count": int(
            outliers.sum().item()
        ),

        "outlier_rate": (
            outliers.double().mean().item()
        ),

        "top_1pct_value_share": (
            top_sum / abs_sum
            if abs_sum > 0
            else None
        ),
    }


# ============================================================
# 2. 数据集分布诊断
# ============================================================

def diagnose_dataset(
    dataset,
    feature_keys: list[str],
    normalizer=None,
) -> dict:

    # 复用训练系统已有的批处理接口。
    batch = collate_trajectories(
        dataset.items
    )

    features = batch["features"]

    missing = batch["missing"].bool()

    pad_mask = batch["pad_mask"].bool()

    if features.shape[-1] != len(feature_keys):

        raise ValueError(
            "临床特征数量与 feature_keys 不一致"
        )

    # 真实访视且该指标存在观测值。
    observed = (
        (~missing)
        & pad_mask.unsqueeze(-1)
    )

    visit_count = int(
        pad_mask.sum().item()
    )

    report = {
        "patients": len(dataset),
        "visits": visit_count,
        "excluded_patients": len(
            dataset.excluded_patients
        ),
        "features": {},
    }

    # 使用训练集拟合的 normalizer，
    # 不在此处重新拟合标准化参数。
    normalized = None

    if normalizer is not None:

        normalized = normalizer.transform(
            features.clone()
        )

    # 按临床指标逐列统计。
    for index, key in enumerate(feature_keys):

        mask = observed[..., index]

        values = features[..., index][mask]

        stats = describe_feature(values)

        observed_count = int(
            mask.sum().item()
        )

        stats["observed_count"] = observed_count

        stats["missing_rate"] = (
            1.0 - observed_count / visit_count
            if visit_count > 0
            else None
        )

        feature_report = {
            "raw": stats,
        }

        if normalized is not None:

            feature_report["normalized"] = (
                describe_feature(
                    normalized[..., index][mask]
                )
            )

        report["features"][key] = (
            feature_report
        )

    return report


# ============================================================
# 3. 标准化逆变换检查
# ============================================================

def diagnose_roundtrip(
    raw: torch.Tensor,
    restored: torch.Tensor,
    observed: torch.Tensor,
    feature_keys: list[str],
) -> dict:
    """
    比较原始数据与标准化后再逆变换的数据。

    理论上：

        inverse(transform(x)) ≈ x

    如果误差较大，说明标准化过程
    可能存在数值精度或实现问题。
    """

    if raw.shape != restored.shape:
        raise ValueError("逆变换数据形状不一致")

    if raw.shape != observed.shape:
        raise ValueError("观测掩码形状不一致")

    report = {}

    for index, key in enumerate(feature_keys):

        mask = observed[..., index].bool()

        original = raw[..., index][mask].double()

        recovered = (
            restored[..., index][mask].double()
        )

        finite = (
            torch.isfinite(original)
            & torch.isfinite(recovered)
        )

        invalid_count = int(
            (~finite).sum().item()
        )

        original = original[finite]
        recovered = recovered[finite]

        if original.numel() == 0:

            report[key] = {
                "count": 0,
                "nonfinite_count": invalid_count,
            }

            continue

        absolute_error = (
            original - recovered
        ).abs()

        # 使用 max(|x|, 1) 作为分母，
        # 避免原始值为0时发生除零。
        scaled_error = (
            absolute_error
            / original.abs().clamp_min(1.0)
        )

        report[key] = {
            "count": original.numel(),
            "nonfinite_count": invalid_count,
            "mae": absolute_error.mean().item(),
            "max_absolute_error": (
                absolute_error.max().item()
            ),
            "mean_scaled_error": (
                scaled_error.mean().item()
            ),
            "max_scaled_error": (
                scaled_error.max().item()
            ),
        }

    return report
