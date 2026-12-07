
"""
MWM-U 预测区间计算。

所有区间首先在标准化空间计算，
再转换到原始临床指标空间。

注意：
未经校准的名义覆盖率，
不等于真实预测覆盖率。
"""

from __future__ import annotations

from statistics import NormalDist

import torch


def gaussian_interval(
    mean: torch.Tensor,
    variance: torch.Tensor,
    level: float = 0.90,
    calibration_scale: float | torch.Tensor = 1.0,
) -> dict:

    if not 0 < level < 1:
        raise ValueError(
            "level 必须位于(0,1)"
        )

    if mean.shape != variance.shape:
        raise ValueError(
            "均值和方差维度不一致"
        )

    if not torch.isfinite(mean).all():
        raise ValueError("预测值异常")

    if not torch.isfinite(variance).all():
        raise ValueError("预测方差异常")

    if (variance <= 0).any():
        raise ValueError("预测方差必须为正")

    scale = torch.as_tensor(
        calibration_scale,
        device=mean.device,
        dtype=mean.dtype,
    )

    if (
        not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError(
            "校准系数必须为有限正值"
        )

    # 双侧高斯分位数。
    quantile = NormalDist().inv_cdf(
        (1.0 + level) / 2.0
    )

    std = variance.sqrt()

    radius = quantile * std * scale

    return {
        "level": level,
        "mean": mean,
        "lower": mean - radius,
        "upper": mean + radius,
        "std": std,
    }


def inverse_interval(
    interval: dict,
    normalizer,
) -> dict:
    """
    将预测区间还原到原始临床单位。

    AFP 使用了 log1p 变换，
    因此必须分别反变换上下界。

    不能直接对标准差执行 inverse_transform。
    """

    point = normalizer.inverse_transform(
        interval["mean"]
    )

    lower = normalizer.inverse_transform(
        interval["lower"]
    )

    upper = normalizer.inverse_transform(
        interval["upper"]
    )

    for value in (point, lower, upper):

        if not torch.isfinite(value).all():
            raise RuntimeError(
                "预测区间反变换异常"
            )

    return {
        "level": interval["level"],
        "point": point,
        "lower": lower,
        "upper": upper,
    }
