"""
MWM-B-03
固定方差概率预测基线。

A: 全局固定方差。
B: 按预测步长和临床指标分别估计固定方差。

只替换预测方差，不改变点预测、
真实目标、观测掩码和模型权重。
"""

from __future__ import annotations

import math

import torch

from packages.data.schemas import CLINICAL_FEATURE_KEYS
from packages.training.uncertainty_metrics import (
    summarize_predictions,
)


class FixedVarianceBaseline:

    def __init__(
        self,
        mode: str = "horizon_feature",
        min_variance: float = 1e-5,
    ):
        if mode not in {"global", "horizon_feature"}:
            raise ValueError("不支持的方差基线类型")

        if not math.isfinite(min_variance) or min_variance <= 0:
            raise ValueError("最小方差必须为有限正数")

        self.mode = mode
        self.min_variance = min_variance

        self.variances = {}
        self.counts = {}
        self.fitted = False

    @staticmethod
    def validate(output: dict):

        mean = output["mean"].detach().cpu().double()
        target = output["target"].detach().cpu().double()
        observed = output["observed"].detach().cpu().bool()

        if not (
            mean.shape == target.shape == observed.shape
        ):
            raise ValueError("预测张量形状不一致")

        if mean.ndim != 2:
            raise ValueError("预测张量必须为 [N, F]")

        if mean.shape[-1] != len(CLINICAL_FEATURE_KEYS):
            raise ValueError("临床特征维度不一致")

        if not torch.isfinite(mean[observed]).all():
            raise ValueError("有效预测值存在非有限值")

        if not torch.isfinite(target[observed]).all():
            raise ValueError("有效目标存在非有限值")

        return mean, target, observed

    def fit(self, predictions: dict):

        # 禁止重复拟合，避免测试阶段修改参数。
        if self.fitted:
            raise RuntimeError("基线已经拟合")

        if not predictions:
            raise ValueError("拟合数据为空")

        squared_errors = {}
        counts = {}

        for horizon, output in sorted(predictions.items()):

            mean, target, observed = self.validate(output)

            # 先处理缺失位置，避免 NaN 污染统计。
            residual = torch.where(
                observed,
                target - mean,
                torch.zeros_like(mean),
            )

            squared_errors[horizon] = (
                residual.square().sum(dim=0)
            )

            counts[horizon] = observed.sum(dim=0)

            if not torch.isfinite(
                squared_errors[horizon]
            ).all():
                raise ValueError("残差平方存在溢出")

        variances = {}

        if self.mode == "global":

            total_error = sum(
                value.sum().item()
                for value in squared_errors.values()
            )

            total_count = sum(
                value.sum().item()
                for value in counts.values()
            )

            if total_count == 0:
                raise ValueError("没有有效拟合目标")

            variance = max(
                total_error / total_count,
                self.min_variance,
            )

            for horizon in predictions:
                variances[horizon] = torch.full(
                    (len(CLINICAL_FEATURE_KEYS),),
                    variance,
                    dtype=torch.float64,
                )

        else:

            for horizon in predictions:

                count = counts[horizon]

                if (count == 0).any():
                    raise ValueError(
                        f"步长 {horizon} 存在无样本指标"
                    )

                variances[horizon] = (
                    squared_errors[horizon] / count
                ).clamp_min(self.min_variance)

        if not all(
            torch.isfinite(v).all()
            for v in variances.values()
        ):
            raise ValueError("拟合方差存在非有限值")

        self.variances = variances
        self.counts = counts
        self.fitted = True

        return self

    def predict(self, predictions: dict) -> dict:

        if not self.fitted:
            raise RuntimeError("请先拟合固定方差")

        result = {}

        for horizon, output in predictions.items():

            mean, _, _ = self.validate(output)

            if horizon not in self.variances:
                raise ValueError(
                    f"未拟合预测步长 {horizon}"
                )

            # 固定方差广播到所有预测窗口。
            # 不修改原始点预测张量。
            variance = (
                self.variances[horizon]
                .to(
                    device=output["mean"].device,
                    dtype=output["mean"].dtype,
                )
                .unsqueeze(0)
                .expand_as(output["mean"])
                .clone()
            )

            if not torch.isfinite(variance).all():
                raise ValueError("输出方差存在非有限值")

            result[horizon] = {
                "mean": output["mean"],
                "target": output["target"],
                "observed": output["observed"],
                "variance": variance,
            }

        return result

    def evaluate(self, predictions: dict) -> dict:

        baseline_predictions = self.predict(predictions)

        # 直接复用 MWM-U 的概率评估体系。
        return summarize_predictions(
            baseline_predictions
        )

    def to_dict(self) -> dict:

        if not self.fitted:
            raise RuntimeError("基线尚未拟合")

        return {
            "model": "MWM-B",
            "version": "0.1.0",
            "mode": self.mode,
            "research_only": True,
            "metric_space": "clinical_normalized",
            "min_variance": self.min_variance,
            "feature_keys": list(CLINICAL_FEATURE_KEYS),
            "variances": {
                str(h): v.tolist()
                for h, v in self.variances.items()
            },
            "counts": {
                str(h): v.tolist()
                for h, v in self.counts.items()
            },
        }


def compare_probability_models(
    fit_predictions: dict,
    test_predictions: dict,
) -> dict:
    """
    拟合两种固定方差基线，并与 MWM-U 比较。

    调用方必须保证拟合队列和测试队列独立。
    本函数只负责算法计算，不负责队列身份验证。
    """

    if set(fit_predictions) != set(test_predictions):
        raise ValueError("拟合与测试步长不一致")

    reports = {
        "MWM-U": summarize_predictions(
            test_predictions
        )
    }

    parameters = {}

    for name, mode in [
        ("FixedGlobal", "global"),
        ("FixedHorizonFeature", "horizon_feature"),
    ]:

        baseline = FixedVarianceBaseline(mode=mode)

        baseline.fit(fit_predictions)

        reports[name] = baseline.evaluate(
            test_predictions
        )

        parameters[name] = baseline.to_dict()

    # 三种方法的点预测必须保持一致。
    reference = reports["MWM-U"]["overall"]["mse"]

    for report in reports.values():

        if not math.isclose(
            report["overall"]["mse"],
            reference,
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise RuntimeError("点预测一致性验证失败")

    return {
        "model": "MWM-B",
        "version": "0.1.0",
        "task": "MWM-B-03",
        "research_only": True,
        "point_prediction_unchanged": True,
        "parameters": parameters,
        "models": reports,
    }