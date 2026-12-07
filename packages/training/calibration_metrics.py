
"""
MWM-C-03
Calibration Evaluation Engine

功能：
1. 比较 Gaussian 与 Conformal 预测区间。
2. 计算单窗口覆盖率。
3. 计算患者级全部窗口覆盖率。
4. 计算区间宽度及 Interval Score。
5. 按预测步长、临床指标、覆盖水平统计。
6. 保持原始点预测不变。

所有指标默认在标准化临床空间计算。
不重新拟合校准参数，不修改模型权重。
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import NormalDist

import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.training.calibration import (
    PatientConformalCalibrator,
)


FEATURE_DIM = len(CLINICAL_FEATURE_KEYS)


def safe_divide(numerator, denominator):
    """没有有效样本时返回 None，而不是伪造0。"""

    if denominator == 0:
        return None

    return float(numerator / denominator)


def interval_score(
    lower: torch.Tensor,
    upper: torch.Tensor,
    target: torch.Tensor,
    level: int,
) -> torch.Tensor:
    """
    Winkler Interval Score。

    同时惩罚过宽区间和未覆盖的实际观测。
    """

    if not 0 < level < 100:
        raise ValueError("非法覆盖水平")

    if not (
        lower.shape
        == upper.shape
        == target.shape
    ):
        raise ValueError("区间形状不匹配")

    if not all(
        torch.isfinite(x).all()
        for x in (lower, upper, target)
    ):
        raise ValueError("区间存在非有限值")

    if (lower > upper).any():
        raise ValueError("预测区间上下界错误")

    alpha = (100 - level) / 100

    width = upper - lower

    below = (lower - target).clamp_min(0)

    above = (target - upper).clamp_min(0)

    return (
        width
        + (2.0 / alpha) * below
        + (2.0 / alpha) * above
    )


class IntervalAccumulator:
    """
    区间指标累计器。

    窗口指标：
        按有效观测数量累计。

    患者指标：
        同一患者所有有效窗口必须全部覆盖。

    同一患者重复进入不同 batch 时，
    患者级结果采用逻辑 AND 合并。
    """

    def __init__(self, level: int):

        if not 0 < level < 100:
            raise ValueError("非法覆盖水平")

        self.level = level

        self.count = 0
        self.covered = 0

        self.width_sum = 0.0
        self.score_sum = 0.0

        self.patient_coverage = {}

    def update(
        self,
        patient_ids: list[str],
        lower: torch.Tensor,
        upper: torch.Tensor,
        target: torch.Tensor,
        observed: torch.Tensor,
    ) -> None:
        """
        输入形状：[B, W]

        每个累计器只负责一个
        horizon / feature / level。
        """

        if lower.ndim != 2:
            raise ValueError("输入必须为 [B, W]")

        if not (
            lower.shape
            == upper.shape
            == target.shape
            == observed.shape
        ):
            raise ValueError("输入形状不一致")

        if len(patient_ids) != lower.shape[0]:
            raise ValueError("患者数量不一致")

        if any(
            not isinstance(pid, str) or not pid
            for pid in patient_ids
        ):
            raise ValueError("非法患者 ID")

        lower = lower.detach().cpu().double()
        upper = upper.detach().cpu().double()
        target = target.detach().cpu().double()

        observed = observed.detach().cpu().bool()

        # 只提取有效观测。
        lo = lower[observed]
        hi = upper[observed]
        y = target[observed]

        if y.numel() == 0:
            return

        scores = interval_score(
            lo,
            hi,
            y,
            self.level,
        )

        if not torch.isfinite(scores).all():
            raise ValueError("区间评分溢出")

        covered = (
            (target >= lower)
            & (target <= upper)
        )

        self.count += y.numel()

        self.covered += int(
            covered[observed].sum().item()
        )

        self.width_sum += float(
            (hi - lo).sum().item()
        )

        self.score_sum += float(
            scores.sum().item()
        )

        # 患者级覆盖率。
        for i, patient_id in enumerate(patient_ids):

            valid = observed[i]

            if not valid.any():
                continue

            patient_covered = bool(
                covered[i][valid].all().item()
            )

            previous = self.patient_coverage.get(
                patient_id,
                True,
            )

            self.patient_coverage[patient_id] = (
                previous and patient_covered
            )

    def result(self) -> dict:

        patient_count = len(
            self.patient_coverage
        )

        patient_covered = sum(
            self.patient_coverage.values()
        )

        window_picp = safe_divide(
            self.covered,
            self.count,
        )

        patient_picp = safe_divide(
            patient_covered,
            patient_count,
        )

        nominal = self.level / 100

        return {
            "level": self.level,

            "window_count": self.count,
            "window_covered": self.covered,
            "window_picp": window_picp,

            "patient_count": patient_count,
            "patient_covered": patient_covered,
            "patient_picp": patient_picp,

            "patient_ace": (
                None
                if patient_picp is None
                else patient_picp - nominal
            ),

            "mpiw": safe_divide(
                self.width_sum,
                self.count,
            ),

            "interval_score": safe_divide(
                self.score_sum,
                self.count,
            ),
        }


def metric_delta(
    before: dict,
    after: dict,
) -> dict:
    """计算校准前后的指标变化。"""

    def difference(key):

        a = before.get(key)
        b = after.get(key)

        if a is None or b is None:
            return None

        return b - a

    width_before = before.get("mpiw")
    width_after = after.get("mpiw")

    width_change = None

    if (
        width_before is not None
        and width_after is not None
        and width_before > 0
    ):
        width_change = (
            width_after / width_before - 1
        )

    return {
        "window_picp": difference(
            "window_picp"
        ),

        "patient_picp": difference(
            "patient_picp"
        ),

        "patient_ace": difference(
            "patient_ace"
        ),

        "mpiw": difference("mpiw"),

        "mpiw_relative_change": width_change,

        "interval_score": difference(
            "interval_score"
        ),
    }


def aggregate_groups(
    groups: list[dict],
    level: int,
) -> dict:
    """
    汇总多个 horizon / feature 分组。

    Window PICP：
        按有效窗口数量加权。

    Patient PICP：
        对各有效分组的患者级覆盖率取宏平均。

    注意：
        宏平均不等于跨指标、跨步长联合覆盖率。
    """

    valid = [
        g for g in groups
        if g["window_count"] > 0
    ]

    total = sum(
        g["window_count"] for g in valid
    )

    covered = sum(
        g["window_covered"] for g in valid
    )

    patient_values = [
        g["patient_picp"]
        for g in valid
        if g["patient_picp"] is not None
    ]

    patient_macro = safe_divide(
        sum(patient_values),
        len(patient_values),
    )

    def weighted(key):

        return safe_divide(
            sum(
                g[key] * g["window_count"]
                for g in valid
            ),
            total,
        )

    return {
        "level": level,

        "group_count": len(valid),

        "window_count": total,

        "window_covered": covered,

        "window_picp": safe_divide(
            covered, total
        ),

        "patient_picp": patient_macro,

        "patient_aggregation": (
            "macro_mean_over_valid_groups"
        ),

        "patient_ace": (
            None
            if patient_macro is None
            else patient_macro - level / 100
        ),

        "mpiw": weighted("mpiw"),

        "interval_score": weighted(
            "interval_score"
        ),
    }


class CalibrationEvaluator:
    """
    校准前后评估器。

    before:
        原始 Gaussian 预测区间。

    after:
        患者级 Conformal 预测区间。
    """

    def __init__(
        self,
        calibrator: PatientConformalCalibrator,
    ):

        if not calibrator.fitted:
            raise ValueError("校准器尚未拟合")

        self.calibrator = calibrator

        self.levels = calibrator.levels

        self.max_horizon = (
            calibrator.max_horizon
        )

        self.accumulators = {}

        self.point_squared_error = defaultdict(
            float
        )

        self.point_count = defaultdict(int)

        # 正式评估要求每个患者完整进入一次。
        # 防止重复数据污染窗口级统计。
        self.seen_patients = defaultdict(set)

    def _get_accumulator(
        self,
        method: str,
        horizon: int,
        feature: str,
        level: int,
    ) -> IntervalAccumulator:

        key = (
            method,
            horizon,
            feature,
            level,
        )

        if key not in self.accumulators:

            self.accumulators[key] = (
                IntervalAccumulator(level)
            )

        return self.accumulators[key]

    def update(
        self,
        horizon: int,
        patient_ids: list[str],
        output: dict,
    ) -> None:
        """
        直接接收 MWM-U predict_windows 输出。
        """

        if not 1 <= horizon <= self.max_horizon:
            raise ValueError("非法预测步长")

        mean = output["mean"].detach().cpu().double()
        std = output["std"].detach().cpu().double()

        target = (
            output["target"]
            .detach().cpu().double()
        )

        observed = (
            output["observed"]
            .detach().cpu().bool()
        )

        if mean.ndim != 3:
            raise ValueError("预测必须为 [B,W,F]")

        if not (
            mean.shape
            == std.shape
            == target.shape
            == observed.shape
        ):
            raise ValueError("预测形状不一致")

        if mean.shape[-1] != FEATURE_DIM:
            raise ValueError("临床指标维度错误")

        if len(patient_ids) != mean.shape[0]:
            raise ValueError("患者数量错误")

        if any(
            not isinstance(pid, str) or not pid
            for pid in patient_ids
        ):
            raise ValueError("非法患者 ID")

        ids = set(patient_ids)

        if len(ids) != len(patient_ids):
            raise ValueError("batch 存在重复患者")

        if ids & self.seen_patients[horizon]:
            raise ValueError("评估队列存在重复患者")

        for name, tensor in [
            ("mean", mean),
            ("std", std),
            ("target", target),
        ]:

            if not torch.isfinite(
                tensor[observed]
            ).all():
                raise ValueError(
                    f"{name} 存在无效预测值"
                )

        if (std[observed] <= 0).any():
            raise ValueError("预测标准差必须为正")

        # 清理无效位置，防止缺失值和 padding
        # 干扰校准区间接口的全张量数值校验。
        mean = mean.masked_fill(~observed, 0.0)
        std = std.masked_fill(~observed, 1.0)
        target = target.masked_fill(~observed, 0.0)

        # 预先生成全部区间。
        # 校准前后使用完全相同的点预测。
        intervals = {}

        for level in self.levels:

            z = NormalDist().inv_cdf(
                (1 + level / 100) / 2
            )

            before_lower = mean - z * std
            before_upper = mean + z * std

            after = self.calibrator.interval(
                mean=mean,
                std=std,
                horizon=horizon,
                level=level,
            )

            if not torch.equal(
                after["mean"], mean
            ):
                raise RuntimeError(
                    "校准修改了点预测"
                )

            intervals[level] = {
                "before": (
                    before_lower,
                    before_upper,
                ),

                "after": (
                    after["lower"],
                    after["upper"],
                ),
            }

            # 提前验证数值，避免部分累计后失败。
            for lo, hi in intervals[level].values():

                score = interval_score(
                    lo[observed],
                    hi[observed],
                    target[observed],
                    level,
                )

                if not torch.isfinite(score).all():
                    raise ValueError("区间评分溢出")

        error = (
            target[observed] - mean[observed]
        ).square()

        if not torch.isfinite(error).all():
            raise ValueError("点预测误差溢出")

        self.point_squared_error[horizon] += (
            float(error.sum().item())
        )

        self.point_count[horizon] += (
            error.numel()
        )

        for level, methods in intervals.items():

            for method, bounds in methods.items():

                lower, upper = bounds

                for index, feature in enumerate(
                    CLINICAL_FEATURE_KEYS
                ):

                    accumulator = (
                        self._get_accumulator(
                            method,
                            horizon,
                            feature,
                            level,
                        )
                    )

                    accumulator.update(
                        patient_ids=patient_ids,
                        lower=lower[..., index],
                        upper=upper[..., index],
                        target=target[..., index],
                        observed=observed[..., index],
                    )

        self.seen_patients[horizon].update(ids)

    def result(self) -> dict:
        """生成完整、可 JSON 序列化的评估报告。"""

        rollout = []

        overall_groups = {
            str(level): {
                "before": [],
                "after": [],
            }
            for level in self.levels
        }

        for horizon in range(
            1,
            self.max_horizon + 1,
        ):

            if self.point_count[horizon] == 0:
                raise ValueError(
                    f"T+{horizon} 没有有效测试数据"
                )

            horizon_report = {
                "horizon": horizon,

                "point_mse": safe_divide(
                    self.point_squared_error[horizon],
                    self.point_count[horizon],
                ),

                "point_count": (
                    self.point_count[horizon]
                ),

                "intervals": {},

                "per_feature": {},
            }

            for level in self.levels:

                level_key = str(level)

                before_groups = []
                after_groups = []

                for feature in CLINICAL_FEATURE_KEYS:

                    before = self._get_accumulator(
                        "before",
                        horizon,
                        feature,
                        level,
                    ).result()

                    after = self._get_accumulator(
                        "after",
                        horizon,
                        feature,
                        level,
                    ).result()

                    feature_report = (
                        horizon_report["per_feature"]
                        .setdefault(feature, {})
                    )

                    feature_report[level_key] = {
                        "before": before,
                        "after": after,

                        "delta": metric_delta(
                            before,
                            after,
                        ),
                    }

                    before_groups.append(before)
                    after_groups.append(after)

                before = aggregate_groups(
                    before_groups,
                    level,
                )

                after = aggregate_groups(
                    after_groups,
                    level,
                )

                horizon_report["intervals"][
                    level_key
                ] = {
                    "before": before,
                    "after": after,

                    "delta": metric_delta(
                        before,
                        after,
                    ),
                }

                overall_groups[level_key][
                    "before"
                ].extend(before_groups)

                overall_groups[level_key][
                    "after"
                ].extend(after_groups)

            rollout.append(horizon_report)

        overall = {}

        for level in self.levels:

            key = str(level)

            before = aggregate_groups(
                overall_groups[key]["before"],
                level,
            )

            after = aggregate_groups(
                overall_groups[key]["after"],
                level,
            )

            overall[key] = {
                "before": before,
                "after": after,

                "delta": metric_delta(
                    before,
                    after,
                ),
            }

        return {
            "model": "MWM-C",

            "version": "0.1.0",

            "research_only": True,

            "metric_space": "clinical_normalized",

            "point_prediction_unchanged": True,

            "point_mse": safe_divide(
                sum(self.point_squared_error.values()),
                sum(self.point_count.values()),
            ),

            "coverage_scope": (
                "patient_all_observed_windows_"
                "per_horizon_feature"
            ),

            "levels": list(self.levels),

            "overall": overall,

            "rollout": rollout,
        }


@torch.no_grad()
def evaluate_calibration(
    model,
    loader,
    calibrator: PatientConformalCalibrator,
    device,
) -> dict:
    """
    在独立测试队列上执行完整评估。

    loader 必须使用原始模型的标准化参数。
    队列身份、随机种子隔离和 checkpoint
    绑定由后续 C-04 执行脚本负责验证。
    """

    model.eval()

    evaluator = CalibrationEvaluator(
        calibrator
    )

    if calibrator.max_horizon > model.max_horizon:
        raise ValueError("模型预测步长不足")

    for batch in loader:

        patient_ids = batch["patient_ids"]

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

        max_steps = min(
            calibrator.max_horizon,
            states.shape[1] - 1,
        )

        for horizon in range(
            1,
            max_steps + 1,
        ):

            output = model.predict_windows(
                batch,
                states,
                horizon,
            )

            evaluator.update(
                horizon=horizon,
                patient_ids=patient_ids,
                output=output,
            )

    return evaluator.result()
