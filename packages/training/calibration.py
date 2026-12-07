
"""
MWM-C-02
Patient-level Split Conformal Calibration

患者级保形预测校准。

核心设计：
1. 冻结 MWM-U，不进行梯度更新。
2. 使用独立校准患者。
3. 每名患者在每个 horizon / feature 下，
   取全部有效预测窗口的最大标准化残差。
4. 使用有限样本修正的 conformal 分位数。
5. 不修改原有点预测及预测方差。
6. 不使用最终测试集拟合校准参数。
"""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)


FEATURE_DIM = len(CLINICAL_FEATURE_KEYS)

COVERAGE_LEVELS = (80, 90, 95)

MAX_HORIZON = 5


def conformal_quantile(
    scores: torch.Tensor,
    coverage: float,
) -> float:
    """
    计算有限样本修正后的 conformal 分位数。

    k = ceil((n + 1) * coverage)

    注意：
    不使用 torch.quantile 的线性插值，
    而是直接选择第 k 个顺序统计量。
    """

    if not 0 < coverage < 1:
        raise ValueError(
            "coverage 必须在 0 和 1 之间"
        )

    scores = scores.detach().cpu().double()

    if scores.ndim != 1:
        raise ValueError("scores 必须是一维张量")

    if not torch.isfinite(scores).all():
        raise ValueError("校准分数存在非有限值")

    if (scores < 0).any():
        raise ValueError("校准分数不能为负")

    n = scores.numel()

    if n == 0:
        raise ValueError("没有有效校准患者")

    k = math.ceil((n + 1) * coverage)

    # 当患者数不足以支持目标覆盖率时，
    # 理论区间应为无穷宽。
    # 当前工程版本拒绝生成不可用的有限区间。
    if k > n:
        raise ValueError(
            f"校准患者不足: n={n}, "
            f"coverage={coverage}, k={k}"
        )

    ordered = torch.sort(scores).values

    return float(ordered[k - 1])


def patient_max_scores(
    mean: torch.Tensor,
    std: torch.Tensor,
    target: torch.Tensor,
    observed: torch.Tensor,
) -> torch.Tensor:
    """
    将窗口级残差聚合为患者级残差。

    输入：
        mean:     [B, W, F]
        std:      [B, W, F]
        target:   [B, W, F]
        observed: [B, W, F]

    B = 患者数
    W = 预测窗口数
    F = 临床指标数

    输出：
        [B, F]

    每名患者每项指标只产生一个分数。
    没有有效观测的指标返回 NaN，
    后续拟合时排除。
    """

    if mean.ndim != 3:
        raise ValueError(
            "输入必须为 [B, W, F]"
        )

    if not (
        mean.shape
        == std.shape
        == target.shape
        == observed.shape
    ):
        raise ValueError("输入形状不一致")

    if mean.shape[1] == 0:
        raise ValueError("预测窗口不能为空")

    mean = mean.detach().cpu().double()
    std = std.detach().cpu().double()
    target = target.detach().cpu().double()

    observed = observed.detach().cpu().bool()

    # 只检查有效观测。
    # 缺失值或 padding 不参与校准。
    for name, tensor in [
        ("mean", mean),
        ("std", std),
        ("target", target),
    ]:
        if not torch.isfinite(
            tensor[observed]
        ).all():
            raise ValueError(
                f"{name} 存在无效数值"
            )

    if (std[observed] <= 0).any():
        raise ValueError(
            "有效预测标准差必须大于0"
        )

    scores = torch.full_like(
        mean,
        float("-inf"),
    )

    scores[observed] = (
        (target[observed] - mean[observed]).abs()
        / std[observed]
    )

    if not torch.isfinite(
        scores[observed]
    ).all():
        raise ValueError("标准化残差溢出")

    # 沿窗口维度取最大值。
    result = scores.max(dim=1).values

    # 没有有效观测的患者指标设为 NaN。
    valid = observed.any(dim=1)

    result[~valid] = float("nan")

    return result


class PatientConformalCalibrator:
    """
    患者级 Conformal 校准器。

    参数组织：
        coverage -> horizon -> feature

    默认：
        3 × 5 × 10 = 150 个校准系数。
    """

    def __init__(
        self,
        max_horizon: int = MAX_HORIZON,
        levels: tuple[int, ...] = COVERAGE_LEVELS,
        min_patients: int = 30,
    ):

        if not 1 <= max_horizon <= 5:
            raise ValueError("非法预测步长")

        if (
            not levels
            or len(set(levels)) != len(levels)
            or any(
                not isinstance(l, int)
                or not 0 < l < 100
                for l in levels
            )
        ):
            raise ValueError("非法覆盖水平")

        if min_patients < 1:
            raise ValueError("非法最小患者数")

        self.max_horizon = max_horizon
        self.levels = tuple(sorted(levels))
        self.min_patients = min_patients

        # 每个 horizon 下保存患者级分数。
        self._scores = defaultdict(dict)

        self.coefficients = {}
        self.patient_counts = {}

        self.fitted = False

    def update(
        self,
        horizon: int,
        patient_ids: list[str],
        mean: torch.Tensor,
        std: torch.Tensor,
        target: torch.Tensor,
        observed: torch.Tensor,
    ) -> None:
        """
        收集一个 batch 的患者级校准分数。

        同一患者重复出现时，按指标取最大值，
        不增加独立患者计数。
        """

        if self.fitted:
            raise RuntimeError(
                "校准器已经拟合，禁止继续写入"
            )

        if not 1 <= horizon <= self.max_horizon:
            raise ValueError("非法预测步长")

        scores = patient_max_scores(
            mean=mean,
            std=std,
            target=target,
            observed=observed,
        )

        if scores.shape[-1] != FEATURE_DIM:
            raise ValueError("临床指标维度错误")

        if len(patient_ids) != scores.shape[0]:
            raise ValueError("患者数量不匹配")

        if any(
            not isinstance(pid, str) or not pid
            for pid in patient_ids
        ):
            raise ValueError("非法患者 ID")

        for pid, score in zip(
            patient_ids,
            scores,
        ):

            previous = self._scores[horizon].get(pid)

            if previous is None:
                self._scores[horizon][pid] = (
                    score.clone()
                )
            else:
                # fmax 忽略单侧 NaN。
                # 双侧均为 NaN 时仍然返回 NaN。
                self._scores[horizon][pid] = (
                    torch.fmax(previous, score)
                )

    def fit(self) -> dict:
        """
        对每个 horizon / feature 独立拟合。

        每个患者只贡献一个校准分数。
        仅在所有分组拟合成功后保存结果。
        """

        if self.fitted:
            raise RuntimeError("禁止重复拟合")

        coefficients = {
            str(level): {}
            for level in self.levels
        }

        patient_counts = {}

        for horizon in range(
            1,
            self.max_horizon + 1,
        ):

            patients = self._scores.get(horizon)

            if not patients:
                raise ValueError(
                    f"T+{horizon} 没有校准数据"
                )

            matrix = torch.stack(
                list(patients.values())
            )

            hkey = str(horizon)

            patient_counts[hkey] = {}

            for level in self.levels:
                coefficients[str(level)][hkey] = {}

            for index, feature in enumerate(
                CLINICAL_FEATURE_KEYS
            ):

                scores = matrix[:, index]

                scores = scores[
                    torch.isfinite(scores)
                ]

                n = scores.numel()

                if n < self.min_patients:
                    raise ValueError(
                        f"T+{horizon}/{feature}: "
                        f"有效患者不足 ({n})"
                    )

                patient_counts[hkey][feature] = n

                for level in self.levels:

                    q = conformal_quantile(
                        scores,
                        coverage=level / 100,
                    )

                    coefficients[
                        str(level)
                    ][hkey][feature] = q

        self.coefficients = coefficients
        self.patient_counts = patient_counts
        self.fitted = True

        return self.to_dict()

    def get_coefficients(
        self,
        horizon: int,
        level: int = 90,
        device=None,
        dtype=torch.float32,
    ) -> torch.Tensor:
        """返回指定步长的 F 维校准系数。"""

        if not self.fitted:
            raise RuntimeError("校准器尚未拟合")

        if not 1 <= horizon <= self.max_horizon:
            raise ValueError("非法预测步长")

        if level not in self.levels:
            raise ValueError("不支持的覆盖水平")

        values = self.coefficients[
            str(level)
        ][str(horizon)]

        return torch.tensor(
            [
                values[key]
                for key in CLINICAL_FEATURE_KEYS
            ],
            device=device,
            dtype=dtype,
        )

    def interval(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        horizon: int,
        level: int = 90,
    ) -> dict:
        """
        计算校准后的预测区间。

        支持：
            [F]
            [B, F]
            [B, W, F]

        不修改原始 mean 和 std。
        """

        if (
            mean.ndim < 1
            or mean.shape != std.shape
            or mean.shape[-1] != FEATURE_DIM
        ):
            raise ValueError("预测形状不匹配")

        if (
            not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("非法预测数值")

        q = self.get_coefficients(
            horizon=horizon,
            level=level,
            device=mean.device,
            dtype=mean.dtype,
        )

        radius = q * std

        lower = mean - radius
        upper = mean + radius

        if (
            not torch.isfinite(lower).all()
            or not torch.isfinite(upper).all()
        ):
            raise ValueError("预测区间溢出")

        return {
            "mean": mean,
            "lower": lower,
            "upper": upper,
            "level": level,
            "horizon": horizon,
            "calibrated": True,
        }

    def forecast_intervals(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        level: int = 90,
    ) -> dict:
        """
        对完整未来预测序列生成区间。

        输入：
            mean: [B, H, F]
            std:  [B, H, F]

        输出：
            lower: [B, H, F]
            upper: [B, H, F]
        """

        if mean.ndim != 3:
            raise ValueError(
                "预测必须为 [B, H, F]"
            )

        if mean.shape != std.shape:
            raise ValueError("预测形状不匹配")

        horizon = mean.shape[1]

        if not 1 <= horizon <= self.max_horizon:
            raise ValueError("预测步长超出范围")

        lower = []
        upper = []

        for h in range(1, horizon + 1):

            result = self.interval(
                mean=mean[:, h - 1],
                std=std[:, h - 1],
                horizon=h,
                level=level,
            )

            lower.append(result["lower"])
            upper.append(result["upper"])

        return {
            "mean": mean,
            "lower": torch.stack(lower, dim=1),
            "upper": torch.stack(upper, dim=1),
            "level": level,
            "calibrated": True,
        }

    def to_dict(self) -> dict:
        """生成可 JSON 序列化的校准参数。"""

        if not self.fitted:
            raise RuntimeError("校准器尚未拟合")

        return {
            "model": "MWM-C",
            "version": "0.1.0",
            "method": "patient_max_split_conformal",
            "coverage_scope": (
                "patient_all_observed_windows_"
                "per_horizon_feature"
            ),
            "metric_space": "clinical_normalized",
            "research_only": True,
            "max_horizon": self.max_horizon,
            "levels": list(self.levels),
            "feature_keys": list(
                CLINICAL_FEATURE_KEYS
            ),
            "min_patients": self.min_patients,
            "coefficients": self.coefficients,
            "patient_counts": self.patient_counts,
        }


@torch.no_grad()
def collect_calibration_scores(
    model,
    loader,
    device,
    calibrator: PatientConformalCalibrator,
) -> None:
    """
    直接复用现有 MWM-U predict_windows 接口。

    loader 必须来自独立 calibration 队列，
    且使用原始 checkpoint 中的标准化参数。

    此函数只负责收集分数。
    队列来源及 checkpoint 绑定由 C-04/C-06 校验。
    """

    model.eval()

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

            calibrator.update(
                horizon=horizon,
                patient_ids=patient_ids,
                mean=output["mean"],
                std=output["std"],
                target=output["target"],
                observed=output["observed"],
            )
