"""训练集拟合的时间特征标准化；验证/测试/推理不得重新拟合。"""
from __future__ import annotations

import math
from typing import Iterable

import torch

# Benchmark / checkpoint 追溯用版本号。
TEMPORAL_NORMALIZER_VERSION = "zscore_v2_2026_03"

# 特征 kind → 变换；未知 kind 必须报错。
_TRANSFORM_BY_KIND: dict[str, str] = {
    "elapsed_days": "log1p",
    "delta": "identity",
    "rate_per_day": "signed_log1p",
    "rolling_mean": "identity",
    "rolling_std": "log1p",
    "observation_age_days": "log1p",
    "treatment_age_days": "log1p",
    "cumulative_dose_intensity": "log1p",
}


def _infer_transform(name: str) -> str:
    """按特征名推断变换；未知类型明确报错。"""
    kind = name.split(":", 1)[0]
    if kind not in _TRANSFORM_BY_KIND:
        raise ValueError(f"未知时间特征类型: {name}")
    return _TRANSFORM_BY_KIND[kind]


def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
    """保留符号的 log1p：sign(x) * log1p(|x|)。"""
    return torch.sign(x) * torch.log1p(x.abs())


class TemporalFeatureNormalizer:
    """按特征名保存 transform / mean / std / count；无效位置输出 0。"""

    def __init__(self, names: list[str] | None = None):
        self.names: list[str] = list(names or [])
        self.transforms: list[str] = [_infer_transform(n) for n in self.names]
        k = len(self.names)
        self.mean = torch.zeros(k)
        self.std = torch.ones(k)
        self.count = torch.zeros(k, dtype=torch.long)
        self._fitted = False
        self.version = TEMPORAL_NORMALIZER_VERSION

    @property
    def fitted(self) -> bool:
        return self._fitted

    def _diagnose_nonnegative(
        self,
        values: torch.Tensor,
        valid: torch.Tensor,
    ) -> None:
        """检查 log1p 类特征在有效位置是否出现异常负值。"""
        issues: list[str] = []
        for i, (name, kind) in enumerate(zip(self.names, self.transforms)):
            if kind != "log1p":
                continue
            mask = valid[..., i].bool()
            if not mask.any():
                continue
            col = values[..., i][mask]
            neg = col < 0
            if neg.any():
                issues.append(
                    f"{name}: count={int(neg.sum())} "
                    f"min={float(col[neg].min()):.6g}"
                )
        if issues:
            raise ValueError(
                "非负时间特征出现异常负值:\n" + "\n".join(issues)
            )

    def _transform(self, values: torch.Tensor) -> torch.Tensor:
        """按列变换；使用 stack，避免原地切片赋值破坏自动微分。"""
        if values.shape[-1] != len(self.transforms):
            raise ValueError(
                f"时间特征维数不匹配: {values.shape[-1]} vs {len(self.transforms)}"
            )
        cols: list[torch.Tensor] = []
        for i, kind in enumerate(self.transforms):
            col = values[..., i]
            if kind == "identity":
                cols.append(col)
            elif kind == "log1p":
                # 负值应在 fit 诊断中拦截；此处再防护并给出诊断。
                if bool((col < 0).any().item()):
                    raise ValueError(
                        f"非负时间特征出现异常负值: {self.names[i]} "
                        f"count={int((col < 0).sum())} "
                        f"min={float(col.min()):.6g}"
                    )
                cols.append(torch.log1p(col))
            elif kind == "signed_log1p":
                cols.append(_signed_log1p(col))
            else:
                raise ValueError(f"未知变换: {kind}")
        return torch.stack(cols, dim=-1)

    @torch.no_grad()
    def fit(self, values: torch.Tensor, valid: torch.Tensor, names: Iterable[str] | None = None):
        """仅使用 valid 位置；忽略 Padding / 无效值。"""
        if names is not None:
            names = list(names)
            if self.names and names != self.names:
                raise ValueError("拟合特征名与已有名称不一致")
            self.names = names
            self.transforms = [_infer_transform(n) for n in self.names]
            self.version = TEMPORAL_NORMALIZER_VERSION
        if not self.names:
            raise ValueError("时间特征名称为空，无法拟合")
        if values.shape[-1] != len(self.names):
            raise ValueError(
                f"时间特征维数不匹配: {values.shape[-1]} vs {len(self.names)}"
            )
        self._diagnose_nonnegative(values, valid)
        flat_v = values.reshape(-1, values.shape[-1])
        flat_m = valid.reshape(-1, valid.shape[-1]).bool()
        transformed = self._transform(flat_v)
        mean = torch.zeros(len(self.names), dtype=torch.float64)
        std = torch.ones(len(self.names), dtype=torch.float64)
        count = torch.zeros(len(self.names), dtype=torch.long)
        for i in range(len(self.names)):
            mask = flat_m[:, i] & torch.isfinite(transformed[:, i])
            n = int(mask.sum().item())
            count[i] = n
            if n == 0:
                mean[i] = 0.0
                std[i] = 1.0
                continue
            col = transformed[:, i][mask].to(torch.float64)
            mean[i] = col.mean()
            # 零方差 → std=1，避免除零。
            var = col.var(unbiased=False)
            std[i] = math.sqrt(float(var)) if float(var) > 0 else 1.0
        self.mean = mean.to(dtype=torch.float32)
        self.std = std.to(dtype=torch.float32)
        self.count = count
        self._fitted = True
        return self

    @torch.no_grad()
    def fit_batches(self, batches: Iterable[tuple[torch.Tensor, torch.Tensor]]):
        """流式累积 sum / sumsq，适合整训练集拟合。"""
        if not self.names:
            raise ValueError("时间特征名称为空，无法拟合")
        k = len(self.names)
        count = torch.zeros(k, dtype=torch.float64)
        total = torch.zeros(k, dtype=torch.float64)
        total_sq = torch.zeros(k, dtype=torch.float64)
        for values, valid in batches:
            if values.shape[-1] != k:
                raise ValueError("时间特征维数不匹配")
            self._diagnose_nonnegative(values, valid)
            flat_v = values.reshape(-1, k)
            flat_m = valid.reshape(-1, k).bool()
            transformed = self._transform(flat_v).to(torch.float64)
            finite = torch.isfinite(transformed)
            mask = flat_m & finite
            safe = transformed.masked_fill(~mask, 0.0)
            count += mask.sum(0).to(torch.float64)
            total += safe.sum(0)
            total_sq += safe.square().sum(0)
        mean = torch.zeros(k, dtype=torch.float64)
        std = torch.ones(k, dtype=torch.float64)
        for i in range(k):
            n = float(count[i])
            if n <= 0:
                continue
            mean[i] = total[i] / n
            var = total_sq[i] / n - mean[i] * mean[i]
            std[i] = math.sqrt(max(float(var), 0.0)) if var > 0 else 1.0
        self.mean = mean.to(dtype=torch.float32)
        self.std = std.to(dtype=torch.float32)
        self.count = count.to(dtype=torch.long)
        self._fitted = True
        self.version = TEMPORAL_NORMALIZER_VERSION
        return self

    def transform(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if not self._fitted:
            raise RuntimeError("TemporalFeatureNormalizer 尚未拟合")
        if values.shape[-1] != len(self.names):
            raise ValueError("时间特征维数不匹配")
        device = values.device
        mean = self.mean.to(device=device, dtype=values.dtype)
        std = self.std.to(device=device, dtype=values.dtype).clamp_min(1e-6)
        out = (self._transform(values) - mean) / std
        out = out.masked_fill(~valid.bool(), 0.0)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def state_dict(self) -> dict:
        return {
            "names": list(self.names),
            "transforms": list(self.transforms),
            "mean": self.mean.detach().cpu().clone(),
            "std": self.std.detach().cpu().clone(),
            "count": self.count.detach().cpu().clone(),
            "fitted": self._fitted,
            "version": self.version,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "TemporalFeatureNormalizer":
        """必须使用 checkpoint 中保存的 transforms，禁止用当前推断静默替换。"""
        if "names" not in state or "transforms" not in state:
            raise ValueError("temporal normalizer state_dict 缺少 names/transforms")
        names = list(state["names"])
        transforms = list(state["transforms"])
        if len(names) != len(transforms):
            raise ValueError("names 与 transforms 长度不一致")
        obj = cls.__new__(cls)
        obj.names = names
        # 显式保留训练时变换；即使与当前 _infer_transform 不一致也不覆盖。
        obj.transforms = transforms
        obj.mean = state["mean"].detach().cpu().float().clone()
        obj.std = state["std"].detach().cpu().float().clone()
        obj.count = state["count"].detach().cpu().long().clone()
        obj._fitted = bool(state.get("fitted", True))
        obj.version = state.get("version", "legacy_pre_v2")
        return obj
