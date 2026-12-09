"""训练集拟合的时间特征标准化；验证/测试/推理不得重新拟合。"""
from __future__ import annotations

import math
from typing import Iterable

import torch


def _infer_transform(name: str) -> str:
    """非负重尾用 log1p；有符号变化量/速率用 identity + zscore。"""
    kind = name.split(":", 1)[0]
    if kind in {"delta", "rate_per_day"}:
        return "identity"
    return "log1p"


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

    @property
    def fitted(self) -> bool:
        return self._fitted

    def _transform(self, values: torch.Tensor) -> torch.Tensor:
        out = values.clone()
        for i, kind in enumerate(self.transforms):
            if kind == "log1p":
                # 非负约束：负数截断为 0 再 log1p，避免 NaN。
                out[..., i] = torch.log1p(out[..., i].clamp_min(0))
            elif kind != "identity":
                raise ValueError(f"未知变换: {kind}")
        return out

    @torch.no_grad()
    def fit(self, values: torch.Tensor, valid: torch.Tensor, names: Iterable[str] | None = None):
        """仅使用 valid 位置；忽略 Padding / 无效值。"""
        if names is not None:
            names = list(names)
            if self.names and names != self.names:
                raise ValueError("拟合特征名与已有名称不一致")
            self.names = names
            self.transforms = [_infer_transform(n) for n in self.names]
        if not self.names:
            raise ValueError("时间特征名称为空，无法拟合")
        if values.shape[-1] != len(self.names):
            raise ValueError(
                f"时间特征维数不匹配: {values.shape[-1]} vs {len(self.names)}"
            )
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
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "TemporalFeatureNormalizer":
        obj = cls(names=list(state["names"]))
        obj.transforms = list(state["transforms"])
        if obj.transforms != [_infer_transform(n) for n in obj.names]:
            # 允许 checkpoint 覆盖推断，保持与训练时一致。
            pass
        obj.mean = state["mean"].detach().cpu().float().clone()
        obj.std = state["std"].detach().cpu().float().clone()
        obj.count = state["count"].detach().cpu().long().clone()
        obj._fitted = bool(state.get("fitted", True))
        return obj
