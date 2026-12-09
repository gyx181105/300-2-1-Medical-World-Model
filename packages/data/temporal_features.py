"""因果时间特征。必须在人工遮蔽之后计算，禁止用被遮蔽真值构造衍生量。"""
from __future__ import annotations

import torch

from packages.data.dataset import TREATMENT_MODALITIES
from packages.data.schemas import CLINICAL_FEATURE_KEYS, TreatmentModality

# 五组配置名 → 特征 kind 前缀（维度随临床特征数动态变化，禁止硬编码总维数）。
TEMPORAL_GROUP_KINDS: dict[str, tuple[str, ...]] = {
    "elapsed_time": ("elapsed_days",),
    "state_change": ("delta", "rate_per_day"),
    "historical_trend": ("rolling_mean", "rolling_std"),
    "observation_age": ("observation_age_days",),
    "treatment_history": ("treatment_age_days", "cumulative_dose_intensity"),
}

DEFAULT_TEMPORAL_GROUPS: dict[str, bool] = {
    name: True for name in TEMPORAL_GROUP_KINDS
}

# 中文日志展示名
TEMPORAL_GROUP_LABELS_ZH: dict[str, str] = {
    "elapsed_time": "流逝时间",
    "state_change": "状态变化",
    "historical_trend": "历史趋势",
    "observation_age": "观测时效",
    "treatment_history": "治疗历史",
}


def _feature_names() -> list[str]:
    keys = list(CLINICAL_FEATURE_KEYS)
    return (
        ["elapsed_days"]
        + [f"{kind}:{key}" for kind in ("delta", "rate_per_day", "rolling_mean", "rolling_std", "observation_age_days") for key in keys]
        + ["treatment_age_days", "cumulative_dose_intensity"]
    )


def _group_slices(names: list[str]) -> dict[str, list[int]]:
    """按名称把每个特征索引归入五组之一。"""
    groups: dict[str, list[int]] = {g: [] for g in TEMPORAL_GROUP_KINDS}
    for i, name in enumerate(names):
        kind = name.split(":", 1)[0]
        for group, kinds in TEMPORAL_GROUP_KINDS.items():
            if kind in kinds or name in kinds:
                groups[group].append(i)
                break
        else:
            raise ValueError(f"未知时间特征: {name}")
    return groups


def select_temporal_columns(
    names: list[str],
    groups: dict[str, bool] | None = None,
) -> tuple[list[int], list[str], dict[str, list[int]]]:
    """按分组开关选择列；返回全局索引、选中名称、组内相对索引映射。"""
    enabled = {**DEFAULT_TEMPORAL_GROUPS, **(groups or {})}
    unknown = set(enabled) - set(TEMPORAL_GROUP_KINDS)
    if unknown:
        raise ValueError(f"未知时间特征分组: {sorted(unknown)}")
    slices = _group_slices(names)
    indices: list[int] = []
    selected_groups: dict[str, list[int]] = {}
    for group, kinds in TEMPORAL_GROUP_KINDS.items():
        del kinds  # 仅保证遍历顺序稳定
        if not enabled.get(group, True):
            selected_groups[group] = []
            continue
        start = len(indices)
        indices.extend(slices[group])
        selected_groups[group] = list(range(start, len(indices)))
    selected_names = [names[i] for i in indices]
    return indices, selected_names, selected_groups


def enabled_temporal_dim(
    feature_dim: int | None = None,
    groups: dict[str, bool] | None = None,
) -> int:
    """启用分组后的时间特征维度（随临床特征数动态计算）。"""
    n = feature_dim if feature_dim is not None else len(CLINICAL_FEATURE_KEYS)
    enabled = {**DEFAULT_TEMPORAL_GROUPS, **(groups or {})}
    dim = 0
    if enabled.get("elapsed_time", True):
        dim += 1
    if enabled.get("state_change", True):
        dim += 2 * n
    if enabled.get("historical_trend", True):
        dim += 2 * n
    if enabled.get("observation_age", True):
        dim += n
    if enabled.get("treatment_history", True):
        dim += 2
    return dim


def build_temporal_features(batch, window=3, groups=None):
    """输入 treatment 必须已按 previous_visit 对齐（首行全零）。

    返回：
      values / valid: [B,T,K]
      names: 启用特征名
      groups: 各组在 K 维中的相对列索引
    """
    if window < 2:
        raise ValueError("window must be >= 2")
    x = batch["features"]
    valid = batch["pad_mask"].bool()
    # 真实缺失 ∪ Padding；调用方须已并入人工遮蔽。
    obs = valid.unsqueeze(-1) & ~batch["missing"].bool() & torch.isfinite(x)
    x = x.masked_fill(~obs, 0)
    dt = batch["delta_t"].masked_fill(~valid, 0).clamp_min(0)
    elapsed = dt.cumsum(1) - dt[:, :1]
    B, T, F = x.shape
    last = torch.zeros_like(x[:, 0])
    last_time = torch.zeros_like(last)
    seen = torch.zeros_like(last, dtype=torch.bool)
    last_tx = torch.zeros_like(elapsed[:, 0])
    seen_tx = torch.zeros_like(last_tx, dtype=torch.bool)
    exposure = torch.zeros_like(last_tx)
    none = TREATMENT_MODALITIES.index(TreatmentModality.NONE.value)
    tx = batch["treatment"]
    active = (tx[..., : len(TREATMENT_MODALITIES)].sum(-1) - tx[..., none] > 0) & valid
    values, masks = [], []
    for t in range(T):
        now = elapsed[:, t, None]
        o = obs[:, t]
        gap = now - last_time
        pair = o & seen & (gap > 0)
        change = x[:, t] - last
        a = max(0, t - window + 1)
        w = obs[:, a : t + 1]
        count = w.sum(1)
        mean = x[:, a : t + 1].sum(1) / count.clamp_min(1)
        # 零方差时 sqrt(0) 梯度为 Inf；乘以 (var>0) 使前向仍为 0 且反传有限。
        var = ((x[:, a : t + 1] - mean[:, None]).square() * w).sum(1) / count.clamp_min(1)
        std = torch.sqrt(var.clamp_min(0) + 1e-12) * (var > 0).to(dtype=var.dtype)
        age = torch.where(o, torch.zeros_like(gap), gap)
        # 历史治疗时间：对齐后 active[t] 对应真实发生于访视 t-1 的治疗。
        exposure = exposure + torch.where(active[:, t], tx[:, t, -1], 0)
        last_tx = torch.where(active[:, t], elapsed[:, max(0, t - 1)], last_tx)
        seen_tx = seen_tx | active[:, t]
        v = torch.cat(
            [
                elapsed[:, t, None],
                change,
                change / gap.clamp_min(1e-6),
                mean,
                std,
                age,
                (elapsed[:, t] - last_tx)[:, None],
                exposure[:, None],
            ],
            -1,
        )
        m = torch.cat(
            [
                valid[:, t, None],
                pair,
                pair,
                count > 0,
                count > 1,
                seen | o,
                seen_tx[:, None],
                valid[:, t, None],
            ],
            -1,
        ) & valid[:, t, None]
        # pair 已要求 gap>0，速率不会除零；仍用 clamp 防御数值噪声。
        values.append(v.masked_fill(~m, 0))
        masks.append(m)
        last = torch.where(o, x[:, t], last)
        last_time = torch.where(o, now, last_time)
        seen = seen | o

    all_names = _feature_names()
    if values[0].shape[-1] != len(all_names):
        raise RuntimeError(
            f"时间特征维数与名称不一致: {values[0].shape[-1]} vs {len(all_names)}"
        )
    stacked_v = torch.stack(values, 1)
    stacked_m = torch.stack(masks, 1)
    indices, names, group_map = select_temporal_columns(all_names, groups)
    if not indices:
        empty = stacked_v.new_zeros(B, T, 0)
        return {
            "values": empty,
            "valid": empty.bool(),
            "names": [],
            "groups": group_map,
        }
    idx = torch.tensor(indices, device=stacked_v.device, dtype=torch.long)
    return {
        "values": stacked_v.index_select(-1, idx),
        "valid": stacked_m.index_select(-1, idx),
        "names": names,
        "groups": group_map,
    }


def _aligned_train_batch(payload):
    from packages.data.dataset import collate_trajectories

    items = payload["datasets"]["train"]["items"]
    b = collate_trajectories(items)
    # 与训练一致：当前访视治疗尚未进入状态编码。
    b["treatment"] = torch.cat(
        [torch.zeros_like(b["treatment"][:, :1]), b["treatment"][:, :-1]], 1
    )
    return b


def temporal_report(payload, window=3, groups=None):
    b = _aligned_train_batch(payload)
    out = build_temporal_features(b, window=window, groups=groups)
    rows = []
    visits = int(b["pad_mask"].sum())
    for i, name in enumerate(out["names"]):
        v = out["values"][..., i][out["valid"][..., i]]
        rows.append(
            {
                "feature": name,
                "count": v.numel(),
                "coverage": v.numel() / max(1, visits),
                "mean": float(v.mean()) if v.numel() else None,
                "std": float(v.std(unbiased=False)) if v.numel() else None,
            }
        )
    return {
        "split": "train",
        "window": window,
        "visits": visits,
        "rows": rows,
        "groups": {g: len(ix) for g, ix in out["groups"].items()},
    }


def temporal_normalization_report(payload, window=3, groups=None):
    """训练集时间特征：原始统计 vs Train Z-Score 标准化后统计（只读诊断）。"""
    from packages.data.temporal_normalizer import (
        TEMPORAL_NORMALIZER_VERSION,
        TemporalFeatureNormalizer,
    )

    b = _aligned_train_batch(payload)
    out = build_temporal_features(b, window=window, groups=groups)
    visits = int(b["pad_mask"].sum())
    if not out["names"]:
        return {
            "split": "train",
            "window": window,
            "visits": visits,
            "version": TEMPORAL_NORMALIZER_VERSION,
            "rows": [],
            "groups": {g: len(ix) for g, ix in out["groups"].items()},
        }
    normalizer = TemporalFeatureNormalizer(out["names"]).fit(
        out["values"], out["valid"]
    )
    normalized = normalizer.transform(out["values"], out["valid"])
    rows = []
    for i, name in enumerate(out["names"]):
        mask = out["valid"][..., i]
        raw = out["values"][..., i][mask]
        z = normalized[..., i][mask]
        rows.append(
            {
                "feature": name,
                "transform": normalizer.transforms[i],
                "count": int(raw.numel()),
                "coverage": raw.numel() / max(1, visits),
                "raw_mean": float(raw.mean()) if raw.numel() else None,
                "raw_std": float(raw.std(unbiased=False)) if raw.numel() else None,
                "normalized_mean": float(z.mean()) if z.numel() else None,
                "normalized_std": float(z.std(unbiased=False)) if z.numel() else None,
            }
        )
    return {
        "split": "train",
        "window": window,
        "visits": visits,
        "version": normalizer.version,
        "rows": rows,
        "groups": {g: len(ix) for g, ix in out["groups"].items()},
    }
