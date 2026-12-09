"""Read-only diagnostics for compiled MSP datasets; no feature mutation."""
import torch
from packages.data.dataset import FeatureNormalizer, collate_trajectories
from packages.data.schemas import CLINICAL_FEATURE_KEYS


def correlation(x, y):
    if x.numel() < 3:
        return None
    x, y = x.double(), y.double()
    x, y = x - x.mean(), y - y.mean()
    den = x.norm() * y.norm()
    return float((x @ y / den).clamp(-1, 1)) if den > 0 else None


def analyze_features(payload):
    items = payload["datasets"]["train"]["items"]
    batch = collate_trajectories(items)
    x = batch["features"]
    valid = batch["pad_mask"]
    observed = valid.unsqueeze(-1) & ~batch["missing"] & torch.isfinite(x)
    normalizer = FeatureNormalizer.from_state_dict(payload["normalizer"])
    normalized = normalizer.transform(x)
    keys = list(CLINICAL_FEATURE_KEYS)
    visits = int(valid.sum())
    rows, matrix = [], []
    for i, key in enumerate(keys):
        mask = observed[..., i]
        values = x[..., i][mask]
        after = normalized[..., i][mask]
        n = values.numel()
        row = {"feature": key, "observed": n, "missing_rate": 1 - n / visits,
               "mean": None, "std": None, "median": None, "outlier_rate": None,
               "normalized_mean": None, "normalized_std": None, "histogram": [],
               "lag_correlation": None, "mean_change_per_day": None}
        if n:
            q = torch.quantile(values, torch.tensor([.25, .5, .75]))
            iqr = q[2] - q[0]
            row.update(mean=float(values.mean()), std=float(values.std(unbiased=False)),
                       median=float(q[1]), outlier_rate=float(((values < q[0]-1.5*iqr) | (values > q[2]+1.5*iqr)).float().mean()),
                       normalized_mean=float(after.mean()), normalized_std=float(after.std(unbiased=False)))
            lo, hi = float(values.min()), float(values.max())
            if lo == hi:
                row["histogram"] = [{"low": lo, "high": hi, "count": n}]
            else:
                counts = torch.histc(values, bins=16, min=lo, max=hi)
                row["histogram"] = [{"low": lo+(hi-lo)*j/16, "high": lo+(hi-lo)*(j+1)/16, "count": int(c)} for j,c in enumerate(counts)]
        pair = mask[:, :-1] & mask[:, 1:] & (batch["delta_t"][:, 1:] > 0)
        prev, nxt = x[:, :-1, i][pair], x[:, 1:, i][pair]
        row["lag_correlation"] = correlation(prev, nxt)
        if prev.numel():
            row["mean_change_per_day"] = float(((nxt-prev)/batch["delta_t"][:,1:][pair]).mean())
        rows.append(row)
        matrix.append([correlation(x[...,i][mask & observed[...,j]], x[...,j][mask & observed[...,j]]) for j in range(len(keys))])
    gaps = batch["delta_t"][:,1:][valid[:,1:]]
    return {"patients": len(items), "visits": visits, "features": rows, "correlation": matrix,
            "keys": keys, "mean_gap_days": float(gaps.mean()) if gaps.numel() else None,
            "transitions": int(gaps.numel()), "split": "train"}
