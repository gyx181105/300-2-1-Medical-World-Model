"""Read-only diagnostics for compiled MSP datasets; no feature mutation."""
import math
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


def _safe_float(v):
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _histogram(values: torch.Tensor, bins: int = 24, lo=None, hi=None):
    """Build histogram bins; empty / degenerate → single bin."""
    n = int(values.numel())
    if n == 0:
        return []
    if lo is None:
        lo = float(values.min())
    if hi is None:
        hi = float(values.max())
    if not math.isfinite(lo) or not math.isfinite(hi):
        return []
    if lo == hi:
        return [{"low": lo, "high": hi, "count": n}]
    bins = max(4, min(int(bins), 64))
    # Clip to range for display zoom; counts outside are dropped from bars only.
    clipped = values[(values >= lo) & (values <= hi)]
    if clipped.numel() == 0:
        return [{"low": lo, "high": hi, "count": 0}]
    counts = torch.histc(clipped.float(), bins=bins, min=lo, max=hi)
    width = (hi - lo) / bins
    return [
        {"low": lo + width * j, "high": lo + width * (j + 1), "count": int(c)}
        for j, c in enumerate(counts)
    ]


def _skew_kurtosis(values: torch.Tensor):
    n = values.numel()
    if n < 3:
        return None, None
    mean = values.mean()
    centered = values - mean
    var = (centered ** 2).mean()
    if float(var) <= 1e-24:
        return 0.0, -3.0
    std = torch.sqrt(var)
    m3 = (centered ** 3).mean()
    m4 = (centered ** 4).mean()
    skew = float(m3 / (std ** 3))
    excess_kurt = float(m4 / (std ** 4) - 3.0)
    return _safe_float(skew), _safe_float(excess_kurt)


def _distribution_type(skewness, excess_kurtosis):
    """Heuristic labels for UI — not training pass/fail criteria."""
    if skewness is None:
        return "insufficient_data"
    if skewness >= 1.5:
        return "right_skew_heavy_tail"
    if skewness >= 0.5:
        return "mild_right_skew"
    if skewness <= -1.5:
        return "left_skew_heavy_tail"
    if skewness <= -0.5:
        return "mild_left_skew"
    if excess_kurtosis is not None and excess_kurtosis >= 3.0:
        return "heavy_tails"
    return "approx_normal"


def _recommend_transform(
    skewness,
    *,
    non_negative: bool,
    applied: str,
    distribution_type: str | None = None,
    mean: float | None = None,
    median: float | None = None,
):
    """Suggest preprocess; user confirms via Training Center / Benchmark."""
    heavy = distribution_type == "right_skew_heavy_tail" or (
        skewness is not None and skewness >= 1.0
    )
    # mean ≫ median is another heavy-right-tail signal (AFP-like).
    mean_median_skew = (
        mean is not None
        and median is not None
        and median > 0
        and mean / median >= 1.5
    )
    if non_negative and (heavy or mean_median_skew):
        recommended = "log1p+zscore"
    else:
        recommended = "zscore"
    return {
        "recommended_transform": recommended,
        "applied_transform": applied,
        "recommendation_matches_applied": recommended == applied,
    }


def diagnose_values(values: torch.Tensor, *, missing_rate: float, bins: int = 24):
    """Stats + Raw / Log1p / Z-Score histograms for one 1-D feature vector."""
    n = int(values.numel())
    empty = {
        "mean": None,
        "median": None,
        "std": None,
        "skewness": None,
        "excess_kurtosis": None,
        "iqr": None,
        "p1": None,
        "p99": None,
        "min": None,
        "max": None,
        "outlier_rate": None,
        "zero_rate": None,
        "missing_rate": missing_rate,
        "observed": n,
        "distribution_type": "insufficient_data",
        "histograms": {"raw": [], "raw_p1_p99": [], "log1p": [], "zscore": []},
    }
    if n == 0:
        return empty

    qs = torch.quantile(
        values.float(),
        torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], dtype=torch.float32),
    )
    p1, q1, median, q3, p99 = (float(v) for v in qs)
    iqr = q3 - q1
    mean = float(values.mean())
    std = float(values.std(unbiased=False))
    vmin, vmax = float(values.min()), float(values.max())
    outlier_rate = float(
        ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).float().mean()
    )
    zero_rate = float((values == 0).float().mean())
    skewness, excess_kurtosis = _skew_kurtosis(values.float())
    dist_type = _distribution_type(skewness, excess_kurtosis)

    # Log1p path: clamp negatives to 0 for diagnosis display only.
    log_vals = torch.log1p(torch.clamp(values.float(), min=0.0))
    log_mean = float(log_vals.mean())
    log_std = max(float(log_vals.std(unbiased=False)), 1e-6)
    z_from_log = (log_vals - log_mean) / log_std

    # Identity Z-Score (no log) for comparison panel when feature is not log-scaled.
    raw_std = max(std, 1e-6)
    z_from_raw = (values.float() - mean) / raw_std

    return {
        "mean": _safe_float(mean),
        "median": _safe_float(median),
        "std": _safe_float(std),
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "iqr": _safe_float(iqr),
        "p1": _safe_float(p1),
        "p99": _safe_float(p99),
        "min": _safe_float(vmin),
        "max": _safe_float(vmax),
        "outlier_rate": _safe_float(outlier_rate),
        "zero_rate": _safe_float(zero_rate),
        "missing_rate": missing_rate,
        "observed": n,
        "distribution_type": dist_type,
        "histograms": {
            "raw": _histogram(values, bins=bins, lo=vmin, hi=vmax),
            "raw_p1_p99": _histogram(values, bins=bins, lo=p1, hi=p99),
            "log1p": _histogram(log_vals, bins=bins),
            "zscore_log1p": _histogram(z_from_log, bins=bins),
            "zscore_identity": _histogram(z_from_raw, bins=bins),
        },
    }


def analyze_features(payload, bins: int = 24):
    items = payload["datasets"]["train"]["items"]
    batch = collate_trajectories(items)
    x = batch["features"]
    valid = batch["pad_mask"]
    observed = valid.unsqueeze(-1) & ~batch["missing"] & torch.isfinite(x)
    normalizer = FeatureNormalizer.from_state_dict(payload["normalizer"])
    normalized = normalizer.transform(x)
    keys = list(CLINICAL_FEATURE_KEYS)
    visits = int(valid.sum())
    afp_idx = keys.index("afp") if "afp" in keys else -1
    rows, matrix = [], []
    for i, key in enumerate(keys):
        mask = observed[..., i]
        values = x[..., i][mask]
        after = normalized[..., i][mask]
        n = values.numel()
        missing_rate = 1 - n / visits if visits else 1.0
        applied = (
            "log1p+zscore"
            if (normalizer.log_afp and i == afp_idx)
            else "zscore"
        )
        diagnosis = diagnose_values(values, missing_rate=missing_rate, bins=bins)
        non_neg = n == 0 or float(values.min()) >= 0
        rec = _recommend_transform(
            diagnosis["skewness"],
            non_negative=non_neg,
            applied=applied,
            distribution_type=diagnosis["distribution_type"],
            mean=diagnosis["mean"],
            median=diagnosis["median"],
        )
        # Model-applied Z-Score histogram (what training actually sees).
        z_applied = _histogram(after, bins=bins) if n else []
        histograms = dict(diagnosis["histograms"])
        histograms["zscore"] = z_applied

        row = {
            "feature": key,
            "observed": n,
            "missing_rate": missing_rate,
            "mean": diagnosis["mean"],
            "std": diagnosis["std"],
            "median": diagnosis["median"],
            "outlier_rate": diagnosis["outlier_rate"],
            "normalized_mean": float(after.mean()) if n else None,
            "normalized_std": float(after.std(unbiased=False)) if n else None,
            "histogram": histograms["raw_p1_p99"] or histograms["raw"],
            "lag_correlation": None,
            "mean_change_per_day": None,
            "skewness": diagnosis["skewness"],
            "excess_kurtosis": diagnosis["excess_kurtosis"],
            "iqr": diagnosis["iqr"],
            "p1": diagnosis["p1"],
            "p99": diagnosis["p99"],
            "min": diagnosis["min"],
            "max": diagnosis["max"],
            "zero_rate": diagnosis["zero_rate"],
            "distribution_type": diagnosis["distribution_type"],
            "recommended_transform": rec["recommended_transform"],
            "applied_transform": applied,
            "recommendation_matches_applied": rec["recommendation_matches_applied"],
            "histograms": histograms,
            "stats_source": "training_set_only",
        }
        pair = mask[:, :-1] & mask[:, 1:] & (batch["delta_t"][:, 1:] > 0)
        prev, nxt = x[:, :-1, i][pair], x[:, 1:, i][pair]
        row["lag_correlation"] = correlation(prev, nxt)
        if prev.numel():
            row["mean_change_per_day"] = float(
                ((nxt - prev) / batch["delta_t"][:, 1:][pair]).mean()
            )
        rows.append(row)
        matrix.append(
            [
                correlation(
                    x[..., i][mask & observed[..., j]],
                    x[..., j][mask & observed[..., j]],
                )
                for j in range(len(keys))
            ]
        )
    gaps = batch["delta_t"][:, 1:][valid[:, 1:]]
    return {
        "patients": len(items),
        "visits": visits,
        "features": rows,
        "correlation": matrix,
        "keys": keys,
        "mean_gap_days": float(gaps.mean()) if gaps.numel() else None,
        "transitions": int(gaps.numel()),
        "split": "train",
    }
