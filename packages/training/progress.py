"""Compact epoch progress / ETA text for training CLIs."""

from __future__ import annotations


def format_hms(seconds: float) -> str:
    """Format seconds as compact wall-clock text (e.g. 1h 09m 22s)."""
    if not (seconds >= 0) or seconds != seconds:  # NaN / negative
        return "—"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def epoch_progress_suffix(
    *,
    epoch: int,
    max_epochs: int,
    epoch_seconds: float,
    elapsed_seconds: float,
    stale: int | None = None,
    patience: int | None = None,
) -> str:
    """Build trailing `12.3s | elapsed … | eta … | pat x/y` fragment."""
    parts = [f"{epoch_seconds:.1f}s", f"elapsed {format_hms(elapsed_seconds)}"]
    remaining = max_epochs - epoch
    if epoch > 0 and remaining > 0:
        avg = elapsed_seconds / epoch
        parts.append(f"eta {format_hms(avg * remaining)}")
    else:
        parts.append("eta —")
    if stale is not None and patience is not None:
        parts.append(f"pat {stale}/{patience}")
    return " | ".join(parts)
