"""Stable logical run ids (mwm-o-* / mwm-d-*) mapped onto experiments/{name}/ layout."""

from __future__ import annotations

import re
from pathlib import Path

RUN_ID_RE = re.compile(r"^mwm-([od])-(.+)$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def experiment_name_from_run_id(run_id: str) -> str | None:
    match = RUN_ID_RE.fullmatch(run_id)
    return match.group(2) if match else None


def stage_from_run_id(run_id: str) -> str | None:
    match = RUN_ID_RE.fullmatch(run_id)
    if not match:
        return None
    return "observation" if match.group(1) == "o" else "dynamics"


def logical_run_id(stage: str, experiment_name: str) -> str:
    prefix = "mwm-o" if stage == "observation" else "mwm-d"
    return f"{prefix}-{experiment_name}"


def nested_run_dir(artifacts_dir: Path, run_id: str) -> Path | None:
    """Return experiments/{name}/observation|dynamics for a logical mwm-* id."""
    match = RUN_ID_RE.fullmatch(run_id)
    if not match or not SAFE_NAME_RE.fullmatch(match.group(2)):
        return None
    stage = "observation" if match.group(1) == "o" else "dynamics"
    return artifacts_dir / "experiments" / match.group(2) / stage


def legacy_run_dir(artifacts_dir: Path, run_id: str) -> Path:
    return artifacts_dir / run_id


def resolve_run_dir(artifacts_dir: Path, run_id: str) -> Path | None:
    """Prefer nested layout; fall back to flat artifacts/mwm-*."""
    if not SAFE_NAME_RE.fullmatch(run_id):
        return None
    nested = nested_run_dir(artifacts_dir, run_id)
    if nested is not None and nested.is_dir() and not nested.is_symlink():
        return nested.resolve()
    legacy = legacy_run_dir(artifacts_dir, run_id)
    if legacy.is_dir() and not legacy.is_symlink():
        resolved = legacy.resolve()
        if resolved.parent == artifacts_dir.resolve():
            return resolved
    return None


def iter_stage_run_dirs(artifacts_dir: Path, stage: str):
    """Yield (logical_id, path) for observation or dynamics runs."""
    if stage not in ("observation", "dynamics"):
        raise ValueError(stage)
    prefix = "mwm-o" if stage == "observation" else "mwm-d"
    seen: set[str] = set()

    experiments = artifacts_dir / "experiments"
    if experiments.is_dir() and not experiments.is_symlink():
        for exp in sorted(experiments.iterdir()):
            if exp.is_symlink() or not exp.is_dir() or not SAFE_NAME_RE.fullmatch(exp.name):
                continue
            path = exp / stage
            if path.is_symlink() or not path.is_dir():
                continue
            run_id = f"{prefix}-{exp.name}"
            seen.add(run_id)
            yield run_id, path

    for path in sorted(artifacts_dir.glob(f"{prefix}-*")):
        if path.is_symlink() or not path.is_dir():
            continue
        run_id = path.name
        if run_id in seen or not SAFE_NAME_RE.fullmatch(run_id):
            continue
        yield run_id, path


def experiment_bundle_dir(artifacts_dir: Path, experiment_name: str) -> Path:
    return artifacts_dir / "experiments" / experiment_name


def paired_observation_id(dynamics_id: str) -> str | None:
    name = experiment_name_from_run_id(dynamics_id)
    if name is None or not dynamics_id.startswith("mwm-d-"):
        return None
    return f"mwm-o-{name}"
