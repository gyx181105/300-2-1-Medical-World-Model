
"""
MWM Studio 训练实验接口。

直接读取模型训练产物：
    config.json
    history.json
    evaluation.json

不加载 PyTorch 权重，不依赖数据库。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from packages.training.artifact_paths import (
    experiment_bundle_dir,
    experiment_name_from_run_id,
    iter_stage_run_dirs,
    paired_observation_id,
    resolve_run_dir,
)


router = APIRouter(
    prefix="/api/v1/training/runs",
    tags=["Training Runs"],
)


class DeleteRunsBody(BaseModel):
    ids: list[str] = Field(..., min_length=1, max_length=20)
    include_observation: bool = False

PROJECT_ROOT = Path(__file__).resolve().parents[3]

ARTIFACTS_DIR = Path(
    os.environ.get(
        "MWM_ARTIFACTS_DIR",
        str(PROJECT_ROOT / "artifacts"),
    )
).resolve()


def read_json(path: Path, default=None):
    """读取训练产物，处理训练过程中的并发写入。"""

    if not path.exists():
        return default

    try:
        return json.loads(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        raise HTTPException(
            status_code=503,
            detail="训练产物暂不可读，请稍后刷新",
        )


def resolve_run(run_id: str) -> Path:
    """限制目录访问范围，防止路径穿越。支持 experiments/{name}/ 与旧扁平路径。"""

    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise HTTPException(400, "Invalid run ID")

    path = resolve_run_dir(ARTIFACTS_DIR, run_id)
    if path is None or not (path / "config.json").is_file():
        raise HTTPException(404, "Run not found")
    return path


def summarize_run(path: Path) -> dict:

    config = read_json(
        path / "config.json", {}
    )

    history = read_json(
        path / "history.json", []
    )

    evaluation = read_json(
        path / "evaluation.json"
    )

    latest = history[-1] if history else {}

    # 没有最终评估报告，不代表进程一定正在运行。
    status = (
        "completed"
        if evaluation is not None
        else "incomplete"
    )

    test = (evaluation or {}).get("test", {})
    overall = test.get("overall", {})
    return {
        "id": path.name,
        "model": config.get("model", "Unknown"),
        "version": config.get("version"),
        "status": status,
        "research_only": True,
        "epoch": latest.get("epoch", 0),
        "max_epochs": config.get("epochs"),
        "train_loss": latest.get("train_loss", latest.get("train_nll")),
        "val_loss": latest.get("val_loss", latest.get("val_nll")),
        "best_epoch": (
            evaluation.get("best_epoch")
            if evaluation else None
        ),
        "test_mse": (
            test.get("mse", overall.get("mse", evaluation.get("point_mse")))
            if evaluation else None
        ),
        "test_nll": overall.get("nll"),
        "patient_picp90": (evaluation or {}).get("overall", {}).get("90", {}).get("after", {}).get("patient_picp"),
        "improvement": (
            evaluation.get("test", {}).get(
                "improvement"
            )
            if evaluation else None
        ),
    }


@router.get("")
def list_runs():

    if not ARTIFACTS_DIR.exists():
        return {"runs": []}

    runs = []
    seen: set[str] = set()

    for stage in ("observation", "dynamics"):
        for run_id, path in iter_stage_run_dirs(ARTIFACTS_DIR, stage):
            if run_id in seen or not (path / "config.json").is_file():
                continue
            seen.add(run_id)
            summary = summarize_run(path)
            summary["id"] = run_id
            runs.append(summary)

    for path in sorted(ARTIFACTS_DIR.iterdir()):
        if path.is_symlink() or not path.is_dir():
            continue
        if path.name in {"experiments", "datasets", "benchmarks", "raw"} or path.name.startswith("."):
            continue
        if path.name in seen or not (path / "config.json").is_file():
            continue
        summary = summarize_run(path)
        runs.append(summary)

    return {"runs": runs}


@router.get("/calibration/reports")
def calibration_reports():
    """只读取独立校准实验的评估产物，不加载模型。"""
    reports = []
    if ARTIFACTS_DIR.exists():
        for path in sorted(ARTIFACTS_DIR.iterdir()):
            if path.is_symlink() or not path.is_dir():
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+", path.name):
                continue
            file = path / "evaluation.json"
            if file.is_symlink() or not file.is_file():
                continue
            if not path.name.startswith("mwm-c-"):
                continue
            report = read_json(file)
            if isinstance(report, dict) and report.get("model") == "MWM-C":
                if isinstance(report.get("overall"), dict) and isinstance(report.get("rollout"), list):
                    reports.append({"id": path.name, "report": report})
    return {"reports": reports}


@router.get("/benchmark/probability")
def probability_benchmarks():
    """Read completed B-03 reports without loading model weights."""
    reports = []
    if ARTIFACTS_DIR.exists():
        for path in sorted(ARTIFACTS_DIR.glob("mwm-b-*")):
            if path.is_symlink() or not path.is_dir():
                continue
            file = path / "evaluation.json"
            if file.is_symlink() or not file.is_file():
                continue
            report = read_json(file)
            if isinstance(report, dict) and report.get("task") == "MWM-B-03" and isinstance(report.get("models"), dict):
                reports.append({"id": path.name, "report": report})
    return {"reports": reports}


@router.get("/benchmark/independent")
def independent_benchmarks():
    """Discover completed B-04 reports; no model loading."""
    reports = []
    for path in sorted(ARTIFACTS_DIR.glob("mwm-b-*"), reverse=True):
        if path.is_symlink() or not path.is_dir():
            continue
        file = path / "evaluation.json"
        if file.is_symlink() or not file.is_file():
            continue
        report = read_json(file)
        if isinstance(report, dict) and report.get("task") == "MWM-B-04" and isinstance(report.get("models"), dict) and report["models"]:
            reports.append({"id": path.name, "report": report})
    return {"reports": reports}


@router.get("/benchmark/robustness")
def robustness_benchmarks():
    reports = []
    for path in sorted(ARTIFACTS_DIR.glob("mwm-b-robustness-*"), reverse=True):
        file = path / "evaluation.json"
        if path.is_symlink() or not path.is_dir() or file.is_symlink() or not file.is_file():
            continue
        report = read_json(file)
        if isinstance(report, dict) and report.get("task") in ("MWM-B-05A", "MWM-B-05B", "MWM-B-05C", "MWM-B-05D", "MWM-B-05E") and isinstance(report.get("scenarios"), list) and report["scenarios"]:
            reports.append({"id": path.name, "report": report})
    return {"reports": reports}


def experiment_fingerprints(config, splits, algorithm):
    """研究分组与严格对照分组分离；不读取权重或验证文件内容。"""
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def canonical_path(value):
        if not value:
            return None
        path = Path(value)
        return str((PROJECT_ROOT / path).resolve())

    protocol = {k: config.get(k) for k in (
        "observation_epoch", "feature_keys", "latent_dim", "treatment_alignment",
        "encoder_frozen")}
    for key in ("data", "observation_checkpoint"):
        protocol[key] = canonical_path(config.get(key))
    protocol["splits"] = splits
    controls = {k: config.get(k) for k in (
        "seed", "hidden_dim", "epochs", "batch_size", "lr", "patience",
        "rollout_steps", "device")}
    controls["clinical_weight"] = config.get("clinical_weight", 0.0)
    controls["clinical_horizon"] = config.get("clinical_horizon", 1)
    controls["clinical_decay"] = config.get("clinical_decay", 0.5)
    controls["clinical_loss_type"] = config.get("clinical_loss_type", "mse")
    controls["huber_delta"] = config.get("huber_delta", 1.0)
    controls["selection_metric"] = config.get("selection_metric", "composite")
    controls["time_weight"] = config.get("time_weight", 0.0)
    return {
        "protocol_id": digest(protocol),
        "control_id": digest({"protocol": protocol, "controls": controls}),
        "config_id": digest({"config": config, "splits": splits, "algorithm": algorithm}),
        "controls": controls,
    }


def _delete_resolved_run_dir(run_id: str, expected_model: str) -> str:
    path = resolve_run_dir(ARTIFACTS_DIR, run_id)
    if path is None:
        raise HTTPException(404, f"Run not found: {run_id}")
    config = read_json(path / "config.json", {})
    if not isinstance(config, dict) or config.get("model") != expected_model:
        raise HTTPException(400, f"Not a {expected_model} run: {run_id}")
    try:
        shutil.rmtree(path)
    except OSError as exc:
        raise HTTPException(500, f"Unable to delete {run_id}") from exc
    return run_id


def _delete_dynamics_run_dir(run_id: str) -> str:
    if not run_id.startswith("mwm-d-"):
        raise HTTPException(400, "Only mwm-d-* dynamics runs can be deleted here")
    return _delete_resolved_run_dir(run_id, "MWM-D")


def _maybe_prune_experiment_bundle(experiment_name: str) -> None:
    bundle = experiment_bundle_dir(ARTIFACTS_DIR, experiment_name)
    if not bundle.is_dir() or bundle.is_symlink():
        return
    remaining = [p for p in bundle.iterdir() if not p.name.startswith(".")]
    if remaining:
        return
    try:
        bundle.rmdir()
    except OSError:
        pass


def _delete_dynamics_benchmark_file(report_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", report_id):
        raise HTTPException(400, "Invalid report id")
    root = (ARTIFACTS_DIR / "benchmarks").resolve()
    if root.is_symlink() or not root.is_dir():
        raise HTTPException(404, "Benchmark archive not found")
    path = (root / f"{report_id}.json").resolve()
    if path.parent != root or path.is_symlink() or not path.is_file():
        raise HTTPException(404, f"Report not found: {report_id}")
    report = read_json(path, {})
    if not isinstance(report, dict) or report.get("model") != "MWM-D":
        raise HTTPException(400, f"Not a dynamics benchmark report: {report_id}")
    try:
        path.unlink()
    except OSError as exc:
        raise HTTPException(500, f"Unable to delete {report_id}") from exc
    return report_id


@router.get("/algorithms/dynamics")
def dynamics_experiments():
    """只读已完成的 MWM-D 实验，不加载权重或启动训练。"""
    runs = []
    for run_id, path in iter_stage_run_dirs(ARTIFACTS_DIR, "dynamics"):
        files = [path / name for name in ("config.json", "evaluation.json", "history.json", "splits.json")]
        if any(f.is_symlink() or not f.is_file() for f in files):
            continue
        config, report, history, splits = [read_json(f) for f in files]
        if not isinstance(config, dict) or not isinstance(report, dict):
            continue
        if config.get("model") != "MWM-D" or report.get("model") != "MWM-D":
            continue
        if not isinstance(report.get("test"), dict) or not isinstance(history, list):
            continue
        algorithm = config.get("algorithm", {"type": "mlp"})
        if not isinstance(algorithm, dict) or report.get("algorithm", algorithm) != algorithm:
            continue
        fingerprints = experiment_fingerprints(config, splits, algorithm)
        runs.append({"id": run_id, "modified_at": (path / "evaluation.json").stat().st_mtime, "algorithm": algorithm, "config": config,
                     "report": report, "history": history, "artifact_path": str(path.relative_to(ARTIFACTS_DIR)), **fingerprints})
    return {"runs": runs}


@router.post("/algorithms/dynamics/delete")
def delete_dynamics_experiments(body: DeleteRunsBody):
    """Delete dynamics run dirs (nested or legacy). Optionally remove paired observation + empty experiment bundle."""
    deleted: list[str] = []
    skipped_observation: list[str] = []
    for run_id in dict.fromkeys(body.ids):
        deleted.append(_delete_dynamics_run_dir(run_id))
        name = experiment_name_from_run_id(run_id)
        if body.include_observation:
            obs_id = paired_observation_id(run_id)
            if not obs_id:
                continue
            if resolve_run_dir(ARTIFACTS_DIR, obs_id) is None:
                skipped_observation.append(obs_id)
            else:
                deleted.append(_delete_resolved_run_dir(obs_id, "MWM-O"))
                if name:
                    meta = experiment_bundle_dir(ARTIFACTS_DIR, name) / "meta"
                    if meta.is_dir() and not meta.is_symlink():
                        try:
                            shutil.rmtree(meta)
                            deleted.append(f"{name}/meta")
                        except OSError:
                            pass
        if name:
            _maybe_prune_experiment_bundle(name)
    return {
        "deleted": deleted,
        "count": len(deleted),
        "skipped_observation": skipped_observation,
        "include_observation": body.include_observation,
    }


@router.get("/benchmark/dynamics")
def dynamics_benchmark_reports():
    """Discover independent reports; never mix validation and test groups."""
    root = ARTIFACTS_DIR / "benchmarks"
    reports = []
    if root.is_symlink():
        return {"runs": reports}
    for file in sorted(root.glob("*.json")):
        if file.is_symlink() or not file.is_file():
            continue
        report = read_json(file)
        if not isinstance(report, dict) or report.get("model") != "MWM-D":
            continue
        config, metrics = report.get("config"), report.get("metrics")
        split = report.get("split")
        if split not in ("val", "test") or not isinstance(config, dict) or not isinstance(metrics, dict):
            continue
        if not isinstance(metrics.get("rollout"), list) or not isinstance(metrics.get("per_feature"), dict):
            continue
        provenance = report.get("provenance") or {}
        # Legacy reports cannot establish content equivalence; isolate them.
        protocol = provenance.get("protocol_id") or ("unverified-" + file.stem)
        reports.append({"id": file.stem, "modified_at": file.stat().st_mtime, "protocol_id": split + ":" + protocol,
                        "algorithm": config.get("algorithm", {"type": "mlp"}),
                        "config": config, "history": [], "split": split,
                        "report": {"best_epoch": report.get("best_epoch"), "test": metrics},
                        "provenance": provenance})
    return {"runs": reports}


@router.post("/benchmark/dynamics/delete")
def delete_dynamics_benchmark_reports(body: DeleteRunsBody):
    """Delete independent dynamics benchmark JSON files under artifacts/benchmarks/."""
    deleted = [_delete_dynamics_benchmark_file(report_id) for report_id in dict.fromkeys(body.ids)]
    return {"deleted": deleted, "count": len(deleted)}


@router.get("/benchmark/observation")
def observation_benchmark_reports():
    root = ARTIFACTS_DIR / "benchmarks"
    reports = []
    if root.is_symlink():
        return {"reports": reports}
    for file in sorted(root.glob("*.json")):
        if file.is_symlink() or not file.is_file():
            continue
        report = read_json(file)
        if not isinstance(report, dict) or report.get("model") != "MWM-O":
            continue
        if report.get("split") not in ("val", "test") or not isinstance(report.get("metrics"), dict):
            continue
        if not isinstance(report.get("provenance"), dict) or not report["provenance"].get("protocol_id"):
            continue
        reports.append({"id": file.stem, "modified_at": file.stat().st_mtime, "report": report})
    return {"reports": reports}


@router.get("/{run_id}")
def get_run(run_id: str):

    path = resolve_run(run_id)

    # 仅展示允许的训练产物，不提供任意文件读取。
    allowed_files = [
        "best.pt",
        "last.pt",
        "initial_evaluation.json",
        "encoder.pt",
        "dynamics.pt",
        "predictor.pt",
        "uncertainty.pt",
        "calibration.json",
        "baseline_parameters.json",
        "cohort_report.json",
        "config.json",
        "history.json",
        "evaluation.json",
        "splits.json",
    ]

    files = []

    for name in allowed_files:

        file = path / name

        if file.is_file():
            files.append({
                "name": name,
                "size_bytes": file.stat().st_size,
            })

    return {
        **summarize_run(path),
        "config": read_json(
            path / "config.json", {}
        ),
        "evaluation": read_json(
            path / "evaluation.json"
        ),
        "files": files,
    }


@router.get("/{run_id}/history")
def get_history(run_id: str):

    path = resolve_run(run_id)

    return {
        "run_id": run_id,
        "history": read_json(
            path / "history.json", []
        ),
    }
