"""Local research-only job manager. Run Studio with one worker, without reload.
No shell commands, arbitrary paths, or PID-based recovery.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from apps.back.routes.training_runs import ARTIFACTS_DIR, PROJECT_ROOT
from packages.training.artifact_paths import iter_stage_run_dirs, resolve_run_dir

router = APIRouter(prefix="/api/v1/algorithm-jobs", tags=["Algorithm Jobs"])
ROOT = ARTIFACTS_DIR / ".algorithm-jobs"
LOCK = threading.RLock()
PROCESSES = {}


class TemporalGroups(BaseModel):
    elapsed_time: bool = True
    state_change: bool = True
    historical_trend: bool = True
    observation_age: bool = True
    treatment_history: bool = True


class JobConfig(BaseModel):
    stage: Literal["observation", "dynamics"] = "dynamics"
    encoder: Literal["gru", "mlp", "lstm", "transformer", "dual_axis_transformer", "multiscale_transformer"] = "gru"
    decoder: Literal["mlp", "linear"] = "mlp"
    mask_ratio: float = Field(0.2, gt=0, lt=1)
    algorithm: Literal["mlp", "residual", "time_gated_residual", "neural_ode", "multiscale"] = "mlp"
    gate: Literal["linear", "log", "exponential"] = "exponential"
    tau_days: float = Field(30, gt=0, le=3650)
    step_days: float = Field(30.0, gt=0, le=3650, allow_inf_nan=False)
    clinical_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    clinical_horizon: int = Field(1, ge=1, le=5)
    clinical_decay: float = Field(0.5, ge=0, le=1, allow_inf_nan=False)
    clinical_loss_type: Literal["mse", "huber"] = "mse"
    huber_delta: float = Field(1.0, gt=0, allow_inf_nan=False)
    selection_metric: Literal["composite", "clinical", "latent"] = "composite"
    time_weight: float = Field(0.0, ge=0, allow_inf_nan=False)
    epochs: int = Field(100, ge=1, le=1000)
    batch_size: int = Field(32, ge=1, le=512)
    lr: float = Field(0.001, gt=0, le=1)
    patience: int = Field(15, ge=1, le=1000)
    rollout_steps: int = Field(3, ge=1, le=20)
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    data: str = "msp-v01"
    observation: str = "mwm-o-v01"
    temporal_features: bool = False
    temporal_window: int = Field(3, ge=2, le=32)
    temporal_projection_dim: int = Field(128, ge=1, le=512)
    temporal_fusion: Literal["gated"] = "gated"
    temporal_normalization: Literal["train_zscore"] = "train_zscore"
    temporal_validity_mask: bool = True
    temporal_groups: TemporalGroups = Field(default_factory=TemporalGroups)
    num_heads: int = Field(4, ge=1, le=32)
    num_layers: int = Field(2, ge=1, le=16)
    ffn_dim: int = Field(256, ge=1, le=4096)


def source(name):
    """Resolve a run checkpoint dir or a dataset path under artifacts/.

    Prefer compiled ``datasets/{name}.pt`` over a same-named raw cohort directory.
    Only ``mwm-*`` ids go through logical run-dir resolution first.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise HTTPException(400, "Invalid source ID")
    # Training / benchmark checkpoint ids only — never treat cohort names as runs.
    if name.startswith("mwm-"):
        path = resolve_run_dir(ARTIFACTS_DIR, name)
        if path is not None:
            return path

    root = ARTIFACTS_DIR.resolve()
    candidates: list[Path] = []
    if name.endswith(".pt"):
        candidates.append(ARTIFACTS_DIR / "datasets" / name)
    else:
        candidates.extend(
            [
                ARTIFACTS_DIR / "datasets" / f"{name}.pt",
                ARTIFACTS_DIR / "datasets" / name,
                ARTIFACTS_DIR / "raw" / name,
                ARTIFACTS_DIR / name,
            ]
        )

    for candidate in candidates:
        if candidate.is_symlink():
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(root):
            continue
        if resolved.is_dir() or resolved.is_file():
            return resolved
    raise HTTPException(400, "Source directory unavailable")


def record_path(job_id):
    if not re.fullmatch(r"(?:mwm-[od]-job|benchmark-job)-[0-9a-f]{32}", job_id):
        raise HTTPException(404, "Job not found")
    return ROOT / (job_id + ".json")


def save(job):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = record_path(job["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def progress(job):
    if job.get("kind") == "benchmark":
        return job
    path = ARTIFACTS_DIR / job["id"] / "history.json"
    epoch = 0
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
        if history:
            epoch = int(history[-1]["epoch"])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return {**job, "epoch": epoch, "max_epochs": job["config"]["epochs"]}


def report_id(job):
    return job.get("report_id", job["id"])


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_result(job):
    if job.get("kind") == "benchmark":
        try:
            report = json.loads((ARTIFACTS_DIR / "benchmarks" / (report_id(job) + ".json")).read_text())
            c = job["config"]
            return (report["model"] == ("MWM-O" if c["stage"] == "observation" else "MWM-D")
                    and report["split"] == c["split"] and report["run"] == c["run"]
                    and bool(report["provenance"]["protocol_id"]))
        except (OSError, ValueError, KeyError, TypeError):
            return False
    out = ARTIFACTS_DIR / job["id"]
    try:
        config = json.loads((out / "config.json").read_text())
        report = json.loads((out / "evaluation.json").read_text())
        c = job["config"]
        if c.get("stage") == "observation":
            return (config.get("model") == report.get("model") == "MWM-O"
                    and (config.get("encoder_config") or {}).get("type") == c["encoder"]
                    and config.get("decoder_config") == {"type": c["decoder"]}
                    and all(config.get(k) == c[k] for k in ("epochs", "batch_size", "lr", "patience", "mask_ratio"))
                    and (out / "best.pt").is_file())
        expected = {"type": c["algorithm"]}
        if c["algorithm"] == "time_gated_residual":
            expected.update(gate=c["gate"], tau_days=c["tau_days"])
        if c["algorithm"] == "neural_ode":
            expected["step_days"] = c.get("step_days", 30.0)
        return (config.get("algorithm") == report.get("algorithm") == expected
                and all(config.get(k) == c[k] for k in
                        ("epochs", "batch_size", "lr", "patience", "rollout_steps"))
                and config.get("clinical_weight", 0.0) == c.get("clinical_weight", 0.0)
                and report.get("clinical_weight", 0.0) == c.get("clinical_weight", 0.0)
                and config.get("time_weight", 0.0) == c.get("time_weight", 0.0)
                and report.get("time_weight", 0.0) == c.get("time_weight", 0.0)
                and fingerprint(source(c["observation"]) / "best.pt") == job["source_sha256"]
                and (out / "best.pt").is_file())
    except (OSError, ValueError, KeyError, HTTPException):
        return False


def load(job_id):
    path = record_path(job_id)
    if not path.is_file():
        raise HTTPException(404, "Job not found")
    job = json.loads(path.read_text(encoding="utf-8"))
    proc = PROCESSES.get(job_id)
    if job["status"] in ("running", "stopping"):
        if proc is None:
            job["status"] = "unknown"
        elif proc.poll() is not None:
            job["returncode"] = proc.returncode
            job["status"] = "stopped" if job["status"] == "stopping" else (
                "completed" if proc.returncode == 0 and
                verify_result(job) else "failed")
            PROCESSES.pop(job_id)
            if job.get("kind") == "benchmark":
                job["finished_at"] = now()
                if job.get("started_at"):
                    job["elapsed_seconds"] = max(0, (datetime.fromisoformat(job["finished_at"]) - datetime.fromisoformat(job["started_at"])).total_seconds())
            save(job)
    return progress(job)


@router.get("/observations")
def observations():
    runs = []
    for run_id, path in iter_stage_run_dirs(ARTIFACTS_DIR, "observation"):
        try:
            config = json.loads((path / "config.json").read_text())
            report = json.loads((path / "evaluation.json").read_text())
            if config.get("model") == report.get("model") == "MWM-O" and (path / "best.pt").is_file():
                runs.append({"id": run_id, "config": config, "report": report})
        except (OSError, ValueError, AttributeError):
            continue
    return {"runs": runs}


class BenchmarkConfig(BaseModel):
    stage: Literal["observation", "dynamics"]
    run: str
    data: str
    split: Literal["val", "test"] = "val"
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"


@router.get("/benchmark/sources")
def benchmark_sources():
    runs, datasets = [], []
    if ARTIFACTS_DIR.is_dir():
        pt_names: list[str] = []
        dir_names: list[str] = []
        datasets_root = ARTIFACTS_DIR / "datasets"
        if datasets_root.is_dir() and not datasets_root.is_symlink():
            for path in sorted(datasets_root.glob("*.pt")):
                if path.is_file() and not path.is_symlink():
                    pt_names.append(path.stem)
        for folder in (ARTIFACTS_DIR, ARTIFACTS_DIR / "raw"):
            if not folder.is_dir() or folder.is_symlink():
                continue
            for path in sorted(folder.iterdir()):
                if path.is_symlink() or not path.is_dir():
                    continue
                if (path / "manifest.json").is_file():
                    dir_names.append(path.name)
        for stage, model in (("observation", "MWM-O"), ("dynamics", "MWM-D")):
            for run_id, path in iter_stage_run_dirs(ARTIFACTS_DIR, stage):
                try:
                    c = json.loads((path / "config.json").read_text())
                    if c.get("model") == model and (path / "best.pt").is_file() and (path / "evaluation.json").is_file():
                        runs.append({"id": run_id, "stage": stage,
                                     "encoder": c.get("encoder_config"), "decoder": c.get("decoder_config"),
                                     "checkpoint_modified_at": datetime.fromtimestamp((path / "best.pt").stat().st_mtime, timezone.utc).isoformat()})
                except (OSError, ValueError, AttributeError):
                    continue
        # Prefer compiled .pt stem when both raw cohort and dataset share a name.
        datasets = list(dict.fromkeys([*pt_names, *dir_names]))
    return {"runs": runs, "datasets": datasets}


@router.post("/benchmark/create")
def create_benchmark(config: BenchmarkConfig):
    source(config.data)
    source(config.run)
    if not any(r["id"] == config.run and r["stage"] == config.stage for r in benchmark_sources()["runs"]):
        raise HTTPException(400, "Completed checkpoint required")
    with LOCK:
        job = {"id": "benchmark-job-" + uuid.uuid4().hex, "kind": "benchmark",
               "status": "created", "created_at": now(), "config": config.model_dump()}
        save(job)
        return job


def start_benchmark(job):
    c = BenchmarkConfig(**job["config"])
    run, data = source(c.run), source(c.data)
    job["started_at"] = now()
    job["report_id"] = c.run + "-" + c.split + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + job["id"][-8:]
    out = ARTIFACTS_DIR / "benchmarks" / (report_id(job) + ".json")
    if out.exists():
        raise HTTPException(409, "Output already exists")
    script = "benchmark_observation.py" if c.stage == "observation" else "benchmark_dynamics.py"
    cmd = [sys.executable, "-u", str(PROJECT_ROOT / "scripts" / script),
           "--run", str(run), "--run-id", c.run, "--data", str(data), "--out", str(out),
           "--split", c.split, "--device", c.device]
    job["status"] = "running"
    save(job)
    try:
        with (ROOT / (job["id"] + ".log")).open("xb") as log:
            PROCESSES[job["id"]] = subprocess.Popen(cmd, cwd=PROJECT_ROOT,
                env=dict(os.environ, PYTHONPATH=str(PROJECT_ROOT)), stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    except OSError as exc:
        job["status"] = "failed"
        job["finished_at"] = now()
        save(job)
        raise HTTPException(500, "Unable to start benchmark") from exc
    return job


class BenchmarkBatch(BaseModel):
    stage: Literal["observation", "dynamics"]
    runs: list[str] = Field(min_length=1, max_length=20)
    data: str
    split: Literal["val", "test"] = "val"
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"


def run_batch(ids):
    for job_id in ids:
        while True:
            with LOCK:
                job = load(job_id)
                if job["status"] != "queued":
                    break
                active = all_jobs()["jobs"]
                if any(j["status"] == "unknown" for j in active):
                    job["status"] = "failed"
                    job["finished_at"] = now()
                    job["error"] = "Manual recovery required"
                    save(job)
                    break
                if not any(j["status"] in ("running", "stopping") for j in active):
                    try:
                        if job.get("comparison_id"):
                            from packages.training.benchmark_provenance import dataset_sha256
                            c = job["config"]
                            if job.get("depends_on") and load(job["depends_on"])["status"] != "completed":
                                raise RuntimeError("Training did not complete")
                            if dataset_sha256(source(c["data"])) != job["comparison_dataset_sha256"]:
                                raise RuntimeError("Comparison dataset changed")
                            if job.get("comparison_observation_sha256"):
                                obs = c.get("observation") or job["comparison_observation"]
                                if fingerprint(source(obs) / "best.pt") != job["comparison_observation_sha256"]:
                                    raise RuntimeError("Comparison observation changed")
                        launch_job(job)
                    except Exception as exc:
                        job["status"] = "failed"
                        job["finished_at"] = now()
                        job["error"] = str(exc)
                        save(job)
                    break
            time.sleep(0.5)
        while True:
            with LOCK:
                if load(job_id)["status"] not in ("running", "stopping"):
                    break
            time.sleep(0.5)


@router.post("/benchmark/batch")
def create_batch(config: BenchmarkBatch):
    with LOCK:
        if any(j["status"] in ("running", "stopping", "unknown", "queued") for j in all_jobs()["jobs"]):
            raise HTTPException(409, "Another job is active or queued")
        configs = [BenchmarkConfig(stage=config.stage, run=r, data=config.data, split=config.split, device=config.device) for r in dict.fromkeys(config.runs)]
        available = benchmark_sources()
        if config.data not in available["datasets"] or any(not any(r["id"] == c.run and r["stage"] == c.stage for r in available["runs"]) for c in configs):
            raise HTTPException(400, "Invalid dataset or checkpoint")
        records = [create_benchmark(c) for c in configs]
        for job in records:
            job["status"] = "queued"
            save(job)
        threading.Thread(target=run_batch, args=([j["id"] for j in records],), daemon=True).start()
        return {"jobs": records}


@router.get("/live/training")
def live_training():
    from packages.training.live_monitor import ROOT as LIVE_ROOT
    records = []
    for path in LIVE_ROOT.glob("*.json"):
        try:
            row = json.loads(path.read_text())
            if row["status"] == "running":
                try:
                    os.kill(int(row["pid"]), 0)
                except ProcessLookupError:
                    row["status"] = "interrupted"
                except PermissionError:
                    pass
            records.append(row)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    records.sort(key=lambda row: row["started_at"], reverse=True)
    return {"runs": records}


def _live_training_row(run_id: str):
    from packages.training.live_monitor import ROOT as LIVE_ROOT

    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise HTTPException(404, "Run not found")
    try:
        row = json.loads((LIVE_ROOT / (run_id + ".json")).read_text())
    except (OSError, ValueError):
        raise HTTPException(404, "Run not found")
    out = Path(row["out"]).resolve()
    # Only serve artifacts inside the project artifact directory.
    if not out.is_relative_to(ARTIFACTS_DIR.resolve()):
        raise HTTPException(400, "Live output must be inside artifacts")
    return row, out


@router.get("/live/training/{run_id}")
def live_training_metrics(run_id: str):
    row, out = _live_training_row(run_id)
    result = {"history": [], "report": None, "config": None, "run": row}
    for key, name in (("history", "history.json"), ("report", "evaluation.json"), ("config", "config.json")):
        try:
            result[key] = json.loads((out / name).read_text())
        except (OSError, ValueError):
            pass
    return result


@router.get("/live/training/{run_id}/log")
def live_training_log(run_id: str):
    """Tail stdout captured for a terminal-launched training run."""
    from packages.training.live_monitor import (
        ROOT as LIVE_ROOT,
        read_log_tail,
        synthesize_history_log,
    )

    row, out = _live_training_row(run_id)
    candidates = []
    for key in ("log", "train_log"):
        raw = row.get(key)
        if isinstance(raw, str) and raw.strip():
            candidates.append(Path(raw))
    candidates.extend(
        [
            LIVE_ROOT / (run_id + ".log"),
            out / "train.log",
        ]
    )

    source = None
    tail = ""
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        # Stay inside the project artifact tree.
        if not (
            resolved.is_relative_to(ARTIFACTS_DIR.resolve())
            or resolved.is_relative_to(LIVE_ROOT.resolve())
        ):
            continue
        if resolved.is_file():
            tail = read_log_tail(resolved)
            if tail.strip():
                source = str(resolved)
                break

    if not tail.strip():
        history = []
        try:
            history = json.loads((out / "history.json").read_text())
        except (OSError, ValueError):
            history = []
        tail = synthesize_history_log(history if isinstance(history, list) else [], row.get("stage", ""))
        source = "history.json" if tail else None

    return {
        "run": row,
        "log": tail,
        "source": source,
        "empty": not bool(tail.strip()),
    }


@router.get("/{job_id}/metrics")
def metrics(job_id: str):
    with LOCK:
        job = load(job_id)
        result = {"job": job, "history": [], "report": None}
        if job.get("kind") == "benchmark":
            try:
                path = ARTIFACTS_DIR / "benchmarks" / (report_id(job) + ".json")
                result["report"] = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            return result
        out = ARTIFACTS_DIR / job_id
        for key, filename in (("history", "history.json"), ("report", "evaluation.json")):
            try:
                result[key] = json.loads((out / filename).read_text())
            except (OSError, ValueError):
                pass
        return result


@router.get("/registry")
def registry():
    return {"algorithms": ["mlp", "residual", "time_gated_residual", "neural_ode", "multiscale"],
            "gates": ["linear", "log", "exponential"],
            "encoders": ["gru", "mlp", "lstm", "transformer", "dual_axis_transformer", "multiscale_transformer"], "decoders": ["mlp", "linear"]}


def all_jobs():
    with LOCK:
        return {"jobs": [load(p.stem) for p in sorted([*ROOT.glob("mwm-[od]-job-*.json"), *ROOT.glob("benchmark-job-*.json")], reverse=True)]}


@router.get("")
def jobs():
    return {"jobs": [j for j in all_jobs()["jobs"] if j.get("kind") != "benchmark"]}


@router.get("/benchmark/jobs")
def benchmark_jobs():
    return {"jobs": [j for j in all_jobs()["jobs"] if j.get("kind") == "benchmark"]}


@router.post("")
def create(config: JobConfig):
    source(config.data)
    if config.stage == "dynamics":
        observation = source(config.observation)
        if not (observation / "best.pt").is_file():
            raise HTTPException(400, "Observation checkpoint missing")
    if config.temporal_features:
        if config.stage != "observation":
            raise HTTPException(400, "Temporal features apply to observation training")
        if config.encoder != "transformer":
            raise HTTPException(400, "Temporal features require transformer encoder")
        if config.temporal_projection_dim != 128:
            raise HTTPException(400, "temporal_projection_dim must be 128")
        if not any(config.temporal_groups.model_dump().values()):
            raise HTTPException(400, "Enable at least one temporal feature group")
    with LOCK:
        job = {"id": ("mwm-o-job-" if config.stage == "observation" else "mwm-d-job-") + uuid.uuid4().hex, "status": "created",
               "config": config.model_dump()}
        save(job)
        return job


@router.post("/{job_id}/start")
def start(job_id: str):
    with LOCK:
        job = load(job_id)
        if job["status"] != "created":
            raise HTTPException(409, "Only new jobs can start")
        if any(j["status"] in ("running", "stopping", "unknown", "queued") for j in all_jobs()["jobs"]):
            raise HTTPException(409, "Another job is active or requires manual recovery")
        return launch_job(job)


def launch_job(job):
    job_id = job['id']
    if job.get("kind") == "benchmark":
        return start_benchmark(job)
    c = JobConfig(**job["config"])
    data = source(c.data)
    out = ARTIFACTS_DIR / job_id
    if out.exists():
        raise HTTPException(409, "Output already exists")
    script = "train_observation.py" if c.stage == "observation" else "train_dynamics.py"
    cmd = [sys.executable, "-u", str(PROJECT_ROOT / "scripts" / script),
           "--data", str(data), "--out", str(out)]
    common = {"epochs", "batch_size", "lr", "patience", "device"}
    if c.stage == "observation":
        keys = common | {"encoder", "decoder", "mask_ratio"}
        if c.encoder in {"transformer", "dual_axis_transformer", "multiscale_transformer"}:
            cmd.extend([
                "--num-heads", str(c.num_heads),
                "--num-layers", str(c.num_layers),
                "--ffn-dim", str(c.ffn_dim),
            ])
        if c.temporal_features:
            cmd.extend([
                "--temporal-features", "1",
                "--temporal-window", str(c.temporal_window),
                "--temporal-projection-dim", str(c.temporal_projection_dim),
                "--temporal-fusion", c.temporal_fusion,
                "--temporal-normalization", c.temporal_normalization,
                "--temporal-groups", json.dumps(c.temporal_groups.model_dump(), separators=(",", ":")),
            ])
            cmd.append(
                "--temporal-validity-mask"
                if c.temporal_validity_mask
                else "--no-temporal-validity-mask"
            )
    else:
        obs = source(c.observation)
        cmd.extend(["--observation", str(obs)])
        job["source_sha256"] = fingerprint(obs / "best.pt")
        keys = common | {"algorithm", "gate", "tau_days", "step_days",
                         "time_weight", "clinical_weight", "clinical_horizon",
                         "clinical_decay", "clinical_loss_type", "huber_delta",
                         "selection_metric", "rollout_steps"}
    for key, value in c.model_dump(include=keys).items():
        cmd.extend(["--" + ("dynamics" if key == "algorithm" else key.replace("_", "-")), str(value)])
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT), MWM_MANAGED_JOB="1")
    job["status"] = "running"
    save(job)
    try:
        with (ROOT / (job_id + ".log")).open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    except OSError as exc:
        job["status"] = "failed"
        save(job)
        raise HTTPException(500, "Unable to start training") from exc
    PROCESSES[job_id] = proc
    job["status"] = "running"
    save(job)
    return job


@router.post("/{job_id}/stop")
def stop(job_id: str):
    with LOCK:
        job = load(job_id)
        if job["status"] != "running" or job_id not in PROCESSES:
            raise HTTPException(409, "Job is not managed and running")
        PROCESSES[job_id].terminate()
        job["status"] = "stopping"
        save(job)
        return job


@router.get("/{job_id}/log")
def log(job_id: str):
    with LOCK:
        job = load(job_id)
        path = ROOT / (job_id + ".log")
        tail = ""
        if path.is_file():
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 65536))
                tail = f.read(65536).decode("utf-8", errors="replace")
        return {"job": job, "log": tail}


@router.delete("/{job_id}")
def delete(job_id: str):
    """Remove a finished queue record, log, and local artifact directory."""
    with LOCK:
        job = load(job_id)
        if job["status"] in ("running", "stopping", "unknown", "queued") or job.get("comparison_id"):
            raise HTTPException(409, "Stop or recover the job before deleting")
        if job.get("kind") == "benchmark":
            raise HTTPException(409, "Benchmark records are retained")
        if any(j["config"].get("stage", "dynamics") == "dynamics" and j["config"].get("observation") == job_id for j in jobs()["jobs"]):
            raise HTTPException(409, "Observation is referenced by a dynamics job")
        PROCESSES.pop(job_id, None)
        record = record_path(job_id)
        log_path = ROOT / (job_id + ".log")
        out = ARTIFACTS_DIR / job_id
        try:
            record.unlink(missing_ok=True)
            log_path.unlink(missing_ok=True)
            if out.is_dir() and not out.is_symlink() and out.resolve().parent == ARTIFACTS_DIR.resolve():
                shutil.rmtree(out)
        except OSError as exc:
            raise HTTPException(500, "Unable to delete job files") from exc
        return {"id": job_id, "deleted": True}


class ComparisonConfig(JobConfig):
    algorithms: list[Literal["mlp", "residual", "time_gated_residual", "neural_ode"]] = Field(default_factory=list, max_length=4)
    encoders: list[Literal["gru", "lstm", "mlp"]] = Field(default_factory=list, max_length=3)
    decoders: list[Literal["mlp", "linear"]] = Field(default_factory=list, max_length=2)


@router.post("/comparison/create")
def create_comparison(config: ComparisonConfig):
    from packages.training.benchmark_provenance import dataset_sha256
    with LOCK:
        if any(j["status"] in ("running", "stopping", "unknown", "queued") for j in all_jobs()["jobs"]):
            raise HTTPException(409, "Another job is active or queued")
        common = config.model_dump(exclude={"algorithms", "encoders", "decoders"})
        if config.stage == "observation":
            variants = [{"encoder": e, "decoder": d} for e in dict.fromkeys(config.encoders)
                        for d in dict.fromkeys(config.decoders)]
        else:
            variants = [{"algorithm": a} for a in dict.fromkeys(config.algorithms)]
        if len(variants) < 2:
            raise HTTPException(400, "Select at least two distinct model combinations")
        configs = [JobConfig(**{**common, **variant}) for variant in variants]
        data_hash = dataset_sha256(source(config.data))
        shared = {"comparison_id": uuid.uuid4().hex, "comparison_dataset_sha256": data_hash}
        if config.stage == "dynamics":
            shared.update(comparison_observation_sha256=fingerprint(source(config.observation) / "best.pt"),
                          comparison_observation=config.observation)
        records = []
        for c in configs:
            job = create(c)
            job.update(status="queued", **shared)
            save(job)
            records.append(job)
            evaluation = {"id": "benchmark-job-" + uuid.uuid4().hex, "kind": "benchmark",
                          "status": "queued", "created_at": now(), **shared,
                          "depends_on": job["id"],
                          "config": BenchmarkConfig(stage=config.stage, run=job["id"], data=config.data,
                                                    split="val", device=config.device).model_dump()}
            save(evaluation)
            records.append(evaluation)
        threading.Thread(target=run_batch, args=([j["id"] for j in records],), daemon=True).start()
        return {"comparison_id": shared["comparison_id"], "jobs": records}


@router.get("/comparison/jobs")
def comparison_jobs():
    return {"jobs": [j for j in all_jobs()["jobs"] if j.get("comparison_id")]}
