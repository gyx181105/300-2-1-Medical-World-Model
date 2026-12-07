"""Local research-only job manager. Run Studio with one worker, without reload.
No shell commands, arbitrary paths, or PID-based recovery.
"""
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from apps.back.routes.training_runs import ARTIFACTS_DIR, PROJECT_ROOT

router = APIRouter(prefix="/api/v1/algorithm-jobs", tags=["Algorithm Jobs"])
ROOT = ARTIFACTS_DIR / ".algorithm-jobs"
LOCK = threading.RLock()
PROCESSES = {}


class JobConfig(BaseModel):
    algorithm: Literal["mlp", "residual", "time_gated_residual"] = "mlp"
    gate: Literal["linear", "log", "exponential"] = "exponential"
    tau_days: float = Field(30, gt=0, le=3650)
    epochs: int = Field(100, ge=1, le=1000)
    batch_size: int = Field(32, ge=1, le=512)
    lr: float = Field(0.001, gt=0, le=1)
    patience: int = Field(15, ge=1, le=1000)
    rollout_steps: int = Field(3, ge=1, le=20)
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    data: str = "msp-v01"
    observation: str = "mwm-o-v01"


def source(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise HTTPException(400, "Invalid source ID")
    path = ARTIFACTS_DIR / name
    if path.is_symlink() or not path.is_dir():
        raise HTTPException(400, "Source directory unavailable")
    return path


def record_path(job_id):
    if not re.fullmatch(r"mwm-d-job-[0-9a-f]{32}", job_id):
        raise HTTPException(404, "Job not found")
    return ROOT / (job_id + ".json")


def save(job):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = record_path(job["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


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
                (ARTIFACTS_DIR / job_id / "evaluation.json").is_file() else "failed")
            PROCESSES.pop(job_id)
            save(job)
    return job


@router.get("/registry")
def registry():
    return {"algorithms": ["mlp", "residual", "time_gated_residual"],
            "gates": ["linear", "log", "exponential"]}


@router.get("")
def jobs():
    with LOCK:
        return {"jobs": [load(p.stem) for p in sorted(ROOT.glob("mwm-d-job-*.json"), reverse=True)]}


@router.post("")
def create(config: JobConfig):
    source(config.data)
    observation = source(config.observation)
    if not (observation / "best.pt").is_file():
        raise HTTPException(400, "Observation checkpoint missing")
    with LOCK:
        job = {"id": "mwm-d-job-" + uuid.uuid4().hex, "status": "created",
               "config": config.model_dump()}
        save(job)
        return job


@router.post("/{job_id}/start")
def start(job_id: str):
    with LOCK:
        job = load(job_id)
        if job["status"] != "created":
            raise HTTPException(409, "Only new jobs can start")
        if any(j["status"] in ("running", "stopping", "unknown") for j in jobs()["jobs"]):
            raise HTTPException(409, "Another job is active or requires manual recovery")
        c = JobConfig(**job["config"])
        data, obs = source(c.data), source(c.observation)
        out = ARTIFACTS_DIR / job_id
        if out.exists():
            raise HTTPException(409, "Output already exists")
        cmd = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/train_dynamics.py"),
               "--data", str(data), "--observation", str(obs), "--out", str(out)]
        for key, value in c.model_dump(exclude={"data", "observation"}).items():
            cmd.extend(["--" + ("dynamics" if key == "algorithm" else key.replace("_", "-")), str(value)])
        env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
        with (ROOT / (job_id + ".log")).open("xb") as log:
            proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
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
