"""Studio API adapter; model implementation remains in packages.world_model."""

from __future__ import annotations

import os
import json
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


router = APIRouter(
    prefix="/api/v1/simulation",
    tags=["Simulation Lab"],
)

ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT = Path(
    os.getenv(
        "MWM_P_CHECKPOINT",
        str(ROOT / "artifacts" / "mwm-p-v01" / "best.pt"),
    )
)

DATA_ROOT = Path(
    os.getenv(
        "MWM_DATA_ROOT",
        str(ROOT / "artifacts" / "msp-v01"),
    )
)


def model_paths():
    paths = {"default": CHECKPOINT}
    for folder in sorted([*CHECKPOINT.parent.parent.glob("mwm-p-*"), *CHECKPOINT.parent.parent.glob("mwm-j-*"), *CHECKPOINT.parent.parent.glob("mwm-u-*")]):
        if folder.is_symlink() or not folder.is_dir() or "smoke" in folder.name.lower():
            continue
        paths[folder.name] = folder / "best.pt"
    root = Path(os.getenv("MWM_ARTIFACTS_DIR", str(ROOT / "artifacts"))).resolve()
    for path in sorted(root.rglob("best.pt")):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        try:
            cfg = json.loads((path.parent / "config.json").read_text())
            if cfg.get("model") == "MWM-D" and dynamics_dataset(path).is_file():
                paths["d:" + str(path.parent.relative_to(root))] = path
        except (ValueError, KeyError, OSError, TypeError):
            continue
    return {key: path for key, path in paths.items()
            if path.is_file() and (path.parent / "evaluation.json").is_file()
            and (path.parent / "splits.json").is_file()}


def dynamics_dataset(checkpoint: Path):
    cfg = json.loads((checkpoint.parent / "config.json").read_text())
    path = (ROOT / cfg["data"]).resolve()
    root = Path(os.getenv("MWM_ARTIFACTS_DIR", str(ROOT / "artifacts"))).resolve()
    if path.suffix != ".pt" or not path.is_relative_to(root):
        raise ValueError("MWM-D requires a compiled dataset under artifacts")
    return path


@lru_cache(maxsize=2)
def load_dynamics_service(checkpoint, revision, dataset, data_revision):
    from packages.world_model.dynamics_inference import DynamicsInference
    return DynamicsInference(checkpoint, dataset)


@lru_cache(maxsize=16)
def checkpoint_digest(path: Path, revision: int, size: int):
    from packages.world_model.calibration_loader import sha256_file
    return sha256_file(path)


def calibration_for(checkpoint: Path):
    # Match by actual checkpoint content, not folder name.
    try:
        config = json.loads((checkpoint.parent / "config.json").read_text())
        if config.get("model") != "MWM-U":
            return None
        stat = checkpoint.stat()
        digest = checkpoint_digest(checkpoint, stat.st_mtime_ns, stat.st_size)
        for folder in sorted(checkpoint.parent.parent.glob("mwm-c-*"), reverse=True):
            path = folder / "calibration.json"
            if folder.is_symlink() or not path.is_file() or not (folder / "evaluation.json").is_file():
                continue
            try:
                from packages.world_model.calibration_loader import restore_calibrator
                payload = json.loads(path.read_text())
                if payload.get("source_checkpoint_sha256") == digest and payload.get("source_model") == "MWM-U":
                    restore_calibrator(payload, expected_horizon=config["max_horizon"])
                    return path
            except (ValueError, KeyError, OSError, TypeError):
                continue
    except (ValueError, KeyError, OSError, ImportError):
        pass
    return None


def resolve_data_root(checkpoint: Path) -> Path:
    """Prefer the dataset recorded in the checkpoint config (supports compiled .pt)."""
    try:
        config = json.loads((checkpoint.parent / "config.json").read_text())
    except (OSError, json.JSONDecodeError, TypeError):
        return DATA_ROOT

    raw = config.get("data")
    if not raw and config.get("model") == "MWM-U":
        raw = (config.get("world_model_config") or {}).get("data")
    if not raw:
        raw = (config.get("dynamics_config") or {}).get("data")
    if not raw:
        return DATA_ROOT

    path = Path(raw)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path if path.exists() else DATA_ROOT


@lru_cache(maxsize=3)
def load_service(checkpoint: Path, revision: int, calibration: Path | None = None, calibration_revision: str = ""):
    from packages.world_model.inference import WorldModelService

    return WorldModelService(
        checkpoint_path=checkpoint,
        data_root=resolve_data_root(checkpoint),
        device="cpu",
        calibration_path=calibration,
    )


def get_service(model_id: str = "default", calibrated: bool = False):
    checkpoint = model_paths().get(model_id)
    if checkpoint is None:
        raise HTTPException(503, "模型产物尚未就绪")
    try:
        if model_id.startswith("d:"):
            if calibrated:
                raise HTTPException(422, "MWM-D only supports point forecasts")
            dataset = dynamics_dataset(checkpoint)
            return load_dynamics_service(checkpoint, checkpoint.stat().st_mtime_ns,
                                         dataset, dataset.stat().st_mtime_ns)
        calibration = calibration_for(checkpoint) if calibrated else None
        if calibrated and calibration is None:
            raise HTTPException(422, "当前模型没有匹配的校准产物")
        revision = hashlib.sha256(calibration.read_bytes()).hexdigest() if calibration else ""
        return load_service(checkpoint, checkpoint.stat().st_mtime_ns, calibration, revision)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            503,
            "模型加载失败，请检查 inference.py、权重和数据",
        ) from exc


class SimulationRequest(BaseModel):
    model_id: str = "default"
    patient_id: str
    start_index: int = Field(ge=0)
    mode: Literal["replay", "simulation"] = "replay"
    horizon: int = Field(default=5, ge=1, le=5)
    interval_days: int = Field(default=30, ge=30, le=120)
    modality: str = "none"
    dose_intensity: float = Field(default=1.0, ge=0, le=1)
    interval_method: Literal["gaussian", "conformal"] = "gaussian"


@router.get("/status")
def status():
    treatments: list[str] = []
    try:
        from packages.data.dataset import TREATMENT_MODALITIES

        treatments = list(TREATMENT_MODALITIES)
    except Exception:
        pass

    models = []
    for key, path in model_paths().items():
        calibration = calibration_for(path)
        models.append({"id": key, "label": key[2:] if key.startswith("d:") else path.parent.name,
                       "calibration_available": calibration is not None,
                       "calibration_id": calibration.parent.name if calibration else None})
    return {
        "models": models,
        "ready": bool(models),
        "research_only": True,
        "data_source": "synthetic",
        "model": "MWM-O+D+P",
        "treatments": treatments,
        "max_horizon": 5,
        "min_interval_days": 30,
        "max_interval_days": 120,
    }


@router.get("/patients")
def patients(model_id: str = "default"):
    return {"patients": get_service(model_id).list_patients()}


@router.get("/patients/{patient_id}")
def patient(patient_id: str, model_id: str = "default"):
    try:
        return get_service(model_id).get_patient(patient_id)
    except KeyError as exc:
        raise HTTPException(404, "患者不存在") from exc


@router.post("/forecast")
def forecast(request: SimulationRequest):
    try:
        return get_service(request.model_id, request.interval_method == "conformal").simulate(**request.model_dump(exclude={"model_id"}))
    except KeyError as exc:
        raise HTTPException(404, "患者不存在") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, "模型推理异常") from exc
