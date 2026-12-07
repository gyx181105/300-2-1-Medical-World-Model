"""Studio API adapter; model implementation remains in packages.world_model."""

from __future__ import annotations

import os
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
    return {key: path for key, path in paths.items()
            if path.is_file() and (path.parent / "evaluation.json").is_file()
            and (path.parent / "splits.json").is_file()}


@lru_cache(maxsize=3)
def load_service(checkpoint: Path, revision: int):
    from packages.world_model.inference import WorldModelService

    return WorldModelService(
        checkpoint_path=checkpoint,
        data_root=DATA_ROOT,
        device="cpu",
    )


def get_service(model_id: str = "default"):
    checkpoint = model_paths().get(model_id)
    if checkpoint is None:
        raise HTTPException(503, "模型产物尚未就绪")
    try:
        return load_service(checkpoint, checkpoint.stat().st_mtime_ns)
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


@router.get("/status")
def status():
    treatments: list[str] = []
    try:
        from packages.data.dataset import TREATMENT_MODALITIES

        treatments = list(TREATMENT_MODALITIES)
    except Exception:
        pass

    models = [{"id": key, "label": path.parent.name} for key, path in model_paths().items()]
    return {
        "models": models,
        "ready": bool(models) and (DATA_ROOT / "manifest.json").is_file(),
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
        return get_service(request.model_id).simulate(**request.model_dump(exclude={"model_id"}))
    except KeyError as exc:
        raise HTTPException(404, "患者不存在") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, "模型推理异常") from exc
