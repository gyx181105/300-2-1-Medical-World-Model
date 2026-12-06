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


@lru_cache(maxsize=1)
def load_service():
    from packages.world_model.inference import WorldModelService

    return WorldModelService(
        checkpoint_path=CHECKPOINT,
        data_root=DATA_ROOT,
        device="cpu",
    )


def get_service():
    if not CHECKPOINT.is_file() or not (
        CHECKPOINT.parent / "evaluation.json"
    ).is_file():
        raise HTTPException(
            503,
            "MWM-P 权重或评估报告尚未生成",
        )

    try:
        return load_service()
    except Exception as exc:
        raise HTTPException(
            503,
            "模型加载失败，请检查 inference.py、权重和数据",
        ) from exc


class SimulationRequest(BaseModel):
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

    ready = (
        CHECKPOINT.is_file()
        and (CHECKPOINT.parent / "evaluation.json").is_file()
        and (DATA_ROOT / "manifest.json").is_file()
    )

    return {
        "ready": ready,
        "research_only": True,
        "data_source": "synthetic",
        "model": "MWM-O+D+P",
        "treatments": treatments,
        "max_horizon": 5,
        "min_interval_days": 30,
        "max_interval_days": 120,
    }


@router.get("/patients")
def patients():
    return {"patients": get_service().list_patients()}


@router.get("/patients/{patient_id}")
def patient(patient_id: str):
    try:
        return get_service().get_patient(patient_id)
    except KeyError as exc:
        raise HTTPException(404, "患者不存在") from exc


@router.post("/forecast")
def forecast(request: SimulationRequest):
    try:
        return get_service().simulate(**request.model_dump())
    except KeyError as exc:
        raise HTTPException(404, "患者不存在") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, "模型推理异常") from exc
