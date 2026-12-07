import json
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from apps.back.routes.training_runs import resolve_run, PROJECT_ROOT

router = APIRouter(prefix="/api/v1/state-evolution", tags=["State Evolution"])


def service(run_id):
    from packages.world_model.state_evolution import StateEvolution
    path = resolve_run(run_id)
    try:
        config = json.loads((path / "config.json").read_text())
        if config.get("model") != "MWM-D" or not (path / "evaluation.json").is_file():
            raise ValueError("Completed MWM-D run required")
        return StateEvolution(path / "best.pt", PROJECT_ROOT / config["data"])
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(422, "Unable to load completed dynamics run") from exc


class ForecastRequest(BaseModel):
    run_id: str
    patient_id: str
    start_index: int = Field(ge=0, le=23)
    days: list[int] = Field(default_factory=lambda: [7, 15, 30, 60, 90, 180], min_length=1, max_length=53)
    modality: str = "none"
    dose_intensity: float = Field(0, ge=0, le=1)
    mode: Literal["direct", "sequential"] = "direct"


@router.get("/patients")
def patients(run_id: str):
    from packages.data.dataset import TREATMENT_MODALITIES
    return {"patients": service(run_id).list_patients(), "treatments": list(TREATMENT_MODALITIES)}


@router.post("/forecast")
def forecast(request: ForecastRequest):
    if any(not 1 <= d <= 365 for d in request.days):
        raise HTTPException(422, "Forecast days must be between 1 and 365")
    try:
        return service(request.run_id).forecast(**request.model_dump(exclude={"run_id"}))
    except KeyError as exc:
        raise HTTPException(404, "Patient unavailable") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


class ReplayRequest(BaseModel):
    run_id: str
    patient_id: str
    start_index: int = Field(ge=0, le=23)
    horizon_days: int = Field(default=180, ge=1, le=365)


@router.post("/replay")
def replay(request: ReplayRequest):
    try:
        return service(request.run_id).replay(**request.model_dump(exclude={"run_id"}))
    except KeyError as exc:
        raise HTTPException(404, "Patient unavailable") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


class CompareRequest(BaseModel):
    run_ids: list[str] = Field(min_length=2, max_length=8)
    patient_id: str
    start_index: int = Field(ge=0, le=23)
    horizon_days: int = Field(default=180, ge=1, le=365)


@router.post("/compare")
def compare(request: CompareRequest):
    if len(set(request.run_ids)) != len(request.run_ids):
        raise HTTPException(422, "Select distinct runs")
    results = []
    reference = None
    reference_patient = None
    try:
        for run_id in request.run_ids:
            model = service(run_id)
            patient = model.patients[request.patient_id]
            # Compare the full source trajectory, including recorded treatments,
            # missingness and elapsed time, not just patient IDs.
            snapshot = patient.model_dump(mode="json")
            if reference_patient is not None and snapshot != reference_patient:
                raise ValueError("Patient trajectories differ between runs")
            reference_patient = snapshot
            result = model.replay(request.patient_id, request.start_index, request.horizon_days)
            if reference is None:
                reference = {k: result[k] for k in ("history", "actual", "persistence")}
            elif any(result[k] != reference[k] for k in reference):
                raise ValueError("Evaluation targets differ between runs")
            results.append({"run_id": run_id, "algorithm": result["algorithm"],
                            "points": result["points"], "metrics": result["metrics"]})
    except KeyError as exc:
        raise HTTPException(422, "Patient must belong to every selected test set") from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {**reference, "runs": results, "research_only": True,
            "warning": "Retrospective replay with recorded future actions and intervals; not a causal or prospective clinical estimate. Day zero is reconstructed. Compare raw errors within each feature."}
