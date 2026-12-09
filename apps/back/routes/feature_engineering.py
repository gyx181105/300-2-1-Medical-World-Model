from fastapi import APIRouter, HTTPException
from apps.back.routes.training_runs import ARTIFACTS_DIR

router = APIRouter(prefix="/api/v1/features", tags=["Feature Engineering"])


@router.get("/datasets")
def datasets():
    root = ARTIFACTS_DIR / "datasets"
    return {"datasets": [p.name for p in sorted(root.glob("*.pt"))
                         if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ARTIFACTS_DIR)]}


@router.get("/analysis")
def analysis(dataset: str):
    from pathlib import Path
    from packages.data.dataset_compiler import read_payload
    from packages.data.feature_engineering import analyze_features
    if Path(dataset).name != dataset or not dataset.endswith(".pt"):
        raise HTTPException(400, "Invalid dataset name")
    path = ARTIFACTS_DIR / "datasets" / dataset
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ARTIFACTS_DIR):
        raise HTTPException(404, "Dataset not found")
    try:
        return analyze_features(read_payload(path))
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise HTTPException(422, "Dataset analysis failed") from exc


from pathlib import Path
from fastapi import Query
from threading import Lock

_importance_lock = Lock()


def _artifact(relative, dataset=False):
    root = ARTIFACTS_DIR.resolve()
    path = root / relative
    if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Artifact not found")
    if dataset and (Path(relative).name != relative or not relative.endswith(".pt")):
        raise HTTPException(400, "Invalid dataset")
    return path


@router.get("/checkpoints")
def checkpoints():
    """List full MWM-D best.pt files (not dynamics-only dynamics.pt)."""
    root = ARTIFACTS_DIR.resolve()
    return {"checkpoints": sorted(str(p.relative_to(root)) for p in root.rglob("best.pt")
                                  if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root)
                                  and p.parent.name.startswith("mwm-d"))}


@router.get("/importance")
def importance(dataset: str, checkpoint: str, horizon: int = Query(1, ge=1, le=5),
               limit: int = Query(64, ge=2, le=128)):
    from packages.data.dataset_compiler import read_payload
    from packages.data.feature_importance import load_model, analyze_importance
    if Path(dataset).name != dataset or not dataset.endswith(".pt"):
        raise HTTPException(400, "Invalid dataset")
    path = _artifact("datasets/" + dataset)
    ck = _artifact(checkpoint)
    if ck.name != "best.pt":
        raise HTTPException(
            400,
            "Select MWM-D best.pt (full model). dynamics.pt is dynamics-only weights.",
        )
    if not _importance_lock.acquire(blocking=False):
        raise HTTPException(409, "Analysis already running")
    try:
        payload = read_payload(path)
        return analyze_importance(load_model(ck, path, payload), payload, horizon=horizon, limit=limit)
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        _importance_lock.release()


@router.get("/mutual-information")
def mi(dataset: str, horizon: int = Query(1, ge=1, le=5)):
    from packages.data.dataset_compiler import read_payload
    from packages.data.feature_importance import mutual_information
    if Path(dataset).name != dataset or not dataset.endswith(".pt"):
        raise HTTPException(400, "Invalid dataset")
    if not _importance_lock.acquire(blocking=False):
        raise HTTPException(409, "Analysis already running")
    try:
        return mutual_information(read_payload(_artifact("datasets/" + dataset)), horizon)
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        _importance_lock.release()


@router.get("/temporal")
def temporal(dataset: str, window: int = Query(3, ge=2, le=12)):
    from packages.data.dataset_compiler import read_payload
    from packages.data.temporal_features import temporal_report
    if Path(dataset).name != dataset or not dataset.endswith(".pt"):
        raise HTTPException(400, "Invalid dataset")
    try:
        return temporal_report(read_payload(_artifact("datasets/" + dataset)), window)
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/temporal-normalization")
def temporal_normalization(dataset: str, window: int = Query(3, ge=2, le=12)):
    from packages.data.dataset_compiler import read_payload
    from packages.data.temporal_features import temporal_normalization_report
    if Path(dataset).name != dataset or not dataset.endswith(".pt"):
        raise HTTPException(400, "Invalid dataset")
    try:
        return temporal_normalization_report(
            read_payload(_artifact("datasets/" + dataset)), window
        )
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
