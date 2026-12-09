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
