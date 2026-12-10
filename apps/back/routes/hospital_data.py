"""医院样例数据可行性报告 API。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from apps.back.routes.training_runs import ARTIFACTS_DIR

router = APIRouter(prefix="/api/v1/hospital-data", tags=["Hospital Data"])

REPORTS_DIR = ARTIFACTS_DIR / "reports"
DEFAULT_REPORT = "hospital_csv_feasibility.json"
DEFAULT_EXTRACT = "hospital_narrative_extract.json"


def _safe_report_path(name: str) -> Path:
    if Path(name).name != name or not name.endswith(".json"):
        raise HTTPException(400, "Invalid report name")
    root = REPORTS_DIR.resolve()
    path = (REPORTS_DIR / name).resolve()
    if not path.is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Report not found")
    return path


@router.get("/reports")
def list_reports():
    if not REPORTS_DIR.exists():
        return {"reports": []}
    names = sorted(
        p.name
        for p in REPORTS_DIR.glob("*.json")
        if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ARTIFACTS_DIR.resolve())
    )
    return {"reports": names, "default": DEFAULT_REPORT if DEFAULT_REPORT in names else (names[0] if names else None)}


@router.get("/feasibility")
def feasibility(report: str = DEFAULT_REPORT):
    path = _safe_report_path(report)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "Failed to read report") from exc


@router.get("/narrative-extract")
def narrative_extract(report: str = DEFAULT_EXTRACT):
    """书写文本抽取预览（regex 启发式，research_only）。"""
    path = _safe_report_path(report)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(422, "Failed to read extract report") from exc
