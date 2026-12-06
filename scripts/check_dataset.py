
"""
检查合成患者训练数据集。

运行方式：

PYTHONPATH=. python scripts/check_dataset.py \
    --data artifacts/msp-v01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from packages.data.schemas import PatientTrajectory
from packages.data.quality import inspect_dataset


def main() -> None:

    parser = argparse.ArgumentParser(
        description="MWM Dataset Quality Check"
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="患者轨迹数据目录",
    )

    args = parser.parse_args()

    # 使用 manifest 确定本次数据集的患者范围，
    # 避免读取之前生成后遗留的旧患者文件。
    manifest_path = args.data / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    patient_ids = manifest["patient_ids"]

    trajectories = []

    for patient_id in patient_ids:

        path = args.data / f"{patient_id}.json"

        trajectory = (
            PatientTrajectory.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        )

        if trajectory.patient.patient_id != patient_id:
            raise ValueError(
                f"患者文件与 manifest 不一致: {path}"
            )

        trajectories.append(trajectory)

    # 执行数据质量检查。
    report = inspect_dataset(trajectories)

    report_path = args.data / "quality_report.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = report["summary"]
    completeness = report["completeness"]
    temporal = report["temporal"]
    validation = report["validation"]

    print("\n" + "=" * 52)
    print("MWM DATASET QUALITY REPORT")
    print("=" * 52)

    print(
        f"Patients:       "
        f"{summary['patient_count']}"
    )

    print(
        f"Observations:   "
        f"{summary['observation_count']}"
    )

    print(
        f"Treatments:     "
        f"{summary['treatment_count']}"
    )

    print(
        f"Transitions:    "
        f"{summary['transition_count']}"
    )

    print(
        f"Features:       "
        f"{summary['feature_count']}"
    )

    rate = completeness["overall_missing_rate"]

    print(
        f"Missing Rate:   "
        f"{rate:.2%}" if rate is not None
        else "Missing Rate:   N/A"
    )

    print(
        f"Time Leakage:   "
        f"{temporal['temporal_leakage_count']}"
    )

    print(
        f"Validation:     "
        f"{'PASSED' if validation['passed'] else 'FAILED'}"
    )

    print(f"Report:         {report_path}")

    print("=" * 52)

    if not validation["passed"]:

        for error in validation["errors"]:
            print(f"ERROR: {error}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
