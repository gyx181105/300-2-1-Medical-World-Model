
"""
MWM-C-01：生成独立校准及测试队列。这个脚本负责一次性生成500名校准患者和500名独立测试患者，并输出队列隔离报告。

运行：
PYTHONPATH=. python scripts/generate_calibration_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from packages.data.msp_dataset import (
    load_msp_trajectories,
)

from packages.data.calibration_dataset import (
    CALIBRATION_SEED,
    TEST_SEED,
    generate_independent_cohort,
    validate_seed_isolation,
    validate_patient_isolation,
    save_cohort,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/mwm-c-data-v01"),
    )

    parser.add_argument(
        "--calibration-n",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--test-n",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--calibration-seed",
        type=int,
        default=CALIBRATION_SEED,
    )

    parser.add_argument(
        "--test-seed",
        type=int,
        default=TEST_SEED,
    )

    args = parser.parse_args()

    # 禁止覆盖已有独立队列。
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(
            f"输出目录非空: {args.out}"
        )

    source_path = args.source / "manifest.json"
    source_bytes = source_path.read_bytes()

    source_manifest = json.loads(source_bytes)

    source = load_msp_trajectories(args.source)

    if source_manifest.get("data_source") != "synthetic":
        raise ValueError("当前版本仅支持合成队列")

    source_ids = [
        item.patient.patient_id
        for item in source
    ]

    max_visits = source_manifest["max_visits"]

    # 原始 MSP 生成器使用连续的患者索引。
    expected_ids = {
        f"SYN{i:05d}"
        for i in range(source_manifest["n"])
    }

    if set(source_ids) != expected_ids:
        raise ValueError(
            "原始患者索引不符合当前种子隔离规则"
        )

    # 检查实际派生随机种子，而非只检查基础 seed。
    validate_seed_isolation(
        source_seed=source_manifest["seed"],
        source_n=source_manifest["n"],
        calibration_seed=args.calibration_seed,
        calibration_n=args.calibration_n,
        test_seed=args.test_seed,
        test_n=args.test_n,
    )

    print("=" * 65)
    print("MWM-C INDEPENDENT COHORT GENERATION")
    print("=" * 65)

    calibration = generate_independent_cohort(
        n=args.calibration_n,
        seed=args.calibration_seed,
        role="calibration",
        max_visits=max_visits,
    )

    test = generate_independent_cohort(
        n=args.test_n,
        seed=args.test_seed,
        role="test",
        max_visits=max_visits,
    )

    validate_patient_isolation(
        source_ids,
        [t.patient.patient_id for t in calibration],
        [t.patient.patient_id for t in test],
    )

    calibration_manifest = save_cohort(
        trajectories=calibration,
        root=args.out / "calibration",
        role="calibration",
        seed=args.calibration_seed,
        max_visits=max_visits,
    )

    test_manifest = save_cohort(
        trajectories=test,
        root=args.out / "test",
        role="test",
        seed=args.test_seed,
        max_visits=max_visits,
    )

    report = {
        "version": "0.1.0",
        "task": "MWM-C-01",
        "research_only": True,
        "source": {
            "path": str(args.source),
            "n": len(source),
            "seed": source_manifest["seed"],
            "manifest_sha256": hashlib.sha256(
                source_bytes
            ).hexdigest(),
        },
        "calibration": calibration_manifest,
        "test": test_manifest,
        "patient_isolation": True,
        "seed_isolation": True,
        "normalizer_refitted": False,
        "model_weights_modified": False,
    }

    (args.out / "cohort_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    for name, manifest in [
        ("Calibration", calibration_manifest),
        ("Independent Test", test_manifest),
    ]:

        print(f"\n{name}")
        print(f"  Patients:     {manifest['n']}")
        print(f"  Eligible:     {manifest['eligible_patients']}")
        print(f"  Observations: {manifest['observations']}")
        print(f"  Transitions:  {manifest['transitions']}")
        print(f"  Seed:         {manifest['seed']}")

    print("\nPatient Isolation: PASSED")
    print("Seed Isolation: PASSED")
    print("Schema Validation: PASSED")
    print("Normalizer Refitted: NO")
    print("Model Weights Modified: NO")
    print(f"Artifacts: {args.out}")


if __name__ == "__main__":
    main()
