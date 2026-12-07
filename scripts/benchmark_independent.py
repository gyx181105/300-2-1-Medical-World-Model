
"""
MWM-B-04 独立队列临床预测评估。

统一比较：
- MWM-P V0.1
- MWM-P V0.2
- MWM-J V0.1
- MWM-U V0.1 的点预测模型

所有模型使用同一独立合成测试队列。
"""

from __future__ import annotations

import argparse
import json
import time

from copy import deepcopy
from pathlib import Path

import torch

from packages.world_model.inference import (
    WorldModelService,
)

from packages.data.calibration_dataset import (
    create_calibration_loader,
)

from packages.training.independent_benchmark import (
    verify_shared_normalizer,
    evaluate_independent_models,
)

from packages.training.io import save_json

from scripts.train_observation import (
    resolve_device,
)

from scripts.calibrate_uncertainty import (
    read_json,
    verify_cohorts,
    sha256_file,
    cohort_fingerprint,
    snapshot_weights,
    verify_weights,
    verify_normalizer,
)


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--cohorts",
        type=Path,
        default=Path(
            "artifacts/mwm-c-data-v01"
        ),
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "artifacts/mwm-b-independent-v01"
        ),
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "mwm-p-v01",
            "mwm-p-v02",
            "mwm-j-v01",
            "mwm-u-v01",
        ],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--device",
        choices=[
            "auto",
            "cpu",
            "cuda",
            "mps",
        ],
        default="cpu",
    )

    return parser.parse_args()


def print_report(report):

    print("\n" + "=" * 88)

    print("MWM-B-04 INDEPENDENT BENCHMARK")

    print("=" * 88)

    print(
        f"{'Model':<20}"
        f"{'Overall MSE':>15}"
        f"{'Baseline MSE':>15}"
        f"{'Improvement':>15}"
    )

    for name, result in (
        report["models"].items()
    ):

        overall = result["overall"]

        improvement = overall["improvement"]

        text = (
            f"{improvement:+.2%}"
            if improvement is not None
            else "N/A"
        )

        print(
            f"{name:<20}"
            f"{overall['mse']:>15.6f}"
            f"{overall['baseline_mse']:>15.6f}"
            f"{text:>15}"
        )

    print("\nMSE BY FORECAST HORIZON")

    print("-" * 88)

    print(
        f"{'Model':<20}"
        + "".join(
            f'{f"T+{h}":>12}'
            for h in range(1, 6)
        )
    )

    for name, result in (
        report["models"].items()
    ):

        rows = sorted(
            result["rollout"],
            key=lambda row: row["horizon"],
        )

        print(
            f"{name:<20}"
            + "".join(
                f"{row['mse']:>12.6f}"
                for row in rows
            )
        )

    first = next(
        iter(report["models"].values())
    )

    print(
        f"{'Persistence':<20}"
        + "".join(
            f"{row['baseline_mse']:>12.6f}"
            for row in first["rollout"]
        )
    )


def main():

    args = parse_args()

    started = time.perf_counter()

    if args.batch_size < 1:
        raise ValueError("非法 batch-size")

    if len(set(args.runs)) != len(args.runs):
        raise ValueError("实验版本重复")

    if args.out.exists() and any(
        args.out.iterdir()
    ):
        raise FileExistsError(
            f"输出目录非空: {args.out}"
        )

    device = resolve_device(args.device)

    models = {}
    services = {}
    provenance = {}
    weights = {}
    normalizer_states = {}

    reference_normalizer = None
    reference_cohorts = None

    print("Device:", device)

    # ==========================================
    # 1. 逐个加载并验证模型
    # ==========================================

    for run_id in args.runs:

        if (
            Path(run_id).name != run_id
            or run_id in {".", ".."}
        ):
            raise ValueError("非法实验版本名称")

        root = args.artifacts / run_id

        checkpoint = root / "best.pt"

        if not checkpoint.is_file():

            raise FileNotFoundError(checkpoint)

        # 每个模型都必须验证训练数据划分。
        # 不仅仅验证 MWM-U。
        cohort_report = verify_cohorts(
            source_root=args.source,
            cohort_root=args.cohorts,
            uncertainty_root=root,
        )

        if reference_cohorts is None:

            reference_cohorts = cohort_report

        else:

            for role in (
                "source",
                "calibration",
                "test",
            ):

                a = reference_cohorts[
                    "cohorts"
                ][role]["fingerprint"]

                b = cohort_report[
                    "cohorts"
                ][role]["fingerprint"]

                if a != b:
                    raise RuntimeError(
                        "模型评估队列不一致"
                    )

        digest = sha256_file(checkpoint)

        service = WorldModelService(
            checkpoint_path=checkpoint,
            data_root=args.source,
            device=device,
        )

        service.model.eval()

        service.model.requires_grad_(False)

        if reference_normalizer is None:

            reference_normalizer = (
                service.normalizer
            )

        else:

            verify_shared_normalizer(
                reference_normalizer,
                service.normalizer,
            )

        model_name = service.config["model"]

        # U 的方差网络不参与点预测评估。
        model = (
            service.model.world_model
            if model_name == "MWM-U"
            else service.model
        )

        models[run_id] = model

        services[run_id] = service

        weights[run_id] = snapshot_weights(
            service.model
        )

        normalizer_states[run_id] = deepcopy(
            service.normalizer.state_dict()
        )

        provenance[run_id] = {
            "model": model_name,
            "version": service.config.get(
                "version"
            ),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": digest,
            "trainable_parameters": sum(
                p.numel()
                for p in service.model.parameters()
                if p.requires_grad
            ),
        }

        print(
            f"{run_id}: LOADED AND VERIFIED"
        )

    print("Shared Normalizer: PASSED")

    print("Patient and Seed Isolation: PASSED")

    # ==========================================
    # 2. 创建统一独立测试队列
    # ==========================================

    loader = create_calibration_loader(
        root=args.cohorts / "test",
        normalizer=reference_normalizer,
        expected_role="test",
        batch_size=args.batch_size,
    )

    print(
        "Test Patients:",
        len(loader.dataset),
    )

    # ==========================================
    # 3. 统一临床预测评估
    # ==========================================

    report = evaluate_independent_models(
        models=models,
        loader=loader,
        normalizer=reference_normalizer,
        device=device,
        max_horizon=5,
    )

    print("Shared Evaluation Protocol: PASSED")

    # ==========================================
    # 4. 验证 J 和 U 的点预测一致性
    # ==========================================

    if {
        "mwm-j-v01",
        "mwm-u-v01",
    }.issubset(models):

        j_state = models[
            "mwm-j-v01"
        ].state_dict()

        u_state = models[
            "mwm-u-v01"
        ].state_dict()

        same = (
            set(j_state) == set(u_state)
            and all(
                torch.equal(
                    j_state[key].cpu(),
                    u_state[key].cpu(),
                )
                for key in j_state
            )
        )

        report["j_u_point_weights_equal"] = same

        if not same:

            raise RuntimeError(
                "MWM-J 与 MWM-U 点预测权重不一致"
            )

        print("J/U Point Weights: PASSED")

    # ==========================================
    # 5. 验证模型和数据未发生变化
    # ==========================================

    for run_id, service in services.items():

        verify_weights(
            service.model,
            weights[run_id],
        )

        verify_normalizer(
            service.normalizer,
            normalizer_states[run_id],
        )

        item = provenance[run_id]

        if sha256_file(
            Path(item["checkpoint"])
        ) != item["checkpoint_sha256"]:

            raise RuntimeError(
                "模型文件发生变化"
            )

    for role, item in (
        reference_cohorts["cohorts"].items()
    ):

        root = Path(item["path"])

        current = cohort_fingerprint(
            root,
            read_json(root / "manifest.json"),
        )

        if current != item["fingerprint"]:

            raise RuntimeError(
                f"{role} 队列发生变化"
            )

    print("Frozen Weights: PASSED")

    print("Frozen Normalizer: PASSED")

    print("Data Integrity: PASSED")

    # ==========================================
    # 6. 保存评估报告
    # ==========================================

    config = {
        "model": "MWM-B",
        "version": "0.1.0",
        "task": "MWM-B-04",
        "research_only": True,
        "evaluation_scope": (
            "independent_synthetic_development_test"
        ),
        "previously_inspected_test": True,
        "test_patients": len(loader.dataset),
        "max_horizon": 5,
        "device": str(device),
        "model_provenance": provenance,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
    }

    report.update(config)

    artifacts = {
        "config.json": config,
        "cohort_report.json": reference_cohorts,
        "evaluation.json": report,
    }

    for value in artifacts.values():

        json.dumps(
            value,
            allow_nan=False,
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, value in artifacts.items():

        save_json(
            args.out / filename,
            value,
        )

    print_report(report)

    print(
        "\nElapsed:",
        f"{config['elapsed_seconds']:.2f}s",
    )

    print("Artifacts:", args.out)

    print("Independent Benchmark: COMPLETED")


if __name__ == "__main__":

    main()
