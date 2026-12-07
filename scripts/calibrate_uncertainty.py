
"""
MWM-C-04
Medical World Model Calibration Pipeline

完整的患者级概率校准执行流程。

1. 加载已经训练完成的 MWM-U。
2. 验证独立队列及患者级随机种子隔离。
3. 冻结全部模型权重和标准化参数。
4. 使用独立校准队列拟合 Conformal 系数。
5. 使用独立测试队列进行校准前后评估。
6. 保存校准产物，供 Studio 自动读取。

不执行反向传播，不创建优化器。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.data.dataset import (
    FeatureNormalizer,
)

from packages.data.msp_dataset import (
    load_msp_trajectories,
)

from packages.data.calibration_dataset import (
    SEED_STRIDE,
    validate_seed_isolation,
    validate_patient_isolation,
    create_calibration_loader,
)

from packages.world_model.uncertainty_model import (
    UncertaintyModel,
)

from packages.training.calibration import (
    PatientConformalCalibrator,
    collect_calibration_scores,
)

from packages.training.calibration_metrics import (
    evaluate_calibration,
)

from packages.training.io import save_json

from scripts.train_observation import (
    resolve_device,
)


# ==============================================
# 1. 文件与数据来源验证
# ==============================================

def read_json(path: Path) -> dict:

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256_file(path: Path) -> str:
    """计算文件指纹，绑定校准参数与模型版本。"""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def cohort_fingerprint(
    root: Path,
    manifest: dict,
) -> str:
    """
    计算完整队列指纹。

    不仅包含 manifest，
    还包含每名患者的实际数据文件。
    """

    digest = hashlib.sha256()

    digest.update(
        sha256_file(
            root / "manifest.json"
        ).encode()
    )

    for pid in sorted(manifest["patient_ids"]):

        if Path(pid).name != pid:
            raise ValueError("非法患者 ID")

        digest.update(pid.encode())

        digest.update(
            sha256_file(
                root / f"{pid}.json"
            ).encode()
        )

    return digest.hexdigest()


def verify_cohorts(
    source_root: Path,
    cohort_root: Path,
    uncertainty_root: Path,
) -> dict:
    """
    验证原始队列、校准队列及测试队列。

    原始训练、验证和历史测试患者
    均不得进入新的校准与独立测试队列。
    """

    roots = {
        "source": source_root,
        "calibration": cohort_root / "calibration",
        "test": cohort_root / "test",
    }

    manifests = {
        name: read_json(root / "manifest.json")
        for name, root in roots.items()
    }

    source = manifests["source"]
    calibration = manifests["calibration"]
    test = manifests["test"]

    for name, manifest in manifests.items():

        if manifest.get("data_source") != "synthetic":
            raise ValueError(
                f"{name} 不是合成数据队列"
            )

        if manifest.get("research_only") is not True:
            raise ValueError(
                f"{name} 缺少科研用途标记"
            )

        if manifest["n"] != len(
            manifest["patient_ids"]
        ):
            raise ValueError(
                f"{name} 患者数量不一致"
            )

        # 完整读取并校验患者 Schema。
        trajectories = load_msp_trajectories(
            roots[name]
        )

        actual_ids = {
            t.patient.patient_id
            for t in trajectories
        }

        if actual_ids != set(
            manifest["patient_ids"]
        ):
            raise ValueError(
                f"{name} 患者清单不一致"
            )

    # 检查独立队列用途和生成规则。
    for role in ("calibration", "test"):

        manifest = manifests[role]

        if manifest.get("role") != role:
            raise ValueError("队列用途错误")

        if manifest.get("seed_stride") != SEED_STRIDE:
            raise ValueError("种子派生规则不一致")

        if manifest["max_visits"] != source["max_visits"]:
            raise ValueError("队列观测长度配置不一致")

        prefix = {
            "calibration": "SYNCAL",
            "test": "SYNTEST",
        }[role]

        expected_ids = {
            f"{prefix}-{manifest['seed']}-{i:06d}"
            for i in range(manifest["n"])
        }

        if set(manifest["patient_ids"]) != expected_ids:
            raise ValueError(
                f"{role} 患者索引不一致"
            )

    expected_source_ids = {
        f"SYN{i:05d}"
        for i in range(source["n"])
    }

    if set(source["patient_ids"]) != expected_source_ids:
        raise ValueError("原始患者索引异常")

    validate_patient_isolation(
        source["patient_ids"],
        calibration["patient_ids"],
        test["patient_ids"],
    )

    validate_seed_isolation(
        source_seed=source["seed"],
        source_n=source["n"],
        calibration_seed=calibration["seed"],
        calibration_n=calibration["n"],
        test_seed=test["seed"],
        test_n=test["n"],
    )

    # 验证原始队列与 MWM-U 保存的患者划分一致。
    splits = read_json(
        uncertainty_root / "splits.json"
    )

    split_ids = [
        pid
        for group in splits.values()
        for pid in group
    ]

    if len(split_ids) != len(set(split_ids)):
        raise ValueError("原始患者划分存在重复")

    if set(split_ids) != set(source["patient_ids"]):
        raise ValueError(
            "原始数据与 MWM-U 患者划分不一致"
        )

    # 与 C-01 生成时记录的来源进行核对。
    generation_report = read_json(
        cohort_root / "cohort_report.json"
    )

    if generation_report["source"][
        "manifest_sha256"
    ] != sha256_file(
        source_root / "manifest.json"
    ):
        raise ValueError(
            "原始数据 manifest 已发生变化"
        )

    for role in ("calibration", "test"):

        if generation_report[role] != manifests[role]:
            raise ValueError(
                f"{role} manifest 与生成报告不一致"
            )

    return {
        "research_only": True,
        "patient_isolation": True,
        "seed_isolation": True,
        "source_split_verified": True,
        "cohorts": {
            name: {
                "path": str(roots[name]),
                "patients": manifest["n"],
                "seed": manifest["seed"],
                "fingerprint": cohort_fingerprint(
                    roots[name],
                    manifest,
                ),
            }
            for name, manifest in manifests.items()
        },
    }


# ==============================================
# 2. 加载完整 MWM-U 模型
# ==============================================

def load_uncertainty_model(
    checkpoint_path: Path,
    device,
):
    """
    恢复 O+D+P+U 完整模型。

    使用 MWM-J 源 checkpoint 初始化结构，
    然后严格加载 MWM-U 完整权重。
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]

    if config["model"] != "MWM-U":
        raise ValueError("需要 MWM-U checkpoint")

    if config.get("research_only") is not True:
        raise ValueError("当前仅支持科研模型")

    if list(config["feature_keys"]) != list(
        CLINICAL_FEATURE_KEYS
    ):
        raise ValueError("临床指标顺序不一致")

    if config.get("distribution") != "diagonal_gaussian":
        raise ValueError("不支持的概率分布")

    joint_path = Path(
        config["source_checkpoint"]
    )

    if not joint_path.is_file():
        raise FileNotFoundError(
            f"缺少 MWM-J 源权重: {joint_path}"
        )

    model = UncertaintyModel.from_checkpoint(
        joint_path,
        hidden_dim=config["variance_hidden_dim"],
        max_horizon=config["max_horizon"],
        min_variance=config["min_variance"],
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    # 冻结包括方差预测头在内的全部参数。
    model.requires_grad_(False)

    model = model.to(device)
    model.eval()

    normalizer = FeatureNormalizer.from_state_dict(
        checkpoint["normalizer"]
    )

    return model, normalizer, checkpoint


def snapshot_weights(model) -> dict:
    """保存模型全部参数及 buffer 的初始副本。"""

    return {
        key: value.detach().cpu().clone()
        for key, value
        in model.state_dict().items()
    }


def verify_weights(model, original: dict):

    current = model.state_dict()

    if set(current) != set(original):
        raise RuntimeError("模型结构发生变化")

    for key, value in current.items():

        if not torch.equal(
            value.detach().cpu(),
            original[key],
        ):
            raise RuntimeError(
                f"模型权重发生变化: {key}"
            )

    if any(
        p.requires_grad or p.grad is not None
        for p in model.parameters()
    ):
        raise RuntimeError("模型冻结状态异常")


def verify_normalizer(normalizer, original):

    current = normalizer.state_dict()

    for key in ("mean", "std"):

        if not torch.equal(
            current[key],
            original[key],
        ):
            raise RuntimeError(
                f"标准化参数发生变化: {key}"
            )

    if current["log_afp"] != original["log_afp"]:
        raise RuntimeError("AFP 转换配置发生变化")


# ==============================================
# 3. 控制台报告
# ==============================================

def print_comparison(report: dict):

    print("\n" + "=" * 76)
    print("MWM-C INDEPENDENT TEST RESULTS")
    print("=" * 76)

    for level in report["levels"]:

        result = report["overall"][str(level)]

        before = result["before"]
        after = result["after"]

        print(f"\nCoverage Level: {level}%")

        print(
            f"Patient PICP:   "
            f"{before['patient_picp']:.2%} -> "
            f"{after['patient_picp']:.2%}"
        )

        print(
            f"Window PICP:    "
            f"{before['window_picp']:.2%} -> "
            f"{after['window_picp']:.2%}"
        )

        print(
            f"MPIW:           "
            f"{before['mpiw']:.6f} -> "
            f"{after['mpiw']:.6f}"
        )

        print(
            f"Interval Score: "
            f"{before['interval_score']:.6f} -> "
            f"{after['interval_score']:.6f}"
        )

        print(
            f"Width Change:   "
            f"{result['delta']['mpiw_relative_change']:+.2%}"
        )

    print("\n90% Patient-level Coverage by Horizon")

    for item in report["rollout"]:

        pair = item["intervals"]["90"]

        print(
            f"Step {item['horizon']} | "
            f"Patient PICP: "
            f"{pair['before']['patient_picp']:.2%} -> "
            f"{pair['after']['patient_picp']:.2%} | "
            f"MPIW: "
            f"{pair['before']['mpiw']:.6f} -> "
            f"{pair['after']['mpiw']:.6f}"
        )

    print(
        "\nPoint MSE:",
        f"{report['point_mse']:.6f}",
    )


# ==============================================
# 4. 完整校准流程
# ==============================================

def main():

    parser = argparse.ArgumentParser(
        description="MWM-C Patient-level Calibration"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--uncertainty",
        type=Path,
        default=Path("artifacts/mwm-u-v01"),
    )

    parser.add_argument(
        "--cohorts",
        type=Path,
        default=Path("artifacts/mwm-c-data-v01"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/mwm-c-v01"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--min-patients",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    if min(args.batch_size, args.min_patients) < 1:
        parser.error("参数必须大于0")

    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(
            "输出目录非空，请使用新的实验目录"
        )

    start_time = time.perf_counter()

    device = resolve_device(args.device)

    checkpoint_path = (
        args.uncertainty / "best.pt"
    )

    checkpoint_hash = sha256_file(
        checkpoint_path
    )

    print("=" * 65)
    print("MWM-C PATIENT-LEVEL CONFORMAL CALIBRATION")
    print("=" * 65)
    print("Device:", device)
    print("Checkpoint:", checkpoint_path)

    # ------------------------------------------
    # A. 验证数据隔离
    # ------------------------------------------

    cohort_report = verify_cohorts(
        source_root=args.source,
        cohort_root=args.cohorts,
        uncertainty_root=args.uncertainty,
    )

    print("Patient Isolation: PASSED")
    print("Seed Isolation: PASSED")
    print("Source Split Verification: PASSED")

    # ------------------------------------------
    # B. 加载冻结模型
    # ------------------------------------------

    model, normalizer, checkpoint = (
        load_uncertainty_model(
            checkpoint_path,
            device,
        )
    )

    original_weights = snapshot_weights(model)

    original_normalizer = {
        key: (
            value.detach().cpu().clone()
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value
        in normalizer.state_dict().items()
    }

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if trainable != 0:
        raise RuntimeError("模型未完全冻结")

    print("Trainable Parameters:", trainable)
    print("Source Epoch:", checkpoint["epoch"])

    # ------------------------------------------
    # C. 加载独立校准队列
    # ------------------------------------------

    calibration_loader = create_calibration_loader(
        root=args.cohorts / "calibration",
        normalizer=normalizer,
        expected_role="calibration",
        batch_size=args.batch_size,
    )

    calibrator = PatientConformalCalibrator(
        max_horizon=model.max_horizon,
        levels=(80, 90, 95),
        min_patients=args.min_patients,
    )

    print(
        "\nCalibration Patients:",
        len(calibration_loader.dataset),
    )

    print("Collecting patient-level scores...")

    collect_calibration_scores(
        model=model,
        loader=calibration_loader,
        device=device,
        calibrator=calibrator,
    )

    # ------------------------------------------
    # D. 拟合并固定校准参数
    # ------------------------------------------

    calibration = calibrator.fit()

    coefficient_count = sum(
        len(features)
        for horizons
        in calibration["coefficients"].values()
        for features in horizons.values()
    )

    expected_count = (
        model.max_horizon
        * len(CLINICAL_FEATURE_KEYS)
        * len(calibrator.levels)
    )

    if coefficient_count != expected_count:
        raise RuntimeError("校准系数数量异常")

    # 验证多层预测区间保持嵌套。
    for h in range(1, model.max_horizon + 1):

        q80 = calibrator.get_coefficients(h, 80)
        q90 = calibrator.get_coefficients(h, 90)
        q95 = calibrator.get_coefficients(h, 95)

        if not (
            (q80 <= q90).all()
            and (q90 <= q95).all()
        ):
            raise RuntimeError("预测区间嵌套关系异常")

    print("Calibration Coefficients:", coefficient_count)
    print("Nested Intervals: PASSED")

    calibration.update({
        "source_model": "MWM-U",
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_hash,
        "source_epoch": checkpoint["epoch"],
        "calibration_cohort_fingerprint": (
            cohort_report["cohorts"]["calibration"][
                "fingerprint"
            ]
        ),
        "coefficient_count": coefficient_count,
    })

    # 保存拟合结果快照。
    # 后续测试过程不得改变这些参数。
    fitted_snapshot = json.dumps(
        calibrator.to_dict(),
        sort_keys=True,
        allow_nan=False,
    )

    # ------------------------------------------
    # E. 独立测试
    # ------------------------------------------

    test_loader = create_calibration_loader(
        root=args.cohorts / "test",
        normalizer=normalizer,
        expected_role="test",
        batch_size=args.batch_size,
    )

    print(
        "\nIndependent Test Patients:",
        len(test_loader.dataset),
    )

    print("Evaluating Gaussian vs Conformal...")

    evaluation = evaluate_calibration(
        model=model,
        loader=test_loader,
        calibrator=calibrator,
        device=device,
    )

    # ------------------------------------------
    # F. 完整性验证
    # ------------------------------------------

    verify_weights(
        model,
        original_weights,
    )

    verify_normalizer(
        normalizer,
        original_normalizer,
    )

    if fitted_snapshot != json.dumps(
        calibrator.to_dict(),
        sort_keys=True,
        allow_nan=False,
    ):
        raise RuntimeError(
            "独立测试修改了校准参数"
        )

    if not evaluation["point_prediction_unchanged"]:
        raise RuntimeError("点预测发生变化")

    if sha256_file(checkpoint_path) != checkpoint_hash:
        raise RuntimeError("源模型文件发生变化")

    # 验证实验过程中队列文件没有发生变化。
    for name, item in cohort_report["cohorts"].items():

        root = Path(item["path"])

        current = cohort_fingerprint(
            root,
            read_json(root / "manifest.json"),
        )

        if current != item["fingerprint"]:
            raise RuntimeError(
                f"{name} 队列文件发生变化"
            )

    print("\nFrozen Weight Verification: PASSED")
    print("Frozen Normalizer Verification: PASSED")
    print("Calibration Parameter Verification: PASSED")
    print("Point Prediction Verification: PASSED")
    print("Data Integrity Verification: PASSED")

    # ------------------------------------------
    # G. 保存正式实验产物
    # ------------------------------------------

    elapsed = time.perf_counter() - start_time

    config = {
        "model": "MWM-C",
        "version": "0.1.0",
        "research_only": True,
        "method": "patient_max_split_conformal",
        "source_model": "MWM-U",
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_hash,
        "source_epoch": checkpoint["epoch"],
        "feature_keys": list(CLINICAL_FEATURE_KEYS),
        "max_horizon": model.max_horizon,
        "levels": list(calibrator.levels),
        "min_patients": args.min_patients,
        "coefficient_count": coefficient_count,
        "calibration_patients": len(
            calibration_loader.dataset
        ),
        "test_patients": len(test_loader.dataset),
        "trainable_parameters": 0,
        "normalizer_refitted": False,
        "model_weights_modified": False,
        "device": str(device),
        "batch_size": args.batch_size,
        "elapsed_seconds": elapsed,
    }

    evaluation.update({
        "calibrated": True,
        "evaluation_scope": "independent_synthetic_test",
        "source_checkpoint_sha256": checkpoint_hash,
        "calibration_patients": len(
            calibration_loader.dataset
        ),
        "test_patients": len(test_loader.dataset),
        "model_weights_modified": False,
        "normalizer_refitted": False,
        "coefficient_count": coefficient_count,
        "elapsed_seconds": elapsed,
    })

    artifacts = {
        "config.json": config,
        "calibration.json": calibration,
        "cohort_report.json": cohort_report,
        "evaluation.json": evaluation,
    }

    # 所有产物必须是合法 JSON。
    # 禁止 NaN / Infinity。
    for artifact in artifacts.values():

        json.dumps(
            artifact,
            allow_nan=False,
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # evaluation.json 最后写入。
    # Studio 将其作为最终评估产物读取。
    for filename, artifact in artifacts.items():

        save_json(
            args.out / filename,
            artifact,
        )

    print_comparison(evaluation)

    print(f"\nElapsed: {elapsed:.2f}s")
    print("Artifacts:", args.out)
    print("Calibration Pipeline: COMPLETED")


if __name__ == "__main__":
    main()
