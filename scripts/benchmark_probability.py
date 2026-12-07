
"""
MWM-B-03
Medical World Model Probability Benchmark

比较三种概率预测方法：

1. FixedGlobal
   全局固定方差。

2. FixedHorizonFeature
   按预测步长及临床指标分别估计固定方差。

3. MWM-U
   基于患者状态的动态条件方差。

实验原则：
- 三种方法使用完全相同的点预测。
- 固定方差只在校准队列拟合。
- 测试队列不参与参数估计。
- 不修改模型权重。
- 不重新拟合标准化参数。
- 不创建优化器，不执行反向传播。
"""

from __future__ import annotations

import argparse
import json
import math
import time

from copy import deepcopy
from pathlib import Path

import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.data.calibration_dataset import (
    create_calibration_loader,
)

from packages.training.probability_baseline import (
    FixedVarianceBaseline,
)

from packages.training.uncertainty_metrics import (
    collect_predictions,
    summarize_predictions,
)

from packages.training.io import save_json

from scripts.train_observation import (
    resolve_device,
)

# 复用已经完成的 MWM-C 实验基础设施。
from scripts.calibrate_uncertainty import (
    read_json,
    sha256_file,
    cohort_fingerprint,
    verify_cohorts,
    load_uncertainty_model,
    snapshot_weights,
    verify_weights,
    verify_normalizer,
)


# ==============================================
# 1. 实验参数
# ==============================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="MWM-B-03 Probability Benchmark"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--cohorts",
        type=Path,
        default=Path("artifacts/mwm-c-data-v01"),
    )

    parser.add_argument(
        "--uncertainty",
        type=Path,
        default=Path("artifacts/mwm-u-v01"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/mwm-b-v01"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
    )

    return parser.parse_args()


# ==============================================
# 2. 验证预测数据
# ==============================================

def verify_predictions(
    predictions: dict,
    max_horizon: int,
):

    expected = set(
        range(1, max_horizon + 1)
    )

    if set(predictions) != expected:

        raise RuntimeError(
            "预测步长不完整"
        )

    for horizon, output in predictions.items():

        mean = output["mean"]

        variance = output["variance"]

        target = output["target"]

        observed = output["observed"].bool()

        if not (
            mean.shape
            == variance.shape
            == target.shape
            == observed.shape
        ):
            raise RuntimeError(
                f"T+{horizon} 张量形状不一致"
            )

        if (
            mean.ndim != 2
            or mean.shape[-1]
            != len(CLINICAL_FEATURE_KEYS)
        ):
            raise RuntimeError(
                "临床特征维度错误"
            )

        if not observed.any():

            raise RuntimeError(
                f"T+{horizon} 无有效预测目标"
            )

        for value in (
            mean,
            variance,
            target,
        ):

            if not torch.isfinite(
                value[observed]
            ).all():

                raise RuntimeError(
                    "有效预测存在非有限值"
                )

        if (variance[observed] <= 0).any():

            raise RuntimeError(
                "预测方差必须为正"
            )


# ==============================================
# 3. 验证点预测一致性
# ==============================================

def verify_point_predictions(
    original: dict,
    baseline: dict,
):

    if set(original) != set(baseline):

        raise RuntimeError(
            "预测步长不一致"
        )

    for horizon in original:

        raw = original[horizon]

        fixed = baseline[horizon]

        mask = raw["observed"].bool()

        if not torch.equal(
            raw["observed"],
            fixed["observed"],
        ):
            raise RuntimeError(
                "有效观测掩码发生变化"
            )

        for key in ("mean", "target"):

            if not torch.equal(
                raw[key][mask],
                fixed[key][mask],
            ):
                raise RuntimeError(
                    f"点预测或目标发生变化: {key}"
                )


# ==============================================
# 4. 实验指标比较
# ==============================================

def compare_reports(
    reports: dict,
) -> dict:

    learned = reports["MWM-U"]["overall"]

    comparisons = {}

    for name in (
        "FixedGlobal",
        "FixedHorizonFeature",
    ):

        baseline = reports[name]["overall"]

        if learned["count"] != baseline["count"]:

            raise RuntimeError(
                "评估样本数量不一致"
            )

        if not math.isclose(
            learned["mse"],
            baseline["mse"],
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                "点预测 MSE 不一致"
            )

        # NLL 可能为负数，因此采用绝对差值，
        # 不使用百分比改善率。
        nll_gain = (
            baseline["nll"]
            - learned["nll"]
        )

        crps_gain = (
            baseline["crps"]
            - learned["crps"]
        )

        comparisons[name] = {

            "nll_gain": nll_gain,

            "crps_gain": crps_gain,

            "crps_improvement": (
                crps_gain / baseline["crps"]
                if baseline["crps"] > 0
                else None
            ),

            "nll_better": nll_gain > 0,

            "crps_better": crps_gain > 0,

            "picp90_gap": (
                learned["intervals"]["90"]["picp"]
                - baseline["intervals"]["90"]["picp"]
            ),

            "ace90_gain": (
                baseline["intervals"]["90"]["ace"]
                - learned["intervals"]["90"]["ace"]
            ),
        }

    return comparisons


# ==============================================
# 5. 控制台实验报告
# ==============================================

def print_report(report: dict):

    print("\n" + "=" * 88)

    print("MWM-B-03 PROBABILITY BENCHMARK")

    print("=" * 88)

    print(
        f"{'Model':<24}"
        f"{'MSE':>11}"
        f"{'NLL':>11}"
        f"{'CRPS':>11}"
        f"{'PICP90':>11}"
        f"{'MPIW90':>11}"
    )

    print("-" * 88)

    for name, result in report["models"].items():

        metrics = result["overall"]

        pi90 = metrics["intervals"]["90"]

        print(
            f"{name:<24}"
            f"{metrics['mse']:>11.6f}"
            f"{metrics['nll']:>11.6f}"
            f"{metrics['crps']:>11.6f}"
            f"{pi90['picp']:>10.2%} "
            f"{pi90['mpiw']:>11.6f}"
        )

    print("\nCRPS BY FORECAST HORIZON")

    print("-" * 68)

    print(
        f"{'Horizon':<12}"
        f"{'FixedGlobal':>18}"
        f"{'FixedH/F':>18}"
        f"{'MWM-U':>18}"
    )

    for h in range(
        1,
        report["max_horizon"] + 1,
    ):

        values = []

        for name in (
            "FixedGlobal",
            "FixedHorizonFeature",
            "MWM-U",
        ):

            metric = next(
                item
                for item in report["models"][name]["rollout"]
                if item["horizon"] == h
            )

            values.append(metric["crps"])

        print(
            f"{'T+' + str(h):<12}"
            + "".join(
                f"{value:>18.6f}"
                for value in values
            )
        )

    print("\nMWM-U VS FIXED VARIANCE")

    for name, comparison in (
        report["comparisons"].items()
    ):

        print(f"\nAgainst {name}")

        print(
            "NLL Gain:",
            f"{comparison['nll_gain']:+.6f}",
        )

        print(
            "CRPS Gain:",
            f"{comparison['crps_gain']:+.6f}",
        )

        improvement = comparison[
            "crps_improvement"
        ]

        if improvement is not None:

            print(
                "CRPS Improvement:",
                f"{improvement:+.2%}",
            )


# ==============================================
# 6. 主实验流程
# ==============================================

def main():

    args = parse_args()

    start_time = time.perf_counter()

    if args.batch_size < 1:

        raise ValueError(
            "batch-size 必须大于0"
        )

    # 防止覆盖已经完成的实验。
    if args.out.exists() and any(
        args.out.iterdir()
    ):

        raise FileExistsError(
            f"实验目录非空: {args.out}"
        )

    device = resolve_device(args.device)

    checkpoint_path = (
        args.uncertainty / "best.pt"
    )

    checkpoint_hash = sha256_file(
        checkpoint_path
    )

    print("=" * 76)

    print("MWM-B-03 FIXED VARIANCE BENCHMARK")

    print("=" * 76)

    print("Device:", device)

    print("Checkpoint:", checkpoint_path)

    # ------------------------------------------
    # A. 数据隔离及来源验证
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
    # B. 加载并冻结模型
    # ------------------------------------------

    model, normalizer, checkpoint = (
        load_uncertainty_model(
            checkpoint_path,
            device,
        )
    )

    original_weights = snapshot_weights(
        model
    )

    original_normalizer = deepcopy(
        normalizer.state_dict()
    )

    verify_weights(
        model,
        original_weights,
    )

    print(
        "Source Epoch:",
        checkpoint["epoch"],
    )

    print(
        "Trainable Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # ------------------------------------------
    # C. 收集校准队列预测
    # ------------------------------------------

    fit_loader = create_calibration_loader(
        root=args.cohorts / "calibration",
        normalizer=normalizer,
        expected_role="calibration",
        batch_size=args.batch_size,
    )

    print(
        "\nFit Patients:",
        len(fit_loader.dataset),
    )

    print("Collecting fitting predictions...")

    fit_predictions = collect_predictions(
        model,
        fit_loader,
        device,
    )

    verify_predictions(
        fit_predictions,
        model.max_horizon,
    )

    # ------------------------------------------
    # D. 拟合两种固定方差基线
    # ------------------------------------------

    baselines = {

        "FixedGlobal": FixedVarianceBaseline(
            mode="global",
        ),

        "FixedHorizonFeature": FixedVarianceBaseline(
            mode="horizon_feature",
        ),
    }

    for name, baseline in baselines.items():

        baseline.fit(fit_predictions)

        print(
            f"{name} fitting: COMPLETED"
        )

    parameters = {

        name: baseline.to_dict()

        for name, baseline in baselines.items()
    }

    # 测试之前固定所有基线参数。
    parameter_snapshot = json.dumps(
        parameters,
        sort_keys=True,
        allow_nan=False,
    )

    del fit_predictions

    # ------------------------------------------
    # E. 独立测试队列
    # ------------------------------------------

    test_loader = create_calibration_loader(
        root=args.cohorts / "test",
        normalizer=normalizer,
        expected_role="test",
        batch_size=args.batch_size,
    )

    print(
        "\nTest Patients:",
        len(test_loader.dataset),
    )

    print("Collecting test predictions...")

    test_predictions = collect_predictions(
        model,
        test_loader,
        device,
    )

    verify_predictions(
        test_predictions,
        model.max_horizon,
    )

    # ------------------------------------------
    # F. 三种方法统一评估
    # ------------------------------------------

    reports = {}

    for name, baseline in baselines.items():

        output = baseline.predict(
            test_predictions
        )

        verify_predictions(
            output,
            model.max_horizon,
        )

        verify_point_predictions(
            test_predictions,
            output,
        )

        reports[name] = summarize_predictions(
            output
        )

        print(
            f"{name} evaluation: COMPLETED"
        )

    reports["MWM-U"] = summarize_predictions(
        test_predictions
    )

    print("MWM-U evaluation: COMPLETED")

    comparisons = compare_reports(
        reports
    )

    # ------------------------------------------
    # G. 实验完整性验证
    # ------------------------------------------

    verify_weights(
        model,
        original_weights,
    )

    verify_normalizer(
        normalizer,
        original_normalizer,
    )

    current_parameters = {

        name: baseline.to_dict()

        for name, baseline in baselines.items()
    }

    if parameter_snapshot != json.dumps(
        current_parameters,
        sort_keys=True,
        allow_nan=False,
    ):

        raise RuntimeError(
            "测试阶段修改了基线参数"
        )

    if sha256_file(
        checkpoint_path
    ) != checkpoint_hash:

        raise RuntimeError(
            "模型文件发生变化"
        )

    for name, item in (
        cohort_report["cohorts"].items()
    ):

        root = Path(item["path"])

        current = cohort_fingerprint(
            root,
            read_json(
                root / "manifest.json"
            ),
        )

        if current != item["fingerprint"]:

            raise RuntimeError(
                f"{name} 数据文件发生变化"
            )

    print("\nFrozen Weight Verification: PASSED")

    print("Frozen Normalizer Verification: PASSED")

    print("Baseline Parameter Verification: PASSED")

    print("Point Prediction Verification: PASSED")

    print("Data Integrity Verification: PASSED")

    # ------------------------------------------
    # H. 保存实验产物
    # ------------------------------------------

    elapsed = (
        time.perf_counter() - start_time
    )

    config = {

        "model": "MWM-B",

        "version": "0.1.0",

        "task": "MWM-B-03",

        "research_only": True,

        "source_model": "MWM-U",

        "source_checkpoint": str(
            checkpoint_path
        ),

        "source_checkpoint_sha256": (
            checkpoint_hash
        ),

        "source_epoch": checkpoint["epoch"],

        "feature_keys": list(
            CLINICAL_FEATURE_KEYS
        ),

        "max_horizon": model.max_horizon,

        "metric_space": "clinical_normalized",

        "fit_patients": len(
            fit_loader.dataset
        ),

        "test_patients": len(
            test_loader.dataset
        ),

        "fit_role": "calibration",

        "test_role": "test",

        "evaluation_scope": (
            "independent_synthetic_development_test"
        ),

        # 当前测试队列已经在此前校准实验中使用，
        # 因此不是最终锁定的未见测试集。
        "previously_inspected_test": True,

        "model_weights_modified": False,

        "normalizer_refitted": False,

        "trainable_parameters": 0,

        "device": str(device),

        "batch_size": args.batch_size,

        "elapsed_seconds": elapsed,
    }

    evaluation = {

        **config,

        "point_prediction_unchanged": True,

        "patient_isolation": True,

        "seed_isolation": True,

        "baseline_parameters_frozen": True,

        "models": reports,

        "comparisons": comparisons,
    }

    artifacts = {

        "config.json": config,

        "baseline_parameters.json": parameters,

        "cohort_report.json": cohort_report,

        "evaluation.json": evaluation,
    }

    # 禁止写入不合法的 JSON 数值。
    for artifact in artifacts.values():

        json.dumps(
            artifact,
            allow_nan=False,
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # evaluation.json 最后保存，
    # 作为实验完成标记。
    for filename, artifact in artifacts.items():

        save_json(
            args.out / filename,
            artifact,
        )

    print_report(evaluation)

    print(f"\nElapsed: {elapsed:.2f}s")

    print("Artifacts:", args.out)

    print("Probability Benchmark: COMPLETED")


if __name__ == "__main__":

    main()
