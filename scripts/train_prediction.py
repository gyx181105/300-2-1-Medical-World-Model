
"""
MWM-P 临床预测模型独立训练入口。

复用 MWM-D 的患者划分及标准化参数。
仅训练 Prediction Head。
"""

from __future__ import annotations

import argparse
import json
import random
import math
import shutil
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
    create_msp_loaders,
)

from packages.world_model.prediction_model import (
    PredictionModel,
)

from packages.training.prediction_metrics import (
    evaluate_prediction,
)

from packages.training.io import save_json
from packages.training.progress import epoch_progress_suffix

from scripts.train_observation import (
    resolve_device,
    move_batch,
)

from packages.world_model.residual_prediction import (
    ResidualPredictionModel,
)


def train_epoch(
    model,
    loader,
    optimizer,
    device,
):

    model.train()

    total = 0.0

    count = 0

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(batch)

        loss = output["loss"]

        if not torch.isfinite(loss):

            raise RuntimeError(
                "预测模型损失异常"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.predictor.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        total += loss.item()

        count += 1

    if count == 0:
        raise RuntimeError("训练集为空")

    return total / count


def weighted_loss(
    report,
    baseline=False,
):

    key = (
        "baseline_mse"
        if baseline
        else "mse"
    )

    return sum(
        item[key]
        * 0.5 ** (item["horizon"] - 1)
        for item in report["rollout"]
    )


def main():

    parser = argparse.ArgumentParser(
        description="Train MWM-P"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--dynamics",
        type=Path,
        default=Path("artifacts/mwm-d-v01"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--device",
        default="auto",
        choices=[
            "auto",
            "cpu",
            "mps",
            "cuda",
        ],
    )

    parser.add_argument(
        "--prediction-mode",
        choices=[
            "absolute",
            "residual",
        ],
        default="absolute",
        help="临床预测方式",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="清空已有 --out 目录后重跑",
    )

    args = parser.parse_args()

    if args.out is None:

        args.out = Path(
            "artifacts/mwm-p-v02"
            if args.prediction_mode == "residual"
            else "artifacts/mwm-p-v01"
        )

    if min(
        args.epochs,
        args.batch_size,
        args.patience,
        args.rollout_steps,
    ) < 1 or args.lr <= 0:

        parser.error("训练参数必须大于0")

    checkpoint_path = (
        args.dynamics / "best.pt"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    source_config = checkpoint["config"]

    seed = source_config["seed"]

    random.seed(seed)

    torch.manual_seed(seed)

    device = resolve_device(args.device)

    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            raise ValueError(
                "请使用新的空训练输出目录，或加 --force 清空后重跑"
            )
        print(f"[force] removing {args.out}", flush=True)
        shutil.rmtree(args.out)

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==================================================
    # 1. 数据集一致性检查
    # ==================================================

    bundle = create_msp_loaders(
        args.data,
        batch_size=args.batch_size,
        seed=seed,
    )

    expected_splits = json.loads(
        (
            args.dynamics / "splits.json"
        ).read_text(encoding="utf-8")
    )

    if bundle["split_ids"] != expected_splits:

        raise RuntimeError(
            "患者划分与 MWM-D 不一致"
        )

    if source_config["feature_keys"] != list(
        CLINICAL_FEATURE_KEYS
    ):

        raise RuntimeError(
            "临床字段顺序不一致"
        )

    saved_normalizer = checkpoint[
        "normalizer"
    ]

    current_normalizer = bundle[
        "normalizer"
    ].state_dict()

    for key in ["mean", "std"]:

        if not torch.equal(
            saved_normalizer[key],
            current_normalizer[key],
        ):

            raise RuntimeError(
                f"标准化参数不一致: {key}"
            )

    if (
        saved_normalizer["log_afp"]
        != current_normalizer["log_afp"]
    ):

        raise RuntimeError(
            "AFP 变换配置不一致"
        )

    normalizer = (
        FeatureNormalizer.from_state_dict(
            saved_normalizer
        )
    )

    loaders = bundle["loaders"]

    # ==================================================
    # 2. 构建预测模型
    # ==================================================

    # 根据实验模式选择预测模型。
    model_class = (
        ResidualPredictionModel
        if args.prediction_mode == "residual"
        else PredictionModel
    )

    model = (
        model_class
        .from_dynamics_checkpoint(
            checkpoint_path,
            hidden_dim=128,
            rollout_steps=args.rollout_steps,
        )
        .to(device)
    )

    optimizer = torch.optim.AdamW(
        model.predictor.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    config = {
        "model": "MWM-P",
        "version": (
            "0.2.0"
            if args.prediction_mode == "residual"
            else "0.1.0"
        ),
        "prediction_mode": args.prediction_mode,
        "anchor_type": (
            "last_observed"
            if args.prediction_mode == "residual"
            else None
        ),
        "research_only": True,
        "data": str(args.data),
        "dynamics_checkpoint": str(
            checkpoint_path
        ),
        "dynamics_config": source_config,
        "dynamics_epoch": checkpoint["epoch"],
        "encoder_config": source_config.get("encoder_config"),
        "decoder_config": source_config.get("decoder_config"),
        "encoder_frozen": True,
        "dynamics_frozen": True,
        "latent_dim": model.latent_dim,
        "hidden_dim": 128,
        "feature_keys": list(
            CLINICAL_FEATURE_KEYS
        ),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,
        "rollout_steps": args.rollout_steps,
        "seed": seed,
        "device": str(device),
        "parameters": parameters,
    }

    save_json(
        args.out / "config.json",
        config,
    )

    save_json(
        args.out / "splits.json",
        bundle["split_ids"],
    )

    print("=" * 65)
    print("MWM-P CLINICAL PREDICTION")
    print("=" * 65)

    print("Device:", device)
    print("Trainable:", parameters)
    print("Latent:", model.latent_dim)

    # ==================================================
    # 3. 正式训练
    # ==================================================

    best_val = float("inf")

    best_epoch = 0

    stale = 0

    history = []

    # 验证残差模型在训练开始时
    # 是否严格等价于持续性基线。

    if args.prediction_mode == "residual":

        initial_report = evaluate_prediction(
            model,
            loaders["val"],
            device,
            normalizer,
            max_horizon=args.rollout_steps,
        )

        for item in initial_report["rollout"]:

            if not math.isclose(
                item["mse"],
                item["baseline_mse"],
                rel_tol=1e-6,
                abs_tol=1e-8,
            ):

                raise RuntimeError(
                    "残差模型零初始化验证失败"
                )

        save_json(
            args.out / "initial_evaluation.json",
            initial_report,
        )

        print(
            "Residual initialization: PASSED"
        )

        print(
            "Initial Validation MSE:",
            initial_report["mse"],
        )

    run_started = time.perf_counter()
    for epoch in range(
        1,
        args.epochs + 1,
        ):
        epoch_started = time.perf_counter()

        train_loss = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
        )

        val = evaluate_prediction(
            model,
            loaders["val"],
            device,
            normalizer,
            max_horizon=args.rollout_steps,
        )

        val_loss = weighted_loss(val)

        baseline = weighted_loss(
            val,
            baseline=True,
        )

        if not math.isfinite(val_loss):

            raise RuntimeError(
                "验证损失异常"
            )

        improved = val_loss < best_val

        if improved:

            best_val = val_loss

            best_epoch = epoch

            stale = 0

            # 保存完整 O+D+P 权重。
            # 后续推理无需依赖独立的 O/D 文件。
            from packages.world_model.checkpoint_io import (
                dump_temporal_normalizer_state,
            )

            payload = {
                "model_state": (
                    model.state_dict()
                ),
                "normalizer": (
                    saved_normalizer
                ),
                "config": config,
                "epoch": epoch,
                "val_loss": val_loss,
            }
            temporal_state = dump_temporal_normalizer_state(
                model.dynamics.observation
            )
            if temporal_state is not None:
                payload["temporal_normalizer_state"] = temporal_state
            torch.save(payload, args.out / "best.pt")

        else:

            stale += 1

        epoch_seconds = time.perf_counter() - epoch_started
        elapsed_seconds = time.perf_counter() - run_started
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_baseline_mse": baseline,
            "val_single_step_mse": val["mse"],
            "epoch_seconds": epoch_seconds,
            "best": improved,
        })

        save_json(
            args.out / "history.json",
            history,
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train {train_loss:.6f} | "
            f"Val {val_loss:.6f} | "
            f"Baseline {baseline:.6f} | "
            + epoch_progress_suffix(
                epoch=epoch,
                max_epochs=args.epochs,
                epoch_seconds=epoch_seconds,
                elapsed_seconds=elapsed_seconds,
                stale=stale,
                patience=args.patience,
            )
            + (" *" if improved else ""),
            flush=True,
        )

        if stale >= args.patience:

            print(
                f"Early stopping at {epoch}"
            )

            break

    # ==================================================
    # 4. 最优模型测试
    # ==================================================

    best = torch.load(
        args.out / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        best["model_state"]
    )

    model.to(device)

    test = evaluate_prediction(
        model,
        loaders["test"],
        device,
        normalizer,
        max_horizon=5,
    )

    report = {
        "model": "MWM-P",
        "version": config["version"],
        "prediction_mode": config["prediction_mode"],
        "research_only": True,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "test": test,
    }

    save_json(
        args.out / "evaluation.json",
        report,
    )

    torch.save(
        {
            "predictor_state": {
                key: value.detach().cpu()
                for key, value
                in model.predictor.state_dict().items()
            },
            "normalizer": saved_normalizer,
            "config": config,
        },
        args.out / "predictor.pt",
    )

    print("=" * 65)
    print("MWM-P FINAL EVALUATION")
    print("=" * 65)

    print("Best Epoch:", best_epoch)

    print(
        f"Test MSE: {test['mse']:.6f}"
    )

    print(
        f"Baseline MSE: "
        f"{test['baseline_mse']:.6f}"
    )

    if test["improvement"] is not None:

        print(
            f"Improvement: "
            f"{test['improvement']:.2%}"
        )

    print("\nMULTI-STEP CLINICAL FORECAST")

    for item in test["rollout"]:

        print(
            f"Step {item['horizon']} | "
            f"MSE={item['mse']:.6f} | "
            f"Baseline={item['baseline_mse']:.6f}"
        )

    print("\nPER-FEATURE METRICS")

    for key, metrics in test[
        "per_feature"
    ].items():

        if metrics["count"] == 0:
            continue

        print(
            f"{key:16s} "
            f"NRMSE={metrics['normalized_rmse']:.4f} "
            f"MAE={metrics['mae']:.4f}"
        )

    print("\nArtifacts:", args.out)


if __name__ == "__main__":
    main()
