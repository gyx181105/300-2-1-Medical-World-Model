
"""
MWM-U V0.1 正式训练入口。

训练目标：
    冻结 MWM-J，只训练方差预测网络。

模型选择：
    验证集各预测步长的平均 Gaussian NLL。

注意：
    本阶段输出未经独立校准的概率预测结果。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time

from pathlib import Path

import torch

from packages.data.msp_dataset import (
    create_msp_loaders,
)

from packages.world_model.uncertainty_model import (
    UncertaintyModel,
)

from packages.training.uncertainty_metrics import (
    evaluate_uncertainty,
)

from packages.training.io import save_json
from packages.training.progress import epoch_progress_suffix

from scripts.train_observation import (
    resolve_device,
    move_batch,
)


def train_epoch(
    model,
    loader,
    optimizer,
    device,
):

    model.train()

    total_loss = 0.0
    total_grad = 0.0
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
                "Gaussian NLL 异常"
            )

        loss.backward()

        # 任何原始世界模型梯度都属于异常。
        for parameter in (
            model.world_model.parameters()
        ):

            if parameter.grad is not None:
                raise RuntimeError(
                    "冻结模型产生了梯度"
                )

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.variance_head.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True,
            )
        )

        optimizer.step()

        total_loss += loss.item()

        total_grad += grad_norm.item()

        count += 1

    if count == 0:
        raise RuntimeError("训练集为空")

    return {
        "loss": total_loss / count,
        "grad_norm": total_grad / count,
    }


def verify_frozen_weights(
    model,
    original_state,
):
    """
    检查 MWM-J 权重是否发生变化。

    不使用近似比较，
    要求所有参数完全一致。
    """

    for key, value in (
        model.world_model.state_dict().items()
    ):

        if not torch.equal(
            value.detach().cpu(),
            original_state[key],
        ):
            raise RuntimeError(
                f"原模型权重发生变化: {key}"
            )


def verify_point_metrics(
    initial,
    final,
):
    """
    检查训练前后点预测误差是否一致。
    """

    initial_rollout = initial["rollout"]
    final_rollout = final["rollout"]

    if len(initial_rollout) != len(final_rollout):
        raise RuntimeError(
            "预测步长不一致"
        )

    for before, after in zip(
        initial_rollout,
        final_rollout,
    ):

        if (
            before["horizon"] != after["horizon"]
            or before["count"] != after["count"]
        ):
            raise RuntimeError(
                "评估样本不一致"
            )

        if not math.isclose(
            before["mse"],
            after["mse"],
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise RuntimeError(
                "点预测性能发生变化"
            )


def main():

    parser = argparse.ArgumentParser(
        description="Train MWM-U V0.1"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            "artifacts/msp-v01"
        ),
    )

    parser.add_argument(
        "--joint",
        type=Path,
        default=Path(
            "artifacts/mwm-j-v01"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "artifacts/mwm-u-v01"
        ),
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
        "--device",
        choices=[
            "auto",
            "cpu",
            "mps",
            "cuda",
        ],
        default="auto",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="清空已有 --out 目录后重跑",
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.patience,
    ) < 1:
        parser.error(
            "训练参数必须大于0"
        )

    if (
        not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error("学习率异常")

    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            raise ValueError(
                "请使用新的空输出目录，或加 --force 清空后重跑"
            )
        print(f"[force] removing {args.out}", flush=True)
        shutil.rmtree(args.out)

    # ==========================================
    # 1. 加载 MWM-J 完整权重
    # ==========================================

    checkpoint_path = (
        args.joint / "best.pt"
    )

    source = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    source_config = source["config"]

    if source_config["model"] != "MWM-J":
        raise ValueError(
            "需要 MWM-J 联合模型"
        )

    seed = source_config["seed"]

    random.seed(seed)
    torch.manual_seed(seed)

    device = resolve_device(
        args.device
    )

    # ==========================================
    # 2. 数据一致性检查
    # ==========================================

    bundle = create_msp_loaders(
        args.data,
        batch_size=args.batch_size,
        seed=seed,
    )

    expected_splits = json.loads(
        (
            args.joint / "splits.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    if bundle["split_ids"] != expected_splits:
        raise RuntimeError(
            "患者划分与 MWM-J 不一致"
        )

    saved_normalizer = source[
        "normalizer"
    ]

    current_normalizer = (
        bundle["normalizer"].state_dict()
    )

    for key in ("mean", "std"):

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
            "AFP 标准化配置不一致"
        )

    loaders = bundle["loaders"]

    # ==========================================
    # 3. 初始化 MWM-U
    # ==========================================

    model = (
        UncertaintyModel.from_checkpoint(
            checkpoint_path,
            hidden_dim=128,
            max_horizon=5,
            min_variance=1e-5,
        ).to(device)
    )

    optimizer = torch.optim.AdamW(
        model.variance_head.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen = sum(
        p.numel()
        for p in model.parameters()
        if not p.requires_grad
    )

    original_state = {
        key: value.detach().cpu().clone()
        for key, value
        in model.world_model.state_dict().items()
    }

    config = {
        "model": "MWM-U",
        "version": "0.1.0",
        "research_only": True,

        "data": str(args.data),

        "source_checkpoint": str(
            checkpoint_path
        ),

        "source_epoch": source["epoch"],

        # 完整保留源模型配置，
        # 供后续推理服务恢复网络结构。
        "world_model_config": source_config,

        "distribution": "diagonal_gaussian",
        "prediction_mode": "probabilistic",
        "metric_space": "clinical_normalized",

        "world_model_frozen": True,

        "latent_dim": model.latent_dim,
        "variance_hidden_dim": 128,
        "max_horizon": 5,
        "min_variance": 1e-5,

        "feature_keys": (
            source_config["feature_keys"]
        ),

        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,

        "seed": seed,
        "device": str(device),

        "parameters": trainable,
        "frozen_parameters": frozen,

        "selection_metric": "validation_nll",
        "calibrated": False,
    }

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        args.out / "config.json",
        config,
    )

    save_json(
        args.out / "splits.json",
        bundle["split_ids"],
    )

    print("=" * 65)
    print("MWM-U UNCERTAINTY TRAINING")
    print("Device:", device)
    print("Trainable:", trainable)
    print("Frozen:", frozen)
    print("Source:", checkpoint_path)
    print("=" * 65)

    # ==========================================
    # 4. 初始验证集评估
    # ==========================================

    initial = evaluate_uncertainty(
        model,
        loaders["val"],
        device,
    )

    save_json(
        args.out / "initial_evaluation.json",
        initial,
    )

    best_val = initial["selection_nll"]
    best_epoch = 0
    stale = 0
    history = []

    def save_checkpoint(
        epoch,
        val_loss,
    ):

        # 保存完整 O+D+P+U 权重。
        torch.save(
            {
                "model_state": {
                    key: value.detach().cpu()
                    for key, value
                    in model.state_dict().items()
                },

                "normalizer": saved_normalizer,
                "config": config,
                "epoch": epoch,
                "val_loss": val_loss,
            },
            args.out / "best.pt",
        )

    # 初始模型也参与最优权重选择。
    save_checkpoint(0, best_val)

    print("Initial NLL:", best_val)

    # ==========================================
    # 5. 正式训练
    # ==========================================

    run_started = time.perf_counter()
    for epoch in range(
        1,
        args.epochs + 1,
    ):
        epoch_started = time.perf_counter()

        train = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
        )

        val = evaluate_uncertainty(
            model,
            loaders["val"],
            device,
        )

        val_loss = val["selection_nll"]

        if not math.isfinite(val_loss):
            raise RuntimeError(
                "验证集 NLL 异常"
            )

        # 每轮验证点预测不变。
        verify_point_metrics(
            initial,
            val,
        )

        improved = val_loss < best_val

        if improved:

            best_val = val_loss
            best_epoch = epoch
            stale = 0

            save_checkpoint(
                epoch,
                val_loss,
            )

        else:

            stale += 1

        overall = val["overall"]

        intervals = overall["intervals"]
        epoch_seconds = time.perf_counter() - epoch_started
        elapsed_seconds = time.perf_counter() - run_started

        history.append({
            "epoch": epoch,

            # 兼容现有 Studio 字段。
            "train_loss": train["loss"],
            "val_loss": val_loss,

            # MWM-U 专用指标。
            "train_nll": train["loss"],
            "val_nll": val_loss,

            "val_crps": overall["crps"],
            "val_mse": overall["mse"],
            "val_mean_std": overall["mean_std"],

            "val_picp80": intervals["80"]["picp"],
            "val_picp90": intervals["90"]["picp"],
            "val_picp95": intervals["95"]["picp"],

            "val_mpiw90": intervals["90"]["mpiw"],

            "val_calibration_error": (
                overall["mean_calibration_error"]
            ),

            "grad_uncertainty": (
                train["grad_norm"]
            ),

            "epoch_seconds": epoch_seconds,
            "best": improved,
        })

        save_json(
            args.out / "history.json",
            history,
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Train NLL={train['loss']:.6f} | "
            f"Val NLL={val_loss:.6f} | "
            f"CRPS={overall['crps']:.6f} | "
            f"PICP90={intervals['90']['picp']:.2%} | "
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
                "Early stopping at",
                epoch,
            )

            break

    # ==========================================
    # 6. 验证原有模型权重
    # ==========================================

    verify_frozen_weights(
        model,
        original_state,
    )

    print(
        "Frozen Weight Verification: PASSED"
    )

    # ==========================================
    # 7. 恢复最优 MWM-U
    # ==========================================

    best = torch.load(
        args.out / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        best["model_state"],
        strict=True,
    )

    model.eval()

    verify_frozen_weights(
        model,
        original_state,
    )

    final_val = evaluate_uncertainty(
        model,
        loaders["val"],
        device,
    )

    verify_point_metrics(
        initial,
        final_val,
    )

    print(
        "Point Prediction Verification: PASSED"
    )

    # ==========================================
    # 8. 原测试集概率评估
    # ==========================================

    test = evaluate_uncertainty(
        model,
        loaders["test"],
        device,
    )

    report = {
        "model": "MWM-U",
        "version": "0.1.0",
        "research_only": True,

        "best_epoch": best_epoch,
        "best_val_loss": best_val,

        "initial_val_nll": (
            initial["selection_nll"]
        ),

        "world_model_frozen": True,
        "point_prediction_preserved": True,
        "trained_checkpoint_selected": (
            best_epoch > 0
        ),

        "calibrated": False,

        # 原测试集已在之前实验中使用。
        # 这里只作为历史基准对照。
        "evaluation_scope": (
            "legacy_synthetic_test"
        ),

        "validation": final_val,
        "test": test,
    }

    save_json(
        args.out / "evaluation.json",
        report,
    )

    # 单独保存方差预测头。
    torch.save(
        {
            "variance_state": {
                key: value.detach().cpu()
                for key, value
                in model.variance_head.state_dict().items()
            },

            "config": config,
            "normalizer": saved_normalizer,
        },
        args.out / "uncertainty.pt",
    )

    print("=" * 65)
    print("MWM-U FINAL EVALUATION")
    print("Best Epoch:", best_epoch)
    print("Best Validation NLL:", best_val)
    print("Calibrated: False")

    for item in test["rollout"]:

        print(
            f"Step {item['horizon']} | "
            f"MSE={item['mse']:.6f} | "
            f"NLL={item['nll']:.6f} | "
            f"CRPS={item['crps']:.6f} | "
            f"PICP90={item['intervals']['90']['picp']:.2%} | "
            f"MPIW90={item['intervals']['90']['mpiw']:.6f}"
        )

    print("Artifacts:", args.out)


if __name__ == "__main__":

    main()
