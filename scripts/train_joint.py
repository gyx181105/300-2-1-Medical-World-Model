
"""
MWM-J V0.1 联合训练入口。

输入：
    已训练的 MWM-P V0.2 完整模型。

输出：
    联合优化后的 O+D+P 完整权重。

训练过程记录：
    1. 联合损失。
    2. 观测损失。
    3. 动力学损失。
    4. 临床预测损失。
    5. O/D/P 各模块梯度范数。
    6. 验证集与测试集预测指标。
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

from packages.world_model.joint_model import (
    JointWorldModel,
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

from scripts.train_prediction import (
    weighted_loss,
)


def gradient_norm(module):
    """
    计算模块裁剪前的 L2 梯度范数。

    用于检查梯度是否真正传播到 O/D/P。
    """

    total = 0.0

    for parameter in module.parameters():

        if parameter.grad is not None:

            grad = parameter.grad.detach()

            total += (
                grad.float().norm().item()
                ** 2
            )

    return math.sqrt(total)


def train_epoch(
    model,
    loader,
    optimizer,
    device,
):

    model.train()

    totals = {
        "loss": 0.0,
        "loss_obs": 0.0,
        "loss_dyn": 0.0,
        "loss_pred": 0.0,
        "grad_obs": 0.0,
        "grad_dyn": 0.0,
        "grad_pred": 0.0,
    }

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
                "联合训练损失异常"
            )

        # 一次反向传播更新完整模型。
        loss.backward()

        gradients = {
            "grad_obs": gradient_norm(
                model.observation
            ),

            "grad_dyn": gradient_norm(
                model.dynamics.dynamics
            ),

            "grad_pred": gradient_norm(
                model.predictor
            ),
        }

        for key, value in gradients.items():

            if not math.isfinite(value):

                raise RuntimeError(
                    f"梯度异常: {key}"
                )

            totals[key] += value

        # 全模型统一梯度裁剪。
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        for key in (
            "loss",
            "loss_obs",
            "loss_dyn",
            "loss_pred",
        ):

            totals[key] += (
                output[key].detach().item()
            )

        count += 1

    if count == 0:

        raise RuntimeError("训练集为空")

    result = {
        key: value / count
        for key, value in totals.items()
    }

    # 每轮检查三个模块均收到梯度。
    for key in (
        "grad_obs",
        "grad_dyn",
        "grad_pred",
    ):

        if result[key] <= 0:

            raise RuntimeError(
                f"梯度未贯通: {key}"
            )

    return result


@torch.no_grad()
def evaluate_joint_losses(
    model,
    loader,
    device,
):
    """
    验证集联合损失诊断。

    每次使用相同的随机掩码种子，
    保证各轮结果具有可比性。

    注意：这里是批次平均损失，
    用于训练监控，不作为正式模型选择指标。
    """

    model.eval()

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(2026)

    totals = {
        "loss": 0.0,
        "loss_obs": 0.0,
        "loss_dyn": 0.0,
        "loss_pred": 0.0,
    }

    count = 0

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        output = model(
            batch,
            generator=generator,
        )

        for key in totals:

            value = output[key].item()

            if not math.isfinite(value):

                raise RuntimeError(
                    f"验证损失异常: {key}"
                )

            totals[key] += value

        count += 1

    if count == 0:

        raise RuntimeError("验证集为空")

    return {
        key: value / count
        for key, value in totals.items()
    }


def main():

    parser = argparse.ArgumentParser(
        description="Train MWM-J"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--prediction",
        type=Path,
        default=Path("artifacts/mwm-p-v02"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/mwm-j-v01"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--lambda-obs",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--lambda-dyn",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lambda-pred",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.2,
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

        parser.error("训练参数必须大于0")

    if args.lr <= 0:

        parser.error("学习率必须大于0")

    if min(
        args.lambda_obs,
        args.lambda_dyn,
        args.lambda_pred,
    ) <= 0:

        parser.error("损失权重必须大于0")

    checkpoint_path = (
        args.prediction / "best.pt"
    )

    source = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    source_config = source["config"]

    seed = source_config["seed"]

    random.seed(seed)

    torch.manual_seed(seed)

    device = resolve_device(args.device)

    if args.out.exists() and any(args.out.iterdir()):
        if not args.force:
            raise ValueError(
                "请使用新的空输出目录，或加 --force 清空后重跑"
            )
        print(f"[force] removing {args.out}", flush=True)
        shutil.rmtree(args.out)

    # ==================================================
    # 1. 数据一致性检查
    # ==================================================

    bundle = create_msp_loaders(
        args.data,
        batch_size=args.batch_size,
        seed=seed,
    )

    expected_splits = json.loads(
        (
            args.prediction / "splits.json"
        ).read_text(encoding="utf-8")
    )

    if bundle["split_ids"] != expected_splits:

        raise RuntimeError(
            "患者划分与预训练模型不一致"
        )

    normalizer = bundle["normalizer"]

    saved = source["normalizer"]

    current = normalizer.state_dict()

    for key in ("mean", "std"):

        if not torch.equal(
            saved[key],
            current[key],
        ):

            raise RuntimeError(
                f"标准化参数不一致: {key}"
            )

    if saved["log_afp"] != current["log_afp"]:

        raise RuntimeError(
            "AFP 标准化配置不一致"
        )

    loaders = bundle["loaders"]

    # ==================================================
    # 2. 加载完整预训练模型
    # ==================================================

    model = JointWorldModel.from_checkpoint(
        checkpoint_path,
        lambda_obs=args.lambda_obs,
        lambda_dyn=args.lambda_dyn,
        lambda_pred=args.lambda_pred,
        mask_ratio=args.mask_ratio,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    module_parameters = {
        "observation": sum(
            p.numel()
            for p in model.observation.parameters()
        ),

        "dynamics": sum(
            p.numel()
            for p in model.dynamics.dynamics.parameters()
        ),

        "prediction": sum(
            p.numel()
            for p in model.predictor.parameters()
        ),
    }

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == sum(
        module_parameters.values()
    )

    config = {
        **source_config,

        "model": "MWM-J",
        "version": "0.1.0",
        "research_only": True,
        "prediction_mode": "residual",

        "source_checkpoint": str(
            checkpoint_path
        ),

        "source_epoch": source["epoch"],

        "encoder_frozen": False,
        "dynamics_frozen": False,

        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,

        "lambda_obs": args.lambda_obs,
        "lambda_dyn": args.lambda_dyn,
        "lambda_pred": args.lambda_pred,
        "mask_ratio": args.mask_ratio,

        "data": str(args.data),
        "device": str(device),
        "parameters": parameters,

        "module_parameters": module_parameters,

        "selection_metric": (
            "weighted_validation_mse"
        ),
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

    print("MWM-J JOINT WORLD MODEL TRAINING")

    print("Device:", device)

    print("Trainable:", parameters)

    print("Modules:", module_parameters)

    print("=" * 65)

    # ==================================================
    # 3. 保存联合训练前的验证结果
    # ==================================================

    initial = evaluate_prediction(
        model,
        loaders["val"],
        device,
        normalizer,
        max_horizon=model.rollout_steps,
    )

    initial_losses = evaluate_joint_losses(
        model,
        loaders["val"],
        device,
    )

    save_json(
        args.out / "initial_evaluation.json",
        {
            "prediction": initial,
            "joint_losses": initial_losses,
        },
    )

    best_val = weighted_loss(initial)

    best_epoch = 0

    stale = 0

    history = []

    def save_checkpoint(epoch, val_loss):
        from packages.world_model.checkpoint_io import (
            dump_temporal_normalizer_state,
        )

        payload = {
            "model_state": (
                model.state_dict()
            ),
            "normalizer": saved,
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

    # 将原始预训练模型保留为 epoch 0 候选。
    # 防止联合训练导致预测能力退化。
    save_checkpoint(0, best_val)

    print("Initial Validation:", best_val)

    # ==================================================
    # 4. 端到端联合训练
    # ==================================================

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

        val = evaluate_prediction(
            model,
            loaders["val"],
            device,
            normalizer,
            max_horizon=model.rollout_steps,
        )

        val_joint = evaluate_joint_losses(
            model,
            loaders["val"],
            device,
        )

        # 正式模型选择仍使用临床预测指标，
        # 保持与原 MWM-P 的评价口径一致。
        val_loss = weighted_loss(val)

        if not math.isfinite(val_loss):

            raise RuntimeError(
                "验证损失异常"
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

        epoch_seconds = time.perf_counter() - epoch_started
        elapsed_seconds = time.perf_counter() - run_started
        history.append({
            "epoch": epoch,

            # 保留 Studio 原有字段。
            "train_loss": train["loss"],
            "val_loss": val_loss,

            "val_baseline_mse": (
                weighted_loss(
                    val,
                    baseline=True,
                )
            ),

            "val_single_step_mse": val["mse"],

            # 联合训练专用字段。
            "train_joint_loss": train["loss"],
            "train_obs_loss": train["loss_obs"],
            "train_dyn_loss": train["loss_dyn"],
            "train_pred_loss": train["loss_pred"],

            "val_joint_loss": val_joint["loss"],
            "val_obs_loss": val_joint["loss_obs"],
            "val_dyn_loss": val_joint["loss_dyn"],
            "val_pred_loss": val_joint["loss_pred"],

            "grad_obs": train["grad_obs"],
            "grad_dyn": train["grad_dyn"],
            "grad_pred": train["grad_pred"],

            "epoch_seconds": epoch_seconds,
            "best": improved,
        })

        save_json(
            args.out / "history.json",
            history,
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"Joint {train['loss']:.6f} | "
            f"O {train['loss_obs']:.6f} | "
            f"D {train['loss_dyn']:.6f} | "
            f"P {train['loss_pred']:.6f} | "
            f"Val {val_loss:.6f} | "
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

        print(
            f"Gradients | "
            f"O={train['grad_obs']:.6f} | "
            f"D={train['grad_dyn']:.6f} | "
            f"P={train['grad_pred']:.6f}",
            flush=True,
        )

        if stale >= args.patience:

            print(
                "Early stopping at",
                epoch,
            )

            break

    # 保留最后一次联合更新后的权重。
    # 即使 best_epoch=0，也能验证完整训练产物。
    torch.save(
        {
            "model_state": model.state_dict(),
            "normalizer": saved,
            "config": config,
            "epoch": epoch,
            "val_loss": val_loss,
        },
        args.out / "last.pt",
    )

    # ==================================================
    # 5. 加载最优完整模型
    # ==================================================

    best_model = (
        JointWorldModel.from_checkpoint(
            args.out / "best.pt"
        ).to(device)
    )

    test = evaluate_prediction(
        best_model,
        loaders["test"],
        device,
        normalizer,
        max_horizon=5,
    )

    report = {
        "model": "MWM-J",
        "version": "0.1.0",
        "research_only": True,
        "prediction_mode": "residual",

        "best_epoch": best_epoch,
        "best_val_loss": best_val,

        "initial_val_loss": (
            weighted_loss(initial)
        ),

        "joint_training_completed": True,

        "joint_checkpoint_selected": (
            best_epoch > 0
        ),

        "module_parameters": module_parameters,

        "test": test,
    }

    save_json(
        args.out / "evaluation.json",
        report,
    )

    print("=" * 65)

    print("MWM-J FINAL EVALUATION")

    print("Best Epoch:", best_epoch)

    print("Best Validation:", best_val)

    print(
        "Joint Checkpoint Selected:",
        best_epoch > 0,
    )

    for item in test["rollout"]:

        print(
            f"Step {item['horizon']} | "
            f"MSE={item['mse']:.6f} | "
            f"Baseline={item['baseline_mse']:.6f}"
        )

    print("Artifacts:", args.out)


if __name__ == "__main__":

    main()
