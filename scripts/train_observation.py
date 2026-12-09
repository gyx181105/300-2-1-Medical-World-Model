
"""
MWM-O 独立训练入口。

运行示例：

PYTHONPATH=. python scripts/train_observation.py \
    --data artifacts/msp-v01 \
    --epochs 100 \
    --batch-size 32 \
    --device auto

产出：
    best.pt
    encoder.pt
    history.json
    evaluation.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from packages.training.benchmark_provenance import dataset_sha256, json_sha256

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS,
)

from packages.data.msp_dataset import (
    create_msp_loaders,
    resolve_msp_patient_ids,
)

from packages.world_model.dynamics_model import DynamicsModel

from packages.world_model.observation import (
    ObservationModel,
)
from packages.data.temporal_features import (
    TEMPORAL_GROUP_LABELS_ZH,
    build_temporal_features,
)
from packages.data.temporal_normalizer import TemporalFeatureNormalizer
from packages.training.io import save_json


# ============================================================
# 1. 基础工具
# ============================================================

def resolve_device(name: str):

    if name != "auto":
        return torch.device(name)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def move_batch(batch, device):

    return {
        key: (
            value.to(device)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in batch.items()
    }


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# 2. 单轮训练
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    mask_ratio,
):

    model.train()

    total_squared_error = 0.0
    total_count = 0
    gate_means = []
    gate_stds = []
    coverages = []

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # 与 MWM-D 一致：当前状态仅接收此前访视的治疗。
        aligned = DynamicsModel.align_history(batch)
        output = model(
            aligned,
            mask_ratio=mask_ratio,
        )

        count = int(
            output["masked_count"].item()
        )

        if count == 0:
            continue

        loss = output["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(
                "训练损失出现 NaN 或 Inf"
            )

        loss.backward()

        # 梯度裁剪，提高 GRU 训练稳定性。
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        total_squared_error += (
            loss.item() * count
        )

        total_count += count
        if "gate_mean" in output:
            gate_means.append(output["gate_mean"])
            gate_stds.append(output["gate_std"])
        if "temporal_coverage" in output:
            coverages.append(output["temporal_coverage"])

    if total_count == 0:
        raise RuntimeError(
            "本轮训练没有有效监督目标"
        )

    metrics = {
        "loss": total_squared_error / total_count,
    }
    if gate_means:
        metrics["gate_mean"] = sum(gate_means) / len(gate_means)
        metrics["gate_std"] = sum(gate_stds) / len(gate_stds)
    if coverages:
        metrics["temporal_coverage"] = sum(coverages) / len(coverages)
    return metrics


# ============================================================
# 3. 独立评估
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    normalizer,
    mask_ratio=0.2,
    seed=2026,
):

    model.eval()

    # 每次评估重新创建固定种子的随机生成器。
    # 保证同一验证集每轮使用相同的遮蔽位置。
    generator = (
        torch.Generator(device="cpu")
        .manual_seed(seed)
    )

    feature_count = len(
        CLINICAL_FEATURE_KEYS
    )

    squared_errors = torch.zeros(
        feature_count,
        dtype=torch.float64,
    )

    baseline_errors = torch.zeros_like(
        squared_errors
    )

    raw_absolute_errors = torch.zeros_like(
        squared_errors
    )

    raw_squared_errors = torch.zeros_like(
        squared_errors
    )

    counts = torch.zeros_like(
        squared_errors
    )

    observed_count = 0

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        # 与 MWM-D 一致：当前状态仅接收此前访视的治疗。
        output = model(
            DynamicsModel.align_history(batch),
            mask_ratio=mask_ratio,
            generator=generator,
        )

        mask = output[
            "artificial_mask"
        ].cpu()

        pred = output[
            "reconstructed"
        ].cpu()

        target = batch[
            "features"
        ].cpu()

        # 标准化空间误差。
        diff = (
            pred - target
        ).masked_fill(
            ~mask,
            0.0,
        )

        squared_errors += (
            diff.double().square()
            .sum(dim=(0, 1))
        )

        # Baseline:
        # 使用训练集变换空间的均值填补。
        # 标准化之后，该均值为0。
        baseline_diff = target.masked_fill(
            ~mask,
            0.0,
        )

        baseline_errors += (
            baseline_diff.double().square()
            .sum(dim=(0, 1))
        )

        # 反标准化后计算临床原始单位误差。
        raw_pred = normalizer.inverse_transform(
            pred
        )

        raw_target = normalizer.inverse_transform(
            target
        )

        raw_diff = (
            raw_pred - raw_target
        ).masked_fill(
            ~mask,
            0.0,
        ).double()

        raw_absolute_errors += (
            raw_diff.abs()
            .sum(dim=(0, 1))
        )

        raw_squared_errors += (
            raw_diff.square()
            .sum(dim=(0, 1))
        )

        counts += (
            mask.sum(dim=(0, 1))
            .double()
        )

        observed_count += int(
            output["observed_count"].item()
        )

    total_count = int(
        counts.sum().item()
    )

    if total_count == 0:
        raise RuntimeError(
            "评估集没有有效监督目标"
        )

    mse = float(
        squared_errors.sum().item()
        / total_count
    )

    baseline_mse = float(
        baseline_errors.sum().item()
        / total_count
    )

    improvement = (
        1.0 - mse / baseline_mse
        if baseline_mse > 0
        else None
    )

    per_feature = {}

    for index, key in enumerate(
        CLINICAL_FEATURE_KEYS
    ):

        count = int(
            counts[index].item()
        )

        if count == 0:

            per_feature[key] = {
                "count": 0,
                "normalized_rmse": None,
                "baseline_rmse": None,
                "mae": None,
                "rmse": None,
            }

            continue

        per_feature[key] = {

            "count": count,

            "normalized_rmse": math.sqrt(
                squared_errors[index].item()
                / count
            ),

            "baseline_rmse": math.sqrt(
                baseline_errors[index].item()
                / count
            ),

            "mae": (
                raw_absolute_errors[index].item()
                / count
            ),

            "rmse": math.sqrt(
                raw_squared_errors[index].item()
                / count
            ),
        }

    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "baseline_mse": baseline_mse,
        "baseline_rmse": math.sqrt(
            baseline_mse
        ),
        "improvement": improvement,
        "masked_count": total_count,
        "observed_count": observed_count,
        "actual_mask_ratio": (
            total_count / observed_count
        ),
        "per_feature": per_feature,
    }


# ============================================================
# 4. 主训练流程
# ============================================================

from packages.training.live_monitor import LiveTraining, monitored_main, atomic_json

live_monitor = LiveTraining("observation")


def main():

    parser = argparse.ArgumentParser(
        description="Train MWM-O Observation Model"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/mwm-o-v01"),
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
        "--mask-ratio",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    #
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
        "--encoder", 
        choices=["gru", "mlp", "lstm", "transformer", "dual_axis_transformer", "multiscale_transformer"], 
        default="gru"
        )

    parser.add_argument(
        "--num-heads",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--ffn-dim",
        type=int,
        default=256,
    )
    parser.add_argument("--decoder", choices=["mlp", "linear"], default="mlp")

    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="仅使用前 N 名患者（按 ID 排序后截断），便于快速试跑",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="在训练开始时说明流程；每轮仍只打印一行状态",
    )
    parser.add_argument(
        "--temporal-features",
        type=int,
        default=0,
        choices=[0, 1],
        help="启用时间特征增强（仅 transformer）",
    )
    parser.add_argument("--temporal-window", type=int, default=3)
    parser.add_argument("--temporal-projection-dim", type=int, default=128)
    parser.add_argument("--temporal-fusion", choices=["gated"], default="gated")
    parser.add_argument(
        "--temporal-normalization",
        choices=["train_zscore"],
        default="train_zscore",
    )
    parser.add_argument(
        "--temporal-groups",
        default="",
        help="JSON object of temporal feature group toggles",
    )
    parser.add_argument(
        "--temporal-validity-mask",
        dest="temporal_validity_mask",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-temporal-validity-mask",
        dest="temporal_validity_mask",
        action="store_false",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    print("[01 初始化] MWM-O：联合训练 Encoder + Decoder", flush=True)
    print(f"  数据={args.data} | 输出={args.out} | epochs={args.epochs} | batch={args.batch_size} | lr={args.lr}", flush=True)

    if args.epochs < 1:
        parser.error("epochs 必须大于0")

    if args.patience < 1:
        parser.error("patience 必须大于0")

    if args.batch_size < 1:
        parser.error("batch-size 必须大于0")

    if not 0 < args.mask_ratio < 1:
        parser.error("mask-ratio 必须位于(0,1)")

    if args.max_patients is not None and args.max_patients < 10:
        parser.error("max-patients 至少为 10")

    random.seed(args.seed)

    torch.manual_seed(args.seed)

    device = resolve_device(
        args.device
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )
    live_monitor.start(args)

    # --------------------------------------------------------
    # 加载 MSP 数据集
    # --------------------------------------------------------

    print('[02 数据准备] 校验数据指纹、划分患者、构建标准化与 DataLoader', flush=True)
    selected_ids = resolve_msp_patient_ids(
        args.data,
        max_patients=args.max_patients,
    )
    if args.max_patients is not None:
        print(
            f"  max_patients={args.max_patients} → 实际加载 {len(selected_ids)} 名患者",
            flush=True,
        )
    training_data_hash = dataset_sha256(
        args.data,
        patient_ids=(
            selected_ids
            if args.max_patients is not None
            else None
        ),
    )
    bundle = create_msp_loaders(
        args.data,
        batch_size=args.batch_size,
        seed=args.seed,
        pin_memory=(device.type == "cuda"),
        max_patients=args.max_patients,
    )

    loaders = bundle["loaders"]

    normalizer = bundle["normalizer"]

    print("[03 模型构建] Encoder → 潜在状态 → Decoder；两者均参与优化", flush=True)

    # ========================================================
    # 构建 Encoder 算法配置
    # ========================================================

    encoder_config = {
        "type": args.encoder,
    }

    if args.encoder in {"transformer", "dual_axis_transformer", "multiscale_transformer"}:

        if min(
            args.num_heads,
            args.num_layers,
            args.ffn_dim,
        ) < 1:
            parser.error("Transformer 参数必须大于 0")

        if 128 % args.num_heads != 0:
            parser.error("128 必须能被 num-heads 整除")

        encoder_config.update({
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "ffn_dim": args.ffn_dim,
        })

        print("\n" + "=" * 65)
        print("TEMPORAL TRANSFORMER CONFIGURATION")
        print("=" * 65)

        print("Hidden Dimension : 128")
        print("Latent Dimension : 128")
        print("Attention Heads  :", args.num_heads)
        print("Layers           :", args.num_layers)
        print("FFN Dimension    :", args.ffn_dim)
        print("Causal Mask      : Enabled")
        print("Padding Mask     : Enabled")
        print("Time Embedding   : Enabled")
        print("Dropout          : 0.1")

    temporal_groups = None
    if args.temporal_groups:
        temporal_groups = json.loads(args.temporal_groups)
        if not isinstance(temporal_groups, dict):
            parser.error("--temporal-groups 必须是 JSON object")
    if args.temporal_features:
        if args.encoder != "transformer":
            parser.error("时间特征增强仅支持 --encoder transformer")
        if args.temporal_window < 2:
            parser.error("--temporal-window 必须 >= 2")
        if args.temporal_projection_dim != 128:
            parser.error("--temporal-projection-dim 必须为 128")
        encoder_config["temporal_features"] = {
            "enabled": True,
            "groups": temporal_groups or {},
            "rolling_window": args.temporal_window,
            "projection_dim": args.temporal_projection_dim,
            "fusion": args.temporal_fusion,
            "normalization": args.temporal_normalization,
            "use_validity_mask": args.temporal_validity_mask,
        }

    # ========================================================
    # 创建 Observation Model
    # ========================================================

    model = ObservationModel(
        hidden_dim=128,
        latent_dim=128,
        encoder_config=encoder_config,
        decoder_config={
            "type": args.decoder,
        },
    ).to(device)

    # --------------------------------------------------------
    # 训练集拟合时间特征标准化（不含人工遮蔽；前向时遮蔽后重算）
    # --------------------------------------------------------
    if model.temporal_config["enabled"]:
        cfg = model.temporal_config
        enabled_labels = [
            TEMPORAL_GROUP_LABELS_ZH[name]
            for name, on in cfg["groups"].items()
            if on
        ]
        print("[时间特征增强] 已启用", flush=True)
        print(
            "[时间特征增强] 启用分组：" + "、".join(enabled_labels),
            flush=True,
        )
        print(f"[时间特征增强] 输入维度：{cfg['temporal_dim']}", flush=True)
        print(f"[时间特征增强] 投影维度：{cfg['projection_dim']}", flush=True)
        print("[时间特征增强] 标准化：Train Z-Score", flush=True)
        print("[时间特征增强] 融合算法：Gated Fusion", flush=True)
        print("[时间特征增强] 人工遮蔽后动态构造：已启用", flush=True)

        # 先跑一个空 batch 结构拿 names，再流式拟合。
        probe = DynamicsModel.align_history(
            move_batch(next(iter(loaders["train"])), device)
        )
        probe_features = build_temporal_features(
            {
                **probe,
                "features": probe["features"].masked_fill(
                    probe["missing"].bool()
                    | (~probe["pad_mask"].bool()).unsqueeze(-1),
                    0.0,
                ),
            },
            window=cfg["rolling_window"],
            groups=cfg["groups"],
        )
        temporal_normalizer = TemporalFeatureNormalizer(probe_features["names"])

        def _train_temporal_batches():
            for batch in loaders["train"]:
                aligned = DynamicsModel.align_history(move_batch(batch, device))
                missing = aligned["missing"].bool() | (
                    ~aligned["pad_mask"].bool()
                ).unsqueeze(-1)
                feat = build_temporal_features(
                    {
                        **aligned,
                        "features": aligned["features"].masked_fill(missing, 0.0),
                        "missing": missing,
                    },
                    window=cfg["rolling_window"],
                    groups=cfg["groups"],
                )
                yield feat["values"].cpu(), feat["valid"].cpu()

        temporal_normalizer.fit_batches(_train_temporal_batches())
        model.set_temporal_normalizer(temporal_normalizer)
    else:
        print("[时间特征增强] 未启用", flush=True)

    print("\nMODEL ARCHITECTURE")
    print("-" * 65)
    print(model)
    print("-" * 65)

    print('[04 优化器] AdamW；仅更新优化器所包含的参数', flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    temporal_parameters = 0
    if model.temporal_config["enabled"]:
        adapter = getattr(model.encoder, "temporal_adapter", None)
        fusion = getattr(model.encoder, "temporal_fusion", None)
        for module in (adapter, fusion):
            if module is not None:
                temporal_parameters += sum(
                    p.numel() for p in module.parameters() if p.requires_grad
                )
        print(
            f"[时间特征增强] 新增可训练参数：{temporal_parameters}",
            flush=True,
        )

    if dataset_sha256(
        args.data,
        patient_ids=(
            selected_ids
            if args.max_patients is not None
            else None
        ),
    ) != training_data_hash:
        raise RuntimeError('Dataset changed during loading')
    config = {
        'training_dataset_sha256': training_data_hash,
        'training_splits_sha256': json_sha256(bundle['split_ids']),
        "model": "MWM-O",
        "version": "0.2.1",
        "treatment_alignment": "previous_visit",
        "encoder_config": model.encoder_config,
        "decoder_config": model.decoder_config,
        "research_only": True,
        "data": str(args.data),
        "max_patients": args.max_patients,
        "hidden_dim": 128,
        "latent_dim": 128,
        "input_dim": model.input_dim,
        "feature_keys": list(
            CLINICAL_FEATURE_KEYS
        ),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "mask_ratio": args.mask_ratio,
        "patience": args.patience,
        "seed": args.seed,
        "device": str(device),
        "parameters": parameters,
        "temporal_parameters": temporal_parameters,
        "temporal_features": model.temporal_config,
    }

    save_json(
        args.out / "config.json",
        config,
    )

    save_json(
        args.out / "splits.json",
        bundle["split_ids"],
    )

    print("\n" + "=" * 65)
    print("MWM-O OBSERVATION MODEL TRAINING")
    print("=" * 65)

    print("Device:", device)
    print("Parameters:", f"{parameters:,}")
    print("Latent Dimension:", model.latent_dim)
    print("Mask Ratio:", args.mask_ratio)

    for name, dataset in (
        bundle["datasets"].items()
    ):

        print(
            f"{name.upper():6s}: "
            f"{len(dataset)} patients"
        )

    print("-" * 65)

    # --------------------------------------------------------
    # 正式训练
    # --------------------------------------------------------

    print("[05 训练循环] 前向 → 损失 → 反向 → 更新 → 验证 → 保存最优", flush=True)
    print(
        f"  splits={ {k: len(v) for k, v in bundle['datasets'].items()} } | "
        f"batches/epoch={len(loaders['train'])}",
        flush=True,
    )
    if args.explain:
        print(
            "  [explain] 每轮: mask 观测 → Encoder → Decoder → 重建损失 → "
            "更新参数 → 验证集评估（不更新）→ 更优则保存 best.pt",
            flush=True,
        )
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        epoch_started = time.perf_counter()
        train_metrics = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            args.mask_ratio,
        )
        train_loss = train_metrics["loss"]

        val = evaluate(
            model,
            loaders["val"],
            device,
            normalizer,
            mask_ratio=args.mask_ratio,
            seed=2026,
        )

        val_loss = val["mse"]

        if not math.isfinite(val_loss):
            raise RuntimeError(
                "验证损失出现 NaN 或 Inf"
            )

        improved = val_loss < best_val

        if improved:

            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0

            payload = {
                "model_state": (
                    model.state_dict()
                ),
                "normalizer": (
                    normalizer.state_dict()
                ),
                "config": config,
                "epoch": epoch,
                "val_loss": val_loss,
            }
            if model.temporal_normalizer is not None:
                payload["temporal_normalizer_state"] = (
                    model.temporal_normalizer.state_dict()
                )
            # 保存验证集最优权重。
            torch.save(
                payload,
                args.out / "best.pt",
            )

        else:

            stale_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_baseline_mse": (
                val["baseline_mse"]
            ),
            "best": improved,
            "temporal_features_enabled": bool(
                model.temporal_config.get("enabled")
            ),
        }
        if "gate_mean" in train_metrics:
            row["gate_mean"] = train_metrics["gate_mean"]
            row["gate_std"] = train_metrics["gate_std"]
        if "temporal_coverage" in train_metrics:
            row["temporal_coverage"] = train_metrics["temporal_coverage"]
        history.append(row)

        atomic_json(
            args.out / "history.json",
            history,
        )

        elapsed = time.perf_counter() - epoch_started
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train {train_loss:.6f} | "
            f"val {val_loss:.6f} | "
            f"base {val['baseline_mse']:.6f} | "
            f"best {best_epoch} ({best_val:.6f}) | "
            f"pat {stale_epochs}/{args.patience} | "
            f"{elapsed:.2f}s"
            + (" *" if improved else ""),
            flush=True,
        )
        if stale_epochs >= args.patience:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    # --------------------------------------------------------
    # 加载最优模型
    # --------------------------------------------------------

    print("[06 最优模型] 恢复验证集最优 checkpoint", flush=True)
    checkpoint = torch.load(
        args.out / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )
    if checkpoint.get("temporal_normalizer_state") is not None:
        model.set_temporal_normalizer(
            TemporalFeatureNormalizer.from_state_dict(
                checkpoint["temporal_normalizer_state"]
            )
        )

    model.to(device)

    # 单独保存 Encoder，
    # 供 MWM-D 及后续联合训练使用。
    encoder_payload = {
        "encoder_state": {
            key: value.detach().cpu()
            for key, value
            in model.encoder.state_dict().items()
        },
        "normalizer": (
            normalizer.state_dict()
        ),
        "config": config,
    }
    if model.temporal_normalizer is not None:
        encoder_payload["temporal_normalizer_state"] = (
            model.temporal_normalizer.state_dict()
        )
    torch.save(
        encoder_payload,
        args.out / "encoder.pt",
    )

    # --------------------------------------------------------
    # 最终测试集评估
    # --------------------------------------------------------

    # 测试集不参与早停或权重选择。
    print("[07 测试评价] 测试集不参与训练或权重选择", flush=True)
    test = evaluate(
        model,
        loaders["test"],
        device,
        normalizer,
        mask_ratio=args.mask_ratio,
        seed=2027,
    )

    if dataset_sha256(
        args.data,
        patient_ids=(
            selected_ids
            if args.max_patients is not None
            else None
        ),
    ) != training_data_hash:
        raise RuntimeError('Dataset changed during training; evaluation not published')
    report = {
        "model": "MWM-O",
        "research_only": True,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "test": test,
    }

    save_json(
        args.out / "evaluation.json",
        report,
    )

    print("\n" + "=" * 65)
    print("MWM-O FINAL EVALUATION")
    print("=" * 65)

    print("Best Epoch:", best_epoch)

    print(
        f"Best Val MSE: "
        f"{best_val:.6f}"
    )

    print(
        f"Test MSE: "
        f"{test['mse']:.6f}"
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

    print(
        f"Masked Targets: "
        f"{test['masked_count']}"
    )

    print("\nPER-FEATURE EVALUATION")

    for key, metrics in (
        test["per_feature"].items()
    ):

        if metrics["count"] == 0:
            continue

        print(
            f"{key:16s} "
            f"NRMSE="
            f"{metrics['normalized_rmse']:.4f} "
            f"Baseline="
            f"{metrics['baseline_rmse']:.4f} "
            f"MAE={metrics['mae']:.4f}"
        )

    print(f"[08 完成] 总耗时 {time.perf_counter()-started:.2f}s | history.json / best.pt / evaluation.json", flush=True)
    print("\nArtifacts:", args.out)

    print("=" * 65)


if __name__ == "__main__":
    monitored_main(main, live_monitor)
