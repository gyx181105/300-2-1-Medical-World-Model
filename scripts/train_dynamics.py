
"""
MWM-D 独立训练入口。

示例：

PYTHONPATH=. python scripts/train_dynamics.py \
    --data artifacts/msp-v01 \
    --observation artifacts/mwm-o-v01 \
    --out artifacts/mwm-d-v01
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

from packages.data.dataset import (
    FeatureNormalizer,
)

from packages.data.msp_dataset import (
    create_msp_loaders,
    resolve_msp_patient_ids,
)

from packages.world_model.dynamics_model import (
    DynamicsModel,
)

from packages.training.dynamics_metrics import (
    evaluate_dynamics,
)

from packages.training.io import save_json
from packages.training.time_consistency import evaluate_time_consistency
from packages.training.time_regularization import time_regularization
from packages.training.clinical_loss import (
    clinical_prediction_loss_details,
    pool_clinical_horizon_stats,
)

from scripts.train_observation import (
    resolve_device,
    move_batch,
)

from packages.training.latent_cache import LatentStateCache

from torch.utils.data import DataLoader

class CachedLatentLoader:
    """
    包装原有 DataLoader。

    不改变原始 DataLoader 的 shuffle 机制。
    每次迭代只增加 cached_states 字段。
    """

    def __init__(self, loader, cache):

        self.loader = loader

        self.cache = cache

    def __len__(self):

        return len(self.loader)

    def __iter__(self):

        for batch in self.loader:

            batch["cached_states"] = (
                self.cache.get(batch)
            )

            yield batch


def synchronize_device(device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    time_weight=0.0,
    clinical_weight=0.0,
    clinical_horizon=1,
    clinical_decay=0.5,
    clinical_loss_type="mse",
    huber_delta=1.0,
):

    model.train()

    total_loss = 0.0

    batches = 0
    supervised_total = 0.0
    temporal_total = 0.0
    clinical_total = 0.0
    weighted_clinical_total = 0.0
    horizon_loss_sums = {h: 0.0 for h in range(1, clinical_horizon + 1)}
    horizon_loss_batches = {h: 0 for h in range(1, clinical_horizon + 1)}

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(batch)

        supervised = output["loss"]
        temporal = time_regularization(model, batch, output["states"]) if time_weight else supervised.new_zeros(())
        if clinical_weight:
            clinical_stats = clinical_prediction_loss_details(
                model,
                batch,
                output["states"],
                horizon=clinical_horizon,
                decay=clinical_decay,
                loss_type=clinical_loss_type,
                huber_delta=huber_delta,
            )
            clinical = clinical_stats["total_loss"]
            for h, value in clinical_stats["per_horizon_loss"].items():
                if value is not None:
                    horizon_loss_sums[h] += value
                    horizon_loss_batches[h] += 1
        else:
            clinical = supervised.new_zeros(())
        weighted_clinical = clinical_weight * clinical
        loss = supervised + time_weight * temporal + weighted_clinical
        clinical_total += clinical.item()
        weighted_clinical_total += weighted_clinical.item()
        supervised_total += supervised.item()
        temporal_total += temporal.item()

        if not torch.isfinite(loss):
            raise RuntimeError("动力学训练损失异常")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.dynamics.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        total_loss += loss.item()

        batches += 1

    if batches == 0:
        raise RuntimeError("训练集为空")

    train_horizon = {
        h: (horizon_loss_sums[h] / horizon_loss_batches[h] if horizon_loss_batches[h] else None)
        for h in range(1, clinical_horizon + 1)
    }
    return {
        "loss": total_loss / batches,
        "supervised": supervised_total / batches,
        "temporal": temporal_total / batches,
        "clinical": clinical_total / batches,
        "weighted_clinical": weighted_clinical_total / batches,
        "clinical_horizons": train_horizon,
    }


@torch.no_grad()
def evaluate_clinical_loss(
    model,
    loader,
    device,
    *,
    clinical_horizon=1,
    clinical_decay=0.5,
    clinical_loss_type="mse",
    huber_delta=1.0,
):
    """Dataset-level multi-step clinical loss (batch-size independent)."""

    model.eval()
    batch_stats = []
    for batch in loader:
        batch = move_batch(batch, device)
        states = model.encode_states(batch)
        batch_stats.append(
            clinical_prediction_loss_details(
                model,
                batch,
                states,
                horizon=clinical_horizon,
                decay=clinical_decay,
                loss_type=clinical_loss_type,
                huber_delta=huber_delta,
            )
        )
    return pool_clinical_horizon_stats(
        batch_stats,
        horizon=clinical_horizon,
        decay=clinical_decay,
    )


def selection_score(
    *,
    selection_metric: str,
    val_latent_loss: float,
    val_clinical_loss: float,
    clinical_weight: float,
) -> float:
    if selection_metric == "latent":
        return val_latent_loss
    if selection_metric == "clinical":
        return val_clinical_loss
    if selection_metric == "composite":
        return val_latent_loss + clinical_weight * val_clinical_loss
    raise ValueError(f"unsupported selection_metric: {selection_metric}")


from packages.training.live_monitor import LiveTraining, monitored_main, atomic_json

live_monitor = LiveTraining("dynamics")


def main():

    parser = argparse.ArgumentParser(
        description="Train MWM-D Dynamics Model"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--observation",
        type=Path,
        default=Path("artifacts/mwm-o-v01"),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/mwm-d-v01"),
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
        choices=["auto", "cpu", "mps", "cuda"],
    )

    parser.add_argument("--dynamics", choices=["mlp", "residual", "time_gated_residual", "neural_ode", "multiscale"], default="mlp")
    parser.add_argument("--gate", choices=["linear", "log", "exponential"], default="exponential")
    parser.add_argument("--tau-days", type=float, default=30.0)
    parser.add_argument('--time-weight', type=float, default=0.0)
    parser.add_argument('--step-days', type=float, default=30.0)
    parser.add_argument('--clinical-weight', type=float, default=0.0)
    parser.add_argument('--clinical-horizon', type=int, default=1)
    parser.add_argument('--clinical-decay', type=float, default=0.5)
    parser.add_argument(
        '--clinical-loss-type',
        choices=['mse', 'huber'],
        default='mse',
    )
    parser.add_argument('--huber-delta', type=float, default=1.0)
    parser.add_argument(
        '--selection-metric',
        choices=['composite', 'clinical', 'latent'],
        default='composite',
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="仅使用前 N 名患者（按 ID 排序后截断），须与 MWM-O 一致",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="在训练开始时说明流程；每轮仍只打印一行状态",
    )
    parser.add_argument(
        "--latent-cache",
        action="store_true",
        help="预计算冻结 Encoder 的潜在状态",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    print("[01 初始化] MWM-D：加载并冻结 Observation，仅优化 Dynamics", flush=True)
    print(f"  数据={args.data} | 输出={args.out} | epochs={args.epochs} | batch={args.batch_size} | lr={args.lr}", flush=True)
    if not math.isfinite(args.clinical_weight) or args.clinical_weight < 0:
        parser.error('clinical-weight must be finite and nonnegative')
    if not math.isfinite(args.time_weight) or args.time_weight < 0:
        parser.error('time-weight must be finite and nonnegative')
    if args.clinical_horizon < 1 or args.clinical_horizon > 5:
        parser.error('clinical-horizon must be in [1, 5]')
    if not math.isfinite(args.clinical_decay) or args.clinical_decay < 0:
        parser.error('clinical-decay must be finite and nonnegative')
    if not math.isfinite(args.huber_delta) or args.huber_delta <= 0:
        parser.error('huber-delta must be finite and positive')
    if args.max_patients is not None and args.max_patients < 10:
        parser.error("max-patients 至少为 10")
    algorithm = {"type": args.dynamics}
    if args.dynamics == "neural_ode":
        if not math.isfinite(args.step_days) or args.step_days <= 0:
            parser.error("step-days must be finite and positive")
        algorithm["step_days"] = args.step_days
    if args.dynamics == "time_gated_residual":
        if not math.isfinite(args.tau_days) or args.tau_days <= 0:
            parser.error("tau-days must be finite and positive")
        algorithm.update(gate=args.gate, tau_days=args.tau_days)


    if min(
        args.epochs,
        args.batch_size,
        args.patience,
        args.rollout_steps,
    ) < 1 or args.lr <= 0:
        parser.error("训练参数必须大于0")

    checkpoint_path = (
        args.observation / "best.pt"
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

    # 防止旧评估报告被误认为本轮结果。
    if args.out.exists() and any(
        args.out.iterdir()
    ):
        raise ValueError(
            "请使用新的空训练输出目录"
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )
    live_monitor.start(args)

    # ==================================================
    # 1. 数据集及标准化参数校验
    # ==================================================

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
        seed=seed,
        pin_memory=(torch.device(device).type == "cuda"),
        max_patients=args.max_patients,
    )

    if source_config.get('training_dataset_sha256') not in (None, training_data_hash):
        raise RuntimeError('Observation training dataset differs')
    expected_splits = json.loads(
        (
            args.observation / "splits.json"
        ).read_text(encoding="utf-8")
    )

    if bundle["split_ids"] != expected_splits:

        raise RuntimeError(
            "患者划分与 MWM-O 不一致"
        )

    if source_config["feature_keys"] != list(
        CLINICAL_FEATURE_KEYS
    ):
        raise RuntimeError("临床字段顺序不一致")

    normalizer = FeatureNormalizer.from_state_dict(
        checkpoint["normalizer"]
    )

    current = bundle[
        "normalizer"
    ].state_dict()

    saved = checkpoint["normalizer"]

    for key in ["mean", "std"]:

        if not torch.equal(
            current[key],
            saved[key],
        ):
            raise RuntimeError(
                f"标准化参数不一致: {key}"
            )

    if current["log_afp"] != saved["log_afp"]:
        raise RuntimeError("AFP 变换配置不一致")

    loaders = bundle["loaders"]

    # ==================================================
    # 2. 加载模型
    # ==================================================

    print("[03 模型构建] 数据划分及标准化校验通过；加载冻结 Encoder/Decoder，构建 Dynamics", flush=True)
    model = DynamicsModel.from_checkpoint(
        checkpoint_path,
        hidden_dim=128,
        rollout_steps=args.rollout_steps,
        dynamics_config=algorithm,
    ).to(device)

    cache_report = {}

    if args.latent_cache:

        print(
            "[03.1 Latent Cache] "
            "Precomputing frozen observation states",
            flush=True,
        )

        for split_name in ("train", "val"):

            original_loader = loaders[split_name]

            # 独立构建一个顺序 DataLoader。
            # 不消耗正式训练 DataLoader 的随机生成器，
            # 保持原有 shuffle 顺序。
            cache_loader = DataLoader(
                original_loader.dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=original_loader.collate_fn,
                generator=torch.Generator().manual_seed(seed),
            )

            cache = LatentStateCache().build(
                model=model,
                loader=cache_loader,
                device=device,
                split_name=split_name,
            )

            # 使用不同批次大小检查有效位置的数值一致性。
            check_loader = DataLoader(
                original_loader.dataset,
                batch_size=max(1, args.batch_size // 2),
                shuffle=False,
                num_workers=0,
                collate_fn=original_loader.collate_fn,
                generator=torch.Generator().manual_seed(seed),
            )

            with torch.no_grad():

                for index, batch in enumerate(check_loader):

                    cached = cache.get(batch).to(device)

                    device_batch = move_batch(
                        batch,
                        device,
                    )

                    direct = model.encode_states(
                        device_batch
                    )

                    valid = device_batch["pad_mask"].bool()

                    torch.testing.assert_close(
                        cached[valid],
                        direct[valid],
                        rtol=1e-4,
                        atol=1e-5,
                    )

                    # 初步检查前三个批次。
                    if index >= 2:
                        break

            loaders[split_name] = CachedLatentLoader(
                original_loader,
                cache,
            )

            cache_report[split_name] = cache.summary()

        save_json(
            args.out / "latent_cache.json",
            cache_report,
        )

        print(
            "[Latent Cache] Consistency check passed",
            flush=True,
        )


    print('[04 优化器] AdamW；仅更新优化器所包含的参数', flush=True)
    optimizer = torch.optim.AdamW(
        model.dynamics.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if not parameter.requires_grad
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
    if source_config.get("max_patients") != args.max_patients:
        raise RuntimeError(
            "max_patients 与 MWM-O checkpoint 不一致"
        )
    config = {
        'training_dataset_sha256': training_data_hash,
        'training_splits_sha256': json_sha256(bundle['split_ids']),
        "model": "MWM-D",
        "version": "0.3.0" if args.dynamics == "neural_ode" else ("0.1.0" if args.dynamics == "mlp" else "0.2.0"),
        "algorithm": algorithm,
        "time_weight": args.time_weight,
        "clinical_weight": args.clinical_weight,
        "clinical_horizon": args.clinical_horizon,
        "clinical_decay": args.clinical_decay,
        "clinical_loss_type": args.clinical_loss_type,
        "huber_delta": args.huber_delta,
        "selection_metric": args.selection_metric,
        "research_only": True,
        "data": str(args.data),
        "max_patients": args.max_patients,
        "observation_checkpoint": str(
            checkpoint_path
        ),
        "observation_epoch": checkpoint["epoch"],
        "observation_hidden_dim": model.observation.hidden_dim,
        "encoder_config": model.observation.encoder_config,
        "decoder_config": model.observation.decoder_config,
        "encoder_frozen": True,
        "treatment_alignment": "previous_visit",
        "latent_dim": model.latent_dim,
        "hidden_dim": 128,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "patience": args.patience,
        "rollout_steps": args.rollout_steps,
        "seed": seed,
        "device": str(device),
        "parameters": parameters,
        "frozen_parameters": frozen_parameters,
        "feature_keys": list(
            CLINICAL_FEATURE_KEYS
        ),
        "latent_cache": args.latent_cache,
        "latent_cache_summary": cache_report,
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
    print("MWM-D DYNAMICS MODEL TRAINING")
    print("=" * 65)

    print("Algorithm:", algorithm)
    print("Device:", device)
    print("Trainable:", parameters)
    print("Frozen:", frozen_parameters)
    print("Rollout Steps:", args.rollout_steps)

    # ==================================================
    # 3. 训练与早停
    # ==================================================

    print("[05 训练循环] 前向 → 损失 → 反向 → 更新 → 验证 → 保存最优", flush=True)
    print(
        f"  splits={ {k: len(v) for k, v in bundle['datasets'].items()} } | "
        f"batches/epoch={len(loaders['train'])}",
        flush=True,
    )
    if args.explain:
        print(
            "  [explain] 每轮: 冻结 Encoder → Dynamics 多步推演 → 损失 → "
            "更新 Dynamics → 验证集评估（不更新）→ 更优则保存 best.pt",
            flush=True,
        )
        print(
            f"  [explain] 损失项: supervised + clinical×{args.clinical_weight} "
            f"(H={args.clinical_horizon}, decay={args.clinical_decay}, "
            f"{args.clinical_loss_type}) + temporal×{args.time_weight} | "
            f"selection={args.selection_metric}",
            flush=True,
        )
    best_val = float("inf")

    best_epoch = 0

    stale = 0

    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        synchronize_device(device)
        epoch_started = time.perf_counter()
        if torch.device(device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            args.time_weight,
            args.clinical_weight,
            clinical_horizon=args.clinical_horizon,
            clinical_decay=args.clinical_decay,
            clinical_loss_type=args.clinical_loss_type,
            huber_delta=args.huber_delta,
        )
        train_loss = train_metrics["loss"]
        supervised_loss = train_metrics["supervised"]
        temporal_loss = train_metrics["temporal"]
        clinical_loss = train_metrics["clinical"]
        weighted_clinical_loss = train_metrics["weighted_clinical"]

        synchronize_device(device)
        train_seconds = time.perf_counter() - epoch_started
        val_started = time.perf_counter()
        val = evaluate_dynamics(
            model,
            loaders["val"],
            device,
            normalizer,
            max_horizon=args.rollout_steps,
        )
        if args.clinical_weight:
            val_clinical_stats = evaluate_clinical_loss(
                model,
                loaders["val"],
                device,
                clinical_horizon=args.clinical_horizon,
                clinical_decay=args.clinical_decay,
                clinical_loss_type=args.clinical_loss_type,
                huber_delta=args.huber_delta,
            )
            val_clinical_loss = float(val_clinical_stats["total_loss"])
            if not val_clinical_stats["effective_horizons"]:
                raise RuntimeError("No observed clinical validation targets")
        else:
            val_clinical_stats = {
                "per_horizon_loss": {
                    h: None for h in range(1, args.clinical_horizon + 1)
                },
                "per_horizon_count": {
                    h: 0 for h in range(1, args.clinical_horizon + 1)
                },
            }
            val_clinical_loss = 0.0

        synchronize_device(device)
        val_seconds = time.perf_counter() - val_started
        throughput = len(bundle["datasets"]["train"]) / max(train_seconds, 1e-9)
        # 隐空间验证：多步衰减加权 MSE（与历史一致）。
        val_latent_loss = sum(
            item["mse"]
            * 0.5 ** (item["horizon"] - 1)
            for item in val["rollout"]
        )
        composite_loss = val_latent_loss + args.clinical_weight * val_clinical_loss
        val_loss = selection_score(
            selection_metric=args.selection_metric,
            val_latent_loss=val_latent_loss,
            val_clinical_loss=val_clinical_loss,
            clinical_weight=args.clinical_weight,
        )

        val_baseline = sum(
            item["baseline_mse"]
            * 0.5 ** (item["horizon"] - 1)
            for item in val["rollout"]
        )

        if not math.isfinite(val_loss):
            raise RuntimeError("验证损失异常")

        improved = val_loss < best_val

        if improved:

            best_val = val_loss

            best_epoch = epoch

            stale = 0

            from packages.world_model.checkpoint_io import mwm_d_payload

            torch.save(
                mwm_d_payload(
                    model,
                    config=config,
                    normalizer_state=saved,
                    epoch=epoch,
                    val_loss=val_loss,
                ),
                args.out / "best.pt",
            )

        else:

            stale += 1

        history_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_supervised_loss": supervised_loss,
            "train_time_loss": temporal_loss,
            "train_clinical_loss": clinical_loss,
            "train_weighted_clinical_loss": weighted_clinical_loss,
            "val_loss": val_loss,
            "val_composite_loss": composite_loss,
            "val_latent_loss": val_latent_loss,
            "val_clinical_loss": val_clinical_loss,
            "val_baseline_mse": val_baseline,
            "val_single_step_mse": val["mse"],
            "selection_metric": args.selection_metric,
            "best": improved,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "patients_per_second": throughput,
            "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(device) / 1e6 if torch.device(device).type == "cuda" else None),
        }
        for h in range(1, args.clinical_horizon + 1):
            history_row[f"train_clinical_loss_h{h}"] = train_metrics["clinical_horizons"].get(h)
            history_row[f"val_clinical_loss_h{h}"] = val_clinical_stats["per_horizon_loss"].get(h)
            history_row[f"val_clinical_count_h{h}"] = val_clinical_stats["per_horizon_count"].get(h, 0)
        history.append(history_row)

        atomic_json(
            args.out / "history.json",
            history,
        )

        elapsed = time.perf_counter() - epoch_started
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train {train_loss:.6f} "
            f"(sup {supervised_loss:.6f} cli {clinical_loss:.6f} "
            f"wcli {weighted_clinical_loss:.6f} tmp {temporal_loss:.6f}) | "
            f"val {val_loss:.6f} "
            f"(lat {val_latent_loss:.6f} cli {val_clinical_loss:.6f} "
            f"cmp {composite_loss:.6f}) | "
            f"base {val_baseline:.6f} | "
            f"best {best_epoch} ({best_val:.6f}) | "
            f"pat {stale}/{args.patience} | "
            f"{elapsed:.2f}s | train {train_seconds:.2f}s | val {val_seconds:.2f}s | {throughput:.1f} patients/s"
            + (" *" if improved else ""),
            flush=True,
        )
        if stale >= args.patience:

            print(
                f"Early stopping at {epoch}"
            )

            break

    # ==================================================
    # 4. 独立测试集评估
    # ==================================================

    print("[06 最优模型] 恢复验证集最优 checkpoint", flush=True)
    best = torch.load(
        args.out / "best.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        best["model_state"]
    )

    model.to(device)

    print("[07 测试评价] 测试集不参与训练或权重选择；评价多步预测及临床指标", flush=True)
    test = evaluate_dynamics(
        model,
        loaders["test"],
        device,
        normalizer,
        max_horizon=5,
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
        "model": "MWM-D",
        "research_only": True,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "test": test,
        "algorithm": algorithm,
        "time_weight": args.time_weight,
        "clinical_weight": args.clinical_weight,
        "clinical_horizon": args.clinical_horizon,
        "clinical_decay": args.clinical_decay,
        "clinical_loss_type": args.clinical_loss_type,
        "huber_delta": args.huber_delta,
        "selection_metric": args.selection_metric,
        "time_consistency": evaluate_time_consistency(model, loaders["test"], device),
    }

    from packages.world_model.checkpoint_io import mwm_d_dynamics_only_payload

    # dynamics.pt = dynamics-only weights (+ temporal normalizer provenance).
    # Full runnable model for Benchmark / Simulation / importance: best.pt.
    torch.save(
        mwm_d_dynamics_only_payload(
            model,
            config=config,
            normalizer_state=saved,
        ),
        args.out / "dynamics.pt",
    )

    save_json(
        args.out / "evaluation.json",
        report,
    )

    print("=" * 65)
    print("MWM-D FINAL EVALUATION")
    print("=" * 65)

    print("Best Epoch:", best_epoch)

    print(
        f"Best Val Loss: {best_val:.6f}"
    )

    print(
        f"Test Single-step MSE: "
        f"{test['mse']:.6f}"
    )

    print(
        f"Persistence Baseline: "
        f"{test['baseline_mse']:.6f}"
    )

    print("\nMULTI-STEP ROLLOUT")

    for item in test["rollout"]:

        improvement = item["improvement"]

        improvement_text = (
            f"{improvement:.2%}"
            if improvement is not None
            else "N/A"
        )

        print(
            f"Step {item['horizon']} | "
            f"MSE={item['mse']:.6f} | "
            f"Baseline={item['baseline_mse']:.6f} | "
            f"Improvement={improvement_text} | "
            f"Cosine={item['cosine_similarity']:.4f}"
        )

    print("\nCLINICAL SPACE EVALUATION")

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

    print(f"[08 完成] 总耗时 {time.perf_counter()-started:.2f}s | history.json / best.pt / evaluation.json", flush=True)
    print("\nArtifacts:", args.out)


if __name__ == "__main__":
    monitored_main(main, live_monitor)
