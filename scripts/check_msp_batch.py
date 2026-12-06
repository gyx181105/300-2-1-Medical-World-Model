
"""
MSP 数据 → PyTorch → HCCWorldModel 冒烟测试。

验证完整的训练计算链路，
不保存模型权重，不代表正式模型训练。

这个脚本不进行正式训练，只验证数据能否真正进入世界模型、完成前向传播、反向传播以及一次参数更新。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from packages.data.msp_dataset import (
    create_msp_loaders,
)

from packages.world_model.model import (
    HCCWorldModel,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("artifacts/msp-v01"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    bundle = create_msp_loaders(
        args.data,
        batch_size=args.batch_size,
        seed=42,
    )

    datasets = bundle["datasets"]
    loaders = bundle["loaders"]

    print("\n" + "=" * 55)
    print("MWM MSP TRAINING DATA CHECK")
    print("=" * 55)

    # --------------------------------------------------------
    # 1. 数据集划分
    # --------------------------------------------------------

    for name, dataset in datasets.items():

        print(
            f"{name.upper():6s}: "
            f"patients={len(dataset)}, "
            f"transitions={dataset.transition_count}, "
            f"excluded={len(dataset.excluded_patients)}"
        )

    # 保存患者级划分，便于后续实验复现。
    split_path = args.data / "splits.json"

    split_path.write_text(
        json.dumps(
            bundle["split_ids"],
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 2. 获取一个真实训练批次
    # --------------------------------------------------------

    batch = next(iter(loaders["train"]))

    print("\nBATCH TENSORS")

    for key, value in batch.items():

        if isinstance(value, torch.Tensor):

            print(
                f"{key:16s} "
                f"{str(tuple(value.shape)):20s} "
                f"{value.dtype}"
            )

    # --------------------------------------------------------
    # 3. 验证缺失值处理
    # --------------------------------------------------------

    features = batch["features"]

    missing = batch["missing"]

    assert torch.isfinite(features).all()

    assert torch.all(
        features[missing] == 0
    )

    print("\nMissing Value Check: PASSED")

    # --------------------------------------------------------
    # 4. 创建现有世界模型
    # --------------------------------------------------------

    model = HCCWorldModel(
        hidden_dim=128,
        latent_dim=128,
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"\nTrainable Parameters: {params:,}")

    # --------------------------------------------------------
    # 5. 前向传播
    # --------------------------------------------------------

    optimizer.zero_grad()

    output = model(batch)

    loss = output["loss"]

    assert torch.isfinite(loss)

    print(
        "Latent Shape:",
        tuple(output["z_seq"].shape),
    )

    print(
        "Prediction Shape:",
        tuple(output["pred_features"].shape),
    )

    print(
        f"Forward Loss: {loss.item():.6f}"
    )

    print("Forward Pass: PASSED")

    # --------------------------------------------------------
    # 6. 反向传播
    # --------------------------------------------------------

    loss.backward()

    grad_count = 0

    for name, parameter in model.named_parameters():

        if parameter.grad is not None:

            assert torch.isfinite(
                parameter.grad
            ).all(), f"非法梯度: {name}"

            grad_count += 1

    assert grad_count > 0

    print("Backward Pass: PASSED")

    # --------------------------------------------------------
    # 7. 更新一次模型参数
    # --------------------------------------------------------

    optimizer.step()

    for parameter in model.parameters():

        assert torch.isfinite(
            parameter
        ).all()

    print("Optimizer Step: PASSED")

    print("\nSplit Manifest:", split_path)

    print("\nMSP TRAINING PIPELINE: PASSED")

    print("=" * 55)


if __name__ == "__main__":
    main()
