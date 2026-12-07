"""
MWM-J 联合训练执行引擎。

负责：
- 前向传播
- 联合损失计算
- 梯度反向传播
- 梯度裁剪
- 模块梯度监控
- Epoch 训练统计
"""

import torch

from packages.training.joint_optimizer import (
    configure_training_stage,
    collect_gradient_norms,
)


def train_joint_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch,
    warmup_epochs=5,
    dynamics_epochs=10,
):

    # 每轮训练开始时重新设置解冻状态。
    stage = configure_training_stage(
        model,
        epoch,
        warmup_epochs=warmup_epochs,
        dynamics_epochs=dynamics_epochs,
    )

    totals = {
        "loss": 0.0,
        "loss_obs": 0.0,
        "loss_dyn": 0.0,
        "loss_pred": 0.0,
    }

    gradient_totals = {
        "observation": 0.0,
        "dynamics": 0.0,
        "prediction": 0.0,
    }

    batches = 0

    for batch in loader:

        batch = {
            key: (
                value.to(device)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        # 计算 O、D、P 三种损失。
        output = model(batch)

        # 不同阶段使用不同训练目标。
        if stage == "prediction_only":

            loss = (
                model.lambda_pred
                * output["loss_pred"]
            )

        elif stage == "dynamics_prediction":

            loss = (
                model.lambda_dyn
                * output["loss_dyn"]
                + model.lambda_pred
                * output["loss_pred"]
            )

        else:

            loss = output["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("联合训练损失异常")

        loss.backward()

        # 裁剪前记录真实梯度大小。
        gradient_norms = collect_gradient_norms(
            model
        )

        # 防止梯度爆炸。
        torch.nn.utils.clip_grad_norm_(
            [
                p for p in model.parameters()
                if p.requires_grad
            ],
            max_norm=1.0,
            error_if_nonfinite=True,
        )

        optimizer.step()

        totals["loss"] += loss.item()

        for key in (
            "loss_obs",
            "loss_dyn",
            "loss_pred",
        ):

            totals[key] += (
                output[key].detach().item()
            )

        for name, value in gradient_norms.items():

            gradient_totals[name] += value

        batches += 1

    if batches == 0:
        raise RuntimeError("训练集为空")

    return {
        "stage": stage,

        **{
            key: value / batches
            for key, value in totals.items()
        },

        "gradient_norms": {
            key: value / batches
            for key, value in gradient_totals.items()
        },

        "learning_rates": {
            group["name"]: group["lr"]
            for group in optimizer.param_groups
        },
    }