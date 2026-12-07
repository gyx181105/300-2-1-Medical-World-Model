"""
MWM-J 联合训练优化器。

功能：
1. 为 O、D、P 设置不同学习率。
2. 支持渐进式解冻。
3. 检查参数是否重复或遗漏。
4. 监控各模块梯度大小。
"""

import torch


def get_module_groups(model):
    """获取三个独立的模型模块。"""

    return {
        "observation": model.observation,
        "dynamics": model.dynamics.dynamics,
        "prediction": model.predictor,
    }


def create_joint_optimizer(
    model,
    lr_obs=1e-5,
    lr_dyn=3e-5,
    lr_pred=1e-4,
    weight_decay=1e-4,
):
    """
    O 使用较小学习率，保护预训练特征。

    D 使用中等学习率，优化疾病状态转移。

    P 使用较大学习率，重点改善临床预测。
    """

    modules = get_module_groups(model)

    learning_rates = {
        "observation": lr_obs,
        "dynamics": lr_dyn,
        "prediction": lr_pred,
    }

    groups = []
    seen = set()

    for name, module in modules.items():

        params = list(module.parameters())

        for param in params:

            if id(param) in seen:
                raise RuntimeError(
                    f"重复优化参数: {name}"
                )

            seen.add(id(param))

        groups.append({
            "name": name,
            "params": params,
            "lr": learning_rates[name],
        })

    expected = {
        id(p) for p in model.parameters()
    }

    if seen != expected:
        raise RuntimeError("优化器参数覆盖不完整")

    return torch.optim.AdamW(
        groups,
        weight_decay=weight_decay,
    )


def configure_training_stage(
    model,
    epoch,
    warmup_epochs=5,
    dynamics_epochs=10,
):
    """
    渐进解冻策略：

    Stage 1: 仅训练 P
    Stage 2: 训练 D + P
    Stage 3: 训练 O + D + P
    """

    modules = get_module_groups(model)

    if epoch <= warmup_epochs:

        stage = "prediction_only"

        active = {"prediction"}

    elif epoch <= warmup_epochs + dynamics_epochs:

        stage = "dynamics_prediction"

        active = {
            "dynamics",
            "prediction",
        }

    else:

        stage = "joint"

        active = {
            "observation",
            "dynamics",
            "prediction",
        }

    model.train()

    for name, module in modules.items():

        enabled = name in active

        module.requires_grad_(enabled)
        module.train(enabled)

        # 清除冻结模块可能残留的梯度。
        if not enabled:

            for param in module.parameters():
                param.grad = None

    return stage


def collect_gradient_norms(model):
    """
    统计每个模块的 L2 梯度范数。

    用于训练监控和 Studio 可视化。
    """

    result = {}

    for name, module in get_module_groups(model).items():

        squared_norm = 0.0

        for param in module.parameters():

            if param.grad is None:
                continue

            grad = param.grad.detach().float()

            squared_norm += (
                grad.square().sum().item()
            )

        result[name] = squared_norm ** 0.5

    return result