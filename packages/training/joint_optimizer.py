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
    """
    获取三个独立的模型模块。

    O = observation（观测编码器）
    D = dynamics（疾病状态动力学）
    P = prediction（临床预测头）
    """

    return {
        "observation": model.observation,
        # dynamics 外层有包装，真正可训练部分在 .dynamics。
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
    按模块分组创建 AdamW 优化器。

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
    # 用参数 id 跟踪是否已被某个组收录，防止重复优化。
    seen = set()

    for name, module in modules.items():

        params = list(module.parameters())

        for param in params:

            # 同一参数不应出现在多个优化组中。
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

    # 校验：优化器覆盖的参数应与 model.parameters() 完全一致。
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

    Stage 1 (epoch ≤ warmup):
        仅训练 P，先让预测头适配表示。

    Stage 2 (warmup < epoch ≤ warmup + dynamics):
        训练 D + P，引入动力学建模。

    Stage 3 (之后):
        训练 O + D + P，全联合微调。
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

    # 先整体切到 train，再按阶段精细控制各模块。
    model.train()

    for name, module in modules.items():

        enabled = name in active

        # 冻结模块：关闭梯度 + 切到 eval，避免 BN/Dropout 更新。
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

    用于训练监控和 Studio 可视化，
    便于观察 O / D / P 各自的更新强度。
    """

    result = {}

    for name, module in get_module_groups(model).items():

        squared_norm = 0.0

        for param in module.parameters():

            # 未参与反传（如冻结）的参数跳过。
            if param.grad is None:
                continue

            grad = param.grad.detach().float()

            # ‖g‖₂ = sqrt(Σ gᵢ²)，先累加平方再开方。
            squared_norm += (
                grad.square().sum().item()
            )

        result[name] = squared_norm ** 0.5

    return result
