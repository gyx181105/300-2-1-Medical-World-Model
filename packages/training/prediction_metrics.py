
"""
MWM-P 临床预测评估模块。

评估内容：
1. 单步临床预测误差。
2. 多步临床预测误差。
3. 每项临床指标的 MAE / RMSE。
4. 与临床持续性基线比较。
5. 原始单位与标准化空间误差。

持续性基线只使用预测起点之前
最后一次有效观测。
"""

import math

import torch

from packages.data.schemas import (
    CLINICAL_FEATURE_KEYS, # 临床指标关键字
)


def last_observed_values(batch): # 最近一次有效观测
    """
    计算每个时间点最近一次有效观测。

    不允许使用未来观测填补历史缺失值。
    尚未出现有效观测时使用训练集标准化均值0。
    """

    features = batch["features"] # 临床指标     

    missing = batch["missing"].bool() # 缺失

    valid = batch["pad_mask"].bool() # 有效

    current = torch.zeros_like(
        features[:, 0] # 初始值
    )

    result = [] # 结果

    for step in range(features.shape[1]): # 遍历步数  

        observed = (
            ~missing[:, step] # 观测
            & valid[:, step].unsqueeze(-1) # 有效
        )

        current = torch.where(
            observed, # 观测
            features[:, step], # 临床指标
            current, # 当前值
        ) # 当前值

        result.append(current) # 结果

    return torch.stack(
        result, # 结果
        dim=1,
    ) # 堆叠


@torch.no_grad()
def evaluate_prediction(
    model, # 模型
    loader, # 加载器
    device, # 设备
    normalizer, # 归一化器    
    max_horizon=5, # 最大步数
): # 评估预测

    model.eval() # 评估模式

    feature_dim = len(
        CLINICAL_FEATURE_KEYS # 临床指标关键字
    )

    def zeros(): # 零初始化

        return torch.zeros(
            feature_dim, # 特征维度
            dtype=torch.float64, # 浮点类型
        ) # 零初始化

    stats = { # 统计
        horizon: {
            "squared": zeros(), # 平方
            "baseline": zeros(), # 基线
            "absolute_raw": zeros(), # 原始绝对误差
            "squared_raw": zeros(), # 原始平方误差
            "count": zeros(), # 计数
        }
        for horizon in range( # 遍历步数
            1,
            max_horizon + 1,
        ) # 遍历步数
    } # 统计

    for batch in loader:

        batch = { # 批量数据
            key: (
                value.to(device) # 设备
                if isinstance(value, torch.Tensor) # 是否为张量
                else value # 值
            )
            for key, value in batch.items()
        } # 批量数据

        states = (
            model.dynamics.encode_states(
                batch # 批量数据
            )
        ) # 状态

        persistence = last_observed_values(
            batch # 批量数据
        )

        available_steps = min(
            max_horizon, # 最大步数
            states.shape[1] - 1, # 状态维度
        ) # 可用步数

        for horizon in range( # 遍历步数
            1, # 起始步数
            available_steps + 1, # 最大步数     
        ):

            output = model.predict_windows(
                batch, # 批量数据
                states, # 状态
                horizon, # 步数
            ) # 输出

            pred = output[
                "prediction"
            ].cpu() # 预测

            target = output[
                "target"
            ].cpu() # 目标

            observed = output[
                "observed"
            ].cpu() # 观测

            baseline = persistence[
                :, :-horizon
            ].cpu() # 基线

            error = (
                (pred - target)
            ).masked_fill(
                ~observed,
                0.0,
            ).double()

            baseline_error = (
                (baseline - target)
            ).masked_fill(
                ~observed,
                0.0,
            ).double()

            raw_pred = (
                normalizer.inverse_transform(pred)
            )

            raw_target = (
                normalizer.inverse_transform(target)
            )

            raw_error = (
                (raw_pred - raw_target)
            ).masked_fill(
                ~observed,
                0.0,
            ).double()

            stat = stats[horizon]

            stat["squared"] += (
                error.square() # 平方
                .sum(dim=(0, 1))
            ) # 平方

            stat["baseline"] += (
                baseline_error.square()
                .sum(dim=(0, 1))
            ) # 平方    

            stat["absolute_raw"] += (
                raw_error.abs() # 绝对误差
                .sum(dim=(0, 1)) # 求和
            ) # 绝对误差

            stat["squared_raw"] += (
                raw_error.square()
                .sum(dim=(0, 1))
            )

            stat["count"] += (
                observed.sum(dim=(0, 1))
                .double()
            )

    rollout = [] # 滚动

    for horizon, stat in stats.items(): # 遍历步数

        count = int(
            stat["count"].sum().item()
        ) # 计数  

        if count == 0:
            continue

        mse = ( # 均方误差
            stat["squared"].sum().item()
            / count
        ) # 均方误差

        baseline_mse = ( # 基线均方误差
            stat["baseline"].sum().item()
            / count
        ) # 基线均方误差

        rollout.append({
            "horizon": horizon, # 步数
            "count": count, # 计数
            "mse": mse,
            "rmse": math.sqrt(mse), # 均方根误差
            "baseline_mse": baseline_mse, # 基线均方误差
            "baseline_rmse": math.sqrt(
                baseline_mse
            ),
            "improvement": (
                1 - mse / baseline_mse
                if baseline_mse > 0
                else None
            ),
        })

    if not rollout:
        raise RuntimeError(
            "没有有效临床评估样本"
        )

    # ==========================================
    # 多步预测 × 临床指标评估矩阵
    # ==========================================
    # 保留所有预测步长的逐指标统计结果，
    # 用于 Benchmark Center 临床预测热力图。
    #
    # 数据结构：
    # per_horizon_feature
    #   ├── "1"
    #   │    ├── afp
    #   │    ├── alt
    #   │    └── ...
    #   ├── "2"
    #   └── "5"

    per_horizon_feature = {}

    for horizon, stat in stats.items():

        feature_metrics = {}

        for index, key in enumerate(
            CLINICAL_FEATURE_KEYS
        ):

            count = int(
                stat["count"][index].item()
            )

            # 无有效观测时返回 None，
            # 避免将缺失数据错误显示为零误差。
            mse = (
                stat["squared"][index].item()
                / count
                if count else None
            )

            baseline_mse = (
                stat["baseline"][index].item()
                / count
                if count else None
            )

            normalized_rmse = (
                math.sqrt(mse)
                if mse is not None
                else None
            )

            baseline_rmse = (
                math.sqrt(baseline_mse)
                if baseline_mse is not None
                else None
            )

            # 相对于持久性基线的 MSE 改善率。
            # 正值表示模型优于基线，
            # 负值表示模型弱于基线。
            improvement = (
                1.0 - mse / baseline_mse
                if (
                    mse is not None
                    and baseline_mse is not None
                    and baseline_mse > 0
                )
                else None
            )

            feature_metrics[key] = {

                # 有效预测目标数量
                "count": count,

                # 标准化空间误差
                "normalized_mse": mse,

                "normalized_rmse": normalized_rmse,

                # 持久性基线误差
                "baseline_mse": baseline_mse,

                "baseline_rmse": baseline_rmse,

                # 相对基线改善率
                "improvement": improvement,

                # 原始临床单位 MAE
                "mae": (
                    stat["absolute_raw"][index].item()
                    / count
                    if count else None
                ),

                # 原始临床单位 RMSE
                "rmse": (
                    math.sqrt(
                        stat["squared_raw"][index].item()
                        / count
                    )
                    if count else None
                ),
            }

        per_horizon_feature[str(horizon)] = (
            feature_metrics
        )

    # 保留原有 T+1 接口，
    # 确保 Evaluation Center 等旧页面兼容。
    per_feature = per_horizon_feature["1"]

    return {
        **rollout[0],

        "metric_space": "clinical_normalized",

        "baseline_type": "last_observed",

        "rollout": rollout,

        "per_feature": per_feature,

        # 新增完整的多步临床指标矩阵。
        "per_horizon_feature": per_horizon_feature,
    }
