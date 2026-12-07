"""
MWM-U V0.1 单元测试。

覆盖：
1. 世界模型冻结 / 方差头可训练。
2. 训练模式下 world_model 保持 eval。
3. 方差为正且有限；反传只更新方差头。
4. 点预测与底层 MWM-J forecast 一致。
5. 高斯 NLL、预测区间、padding / missing 处理。
"""

import pytest
import torch

from packages.data.dataset import (
    FEATURE_DIM,
    TREATMENT_DIM,
)

from packages.world_model.observation import (
    ObservationModel,
)

from packages.world_model.joint_model import (
    JointDynamicsModel,
    JointWorldModel,
)

from packages.world_model.uncertainty_model import (
    UncertaintyModel,
)

from packages.world_model.prediction_interval import (
    gaussian_interval,
)


@pytest.fixture
def batch():
    """
    合成 batch：B=4, T=8，全观测、无 padding。

    字段与 JointWorldModel / UncertaintyModel 输入对齐。
    """

    torch.manual_seed(42)

    return {
        # [B, T, F] 临床特征序列
        "features": torch.randn(
            4, 8, FEATURE_DIM
        ),

        # False = 该位置有观测
        "missing": torch.zeros(
            4, 8, FEATURE_DIM,
            dtype=torch.bool,
        ),

        # True = 有效时间步（非 padding）
        "pad_mask": torch.ones(
            4, 8,
            dtype=torch.bool,
        ),

        "treatment": torch.randn(
            4, 8, TREATMENT_DIM
        ),

        # 相邻时间间隔（天）
        "delta_t": torch.full(
            (4, 8), 30.0
        ),

        "lengths": torch.full(
            (4,), 8,
            dtype=torch.long,
        ),
    }


@pytest.fixture
def model():
    """
    构建 UncertaintyModel：内部包一层已初始化的 JointWorldModel。

    给 predictor 加微小噪声，避免全零权重掩盖形状 / 数值问题。
    """

    torch.manual_seed(42)

    world_model = JointWorldModel(
        dynamics=JointDynamicsModel(
            observation=ObservationModel()
        )
    )

    # 模拟已经训练过的非零预测头。
    with torch.no_grad():

        for p in world_model.predictor.parameters():

            p.add_(
                torch.randn_like(p) * 0.01
            )

    return UncertaintyModel(
        world_model
    )


def test_world_model_frozen(model):
    """MWM-U 要求冻结 O/D/P，不参与不确定性训练。"""

    assert all(
        not p.requires_grad
        for p in model.world_model.parameters()
    )


def test_variance_head_trainable(model):
    """仅 variance_head 应可训练。"""

    assert all(
        p.requires_grad
        for p in model.variance_head.parameters()
    )


def test_parameter_count(model):
    """可训练参数量应与当前 VarianceHead 结构锁定一致。"""

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 26954 


def test_training_mode(model):
    """
    model.train() 时：
    - variance_head 进入 train
    - world_model 及其子模块必须保持 eval（BN/Dropout 等）
    """

    model.train()

    assert model.variance_head.training

    assert not model.world_model.training

    assert all(
        not module.training
        for module in model.world_model.modules()
    )


def test_positive_variance(model, batch):
    """预测方差必须严格为正且有限；形状为 [B, T-h+1?, F]。"""

    states = (
        model.world_model.dynamics
        .encode_states(batch)
    )

    # T=8, horizon=3 → 可滑动窗口数 = 8-3 = 5
    output = model.predict_windows(
        batch,
        states,
        horizon=3,
    )

    assert output["variance"].shape == (
        4, 5, FEATURE_DIM
    )

    assert (
        output["variance"] > 0
    ).all()

    assert torch.isfinite(
        output["variance"]
    ).all()


def test_forward_loss(model, batch):
    """前向应返回有限标量 loss，以及每步 step_losses（默认 horizon 1～5）。"""

    output = model(batch)

    assert torch.isfinite(
        output["loss"]
    )

    # 默认对 horizon=1..5 各算一步损失
    assert len(
        output["step_losses"]
    ) == 5


def test_backward_only_variance_head(
    model,
    batch,
):
    """反传后 world_model 无梯度；variance_head 至少有一个非零梯度。"""

    model.train()

    model.zero_grad(
        set_to_none=True
    )

    model(batch)["loss"].backward()

    assert all(
        p.grad is None
        for p in model.world_model.parameters()
    )

    assert any(
        p.grad is not None
        and p.grad.abs().sum().item() > 0
        for p in model.variance_head.parameters()
    )


def test_optimizer_preserves_world_model(
    model,
    batch,
):
    """只优化 variance_head 时，world_model 权重应完全不变。"""

    before = {
        key: value.detach().clone()
        for key, value
        in model.world_model.state_dict().items()
    }

    optimizer = torch.optim.AdamW(
        model.variance_head.parameters(),
        lr=1e-3,
    )

    model.train()

    optimizer.zero_grad()

    model(batch)["loss"].backward()

    optimizer.step()

    for key, value in (
        model.world_model.state_dict().items()
    ):

        assert torch.equal(
            before[key],
            value,
        )


def test_forecast_shape(model, batch):
    """forecast 输出 mean / variance / latent 形状一致：未来 5 步。"""

    actions = torch.zeros(
        4, 5, TREATMENT_DIM
    )

    delta_t = torch.full(
        (4, 5), 30.0
    )

    output = model.forecast(
        batch,
        actions,
        delta_t,
    )

    assert output["mean"].shape == (
        4, 5, FEATURE_DIM
    )

    assert output["variance"].shape == (
        4, 5, FEATURE_DIM
    )

    # latent_dim 默认 128
    assert output["latent"].shape == (
        4, 5, 128
    )


def test_point_prediction_unchanged(
    model,
    batch,
):
    """
    不确定性层不得改变点预测：
    UncertaintyModel.mean ≡ JointWorldModel.features。
    """

    actions = torch.zeros(
        4, 5, TREATMENT_DIM
    )

    delta_t = torch.full(
        (4, 5), 30.0
    )

    original = model.world_model.forecast(
        batch,
        actions,
        delta_t,
    )

    probabilistic = model.forecast(
        batch,
        actions,
        delta_t,
    )

    assert torch.equal(
        original["features"],
        probabilistic["mean"],
    )


def test_elapsed_days():
    """
    window_elapsed_days：从当前窗起点累计到未来各步的天数。

    delta_t = [0, 30, 60, 90]，horizon=2：
    末两步累计应为 90、150。
    """

    batch = {
        "delta_t": torch.tensor(
            [[0.0, 30.0, 60.0, 90.0]]
        )
    }

    elapsed = (
        UncertaintyModel.window_elapsed_days(
            batch,
            horizon=2,
        )
    )

    expected = torch.tensor(
        [[90.0, 150.0]]
    )

    assert torch.equal(
        elapsed,
        expected,
    )


def test_missing_targets_excluded():
    """缺失目标（observed=False / nan）不应破坏 NLL 有限性。"""

    mean = torch.tensor(
        [0.0, 0.0]
    )

    variance = torch.tensor(
        [1.0, 1.0]
    )

    target = torch.tensor(
        [1.0, float("nan")]
    )

    observed = torch.tensor(
        [True, False]
    )

    loss = UncertaintyModel.gaussian_nll(
        mean,
        variance,
        target,
        observed,
    )

    assert torch.isfinite(loss)


def test_interval_order():
    """高斯区间：lower < mean < upper。"""

    mean = torch.zeros(10)

    variance = torch.ones(10)

    interval = gaussian_interval(
        mean,
        variance,
        level=0.90,
    )

    assert (
        interval["lower"] < mean
    ).all()

    assert (
        interval["upper"] > mean
    ).all()


def test_interval_width():
    """置信水平越高，区间越宽（95% 包住 80%）。"""

    mean = torch.zeros(10)

    variance = torch.ones(10)

    i80 = gaussian_interval(
        mean,
        variance,
        level=0.80,
    )

    i95 = gaussian_interval(
        mean,
        variance,
        level=0.95,
    )

    assert (
        i95["upper"] > i80["upper"]
    ).all()

    assert (
        i95["lower"] < i80["lower"]
    ).all()


def test_invalid_variance():
    """方差为 0（非正）应拒绝构造区间。"""

    with pytest.raises(ValueError):

        gaussian_interval(
            torch.zeros(10),
            torch.zeros(10),
        )


def test_padding_excluded(model, batch):
    """
    padding 时间步不得计入观测掩码。

    将样本 0 的 t≥4 标为 padding，horizon=2 时
    对应窗口后半段 observed 应为全 False。
    """

    batch["pad_mask"][0, 4:] = False

    states = (
        model.world_model.dynamics
        .encode_states(batch)
    )

    output = model.predict_windows(
        batch,
        states,
        horizon=2,
    )

    assert not (
        output["observed"][0, 2:].any()
    )
