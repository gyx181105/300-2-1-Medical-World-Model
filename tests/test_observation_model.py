
"""
MWM-O 观测模型单元测试。
"""

import pytest # 单元测试框架
import torch # 张量计算库     

from packages.world_model.observation import (  # 导入观测模型
    ObservationModel,  # 观测模型类
)


@pytest.fixture # 定义一个测试用例
def batch(): # 定义一个批次数据

    generator = (  # 定义一个随机数生成器
        torch.Generator()  # 定义一个随机数生成器
        .manual_seed(42)  # 设置随机种子
    )

    B, T, F = 4, 6, 10  # 定义一个批次数据

    features = torch.randn(  # 定义一个特征
        B, T, F,
        generator=generator,  # 设置随机数生成器
    )

    missing = torch.zeros(  # 定义一个缺失掩码
        B, T, F,  # 定义一个批次数据
        dtype=torch.bool,  # 定义一个布尔掩码
    )

    # 模拟真实缺失字段。
    missing[:, :, 0] = True  # 设置第一个特征为缺失

    # 模拟变长患者轨迹。
    pad_mask = torch.ones(  # 定义一个填充掩码
        B, T,  # 定义一个批次数据
        dtype=torch.bool,
    )

    pad_mask[0, 4:] = False  # 设置第四个时间步之后的填充掩码为 False

    missing = (  # 定义一个缺失掩码
        missing  # 缺失掩码   
        | (~pad_mask).unsqueeze(-1)  # 填充掩码
    )

    features = features.masked_fill(  # 填充特征
        missing,  # 缺失掩码
        0.0,  # 填充值
    )  # 填充特征

    return {
        "features": features,  # 特征
        "missing": missing,  # 缺失掩码
        "delta_t": torch.full(
            (B, T), 30.0  # 定义一个时间间隔
        ),
        "treatment": torch.zeros(  # 定义一个治疗
            B, T, 10  # 定义一个批次数据
        ),
        "pad_mask": pad_mask,  # 填充掩码
    }  # 返回一个批次数据


def test_model_input_dimension(): # 测试模型输入维度

    model = ObservationModel()  # 定义一个观测模型

    assert model.input_dim == 31  # 输入维度为 31


def test_latent_shape(batch): # 测试隐状态形状

    model = ObservationModel()  # 定义一个观测模型

    z = model.encode(batch)  # 编码批次数据

    assert z.shape == (4, 6, 128)  # 隐状态形状为 (4, 6, 128)


def test_reconstruction_shape(batch): # 测试重建形状

    model = ObservationModel()  # 定义一个观测模型

    output = model(batch)  # 重建批次数据

    assert (
        output["reconstructed"].shape
        == (4, 6, 10)  # 重建形状为 (4, 6, 10)
    )


def test_original_missing_not_masked(batch): # 测试原始缺失未被掩码

    model = ObservationModel()  # 定义一个观测模型

    mask = model.create_mask(batch)  # 创建掩码

    assert not (
        mask & batch["missing"]  # 掩码与缺失掩码           
    ).any()  # 是否存在任何掩码与缺失掩码的交集


def test_padding_not_masked(batch): # 测试填充未被掩码

    model = ObservationModel()  # 定义一个观测模型

    mask = model.create_mask(batch)  # 创建掩码

    padding = (
        ~batch["pad_mask"]  # 填充掩码
    ).unsqueeze(-1)

    assert not (
        mask & padding
    ).any()  # 是否存在任何掩码与填充掩码的交集


def test_artificial_mask_hides_values(batch): # 测试人工掩码隐藏值

    model = ObservationModel()  # 定义一个观测模型

    mask = model.create_mask(batch)  # 创建掩码

    x_in = model.build_input(
        batch,  # 批次数据
        artificial_mask=mask,
    )  # 构建输入

    observed_features = x_in[..., :10]  # 观测特征

    assert torch.all(
        observed_features[mask] == 0  # 观测特征与掩码的交集为 0                          
    )


def test_mask_reproducibility(batch): # 测试掩码可重复性

    model = ObservationModel()  # 定义一个观测模型

    first = model.create_mask(
        batch,  # 批次数据
        generator=(  # 定义一个随机数生成器
            torch.Generator()  # 定义一个随机数生成器
            .manual_seed(42)  # 设置随机种子
        ),
    )  # 创建掩码

    second = model.create_mask(
        batch,  # 批次数据
        generator=(
            torch.Generator()  # 定义一个随机数生成器
            .manual_seed(42)
        ),
    )  # 创建掩码

    assert torch.equal(
        first,  # 第一个掩码
        second,  # 第二个掩码
    )  # 是否相等


def test_loss_is_finite(batch): # 测试损失是否有限          

    model = ObservationModel()  # 定义一个观测模型

    output = model(batch)  # 重建批次数据

    assert torch.isfinite(
        output["loss"]
    )  # 是否有限


def test_backward(batch): # 测试反向传播

    model = ObservationModel()  # 定义一个观测模型

    output = model(batch)  # 重建批次数据

    output["loss"].backward()  # 反向传播

    gradients = [
        p.grad  # 梯度
        for p in model.parameters()
        if p.grad is not None
    ]  # 梯度

    assert gradients  # 是否存在梯度            

    for grad in gradients:  # 遍历梯度

        assert torch.isfinite(
            grad
        ).all()  # 是否有限


def test_optimizer_step(batch): # 测试优化器步长

    model = ObservationModel()  # 定义一个观测模型

    optimizer = torch.optim.AdamW(
        model.parameters(),  # 参数
        lr=1e-3,
    )  # 优化器                     

    before = (
        model.encoder.gru.weight_ih_l0  # 编码器权重
        .detach()  # 分离
        .clone()  # 克隆
    )  # 权重

    optimizer.zero_grad()  # 清零梯度

    output = model(batch)  # 重建批次数据

    output["loss"].backward()  # 反向传播

    optimizer.step()  # 优化器步长

    after = (
        model.encoder.gru.weight_ih_l0  # 编码器权重
        .detach()  # 分离
    )  # 权重

    assert not torch.equal(
        before,  # 第一个权重
        after,  # 第二个权重
    )  # 是否相等


def test_no_hidden_value_leakage(batch): # 测试隐藏值泄漏

    model = ObservationModel()  # 定义一个观测模型
    model.eval()

    mask = model.create_mask(batch)  # 创建掩码

    modified = dict(batch)  # 修改批次数据

    modified["features"] = (
        batch["features"].masked_fill(
            mask | batch["missing"],  # 掩码与缺失掩码
            99999.0,  # 填充值
        )
    )  # 修改特征

    with torch.no_grad():  # 不计算梯度

        first = model(
            batch,  # 批次数据
            artificial_mask=mask,
        )

        second = model(
            modified,
            artificial_mask=mask,  # 掩码 
        )

    # 人工遮蔽值变化只能影响监督目标，
    # 不得影响模型的隐状态或重建输出。
    assert torch.allclose(
        first["z_seq"],  # 隐状态
        second["z_seq"],  # 隐状态
    )  # 是否相等

    assert torch.allclose(
        first["reconstructed"],  # 重建特征
        second["reconstructed"],  # 重建特征
    )  # 是否相等
  


def test_no_future_observation_leakage(batch): # 测试未来观测值泄漏

    model = ObservationModel()  # 定义一个观测模型
    model.eval()

    modified = dict(batch)  # 修改批次数据

    modified["features"] = (
        batch["features"].clone()
    )  # 修改特征

    # 修改未来访视的观测值。
    modified["features"][:, 3:, :] += 100  # 修改未来访视的观测值

    with torch.no_grad():

        first = model.encode(batch)  # 编码批次数据

        second = model.encode(modified)  # 编码修改后的批次数据

    # 未来观测不能改变此前的隐状态。
    assert torch.allclose(
        first[:, :3, :],
        second[:, :3, :],  # 隐状态
        atol=1e-6,
        rtol=1e-5,
    )  # 是否相等


def test_checkpoint_roundtrip( # 测试检查点往返
    batch,
    tmp_path,
):

    model = ObservationModel()  # 定义一个观测模型
    model.eval()

    path = tmp_path / "observation.pt"

    torch.save(
        model.state_dict(),
        path,
    )

    restored = ObservationModel()

    restored.load_state_dict(  # 加载状态字典   
        torch.load(
            path,
            map_location="cpu",  # 映射位置
            weights_only=True,
        )  # 加载状态字典
    )

    restored.eval()  # 评估模式

    with torch.no_grad():  # 不计算梯度

        first = model.encode(batch)  # 编码批次数据

        second = restored.encode(batch)  # 编码修改后的批次数据

    assert torch.allclose(
        first,  # 隐状态
        second,  # 隐状态
    )  # 是否相等
    
