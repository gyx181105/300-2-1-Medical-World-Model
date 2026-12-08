
import torch

from packages.world_model.encoder import build_encoder


def create_model():

    torch.manual_seed(42)

    return build_encoder(
        input_dim=31,
        hidden_dim=128,
        latent_dim=128,
        dropout=0.0,
        config={
            "type": "transformer",
            "num_heads": 4,
            "num_layers": 2,
            "ffn_dim": 256,
        },
    )


def create_inputs():

    x = torch.randn(2, 6, 31)

    delta_t = torch.tensor([
        [0., 30., 60., 90., 180., 30.],
        [0., 15., 45., 90., 0., 0.],
    ])

    pad_mask = torch.tensor([
        [True, True, True, True, True, True],
        [True, True, True, True, False, False],
    ])

    return x, delta_t, pad_mask


# ============================================================
# 测试1：输出维度
# ============================================================

def test_transformer_output_shape():

    model = create_model()

    x, dt, mask = create_inputs()

    h, z = model(
        x,
        delta_t=dt,
        pad_mask=mask,
    )

    assert h.shape == (2, 6, 128)
    assert z.shape == (2, 6, 128)

    assert torch.isfinite(h).all()
    assert torch.isfinite(z).all()


# ============================================================
# 测试2：Padding 位置必须为零
# ============================================================

def test_transformer_padding():

    model = create_model()

    x, dt, mask = create_inputs()

    h, z = model(
        x,
        delta_t=dt,
        pad_mask=mask,
    )

    assert torch.all(h[~mask] == 0)
    assert torch.all(z[~mask] == 0)


# ============================================================
# 测试3：禁止未来信息泄漏
# ============================================================

def test_transformer_causality():

    model = create_model().eval()

    x, dt, mask = create_inputs()

    with torch.no_grad():

        _, z_original = model(
            x,
            delta_t=dt,
            pad_mask=mask,
        )

        changed_x = x.clone()
        changed_dt = dt.clone()

        # 修改未来访视的临床数据和时间。
        changed_x[:, 3:] += 100.0
        changed_dt[:, 3:] += 365.0

        _, z_changed = model(
            changed_x,
            delta_t=changed_dt,
            pad_mask=mask,
        )

    # 未来数据变化不应影响过去的状态。
    torch.testing.assert_close(
        z_original[:, :3],
        z_changed[:, :3],
        atol=1e-5,
        rtol=1e-5,
    )


# ============================================================
# 测试4：反向传播及梯度
# ============================================================

def test_transformer_gradient():

    model = create_model()

    x, dt, mask = create_inputs()

    _, z = model(
        x,
        delta_t=dt,
        pad_mask=mask,
    )

    loss = z[mask].square().mean()

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.requires_grad
    ]

    assert gradients

    assert all(
        g is not None
        and torch.isfinite(g).all()
        for g in gradients
    )

    assert any(
        g.abs().sum() > 0
        for g in gradients
    )


# ============================================================
# 测试5：时间变化应影响状态表达
# ============================================================

def test_transformer_time_awareness():

    model = create_model().eval()

    x, dt, mask = create_inputs()

    with torch.no_grad():

        _, z1 = model(
            x,
            delta_t=dt,
            pad_mask=mask,
        )

        _, z2 = model(
            x,
            delta_t=dt * 3,
            pad_mask=mask,
        )

    assert not torch.allclose(
        z1[mask],
        z2[mask],
    )
