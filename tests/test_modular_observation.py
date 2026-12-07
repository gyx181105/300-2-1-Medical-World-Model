import pytest
import torch

from packages.world_model.encoder import build_encoder
from packages.world_model.decoder import build_decoder
from packages.world_model.observation import ObservationModel


@pytest.mark.parametrize("kind", ["gru", "mlp", "lstm"])
def test_encoder_prefix(kind):
    model = build_encoder(input_dim=31, hidden_dim=16, latent_dim=8,
                          config={"type": kind}).eval()
    x = torch.randn(2, 5, 31)
    h, z = model(x)
    assert h.shape == (2, 5, 16)
    assert z.shape == (2, 5, 8)
    torch.testing.assert_close(z[:, :3], model(x[:, :3])[1])


@pytest.mark.parametrize("kind", ["mlp", "linear"])
def test_decoder_zero_init(kind):
    model = build_decoder(latent_dim=8, feature_dim=10, config={"type": kind})
    torch.testing.assert_close(model(torch.randn(2, 5, 8)), torch.zeros(2, 5, 10))


def test_legacy_defaults():
    a = ObservationModel()
    b = ObservationModel(encoder_config={"type": "gru"}, decoder_config={"type": "mlp"})
    b.load_state_dict(a.state_dict(), strict=True)


@pytest.mark.parametrize("encoder", ["gru", "mlp", "lstm"])
@pytest.mark.parametrize("decoder", ["mlp", "linear"])
def test_observation_backward(encoder, decoder):
    model = ObservationModel(encoder_config={"type": encoder},
                             decoder_config={"type": decoder})
    batch = {"features": torch.randn(2, 4, 10),
             "missing": torch.zeros(2, 4, 10, dtype=torch.bool),
             "pad_mask": torch.ones(2, 4, dtype=torch.bool),
             "delta_t": torch.ones(2, 4),
             "treatment": torch.zeros(2, 4, 10)}
    result = model(batch)
    assert result["reconstructed"].shape == (2, 4, 10)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert all(p.grad is not None for p in model.parameters())
