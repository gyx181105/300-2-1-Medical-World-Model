"""TEST-13: Early-stopping selection strategies."""

from scripts.train_dynamics import selection_score


def test_selection_metric_strategies():
    latent = 0.02
    clinical = 0.10
    weight = 0.3
    assert selection_score(
        selection_metric="latent",
        val_latent_loss=latent,
        val_clinical_loss=clinical,
        clinical_weight=weight,
    ) == latent
    assert selection_score(
        selection_metric="clinical",
        val_latent_loss=latent,
        val_clinical_loss=clinical,
        clinical_weight=weight,
    ) == clinical
    assert selection_score(
        selection_metric="composite",
        val_latent_loss=latent,
        val_clinical_loss=clinical,
        clinical_weight=weight,
    ) == latent + weight * clinical


def test_composite_default_matches_weighted_sum():
    score = selection_score(
        selection_metric="composite",
        val_latent_loss=0.021839,
        val_clinical_loss=0.12695,
        clinical_weight=0.1,
    )
    assert abs(score - (0.021839 + 0.1 * 0.12695)) < 1e-12


def test_clinical_selection_ignores_zero_weight():
    """selection_metric=clinical must use clinical val even if weight=0."""
    score = selection_score(
        selection_metric="clinical",
        val_latent_loss=0.02,
        val_clinical_loss=0.11,
        clinical_weight=0.0,
    )
    assert score == 0.11
    composite = selection_score(
        selection_metric="composite",
        val_latent_loss=0.02,
        val_clinical_loss=0.11,
        clinical_weight=0.0,
    )
    assert composite == 0.02
