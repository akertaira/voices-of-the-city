import numpy as np
import pytest

torch = pytest.importorskip("torch")

from voices.gen_metrics import frechet_distance, prdc, privacy_report  # noqa: E402
from voices.generative import (  # noqa: E402
    CVAE,
    Critic,
    gan_sample,
    gradient_penalty,
    one_hot,
    train_cvae,
    train_wgan_gp,
    vae_terms,
)
from voices.utils import l2_normalize  # noqa: E402


def _toy(n=256, d=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    x = (rng.normal(size=(n, d)) + 2.0 * np.eye(3, d)[y]).astype(np.float32)
    return x, one_hot(y, 3)


def test_cvae_shapes_and_finite_loss():
    x, c = _toy()
    model = CVAE(x.shape[1], c.shape[1], z_dim=4, hidden=(32, 16))
    x_hat, mu, logvar = model(torch.from_numpy(x), torch.from_numpy(c))
    assert x_hat.shape == x.shape and mu.shape == (len(x), 4)
    recon, kl = vae_terms(torch.from_numpy(x), x_hat, mu, logvar)
    assert torch.isfinite(recon) and torch.isfinite(kl) and kl >= 0


def test_cvae_training_improves_validation_loss():
    x, c = _toy()
    res = train_cvae(x[:200], c[:200], x[200:], c[200:], beta=1.0, z_dim=4, epochs=40, warmup=5, seed=0)
    losses = [h["val_loss"] for h in res.history]
    assert min(losses[5:]) < losses[5]


def test_gradient_penalty_is_finite_and_non_negative():
    x, c = _toy(64)
    critic = Critic(x.shape[1], c.shape[1])
    gp = gradient_penalty(critic, torch.from_numpy(x), torch.from_numpy(x[::-1].copy()), torch.from_numpy(c))
    assert torch.isfinite(gp) and gp >= 0


def test_wgan_runs_and_samples_have_right_shape():
    x, c = _toy()
    res = train_wgan_gp(x, c, iters=20, batch=32, seed=0)
    out = gan_sample(res.generator, c[:10], seed=0)
    assert out.shape == (10, x.shape[1])
    assert np.isfinite(out).all()


def test_quality_metrics_on_identical_sets():
    rng = np.random.default_rng(0)
    a = l2_normalize(rng.normal(size=(300, 8)))
    assert abs(frechet_distance(a, a)) < 1e-6
    m = prdc(a, a.copy(), k=5)
    assert m["precision"] == 1.0 and m["coverage"] == 1.0


def test_privacy_check_flags_copied_records():
    rng = np.random.default_rng(1)
    train = l2_normalize(rng.normal(size=(200, 16)))
    holdout = l2_normalize(rng.normal(size=(200, 16)))
    copies = l2_normalize(train + 1e-4 * rng.normal(size=train.shape))
    fresh = l2_normalize(rng.normal(size=(200, 16)))
    leak, safe = privacy_report(copies, train, holdout), privacy_report(fresh, train, holdout)
    assert leak["mia_auc"] > 0.95 and leak["share_near_copies_cos_gt_0.95"] == 1.0
    assert 0.35 < safe["mia_auc"] < 0.65
