"""Stage 2: a conditional beta-VAE and a conditional WGAN-GP on sentence embeddings.

Both models are conditioned on the topic (one-hot) only, never on the language:
the language of a generated vector is left to the model. That makes "does the
generator keep all six languages?" a direct, concrete test for mode collapse.

Models work in a standardised space (z-scores fitted on the training split);
`to_embedding` maps generated vectors back to unit-norm sentence embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .utils import l2_normalize, set_seed


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        return cls(x.mean(axis=0), x.std(axis=0) + 1e-6)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean

    def to_embedding(self, z: np.ndarray) -> np.ndarray:
        return l2_normalize(self.inverse(z)).astype(np.float32)


def one_hot(idx: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(idx), n), dtype=np.float32)
    out[np.arange(len(idx)), idx] = 1.0
    return out


# --------------------------------------------------------------------------- VAE


class CVAE(nn.Module):
    def __init__(self, x_dim: int, c_dim: int, z_dim: int = 32, hidden: tuple[int, int] = (512, 256)):
        super().__init__()
        h1, h2 = hidden
        self.z_dim, self.c_dim = z_dim, c_dim
        self.enc = nn.Sequential(nn.Linear(x_dim + c_dim, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.mu = nn.Linear(h2, z_dim)
        self.logvar = nn.Linear(h2, z_dim)
        self.dec = nn.Sequential(
            nn.Linear(z_dim + c_dim, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, x_dim)
        )

    def encode(self, x, c):
        h = self.enc(torch.cat([x, c], dim=1))
        return self.mu(h), self.logvar(h).clamp(-12, 8)

    def decode(self, z, c):
        return self.dec(torch.cat([z, c], dim=1))

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, c), mu, logvar


def vae_terms(x, x_hat, mu, logvar):
    """Per-batch mean of the Gaussian reconstruction term (sigma=1) and the KL term, in nats."""
    recon = 0.5 * ((x - x_hat) ** 2).sum(dim=1).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=1).mean()
    return recon, kl


@dataclass
class VAEResult:
    model: CVAE
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0


def train_cvae(
    x_tr,
    c_tr,
    x_val,
    c_val,
    beta: float = 1.0,
    z_dim: int = 32,
    epochs: int = 200,
    batch: int = 128,
    lr: float = 1e-3,
    warmup: int = 20,
    patience: int = 25,
    seed: int = 0,
) -> VAEResult:
    """Train with KL warm-up and early stopping on the validation ELBO (at the target beta)."""
    set_seed(seed)
    model = CVAE(x_tr.shape[1], c_tr.shape[1], z_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    xt, ct = torch.from_numpy(x_tr), torch.from_numpy(c_tr)
    xv, cv = torch.from_numpy(x_val), torch.from_numpy(c_val)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, wait, history = np.inf, None, 0, 0, []
    for epoch in range(epochs):
        model.train()
        b_eff = beta * min(1.0, (epoch + 1) / warmup)
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch):
            idx = perm[i : i + batch]
            x_hat, mu, logvar = model(xt[idx], ct[idx])
            recon, kl = vae_terms(xt[idx], x_hat, mu, logvar)
            loss = recon + b_eff * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            x_hat, mu, logvar = model(xv, cv)
            recon_v, kl_v = vae_terms(xv, x_hat, mu, logvar)
            val = float(recon_v + beta * kl_v)
        history.append({"epoch": epoch, "val_recon": float(recon_v), "val_kl": float(kl_v), "val_loss": val})
        if epoch >= warmup and val < best - 1e-3:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch >= warmup:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return VAEResult(model, history, best_epoch)


@torch.no_grad()
def vae_encode(model: CVAE, x: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, logvar = model.encode(torch.from_numpy(x), torch.from_numpy(c))
    return mu.numpy(), logvar.numpy()


@torch.no_grad()
def vae_decode(model: CVAE, z: np.ndarray, c: np.ndarray) -> np.ndarray:
    return model.decode(torch.from_numpy(z.astype(np.float32)), torch.from_numpy(c)).numpy()


@torch.no_grad()
def vae_sample(model: CVAE, c: np.ndarray, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(len(c), model.z_dim, generator=g)
    return model.decode(z, torch.from_numpy(c)).numpy()


def active_units(mu: np.ndarray, threshold: float = 0.01) -> int:
    """Latent dimensions whose posterior mean varies across data (Burda et al., 2016)."""
    return int((mu.var(axis=0) > threshold).sum())


# --------------------------------------------------------------------------- WGAN-GP


class Generator(nn.Module):
    def __init__(self, noise_dim: int, c_dim: int, x_dim: int):
        super().__init__()
        self.noise_dim = noise_dim
        self.net = nn.Sequential(
            nn.Linear(noise_dim + c_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, x_dim),
        )

    def forward(self, z, c):
        return self.net(torch.cat([z, c], dim=1))


class Critic(nn.Module):
    def __init__(self, x_dim: int, c_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + c_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x, c):
        return self.net(torch.cat([x, c], dim=1))


def gradient_penalty(critic: Critic, real, fake, c, gen: torch.Generator | None = None):
    eps = torch.rand(len(real), 1, generator=gen)
    mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = critic(mix, c)
    grad = torch.autograd.grad(out.sum(), mix, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


@dataclass
class GANResult:
    generator: Generator
    critic: Critic
    history: list[dict] = field(default_factory=list)


def train_wgan_gp(
    x_tr,
    c_tr,
    iters: int = 3000,
    noise_dim: int = 64,
    batch: int = 128,
    n_critic: int = 5,
    gp_weight: float = 10.0,
    lr: float = 1e-4,
    seed: int = 0,
    log_every: int = 100,
) -> GANResult:
    """Conditional WGAN-GP (Gulrajani et al., 2017) with the usual Adam(0.5, 0.9) settings."""
    set_seed(seed)
    g, d = Generator(noise_dim, c_tr.shape[1], x_tr.shape[1]), Critic(x_tr.shape[1], c_tr.shape[1])
    opt_g = torch.optim.Adam(g.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(d.parameters(), lr=lr, betas=(0.5, 0.9))
    xt, ct = torch.from_numpy(x_tr), torch.from_numpy(c_tr)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for it in range(iters):
        for _ in range(n_critic):
            idx = torch.randint(0, len(xt), (batch,), generator=gen)
            real, c = xt[idx], ct[idx]
            fake = g(torch.randn(batch, noise_dim, generator=gen), c).detach()
            w_dist = d(real, c).mean() - d(fake, c).mean()
            loss_d = -w_dist + gp_weight * gradient_penalty(d, real, fake, c, gen)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()
        idx = torch.randint(0, len(xt), (batch,), generator=gen)
        c = ct[idx]
        loss_g = -d(g(torch.randn(batch, noise_dim, generator=gen), c), c).mean()
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if it % log_every == 0 or it == iters - 1:
            history.append(
                {"iter": it, "wasserstein_estimate": float(w_dist.detach()), "loss_g": float(loss_g.detach())}
            )
    g.eval()
    return GANResult(g, d, history)


@torch.no_grad()
def gan_sample(g: Generator, c: np.ndarray, seed: int = 0) -> np.ndarray:
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(len(c), g.noise_dim, generator=gen)
    return g(z, torch.from_numpy(c)).numpy()
