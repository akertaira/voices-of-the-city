"""Stage 2 evaluation: sample quality, mode collapse, utility (TSTR) and privacy of synthetic embeddings."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Frechet distance between Gaussian fits of two sets of embeddings (the FID formula)."""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):  # older SciPy returned (sqrtm, error estimate)
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict[str, float]:
    """Precision, recall, density and coverage with k-NN balls (Naeem et al., 2020).

    Coverage is the share of real points whose k-NN ball contains at least one fake
    point: a generator that drops modes leaves real regions uncovered.
    """
    nn_real = NearestNeighbors(n_neighbors=k + 1).fit(real)
    r_real = nn_real.kneighbors(real)[0][:, -1]  # distance to k-th neighbour (self excluded)
    nn_fake = NearestNeighbors(n_neighbors=k + 1).fit(fake)
    r_fake = nn_fake.kneighbors(fake)[0][:, -1]
    d_fr = euclidean_distances(fake, real)  # fake x real, computed via dot products
    precision = float((d_fr < r_real[None, :]).any(axis=1).mean())
    recall = float((d_fr.T < r_fake[None, :]).any(axis=1).mean())
    density = float((d_fr < r_real[None, :]).sum(axis=1).mean() / k)
    coverage = float((d_fr.min(axis=0) < r_real).mean())
    return {"precision": precision, "recall": recall, "density": density, "coverage": coverage}


def c2st_auc(real: np.ndarray, fake: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test: cross-validated AUC of real-vs-synthetic (0.5 = indistinguishable)."""
    n = min(len(real), len(fake))
    rng = np.random.default_rng(seed)
    a = real[rng.choice(len(real), n, replace=False)]
    b = fake[rng.choice(len(fake), n, replace=False)]
    x = np.vstack([a, b])
    y = np.r_[np.zeros(n), np.ones(n)]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def nearest(query: np.ndarray, base: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Cosine distance and index of the k nearest base rows (inputs are unit-norm)."""
    sims = query @ base.T
    idx = np.argsort(-sims, axis=1)[:, :k]
    return 1 - np.take_along_axis(sims, idx, axis=1), idx


def nn_diversity(fake: np.ndarray, base: np.ndarray) -> float:
    """Distinct nearest real neighbours per generated sample (1.0 = every sample maps to a new sentence)."""
    _, idx = nearest(fake, base)
    return float(len(np.unique(idx[:, 0])) / len(fake))


def language_mix(pred_lang: np.ndarray, langs: list[str]) -> dict[str, float]:
    vals, counts = np.unique(pred_lang, return_counts=True)
    share = dict(zip(vals, counts / counts.sum(), strict=True))
    return {lang: float(share.get(lang, 0.0)) for lang in langs}


def tvd_from_uniform(shares: dict[str, float]) -> float:
    v = np.array(list(shares.values()))
    return float(0.5 * np.abs(v - 1 / len(v)).sum())


def privacy_report(fake: np.ndarray, train: np.ndarray, holdout: np.ndarray) -> dict[str, float]:
    """Distance-to-closest-record (DCR) and a distance-based membership-inference attack.

    * DCR: cosine distance from each synthetic vector to its nearest training vector,
      compared with the same distance for real *held-out* vectors. Synthetic data that sits
      much closer to training records than fresh real data does is copying them.
    * MIA: score each real record by its distance to the nearest synthetic vector; AUC of
      separating training members from held-out non-members (0.5 = no leakage).
    """
    dcr_fake = nearest(fake, train)[0][:, 0]
    dcr_hold = nearest(holdout, train)[0][:, 0]
    p5 = np.percentile(dcr_hold, 5)
    d_train = nearest(train, fake)[0][:, 0]
    d_hold = nearest(holdout, fake)[0][:, 0]
    y = np.r_[np.ones(len(d_train)), np.zeros(len(d_hold))]
    mia = roc_auc_score(y, -np.r_[d_train, d_hold])
    return {
        "dcr_median_synthetic": float(np.median(dcr_fake)),
        "dcr_median_holdout": float(np.median(dcr_hold)),
        "share_closer_than_holdout_p5": float((dcr_fake < p5).mean()),
        "share_near_copies_cos_gt_0.95": float((dcr_fake < 0.05).mean()),
        "mia_auc": float(mia),
    }


def tstr_accuracy(x_syn, y_syn, x_test, y_test, c: float = 10.0) -> tuple[float, np.ndarray]:
    clf = LogisticRegression(C=c, max_iter=3000).fit(x_syn, y_syn)
    pred = clf.predict(x_test)
    return float((pred == y_test).mean()), pred
