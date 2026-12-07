"""Train, evaluate and package a production router version (used by notebook 04).

A version directory models/router-<version>/ contains everything the API needs plus the
reference statistics the drift monitor compares live traffic against:

    router.joblib                     topic router (logistic regression on embeddings)
    langid.joblib                     language identifier (character n-grams of the text)
    lang_means.npy, global_mean.npy   language-centring offsets (only if alpha > 0)
    monitor_pca.joblib                5-component PCA used to summarise embeddings for drift checks
    monitor_reference.npz             reference confidence / department / language / PC scores
    metadata.json                     encoder, revision, classes, thresholds, metrics, provenance
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from . import __version__
from .config import DEPARTMENTS, ENCODERS, LANG_ORDER, MODELS, PRIMARY_ENCODER, SIB200_REVISION, TOPICS
from .fairness import center_with, oof_router, review_threshold
from .langid import make_langid


def fit_router(x: np.ndarray, y: np.ndarray, lang: np.ndarray, alpha: float, c: float, texts):
    """Fit the language identifier (on texts) and the router (on embeddings).

    With alpha > 0 the router sees language-centred inputs.
    """
    langid = make_langid().fit(list(texts), lang)
    means = mu = None
    xs = x
    if alpha:
        mu = x.mean(axis=0)
        means = np.vstack([x[lang == g].mean(axis=0) for g in range(len(LANG_ORDER))])
        xs = center_with(x, lang, means, mu, alpha)
    router = LogisticRegression(C=c, max_iter=3000).fit(xs, y)
    return router, langid, means, mu


def predict_proba(router, langid, means, mu, alpha: float, x: np.ndarray, texts):
    lang_hat = langid.predict(list(texts))
    xs = center_with(x, lang_hat, means, mu, alpha) if alpha else x
    return router.predict_proba(xs), lang_hat


def data_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for uid, text in zip(df["uid"], df["text"], strict=True):
        h.update(f"{uid}\t{text}\n".encode())
    return h.hexdigest()[:16]


def build_version(
    version: str,
    alpha: float,
    c: float,
    x: np.ndarray,
    df: pd.DataFrame,
    train_mask: np.ndarray,
    ref_mask: np.ndarray,
    test_mask: np.ndarray,
    target_precision: float = 0.9,
    notes: str = "",
) -> dict:
    """Train on train_mask rows, calibrate the review threshold out-of-fold, evaluate on test_mask.

    ref_mask rows (held out) provide the monitoring reference statistics.
    """
    y = df["topic"].map({t: i for i, t in enumerate(TOPICS)}).to_numpy()
    lang = df["lang"].map({l: i for i, l in enumerate(LANG_ORDER)}).to_numpy()
    ids = df["index_id"].to_numpy()

    texts = df["text"].to_numpy()
    router, langid, means, mu = fit_router(x[train_mask], y[train_mask], lang[train_mask], alpha, c, texts[train_mask])

    # review threshold: out-of-fold confidences on the training rows only
    oof, _ = oof_router(
        x[train_mask],
        y[train_mask],
        lang[train_mask],
        ids[train_mask],
        seed=0,
        c=c,
        alpha=alpha,
        texts=texts[train_mask],
    )
    tau = review_threshold(oof.max(1), oof.argmax(1) == y[train_mask], target_precision)

    proba, lang_hat = predict_proba(router, langid, means, mu, alpha, x[test_mask], texts[test_mask])
    pred = proba.argmax(1)
    yt, lt = y[test_mask], lang[test_mask]
    per_lang = {LANG_ORDER[g]: float((pred[lt == g] == yt[lt == g]).mean()) for g in range(len(LANG_ORDER))}
    auto = proba.max(1) >= tau
    metrics = {
        "test_accuracy": float((pred == yt).mean()),
        "test_accuracy_by_language": per_lang,
        "test_accuracy_gap": float(max(per_lang.values()) - min(per_lang.values())),
        "test_language_id_accuracy": float((lang_hat == lt).mean()),
        "auto_routed_share": float(auto.mean()),
        "auto_routed_accuracy": float((pred[auto] == yt[auto]).mean()),
        "human_review_share_by_language": {
            LANG_ORDER[g]: float(1 - auto[lt == g].mean()) for g in range(len(LANG_ORDER))
        },
    }

    # monitoring reference on held-out rows
    pca = PCA(n_components=5, svd_solver="full", random_state=0).fit(x[train_mask])
    ref_proba, ref_lang = predict_proba(router, langid, means, mu, alpha, x[ref_mask], texts[ref_mask])

    out = MODELS / f"router-{version}"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(router, out / "router.joblib")
    joblib.dump(langid, out / "langid.joblib")
    joblib.dump(pca, out / "monitor_pca.joblib")
    if alpha:
        np.save(out / "lang_means.npy", means.astype(np.float32))
        np.save(out / "global_mean.npy", mu.astype(np.float32))
    np.savez_compressed(
        out / "monitor_reference.npz",
        confidence=ref_proba.max(1).astype(np.float32),
        topic=np.array(TOPICS)[ref_proba.argmax(1)],
        language=np.array(LANG_ORDER)[ref_lang],
        pcs=pca.transform(x[ref_mask]).astype(np.float32),
    )
    enc = ENCODERS[PRIMARY_ENCODER]
    meta = {
        "version": version,
        "package_version": __version__,
        "created_utc": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "encoder": {"name": enc["name"], "revision": enc["revision"], "dim": enc["dim"]},
        "topics": TOPICS,
        "departments": DEPARTMENTS,
        "languages": LANG_ORDER,
        "centering_alpha": alpha,
        "router": {"type": "LogisticRegression", "C": c},
        "review_threshold": tau,
        "review_target_precision": target_precision,
        "language_identifier": "character 1-3-gram TF-IDF + logistic regression, trained on the same texts",
        "language_confidence_threshold": 0.5,
        "training_data": {
            "dataset": "Davlan/sib200",
            "revision": SIB200_REVISION,
            "rows": int(train_mask.sum()),
            "fingerprint": data_fingerprint(df[train_mask]),
        },
        "metrics": metrics,
        "notes": notes,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_registry(production: str, versions: dict[str, str], previous: str | None = None) -> Path:
    path = MODELS / "registry.json"
    path.write_text(
        json.dumps({"production": production, "previous": previous, "versions": versions}, indent=2), encoding="utf-8"
    )
    return path
