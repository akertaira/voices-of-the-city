"""Stage 3: the routing model, per-language performance and fairness metrics.

Because the corpus is parallel, out-of-fold predictions are stored as a matrix
P[sentence, language]. Every row holds the *same* message in six languages, so:

* a paired bootstrap over sentences gives tight intervals for gaps between languages;
* counterfactual fairness can be measured directly: change only the language of a
  message and check whether the routing decision changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from .langid import make_langid
from .utils import l2_normalize

# --------------------------------------------------------------------------- model


def make_router(c: float = 10.0) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=3000)


def center_with(x: np.ndarray, lang: np.ndarray, means: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    """Subtract alpha * (language mean - global mean) and re-normalise (language-mean centring)."""
    return l2_normalize(x - alpha * (means[lang] - mu))


def oof_router(
    x,
    y,
    lang,
    groups,
    seed: int = 0,
    c: float = 10.0,
    alpha: float = 0.0,
    n_splits: int = 5,
    sample_weight: np.ndarray | None = None,
    texts: np.ndarray | None = None,
    lang_pred: np.ndarray | None = None,
):
    """Out-of-fold class probabilities from grouped, topic-stratified CV.

    Folds are grouped by sentence id, so a translation of a test sentence is never in training.
    With alpha > 0 the inputs are language-centred; the test fold is centred with the language
    predicted from the *text* by a character n-gram identifier trained on the training fold
    (no access to the true label). `lang_pred` can pass those out-of-fold predictions in when they
    were already computed with the same seed (see `oof_langid`). Returns (proba, predicted_language).
    """
    if alpha and texts is None and lang_pred is None:
        raise ValueError("language-mean centring needs the message texts to identify their language")
    n_classes = int(y.max()) + 1
    n_lang = int(lang.max()) + 1
    proba = np.zeros((len(x), n_classes))
    lang_hat = lang.copy()
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(x, y, groups):
        xtr, xte = x[tr], x[te]
        if alpha:
            if lang_pred is not None:
                lang_hat[te] = lang_pred[te]
            else:
                lang_hat[te] = make_langid().fit(texts[tr], lang[tr]).predict(texts[te])
            mu = xtr.mean(axis=0)
            means = np.vstack([xtr[lang[tr] == g].mean(axis=0) for g in range(n_lang)])
            xtr = center_with(xtr, lang[tr], means, mu, alpha)
            xte = center_with(xte, lang_hat[te], means, mu, alpha)
        w = None if sample_weight is None else sample_weight[tr]
        clf = make_router(c).fit(xtr, y[tr], sample_weight=w)
        proba[te] = clf.predict_proba(xte)
    return proba, lang_hat


def oof_langid(texts, y, lang, groups, seed: int = 0, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold language predictions from the text, on exactly the folds `oof_router` uses."""
    pred = np.empty(len(lang), dtype=lang.dtype)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(texts, y, groups):
        pred[te] = make_langid().fit(texts[tr], lang[tr]).predict(texts[te])
    return pred


# --------------------------------------------------------------------------- parallel matrices


def to_matrix(values: np.ndarray, sentence_ids: np.ndarray, lang: np.ndarray, n_lang: int):
    """Reshape row-level values into (n_sentences, n_lang), rows ordered by sorted sentence id."""
    ids = np.unique(sentence_ids)
    pos = np.searchsorted(ids, sentence_ids)
    out = np.empty((len(ids), n_lang), dtype=values.dtype)
    out[pos, lang] = values
    return ids, out


def fairness_metrics(y: np.ndarray, p: np.ndarray, n_topics: int) -> dict[str, np.ndarray | float]:
    """Fairness metrics from a true-topic vector y (n,) and prediction matrix p (n, n_lang).

    acc_gap   : accuracy parity difference, max - min accuracy across languages
    eo_gap    : equal-opportunity difference, mean over topics of (max - min) recall across languages
    dp_gap    : routing-rate (demographic parity) difference, max over topics of (max - min) share
                of messages sent to that queue; the true shares are identical in every language
    cf_vs_en  : counterfactual consistency, share of sentences routed exactly as their English version
    """
    correct = p == y[:, None]
    acc = correct.mean(axis=0)
    tpr = np.full((n_topics, p.shape[1]), np.nan)
    share = np.zeros((n_topics, p.shape[1]))
    for t in range(n_topics):
        m = y == t
        if m.any():
            tpr[t] = correct[m].mean(axis=0)
        share[t] = (p == t).mean(axis=0)
    cf = (p == p[:, [0]]).mean(axis=0)
    return {
        "acc": acc,
        "acc_gap": float(acc.max() - acc.min()),
        "tpr": tpr,
        "eo_gap": float(np.nanmean(np.nanmax(tpr, 1) - np.nanmin(tpr, 1))),
        "dp_gap": float((share.max(1) - share.min(1)).max()),
        "cf_vs_en": cf,
        "cf_all_agree": float((p == p[:, [0]]).all(axis=1).mean()),
        "overall_acc": float(correct.mean()),
    }


def paired_bootstrap(
    y: np.ndarray, p_by_seed: list[np.ndarray], n_topics: int, n_boot: int = 1000, seed: int = 0, extra=None
) -> dict:
    """Bootstrap over sentences (all six translations move together); metrics are averaged over seeds.

    Returns point estimates (mean over seeds), the seed std and 95% percentile intervals.
    `extra(y, p) -> dict[str, float]` adds further scalar metrics.
    """

    def evaluate(idx):
        vals = [fairness_metrics(y[idx], p[idx], n_topics) for p in p_by_seed]
        out = {}
        for key in vals[0]:
            out[key] = np.mean([np.asarray(v[key], dtype=float) for v in vals], axis=0)
        if extra is not None:
            ex = [extra(y[idx], p[idx]) for p in p_by_seed]
            for key in ex[0]:
                out[key] = float(np.mean([e[key] for e in ex]))
        return out

    full_idx = np.arange(len(y))
    point = evaluate(full_idx)
    per_seed = [fairness_metrics(y, p, n_topics) for p in p_by_seed]
    rng = np.random.default_rng(seed)
    reps = [evaluate(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
    result = {}
    for key, val in point.items():
        arr = np.stack([np.asarray(r[key], dtype=float) for r in reps])
        lo, hi = np.nanpercentile(arr, [2.5, 97.5], axis=0)
        entry = {"value": val, "ci_low": lo, "ci_high": hi}
        if key in per_seed[0]:
            stack = np.stack([np.asarray(s[key], dtype=float) for s in per_seed])
            entry["seed_std"] = stack.std(axis=0, ddof=1) if len(per_seed) > 1 else np.zeros_like(stack[0])
        result[key] = entry
    return result


def per_language_table(y_rows, pred_rows, lang_rows, langs: list[str]) -> pd.DataFrame:
    rows = []
    for g, name in enumerate(langs):
        m = lang_rows == g
        rows.append(
            {
                "lang": name,
                "accuracy": float((pred_rows[m] == y_rows[m]).mean()),
                "macro_f1": float(f1_score(y_rows[m], pred_rows[m], average="macro")),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(proba: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = proba.max(1)
    correct = proba.argmax(1) == y
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


# --------------------------------------------------------------------------- proxy features


def correlation_ratio(feature: np.ndarray, groups: np.ndarray) -> float:
    """eta squared: share of a numeric feature's variance explained by group membership."""
    mu = feature.mean()
    total = ((feature - mu) ** 2).sum()
    between = sum(((groups == g).sum()) * (feature[groups == g].mean() - mu) ** 2 for g in np.unique(groups))
    return float(between / total) if total > 0 else 0.0


# --------------------------------------------------------------------------- human review policy


def review_threshold(conf: np.ndarray, correct: np.ndarray, target_precision: float = 0.9) -> float:
    """Lowest confidence threshold whose auto-routed messages reach the target accuracy."""
    order = np.argsort(-conf)
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(cum_acc >= target_precision)
    if not len(ok):
        return 1.0
    return float(conf[order][ok.max()])
