"""Stage 1: dimensionality reduction, clustering, model selection, stability and null models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold

from .utils import l2_normalize

# --------------------------------------------------------------------------- reduction


class Reducer:
    """Fit/transform wrapper so that bootstrap refits can embed all points."""

    def __init__(self, method: str, n_components: int = 50, seed: int = 0, n_neighbors: int = 30):
        self.method, self.n_components, self.seed, self.n_neighbors = method, n_components, seed, n_neighbors
        self.model = None

    def fit(self, x: np.ndarray) -> Reducer:
        if self.method == "pca":
            self.model = PCA(n_components=self.n_components, svd_solver="full", random_state=self.seed).fit(x)
        elif self.method == "umap":
            import umap

            self.model = umap.UMAP(
                n_components=self.n_components,
                n_neighbors=self.n_neighbors,
                min_dist=0.0,
                metric="cosine",
                random_state=self.seed,
                n_jobs=1,  # single-threaded so that a fixed random_state gives identical results
                compatibility_layout=True,  # the classic umap-learn 0.5 pipeline, set explicitly
            ).fit(x)
        elif self.method != "none":
            raise ValueError(self.method)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.method == "none":
            return x
        return self.model.transform(x)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.fit(x)
        if self.method == "umap":
            return self.model.embedding_
        return self.transform(x)


# --------------------------------------------------------------------------- clustering


def fit_cluster(z: np.ndarray, method: str, k: int, seed: int = 0):
    """Return (labels, centroids_or_model). Ward uses scipy linkage (deterministic)."""
    if method == "kmeans":
        m = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(z)
        return m.labels_, m
    if method == "gmm":
        cov = "full" if z.shape[1] <= 16 else "diag"
        m = GaussianMixture(n_components=k, covariance_type=cov, reg_covar=1e-4, random_state=seed).fit(z)
        return m.predict(z), m
    if method == "ward":
        labels = fcluster(linkage(z, method="ward"), t=k, criterion="maxclust") - 1
        return labels, centroids(z, labels)
    raise ValueError(method)


def centroids(z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.vstack([z[labels == c].mean(axis=0) for c in np.unique(labels)])


def assign(model, z: np.ndarray) -> np.ndarray:
    """Assign points to clusters of a fitted model (nearest centroid for Ward)."""
    if isinstance(model, KMeans | GaussianMixture):
        return model.predict(z)
    d = ((z[:, None, :] - model[None, :, :]) ** 2).sum(-1)
    return d.argmin(1)


def internal_scores(z: np.ndarray, labels: np.ndarray, seed: int = 0, sample: int = 2500) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    return {
        "silhouette": float(silhouette_score(z, labels, sample_size=min(sample, len(z)), random_state=seed)),
        "calinski_harabasz": float(calinski_harabasz_score(z, labels)),
        "davies_bouldin": float(davies_bouldin_score(z, labels)),
    }


def external_scores(labels: np.ndarray, lang: np.ndarray, topic: np.ndarray) -> dict[str, float]:
    """Chance-corrected agreement of clusters with language and with topic."""
    return {
        "ami_lang": float(adjusted_mutual_info_score(lang, labels)),
        "ami_topic": float(adjusted_mutual_info_score(topic, labels)),
        "ari_lang": float(adjusted_rand_score(lang, labels)),
        "ari_topic": float(adjusted_rand_score(topic, labels)),
    }


def k_selection_grid(
    spaces: dict[str, list[np.ndarray]], methods: dict[str, list[str]], ks, seeds, lang: np.ndarray, topic: np.ndarray
) -> pd.DataFrame:
    """Evaluate every (space, method, k, seed) with internal and external criteria.

    spaces[name][i] is the reduced data for seeds[i] (deterministic spaces repeat the same array).
    methods[name] lists the clustering methods run in that space.
    """
    rows = []
    trees: dict[int, np.ndarray] = {}  # Ward is deterministic: one tree per distinct array
    for space, zs in spaces.items():
        for s_idx, seed in enumerate(seeds):
            z = zs[s_idx]
            for method in methods[space]:
                if method == "ward":
                    if id(z) not in trees:
                        trees[id(z)] = linkage(z, method="ward")
                    tree = trees[id(z)]
                for k in ks:
                    if method == "ward":
                        labels = fcluster(tree, t=k, criterion="maxclust") - 1
                        bic = np.nan
                    else:
                        labels, model = fit_cluster(z, method, k, seed)
                        bic = float(model.bic(z)) if method == "gmm" else np.nan
                    row = {"space": space, "method": method, "k": k, "seed": seed, "bic": bic}
                    row.update(internal_scores(z, labels, seed))
                    row.update(external_scores(labels, lang, topic))
                    rows.append(row)
    return pd.DataFrame(rows)


def choose_k(grid: pd.DataFrame) -> pd.DataFrame:
    """Best k per (space, method) under each criterion, using seed-averaged curves."""
    agg = grid.groupby(["space", "method", "k"]).mean(numeric_only=True).reset_index()
    out = []
    for (space, method), g in agg.groupby(["space", "method"]):
        rec = {
            "space": space,
            "method": method,
            "k_silhouette": int(g.loc[g["silhouette"].idxmax(), "k"]),
            "k_calinski_harabasz": int(g.loc[g["calinski_harabasz"].idxmax(), "k"]),
            "k_davies_bouldin": int(g.loc[g["davies_bouldin"].idxmin(), "k"]),
        }
        if g["bic"].notna().any():
            rec["k_bic"] = int(g.loc[g["bic"].idxmin(), "k"])
        out.append(rec)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- stability


def bootstrap_stability(
    x: np.ndarray, space: str, dim: int, method: str, k: int, lang, topic, n_boot: int = 20, seed: int = 0
) -> tuple[np.ndarray, pd.DataFrame]:
    """Refit reduction + clustering on bootstrap resamples; compare with the full-data partition.

    Each refit labels *all* points (transform + predict / nearest centroid) so that the
    Adjusted Rand Index against the reference partition is computed on the same rows.
    """
    red = Reducer(space, dim, seed)
    z_ref = red.fit_transform(x)
    ref_labels, _ = fit_cluster(z_ref, method, k, seed)
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        red_b = Reducer(space, dim, seed + 1000 + b).fit(x[idx])
        z_all = red_b.transform(x)
        _, model_b = fit_cluster(z_all[idx], method, k, seed + 1000 + b)
        labels_b = assign(model_b, z_all)
        rows.append(
            {
                "boot": b,
                "ari_vs_reference": adjusted_rand_score(ref_labels, labels_b),
                **external_scores(labels_b, lang, topic),
            }
        )
    return ref_labels, pd.DataFrame(rows)


# --------------------------------------------------------------------------- null model


def gaussian_null(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Structure-free surrogate: one Gaussian with the real mean and covariance, projected to the sphere."""
    mu = x.mean(axis=0)
    cov = np.cov(x, rowvar=False)
    return l2_normalize(rng.multivariate_normal(mu, cov, size=len(x), method="eigh").astype(np.float32))


def null_silhouette_curves(x: np.ndarray, space: str, dim: int, ks, n_null: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_null):
        xn = gaussian_null(x, rng)
        z = Reducer(space, dim, seed + r).fit_transform(xn)
        for k in ks:
            labels, _ = fit_cluster(z, "kmeans", k, seed + r)
            rows.append({"space": space, "draw": r, "k": k, **internal_scores(z, labels, seed + r)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- structure diagnostics


def r2_between(x: np.ndarray, groups: np.ndarray) -> float:
    """Share of total variance explained by group means (multivariate eta squared)."""
    mu = x.mean(axis=0)
    total = ((x - mu) ** 2).sum()
    between = 0.0
    for g in np.unique(groups):
        xg = x[groups == g]
        between += len(xg) * ((xg.mean(axis=0) - mu) ** 2).sum()
    return float(between / total)


def r2_bootstrap(x: np.ndarray, groups: np.ndarray, sentence_ids: np.ndarray, n_boot: int = 200, seed: int = 0):
    """Point estimate and 95% CI, resampling whole sentence ids (all translations together)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(sentence_ids)
    rows_by_id = {i: np.flatnonzero(sentence_ids == i) for i in uniq}
    reps = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows_by_id[i] for i in pick])
        reps.append(r2_between(x[idx], groups[idx]))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"r2": r2_between(x, groups), "ci_low": float(lo), "ci_high": float(hi)}


def probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> float:
    """Balanced accuracy of a linear probe under 5-fold CV grouped by sentence id."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.empty(len(y), dtype=object)
    for tr, te in cv.split(x, y, groups):
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(x[tr], y[tr])
        pred[te] = clf.predict(x[te])
    return float(balanced_accuracy_score(y, pred.astype(str)))


def translation_retrieval(x: np.ndarray, df: pd.DataFrame, src: str, tgt: str = "en") -> float:
    """Share of src sentences whose nearest tgt sentence (cosine) is their own translation."""
    s = df.index[df["lang"] == src].to_numpy()
    t = df.index[df["lang"] == tgt].to_numpy()
    s = s[np.argsort(df.loc[s, "index_id"].to_numpy())]
    t = t[np.argsort(df.loc[t, "index_id"].to_numpy())]
    sims = x[s] @ x[t].T
    return float((sims.argmax(1) == np.arange(len(s))).mean())


def center_by_group(x: np.ndarray, groups: np.ndarray, alpha: float = 1.0, means: dict | None = None) -> np.ndarray:
    """Remove a fraction alpha of each group's mean offset, then re-normalise."""
    mu = x.mean(axis=0)
    means = means or {g: x[groups == g].mean(axis=0) for g in np.unique(groups)}
    out = x.copy()
    for g, mg in means.items():
        mask = groups == g
        out[mask] = x[mask] - alpha * (mg - mu)
    return l2_normalize(out)


# --------------------------------------------------------------------------- profiles


def ctfidf_keywords(docs_per_cluster: dict[int, list[str]], top_n: int = 6) -> dict[int, list[str]]:
    """Class-based TF-IDF (as in BERTopic) over the English versions of each cluster's sentences."""
    keys = sorted(docs_per_cluster)
    joined = [" ".join(docs_per_cluster[c]) for c in keys]
    vec = CountVectorizer(stop_words="english", min_df=2, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b")
    counts = vec.fit_transform(joined).toarray().astype(float)
    vocab = np.array(vec.get_feature_names_out())
    tf = counts / counts.sum(axis=1, keepdims=True)
    avg_words = counts.sum() / len(keys)
    idf = np.log(1 + avg_words / counts.sum(axis=0))
    scores = tf * idf
    return {c: vocab[np.argsort(-scores[i])[:top_n]].tolist() for i, c in enumerate(keys)}


def cluster_profiles(labels: np.ndarray, z: np.ndarray, df: pd.DataFrame, en_text: dict[int, str]) -> pd.DataFrame:
    """Size, language mix, topic mix, keywords and a representative sentence for each cluster."""
    docs = {c: [en_text[i] for i in df.loc[labels == c, "index_id"]] for c in np.unique(labels)}
    keywords = ctfidf_keywords(docs)
    rows = []
    for c in np.unique(labels):
        mask = labels == c
        part = df[mask]
        lang_share = part["lang"].value_counts(normalize=True)
        topic_share = part["topic"].value_counts(normalize=True)
        center = z[mask].mean(axis=0)
        rep_pos = np.flatnonzero(mask)[((z[mask] - center) ** 2).sum(1).argmin()]
        rep = df.iloc[rep_pos]
        rows.append(
            {
                "cluster": int(c),
                "size": int(mask.sum()),
                "top_lang": lang_share.index[0],
                "top_lang_share": float(lang_share.iloc[0]),
                "n_langs_over_10pct": int((lang_share > 0.10).sum()),
                "top_topic": topic_share.index[0],
                "top_topic_share": float(topic_share.iloc[0]),
                "lang_mix": "; ".join(f"{k} {v:.0%}" for k, v in lang_share.head(3).items()),
                "topic_mix": "; ".join(f"{k} {v:.0%}" for k, v in topic_share.head(3).items()),
                "keywords": ", ".join(keywords[c]),
                "example_lang": rep["lang"],
                "example_text": rep["text"],
                "example_en": en_text[int(rep["index_id"])],
            }
        )
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)


def plain_label(row: pd.Series, lang_names: dict[str, str]) -> str:
    """Rule-based one-line description used as a starting point for the written profiles."""
    if row["top_lang_share"] >= 0.6:
        return f"{lang_names[row['top_lang']]}-language messages, mixed topics (mostly {row['top_topic']})"
    if row["top_topic_share"] >= 0.5:
        return f"'{row['top_topic']}' messages across {row['n_langs_over_10pct']} languages"
    return "mixed language and topic"
