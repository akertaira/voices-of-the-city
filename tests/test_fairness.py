import numpy as np

from voices.fairness import center_with, fairness_metrics, paired_bootstrap, review_threshold, to_matrix


def test_perfect_router_is_perfectly_fair():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.repeat(y[:, None], 3, axis=1)
    m = fairness_metrics(y, p, n_topics=3)
    assert m["acc_gap"] == 0.0
    assert m["eo_gap"] == 0.0
    assert m["dp_gap"] == 0.0
    assert m["cf_all_agree"] == 1.0


def test_gaps_on_a_hand_computed_example():
    y = np.array([0, 0, 1, 1])
    # language 0 always right; language 1 sends every message to topic 0
    p = np.array([[0, 0], [0, 0], [1, 0], [1, 0]])
    m = fairness_metrics(y, p, n_topics=2)
    assert np.allclose(m["acc"], [1.0, 0.5])
    assert m["acc_gap"] == 0.5
    assert m["eo_gap"] == 0.5  # topic 0 recall gap 0, topic 1 recall gap 1
    assert m["dp_gap"] == 0.5  # share routed to topic 0: 0.5 vs 1.0
    assert np.allclose(m["cf_vs_en"], [1.0, 0.5])


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    p = np.where(rng.random((300, 3)) < [0.9, 0.8, 0.6], y[:, None], rng.integers(0, 4, (300, 3)))
    res = paired_bootstrap(y, [p], n_topics=4, n_boot=200)
    gap = res["acc_gap"]
    assert gap["ci_low"] <= gap["value"] <= gap["ci_high"]
    assert gap["ci_low"] > 0  # a real 0.3 accuracy gap is detected


def test_to_matrix_aligns_translations():
    ids = np.array([7, 7, 3, 3])
    lang = np.array([0, 1, 1, 0])
    vals = np.array([70, 71, 31, 30])
    uniq, mat = to_matrix(vals, ids, lang, n_lang=2)
    assert uniq.tolist() == [3, 7]
    assert mat.tolist() == [[30, 31], [70, 71]]


def test_centering_removes_language_offset():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 8))
    lang = np.repeat([0, 1], 200)
    x[lang == 1] += 3.0
    means = np.vstack([x[lang == g].mean(0) for g in (0, 1)])
    xc = center_with(x, lang, means, x.mean(0), alpha=1.0)
    gap_before = np.linalg.norm(x[lang == 0].mean(0) - x[lang == 1].mean(0))
    gap_after = np.linalg.norm(xc[lang == 0].mean(0) - xc[lang == 1].mean(0))
    assert gap_after < 0.1 * gap_before


def test_review_threshold_meets_target():
    conf = np.linspace(0.05, 1.0, 100)
    correct = conf > 0.4
    t = review_threshold(conf, correct, target_precision=0.9)
    assert correct[conf >= t].mean() >= 0.9
