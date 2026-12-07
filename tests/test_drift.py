import numpy as np

from voices.drift import DriftMonitor, ks_min_pvalue, psi, psi_categorical


def test_psi_is_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_flags_a_mean_shift():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=5000), rng.normal(1.0, 1.0, size=5000)) > 0.25


def test_categorical_psi_detects_new_mix():
    ref = np.array(["a"] * 50 + ["b"] * 50)
    same = np.array(["a"] * 50 + ["b"] * 50)
    shifted = np.array(["a"] * 90 + ["b"] * 10)
    assert psi_categorical(ref, same, ["a", "b"]) == 0.0
    assert psi_categorical(ref, shifted, ["a", "b"]) > 0.25


def test_ks_bonferroni_detects_one_shifted_column():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(800, 5))
    cur = rng.normal(size=(800, 5))
    cur[:, 3] += 0.5
    _, p = ks_min_pvalue(ref, cur)
    _, p_same = ks_min_pvalue(ref, rng.normal(size=(800, 5)))
    assert p < 1e-6 < p_same


def test_monitor_levels():
    rng = np.random.default_rng(3)
    deps, langs = ["x", "y"], ["en", "kk"]
    mon = DriftMonitor(
        rng.uniform(size=2000), rng.choice(deps, 2000), rng.choice(langs, 2000), rng.normal(size=(2000, 3)), deps, langs
    )
    calm = mon.check(
        rng.uniform(size=2000), rng.choice(deps, 2000), rng.choice(langs, 2000), rng.normal(size=(2000, 3))
    )
    assert calm["level"] == "ok"
    storm = mon.check(
        rng.uniform(size=2000) ** 4, np.array(["x"] * 2000), rng.choice(langs, 2000), rng.normal(size=(2000, 3))
    )
    assert storm["level"] == "alert"
