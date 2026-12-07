import json

import numpy as np

from voices.drift import DriftMonitor, ks_min_pvalue, psi, psi_categorical
from voices.monitor import apply_calibrated_thresholds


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


def test_calibrated_thresholds_replace_the_generic_rule(tmp_path):
    path = tmp_path / "alarm_thresholds.json"
    path.write_text(json.dumps({"q99": {"psi_department": 0.13, "psi_language": 0.02}}), encoding="utf-8")
    # department PSI of 0.11 is ordinary noise for this signal, a language PSI of 0.05 is not
    quiet = {"psi_department": 0.11, "psi_language": 0.01, "level": "warn"}
    apply_calibrated_thresholds(quiet, path)
    assert quiet["level"] == "ok"
    shifted = {"psi_department": 0.11, "psi_language": 0.05, "level": "ok"}
    apply_calibrated_thresholds(shifted, path)
    assert shifted["level"] == "warn" and shifted["signals_above_threshold"] == ["psi_language"]
    apply_calibrated_thresholds(report := {"psi_department": 0.3, "psi_language": 0.0}, path)
    assert report["level"] == "alert"
    apply_calibrated_thresholds(untouched := {"level": "warn"}, tmp_path / "missing.json")
    assert untouched["level"] == "warn"
