"""Stage 4: drift statistics (PSI, KS) and a monitor that turns them into alert levels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

PSI_WARN = 0.10  # common rule of thumb: 0.1-0.25 moderate shift, > 0.25 major shift
PSI_ALERT = 0.25


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index of a numeric feature, with quantile bins taken from the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def psi_categorical(reference, current, categories, eps: float = 1e-4) -> float:
    """PSI of a categorical feature (e.g. predicted department or detected language)."""
    reference, current = np.asarray(reference), np.asarray(current)
    ref = np.array([(reference == c).mean() for c in categories])
    cur = np.array([(current == c).mean() for c in categories])
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def ks_min_pvalue(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample KS test per column; returns (max statistic, Bonferroni-adjusted min p-value)."""
    reference, current = np.atleast_2d(reference.T).T, np.atleast_2d(current.T).T
    res = [stats.ks_2samp(reference[:, j], current[:, j]) for j in range(reference.shape[1])]
    p_min = min(r.pvalue for r in res) * reference.shape[1]
    return float(max(r.statistic for r in res)), float(min(1.0, p_min))


def level(value: float, warn: float = PSI_WARN, alert: float = PSI_ALERT) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


@dataclass
class DriftMonitor:
    """Reference statistics captured at deployment time, compared against a window of live traffic."""

    ref_confidence: np.ndarray
    ref_department: np.ndarray
    ref_language: np.ndarray
    ref_pcs: np.ndarray
    departments: list[str]
    languages: list[str]

    def check(self, confidence, department, language, pcs) -> dict:
        ks_stat, ks_p = ks_min_pvalue(self.ref_pcs, pcs)
        report = {
            "psi_confidence": psi(self.ref_confidence, confidence),
            "psi_department": psi_categorical(self.ref_department, department, self.departments),
            "psi_language": psi_categorical(self.ref_language, language, self.languages),
            "psi_embedding_pc_mean": float(
                np.mean([psi(self.ref_pcs[:, j], pcs[:, j]) for j in range(self.ref_pcs.shape[1])])
            ),
            "ks_max_stat": ks_stat,
            "ks_p_bonferroni": ks_p,
        }
        worst = max(
            report["psi_confidence"], report["psi_department"], report["psi_language"], report["psi_embedding_pc_mean"]
        )
        report["level"] = level(worst)
        if ks_p < 0.01 and report["level"] == "ok":
            report["level"] = "warn"
        return report
