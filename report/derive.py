"""Numbers and short data-dependent phrases for the report templates, computed from results/*.json.

Kept separate from the templates so that every sentence that states a number takes it from the
results files: rerunning the notebooks and `python report/build_report.py` keeps the text consistent.
"""

from __future__ import annotations

import datetime as dt

LN = {"en": "English", "ru": "Russian", "tr": "Turkish", "kk": "Kazakh", "uz": "Uzbek", "ug": "Uyghur"}


def f(x, d=3):
    return f"{x:.{d}f}"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def ci(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def ms(m, d=3):
    return f"{m['mean']:.{d}f} ± {m['std']:.{d}f}"


def week(w):
    return "never (8 weeks)" if w is None else f"week {w}"


# --------------------------------------------------------------------------- stage 3


def stage3(s3: dict) -> dict:
    d = {}
    base = {r["metric"]: r for r in s3["fairness_baseline"]}
    mit = s3["bootstrap_mitigated"]
    keys = [
        ("acc_gap", "accuracy parity gap", "max − min accuracy over languages (0 = equal)"),
        ("eo_gap", "equal-opportunity gap", "max − min recall over languages, mean over departments (0 = equal)"),
        ("dp_gap", "routing-rate gap", "max − min share routed to a department over languages, worst department (0)"),
        ("cf_all_agree", "counterfactual consistency", "share of sentences routed alike in all six languages (1)"),
    ]
    names = {
        "acc_gap": "accuracy parity gap",
        "eo_gap": "equal-opportunity gap",
        "dp_gap": "routing-rate gap",
        "cf_all_agree": "all six translations routed identically",
    }
    d["fair_rows"] = keys
    d["fair"] = {}
    for k, _, _ in keys:
        b = base[names[k]]
        m = mit[k]
        d["fair"][k] = {
            "base": f"{ci(b['value'], b['ci_low'], b['ci_high'])} ± {b['seed_std']:.3f}",
            "mit": f"{ci(m['value'], m['ci_low'], m['ci_high'])} ± {m['seed_std']:.3f}",
            "b": b["value"],
            "m": m["value"],
        }
    acc = {r["lang"]: r for r in s3["per_language"]}
    d["acc"] = acc
    best = max(acc.values(), key=lambda r: r["accuracy"])
    worst = min(acc.values(), key=lambda r: r["accuracy"])
    d["best_lang_name"], d["best_lang_acc"] = best["language"], pct(best["accuracy"])
    d["worst_lang_name"], d["worst_lang_acc"] = worst["language"], pct(worst["accuracy"])
    d["kk_acc"], d["ru_acc"] = f(acc["kk"]["accuracy"]), f(acc["ru"]["accuracy"])
    d["cf_all_base"] = pct(base[names["cf_all_agree"]]["value"])
    aligned = [acc[l]["accuracy"] for l in ("en", "ru", "tr")]
    unaligned = [acc[l]["accuracy"] for l in ("kk", "uz", "ug")]
    d["aligned_range"] = f"{min(aligned):.3f}–{max(aligned):.3f}"
    d["unaligned_range"] = f"{min(unaligned):.3f}–{max(unaligned):.3f}"
    sweep = {r["alpha"]: r for r in s3["mitigation_sweep"]}
    d["sweep"] = sweep
    d["alpha_star"] = s3["alpha_star"]
    pol = {k: {r["language"]: r for r in s3["review_policy"][k]["table"]} for k in ("baseline", "mitigated")}
    d["policy"] = pol
    probe = {r["input"]: r["language_id_accuracy"] for r in s3["lang_probe"]}
    d["probe"] = probe
    proxy = {r["feature"]: r for r in s3["proxy"]}
    d["proxy"] = proxy
    d["fert_q"] = s3["fertility_error"]
    return d


# --------------------------------------------------------------------------- stage 4


SCENARIO_TEXT = {
    "no drift": "nothing (control)",
    "new script & slang": "Kazakh/Russian in informal Latin, Kazakh on a Russian keyboard (up to 70% of kk+ru)",
    "new topic": "a department the router never saw (health) grows to 60% of traffic",
    "department merger": "from week 5 science/technology goes to Public Administration; inputs unchanged",
}


def stage4(s4: dict) -> dict:
    d = {"scenario_text": SCENARIO_TEXT, "week": week}
    det = {r["scenario"]: r for r in s4["detection"]}
    d["det"] = det
    d["detect"] = {sc: (r["first_week_psi_warn"] or "—") for sc, r in det.items()}
    m = det["department merger"]
    d["merger_acc1"], d["merger_acc8"] = f(m["accuracy_week1"]), f(m["accuracy_week8"])
    d["n_tests"] = s4["pytest_summary"].split(" passed")[0].split()[-1]
    return d


def derive(ctx: dict) -> dict:
    d = {"today": dt.date.today().strftime("%d %B %Y").lstrip("0")}
    d.update(stage3(ctx["s3"]))
    d.update(stage4(ctx["s4"]))
    return d
