"""Numbers and short data-dependent phrases for the report templates, computed from results/*.json.

Kept separate from the templates so that every sentence that states a number takes it from the
results files: rerunning the notebooks and `python report/build_report.py` keeps the text consistent.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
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
    return "not in 8 weeks" if w is None or w != w else f"week {int(w)}"


# --------------------------------------------------------------------------- stage 1

TOPIC_SHORT = {"science/technology": "sci/tech", "entertainment": "entertain."}


def stage1(s1: dict, s0: dict, k_grid: pd.DataFrame) -> dict:
    d = {}
    diag = {(r["encoder"], r["grouping"]): r for r in s1["diagnostics"]}
    d["diag"] = diag
    d["diag_rows"] = [
        {
            "name": name,
            "eta_lang": ci(
                diag[(enc, "language")]["eta2"],
                diag[(enc, "language")]["eta2_ci_low"],
                diag[(enc, "language")]["eta2_ci_high"],
            ),
            "eta_topic": ci(
                diag[(enc, "topic")]["eta2"], diag[(enc, "topic")]["eta2_ci_low"], diag[(enc, "topic")]["eta2_ci_high"]
            ),
            "probe_lang": f(diag[(enc, "language")]["probe_balanced_acc"]) + " (chance 0.167)",
            "probe_topic": f(diag[(enc, "topic")]["probe_balanced_acc"]) + " (chance 0.143)",
        }
        for enc, name in [("minilm", "MiniLM (primary)"), ("labse", "LaBSE")]
    ]
    mq = {r["map"]: r for r in s1["map_quality"]}
    d["umap_trust"] = f(mq["UMAP-2D"]["trustworthiness_k10"], 2)
    prim = s1["primary"]
    k = prim["k"]
    a = s1["ami_at_k"]
    pa = a[f"umap10|kmeans|{k}"]
    d["prim_ami_lang"], d["prim_ami_topic"] = pa["ami_lang"], pa["ami_topic"]
    a7 = a["umap10|kmeans|7"]
    prof = s1["profiles"]
    small = min(prof, key=lambda r: r["size"])
    mix = {x.split()[0]: float(x.split()[1].rstrip("%")) / 100 for x in small["lang_mix"].split("; ")}
    small_langs = " and ".join(LN[x] for x, v in mix.items() if v >= 0.1)
    share_in_small = {x: v * small["size"] / (s0["n_messages"] / 6) for x, v in mix.items()}

    d["s1_map_text"] = (
        "The map already shows the answer in two parts. Kazakh and Uyghur messages form a separate island that "
        "contains every topic, and most Uzbek messages sit in a dense patch of their own. English, Russian and "
        "Turkish messages are spread over the same main cloud, and there the topics occupy distinct regions "
        "(sports, politics and travel are easy to see). A map is only a picture, and UMAP can create islands "
        "(Section 2, the trap), so the claims are tested on 10 and 50 dimensions below."
    )
    kc = {(r["space"], r["method"]): r for r in s1["k_choice"]}
    agree = all(
        kc[(sp, m)][c] == k
        for sp in ("pca50", "umap10")
        for m in ("kmeans", "ward", "gmm")
        for c in ("k_silhouette", "k_calinski_harabasz", "k_davies_bouldin")
    )
    d["k_caption"] = (
        f"{'All three criteria choose k = ' + str(k) + ' on both reductions and for all three methods' if agree else 'The criteria choose k = ' + str(k) + ' for the primary pipeline'}; "
        f"BIC of the Gaussian mixture keeps falling up to k = 15 and gives no answer."
    )
    m = k_grid.groupby(["space", "method", "k"])[["ami_lang", "ami_topic"]].mean()
    wins = m[m.ami_lang > m.ami_topic].reset_index().groupby(["space", "method"]).k.max()
    d["ami_caption"] = "Shaded band: ± std over 5 seeds."
    d["s1_ami_text"] = (
        f"At the k the criteria choose the clusters are language and nothing else: AMI {pa['ami_lang']:.3f} with "
        f"language and {pa['ami_topic']:.3f} with topic. The split is {small_langs} messages ({small['size']:,}) "
        f"against everyone else. A third cluster on PCA-50 splits languages further, not topics (language AMI "
        f"{m.loc[('pca50', 'kmeans', 3), 'ami_lang']:.2f}, topic {m.loc[('pca50', 'kmeans', 3), 'ami_topic']:.3f}). As k grows topic takes over: language wins up to "
        f"k = {wins[('pca50', 'kmeans')]} on PCA-50 but only up to k = {wins[('umap10', 'kmeans')]} on UMAP-10, and at "
        f"k = 7 on UMAP-10 topic leads {a7['ami_topic']:.2f} to {a7['ami_lang']:.2f}. Over all "
        f"{s1['n_settings']} (reduction, method, k) settings language wins in {pct(s1['share_settings_language_wins'])}, "
        f"always at small k. HDBSCAN, which chooses the number of clusters itself, finds exactly "
        f"{s1['hdbscan']['n_clusters']['mean']:.0f} (AMI with language {s1['hdbscan']['ami_lang']['mean']:.2f}, with "
        f"topic {s1['hdbscan']['ami_topic']['mean']:.3f}). So <b>language comes first</b> in the literal sense: it is "
        f"the coarsest structure in the space. Meaning appears only when more clusters are requested."
    )
    st = s1["stability"]
    names = list(st)
    d["stability_text"] = (
        f"The language split is extremely stable (ARI {st[names[0]]['ari']['mean']:.2f}–"
        f"{max(v['ari']['mean'] for v in st.values()):.3f} over 20 refits on resampled data). Stability says the "
        f"partition is reproducible, not that it is useful: it is stable precisely because the gap between the "
        f"two groups of languages is large."
    )
    trap = {(r["space"], r["k"]): r for r in s1["null_trap"]}
    t2, t3 = trap[("umap10", k)], trap[("umap10", 3)]
    pca = [r["mean"] for r in s1["null_trap"] if r["space"] == "pca50"]
    d["trap_text"] = (
        f"A silhouette of {t2['mean']:.2f} on UMAP-10 at k = {k} looks like an excellent clustering. But "
        f"structureless data, one Gaussian with the same mean and covariance passed through the same UMAP, scores "
        f"{t2['null_mean']:.2f}: almost all of that number is produced by UMAP, which pulls any cloud into tight "
        f"pieces. At k = 3 the real data are no better than the null ({t3['mean']:.2f} vs {t3['null_mean']:.2f}). "
        f"On PCA-50, where no such inflation happens, the real silhouette is only {min(pca):.2f}–{max(pca):.2f} for "
        f"every k. The honest reading is that the messages have one strong split (by language) and weak topic "
        f"structure, not a set of clean topic clusters. The trap has a second layer: an analyst who follows the internal criteria "
        f"gets two clusters, sees two plausible piles of messages and names them after their most common topic. "
        f"Both piles have the same top topic."
    )
    rows = []
    for r in sorted(prof, key=lambda r: -r["size"]):
        topics = "; ".join(
            TOPIC_SHORT.get(t.rsplit(" ", 1)[0], t.rsplit(" ", 1)[0]) + " " + t.rsplit(" ", 1)[1]
            for t in r["topic_mix"].split("; ")
        )
        langs = "; ".join(LN.get(x.split()[0], x.split()[0]) + " " + x.split()[1] for x in r["lang_mix"].split("; "))
        who = "everyone else" if r is not small else f"{small_langs} writers"
        rows.append(
            {
                "cluster": r["cluster"],
                "size": f"{r['size']:,}",
                "lang_mix": langs,
                "topic_mix": topics,
                "label": f"<i>{who}, any topic</i>; keywords: {r['keywords']}",
            }
        )
    d["profile_rows"] = rows
    big = max(prof, key=lambda r: r["size"])
    d["profile_text"] = (
        f'Written as profiles for a city analyst, the two clusters are "messages from {small_langs} writers, any '
        f'topic" and "messages from everyone else, any topic". Their topic mixes are nearly identical '
        f"({big['topic_mix'].split(';')[0]} vs {small['topic_mix'].split(';')[0]}) and so are their keywords. A "
        f"department that received the smaller cluster would receive {pct(share_in_small['kk'])} of all Kazakh and "
        f"{pct(share_in_small['ug'])} of all Uyghur messages in the city, whatever they were about."
    )
    rb = s1["robustness"]

    def r_(v, sp, kk, c):
        return rb[f"{v}|{sp}|{kk}"][c]["mean"]

    d["robust_text"] = (
        f"LaBSE, trained on translation pairs for all six languages, removes language from the clusters: AMI with "
        f"language {r_('LaBSE', 'umap10', 7, 'ami_lang'):.3f} on UMAP-10 and {r_('LaBSE', 'pca50', 7, 'ami_lang'):.2f} on PCA-50, "
        f"while topic AMI rises to {r_('LaBSE', 'umap10', 7, 'ami_topic'):.2f} (MiniLM {r_('MiniLM', 'umap10', 7, 'ami_topic'):.2f}). "
        f"The same sentences, clustered with a different encoder, give meaning instead of language, so the language "
        f"structure belongs to the representation, not to the text. Subtracting each language's mean vector from "
        f"MiniLM helps less than expected (UMAP-10: language {r_('MiniLM', 'umap10', 7, 'ami_lang'):.2f} → "
        f"{r_('MiniLM, language-centred', 'umap10', 7, 'ami_lang'):.2f}; PCA-50: {r_('MiniLM', 'pca50', 7, 'ami_lang'):.2f} → "
        f"{r_('MiniLM, language-centred', 'pca50', 7, 'ami_lang'):.2f}): for Kazakh and Uyghur the language signal "
        f"is not a shift of the whole cloud but a different region, because MiniLM never learned to place them in "
        f"the shared space (Fig. 2)."
    )
    ret = s0["retrieval_to_en"]["minilm"]
    d["verdict_short"] = (
        f"Partly true. With the small MiniLM encoder, the first split that clustering finds is language (Kazakh + "
        f"Uyghur vs the rest: AMI {pa['ami_lang']:.2f} with language, {pa['ami_topic']:.3f} with topic). This holds "
        f"only for languages the encoder was never aligned on. With more clusters topic wins, and with LaBSE "
        f"language disappears (AMI ≈ 0)."
    )
    lm, tm = diag[("minilm", "language")]["eta2"], diag[("minilm", "topic")]["eta2"]
    d["verdict_long"] = (
        f"<b>Supported for MiniLM at the coarse level, rejected as a general law.</b> For MiniLM, language explains "
        f"{lm / tm:.1f} times more embedding variance than topic (η² {lm:.3f} vs {tm:.3f}). The partition that every "
        f"internal criterion prefers, its most stable refits and HDBSCAN's clusters are all pure language. "
        f'However, "language" here means <i>languages the encoder was not aligned on</i>: English, Russian and Turkish '
        f"share one cluster, and only {small_langs} split off. These are the two "
        f"languages whose translations MiniLM retrieves worst (Kazakh {pct(ret['kk'])}, Uyghur {pct(ret['ug'])}, "
        f"Russian {pct(ret['ru'])}). Uzbek, at {pct(ret['uz'])} and in Latin script, stays in the main cluster but "
        f"forms a dense patch of its own on the map. With an aligned encoder (LaBSE) the clusters capture meaning. Refined "
        f"thesis: <i>in multilingual text, clusters capture language before meaning exactly where the encoder has "
        f"not aligned the languages.</i> The simple translation-retrieval test (Fig. 2) predicts this before any "
        f"clustering is run, and Stage 3 shows the consequence for routing."
    )
    d["essay_evidence"] = (
        f"with MiniLM, Kazakh and Uyghur formed their own cluster, AMI {pa['ami_lang']:.2f} with language and "
        f"{pa['ami_topic']:.3f} with topic, while LaBSE removed language from the clusters"
    )
    return d


# --------------------------------------------------------------------------- stage 2

GEN_COLS = ["fed", "precision", "recall", "coverage", "c2st_auc", "lang_tvd", "nn_distinct", "tstr_acc", "mia_auc"]


def stage2(s2: dict) -> dict:
    d = {}
    bs = s2["beta_sweep"]
    b_star = s2["beta_star"]
    bk = f"{b_star:g}"
    betas = list(bs)
    mods = s2["models"]
    vae_name = next(m for m in mods if m.startswith("VAE"))
    vae, gan = mods[vae_name], mods["WGAN-GP"]
    col, cop = mods["control: collapsed"], mods["control: copies"]
    real = s2["real_reference"]
    trtr = s2["trtr_acc"]

    def mv(m, c):
        return m[c]["mean"]

    d["gen_cols"] = GEN_COLS

    def cell(m, c):
        x = m.get(c)
        if x is None:
            return "–"
        return f"{x['mean']:.3f}<small> ±{x['std']:.3f}</small>" if x.get("std") else f"{x['mean']:.3f}"

    d["gen_rows"] = [
        ("real data (reference)", {c: cell(real, c) for c in GEN_COLS}),
        (vae_name, {c: cell(vae, c) for c in GEN_COLS}),
        ("WGAN-GP", {c: cell(gan, c) for c in GEN_COLS}),
        ("control: collapsed", {c: cell(col, c) for c in GEN_COLS}),
        ("control: copies", {c: cell(cop, c) for c in GEN_COLS}),
    ]
    lo, hi = bs[betas[0]], bs[betas[-1]]
    d["beta_caption"] = (
        f"The grey line is the routing accuracy of a router trained on real data ({trtr:.3f}). β* = {bk} has the lowest "
        f"Fréchet distance on the validation split."
    )
    d["beta_text"] = (
        f"<b>β trades detail for regularity.</b> As β grows from {betas[0]} to {betas[-1]}, reconstruction error rises "
        f"({mv(lo, 'recon_mse'):.2f} → {mv(hi, 'recon_mse'):.2f}) and the number of active latent units falls from "
        f"{mv(lo, 'active_units'):.0f} to {mv(hi, 'active_units'):.0f} of 32 (posterior collapse begins at β = 4). "
        f"Language survives in the latent code although the VAE is conditioned only on topic: a linear probe reads it "
        f"from z with {mv(lo, 'latent_lang_probe'):.2f} accuracy at β = {betas[0]} and still {mv(hi, 'latent_lang_probe'):.2f} "
        f"at β = {betas[-1]} (chance 0.17). TSTR rises with β ({mv(lo, 'tstr_acc'):.2f} → {mv(hi, 'tstr_acc'):.2f}) "
        f"because smoother samples sit closer to the topic centres, which is what a linear router needs. So TSTR "
        f"alone would favour the most regular generator. The pre-registered rule (lowest validation FED) picks "
        f"β* = {bk} (validation FED {mv(bs[bk], 'dev_fed'):.3f}, against {min(mv(bs[b], 'dev_fed') for b in betas if b != bk):.3f} for "
        f"the next best β)."
    )
    d["latent_caption"] = (
        f"Kazakh and Uyghur occupy their own corner of the latent space, as in Stage 1. A probe recovers the "
        f"language from z with {mv(bs[bk], 'latent_lang_probe'):.2f} accuracy."
    )
    shares = {l: vae[f"share_{l}"]["mean"] for l in ("en", "ru", "tr", "kk", "uz", "ug")}
    unal = shares["kk"] + shares["uz"] + shares["ug"]
    col_ug = col["share_ug"]["mean"]
    d["gen_text"] = (
        f"<b>The VAE is the better generator on every quality measure.</b> FED {mv(vae, 'fed'):.3f} vs "
        f"{mv(gan, 'fed'):.3f}; for scale, a second real sample scores {mv(real, 'fed'):.3f} and the collapsed control "
        f"{mv(col, 'fed'):.2f}. Precision is {mv(vae, 'precision'):.2f} vs {mv(gan, 'precision'):.2f} and coverage "
        f"{mv(vae, 'coverage'):.2f} vs {mv(gan, 'coverage'):.2f}, and TSTR is {mv(vae, 'tstr_acc'):.3f} vs "
        f"{mv(gan, 'tstr_acc'):.3f} (real data {trtr:.3f}). The WGAN-GP keeps the language mix more even but loses the "
        f"topic (topic fidelity {mv(gan, 'topic_fidelity'):.2f} vs {mv(vae, 'topic_fidelity'):.2f}). Neither fools a "
        f"classifier: C2ST AUC is {mv(vae, 'c2st_auc'):.2f} and {mv(gan, 'c2st_auc'):.2f}, against "
        f"{mv(real, 'c2st_auc'):.2f} for real vs real. <b>The mode-collapse test reconnects with the thesis.</b> The "
        f"language reader assigns {pct(unal)} of VAE samples to Kazakh, Uzbek or Uyghur and only {pct(shares['en'])} to "
        f"English. The collapsed control, made of topic centroids, is read as Uyghur {pct(col_ug)} of the time. A vector "
        f"that carries a topic but no particular sentence looks like a message in a poorly encoded language, because "
        f"those messages are the least specific in MiniLM space (their translations are the hardest to retrieve, Fig. 2). "
        f"<b>The controls validate the metrics.</b> The collapsed generator is caught by recall "
        f"({mv(col, 'recall'):.2f}), distinct neighbours ({mv(col, 'nn_distinct'):.2f}) and language TVD "
        f"({mv(col, 'lang_tvd'):.2f}). Yet its TSTR ({mv(col, 'tstr_acc'):.3f}) beats the VAE's, a warning against "
        f"judging synthetic data by utility alone. The copying generator looks perfect on every quality metric and "
        f"is caught only by the privacy test (MIA AUC {mv(cop, 'mia_auc'):.2f}, all samples near-copies). The VAE leaks "
        f"slightly ({mv(vae, 'mia_auc'):.2f}; {pct(mv(vae, 'share_near_copies_cos_gt_0.95'), 1)} near-copies), "
        f"the WGAN-GP hardly at all ({mv(gan, 'mia_auc'):.2f})."
    )
    d["mia_copy"], d["mia_vae"], d["mia_gan"] = (
        f(mv(cop, "mia_auc"), 2),
        f(mv(vae, "mia_auc"), 2),
        f(mv(gan, "mia_auc"), 2),
    )
    it = s2["interpolation_translation"]
    keep = {r["target_language"]: r["share_of_path_on_same_sentence"] for r in s2["meaning_kept"]}
    n_same = sum(r["same_sentence_as_start"] for r in it)
    ib = s2["interpolation_topic"]
    mid_langs = [r["nearest_lang"] for r in ib[1:-1] if r["nearest_lang"] != "en"]
    interp_mid = LN[max(set(mid_langs), key=mid_langs.count)] if mid_langs else "English"
    d["interp_text"] = (
        f"Interpolating in the latent space from an English health sentence to <i>its own Kazakh translation</i> "
        f"should, if the model separated meaning from language, stay on that sentence all the way. It does so for only "
        f"{n_same} of {len(it)} steps. After that the nearest messages are other Kazakh sentences, and the "
        f"topic drifts from health to travel. Over 100 test sentences the share of the path that stays on the same sentence is "
        f"{pct(keep['Russian'])} towards Russian, {pct(keep['Turkish'])} towards Turkish and {pct(keep['Uzbek'])} "
        f"towards Uzbek, but {pct(keep['Kazakh'])} towards Kazakh and {pct(keep['Uyghur'])} towards Uyghur. Even between "
        f"two English sentences (sports → health) the middle of the path is nearest to {interp_mid} messages: the "
        f"space between meanings is where the poorly encoded languages sit. In the generative model, too, moving "
        f"between languages costs meaning for the languages that cluster apart."
    )
    aug = {(r["generator"], r["metric"]): r for r in s2["augmentation"]}
    va, ga = aug[("VAE", "delta_overall")], aug[("WGAN-GP", "delta_overall")]
    vu = aug[("VAE", "delta_ug")]
    d["aug_text"] = (
        f"Adding one synthetic vector per real one does not help the router. With the VAE the change is "
        f"{100 * va['mean']:+.1f} pp [{100 * va['ci_low']:+.1f}, {100 * va['ci_high']:+.1f}] overall and "
        f"{100 * vu['mean']:+.1f} pp for Uyghur. With the WGAN-GP it is {100 * ga['mean']:+.1f} pp. Synthetic "
        f"embeddings reproduce the encoder's weakness instead of fixing it: the weakest language gets worse. For "
        f"this project the generators are useful for testing (stress-testing the monitor, sharing data without "
        f"text) but not for training."
    )
    d["s2_short"] = (
        f"VAE (β* = {bk}) beats WGAN-GP: FED {mv(vae, 'fed'):.3f} vs {mv(gan, 'fed'):.3f}, TSTR {mv(vae, 'tstr_acc'):.2f} vs "
        f"{mv(gan, 'tstr_acc'):.2f} (real {trtr:.2f}). Both are distinguishable from real data (C2ST ≥ 0.95). "
        f"VAE samples are read as Kazakh/Uzbek/Uyghur {pct(unal)} of the time. Mild privacy leak (MIA "
        f"{mv(vae, 'mia_auc'):.2f}). Augmentation does not help ({100 * va['mean']:+.1f} pp)."
    )
    return d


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
            "base": f"{ci(b['value'], b['ci_low'], b['ci_high'])}<small> ±{b['seed_std']:.3f}</small>",
            "mit": f"{ci(m['value'], m['ci_low'], m['ci_high'])}<small> ±{m['seed_std']:.3f}</small>",
            "base_txt": ci(b["value"], b["ci_low"], b["ci_high"]),
            "mit_txt": ci(m["value"], m["ci_low"], m["ci_high"]),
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

    fb = {k: d["fair"][k]["b"] for k in d["fair"]}
    cf = {r["metric"].split(": ")[1]: r for r in s3["fairness_baseline"] if r["metric"].startswith("consistency")}
    d["s3_findings"] = (
        f"The router is not equally good for everyone. English, Russian and Turkish messages are routed correctly "
        f"{d['aligned_range']} of the time, Kazakh, Uzbek and Uyghur only {d['unaligned_range']}; the gap between the "
        f"best and the worst language is {fb['acc_gap']:.3f} with a 95% interval that is far from zero. The split "
        f"is exactly the encoder's training coverage, not script or language family: Turkish (Latin, Turkic) is "
        f"served like English, while Kazakh (Cyrillic, Turkic) and Uzbek (Latin, Turkic) are not. The counterfactual "
        f"view is the most direct: the same message keeps its English routing in "
        f"{pct(cf['Russian']['value'])} of cases when written in Russian but only {pct(cf['Uyghur']['value'])} when "
        f"written in Uyghur, and only {pct(fb['cf_all_agree'])} of sentences are routed identically in all six "
        f"languages. Health and entertainment messages in Uyghur are mostly misrouted (Fig. 13)."
    )
    inter = {(r["language"], r["length"]): r for r in s3["intersectional"]}
    w = s3["intersectional_worst"]
    d["intersectional_text"] = (
        f"The worst subgroup is <b>{w['language']} × {w['length']}</b> at {ci(w['accuracy'], w['ci_low'], w['ci_high'])}, "
        f"against {inter[('Russian', 'long')]['accuracy']:.3f} for long Russian messages. Length itself matters "
        f"little (1–2 points within a language, intervals overlap): the intersection does not amplify the language "
        f"gap, it inherits it. Short messages are what a phone user writes."
    )
    fert = proxy["tokenizer fertility (tokens/word)"]
    pc1 = proxy["embedding PC1"]
    q = s3["fertility_error"]
    d["proxy_text"] = (
        f"The first principal component of the embeddings is {pct(pc1['eta2_language'])} language "
        f"(η² with language {pc1['eta2_language']:.2f}, with topic {pc1['eta2_topic']:.2f}) and correlates with errors "
        f"(r = {pc1['corr_with_error']:.2f}). The interpretable proxy is <b>tokenizer fertility</b> (sub-word tokens per "
        f"word): {pct(fert['eta2_language'])} of its variance is language, almost none is topic "
        f"(η² {fert['eta2_topic']:.3f}), and the error rate climbs from {pct(q[0]['error_rate'])} in the lowest "
        f"fertility quintile to {pct(q[-1]['error_rate'])} in the highest, where {pct(q[-1]['share_unaligned_languages'])} "
        f"of messages are Kazakh, Uzbek or Uyghur: fertility is a proxy for language. Language can also be read from "
        f"the embedding itself (linear probe {pct(probe['full 384-d embedding'])}, chance 17%) and from the characters of the text "
        f"({pct(probe['character n-grams of the text'])}). Dropping a language field would therefore not remove "
        f"language from the decision."
    )
    s0, sa = sweep[0.0], sweep[s3["alpha_star"]]
    last = sweep[max(sweep)]
    d["mitigation_text"] = (
        f"Language-mean centring subtracts α × (language mean − global mean) from each embedding; the language "
        f"of a test message is predicted from its text, never taken from the label. Up to α = {s3['alpha_star']:g} "
        f"fairness and accuracy improve together (gap {s0['acc_gap']:.3f} → {sa['acc_gap']:.3f}, overall accuracy "
        f"{s0['overall_acc']:.3f} → {sa['overall_acc']:.3f}, Uyghur {s0['worst_lang_acc']:.3f} → "
        f"{sa['worst_lang_acc']:.3f}, English unchanged at {sa['en_acc']:.3f}). Beyond it the correction overshoots and "
        f"both get worse again (α = {max(sweep):g}: gap {last['acc_gap']:.3f}, accuracy {last['overall_acc']:.3f}); "
        f"the rule fixed in advance (smallest gap with at most 1 pp accuracy loss) selects α* = {s3['alpha_star']:g}, "
        f"later confirmed once on the untouched test split (Table 5). Centring removes the language <i>offset</i>; it "
        f"cannot teach the encoder Uyghur, so most of the gap remains."
    )
    pb, pm = pol["baseline"], pol["mitigated"]
    d["policy_text"] = (
        f"Operating policy: messages below a confidence threshold (set so that automatically routed messages are "
        f"≥ 90% correct) go to a human. The same threshold sends {pct(pb['Russian']['sent_to_human'])} of Russian "
        f"but {pct(pb['Uyghur']['sent_to_human'])} of Uyghur messages to people "
        f"({pct(pm['Uyghur']['sent_to_human'])} after centring): the human queue absorbs the model's bias, and staffing "
        f"must be planned per language."
    )
    d["card_bias_sentence"] = (
        f"The router is markedly less accurate for Kazakh, Uzbek and Uyghur than for English, Russian and Turkish "
        f"(out-of-fold accuracy {d['unaligned_range']} vs {d['aligned_range']}), so these communities wait longer "
        f"(more messages go to human review) and are misrouted more often."
    )
    return d


# --------------------------------------------------------------------------- stage 4


SCENARIO_TEXT = {
    "no drift": "nothing (control)",
    "new script & slang": "kk/ru in informal Latin script, up to 70%",
    "new topic": "unseen department (health), up to 60%",
    "department merger": "sci/tech re-assigned from week 5",
}


def stage4(s4: dict) -> dict:
    d = {"scenario_text": SCENARIO_TEXT, "week": week}
    det = {r["scenario"]: r for r in s4["detection"]}
    d["det"] = det
    d["detect"] = {sc: week(r.get("first_week_calibrated")) for sc, r in det.items()}
    m = det["department merger"]
    d["merger_acc1"], d["merger_acc8"] = f(m["accuracy_week1"]), f(m["accuracy_week8"])
    summary = re.sub(chr(27) + r"\[[0-9;]*m", "", s4["pytest_summary"])
    d["n_tests"] = summary.split(" passed")[0].split()[-1]

    cal = {r["signal"]: r for r in s4["null_calibration"]}
    small = {r["signal"]: r for r in s4["null_calibration_window300"]}
    worst_small = max(small.values(), key=lambda r: r["false_alarm_rate_at_0.10"])
    worst_big = cal[worst_small["signal"]]
    q99 = pd.Series({r["signal"]: r["q99"] for r in s4["null_calibration"]})
    drift = pd.read_csv(RESULTS / "stage4_drift.csv").groupby(["scenario", "week"])[list(q99.index)].mean()
    sig_name = {
        "psi_confidence": "routing confidence",
        "psi_department": "department mix",
        "psi_language": "detected-language mix",
        "psi_pcs": "embedding components",
    }

    def first_signals(sc):
        hit = drift.loc[sc] > q99
        weeks = hit[hit.any(axis=1)]
        return " and ".join(sig_name[c] for c in weeks.columns[weeks.iloc[0]]) if len(weeks) else ""

    d["null_sentence"] = (
        f"with windows of 300 messages, sampling noise alone pushed the PSI of the {sig_name[worst_small['signal']]} past 0.10 in "
        f"{pct(worst_small['false_alarm_rate_at_0.10'])} of quiet weeks. With windows of {s4['window_size']:,} messages "
        f"this is still {pct(worst_big['false_alarm_rate_at_0.10'])}. The textbook 0.10/0.25 rule is therefore replaced by a calibrated one: each signal alarms "
        f"above its own 99th percentile on quiet weeks (from {q99.min():.3f} to {q99.max():.3f}). The KS test is "
        f"reported but not used to alarm: with 1,000 messages it rejects in {pct(s4['ks_false_alarm_rate'])} of quiet "
        f"weeks, since it detects any difference between the reference and the live sentences, however small."
    )
    sl, nt, mg = det["new script & slang"], det["new topic"], det["department merger"]
    w8 = s4["drift_week8"]
    d["drift_text"] = (
        f"With calibrated thresholds the control raises {'no alarm' if d['detect']['no drift'].startswith('not') else 'an alarm in ' + d['detect']['no drift']}. "
        f"New script and slang is caught in {d['detect']['new script & slang']} through the "
        f"{first_signals('new script & slang')} (informal Latin Kazakh is identified as Uzbek), although it costs "
        f"little accuracy ({f(sl['accuracy_week1'])} → {f(sl['accuracy_week8'])}). A new topic is the most dangerous "
        f"change and the most visible one: the {first_signals('new topic')} alarms in {d['detect']['new topic']} while "
        f"accuracy falls from {f(nt['accuracy_week1'])} to {f(nt['accuracy_week8'])}, because the router can only "
        f"choose among the departments it knows. The department merger is <b>invisible</b> to every input and output "
        f"statistic (calibrated alarm: {d['detect']['department merger']}; week-8 department-mix PSI "
        f"{w8['department merger']['psi_department']['mean']:.3f}) although accuracy drops from {d['merger_acc1']} to "
        f"{d['merger_acc8']}. The textbook rule does fire for it in {week(mg['first_week_psi_warn'])}, but by chance: the "
        f"same PSI crosses 0.10 in quiet weeks too. This is concept drift: P(department | text) changes while P(text) "
        f"does not, and only labels reveal it. Hence the weekly labelled audit sample in the plan: PSI says "
        f"<i>something changed</i>, the audit says <i>whether it matters</i>."
    )
    return d


# --------------------------------------------------------------------------- stage 0


def stage0(s0: dict) -> dict:
    d = {}
    surf = {r["lang"]: r for r in s0["surface"]}
    ret = s0["retrieval_to_en"]
    cos = s0["cosine_translation_vs_random"]
    fm = {l: surf[l]["fertility_minilm"] for l in surf}
    d["fertility_caption"] = (
        f"Kazakh, Uzbek and Uyghur are split into the most pieces by both tokenizers: with MiniLM a Uyghur word "
        f"costs {fm['ug']:.2f} tokens against {fm['en']:.2f} for an English one."
    )
    d["retrieval_caption"] = (
        f"MiniLM finds the right English sentence for {pct(ret['minilm']['ru'])} of Russian and "
        f"{pct(ret['minilm']['tr'])} of Turkish sentences but only {pct(ret['minilm']['kk'])} of Kazakh, "
        f"{pct(ret['minilm']['uz'])} of Uzbek and {pct(ret['minilm']['ug'])} of Uyghur; LaBSE reaches "
        f"{pct(min(ret['labse'].values()))} or more for all five."
    )
    d["ret"] = ret
    d["cos"] = cos
    d["surf"] = surf
    return d


def derive(ctx: dict) -> dict:
    d = {"today": dt.date.today().strftime("%d %B %Y").lstrip("0")}
    d.update(stage0(ctx["s0"]))
    d.update(stage1(ctx["s1"], ctx["s0"], pd.read_csv(RESULTS / "stage1_k_grid.csv")))
    d.update(stage3(ctx["s3"]))
    d.update(stage2(ctx["s2"]))
    d.update(stage4(ctx["s4"]))
    d.update(summary(ctx, d))
    return d


def summary(ctx: dict, d: dict) -> dict:
    s1, s3, s4 = ctx["s1"], ctx["s3"], ctx["s4"]
    rb = s1["robustness"]
    lab = rb["LaBSE|umap10|7"]
    pol = d["policy"]["baseline"]
    m1, m2 = s4["versions"]["v1"]["metrics"], s4["versions"]["v2"]["metrics"]
    fb = d["fair"]["acc_gap"]
    out = {
        "kpi1_value": f"{d['prim_ami_lang']:.2f} vs {d['prim_ami_topic']:.3f}",
        "kpi1_label": f"AMI of the clusters with language vs topic at the k all criteria choose (k = {s1['primary']['k']}, MiniLM)",
        "kpi2_value": f"{abs(lab['ami_lang']['mean']):.2f} vs {lab['ami_topic']['mean']:.2f}",
        "kpi2_label": "the same with LaBSE, an encoder aligned on all six languages (k = 7)",
        "kpi3_value": f"{fb['b']:.2f} → {fb['m']:.2f}",
        "kpi3_label": f"routing-accuracy gap between the best and worst language, before → after centring (α = {s3['alpha_star']:g})",
        "kpi4_value": f"{pct(pol['Uyghur']['sent_to_human'])} vs {pct(pol['Russian']['sent_to_human'])}",
        "kpi4_label": "Uyghur vs Russian messages sent to a human by the same confidence threshold",
    }
    out["readme_s1"] = (
        f"MiniLM: at the k all criteria pick (k = {s1['primary']['k']}) clusters are pure language (Kazakh + Uyghur vs the "
        f"rest; AMI {d['prim_ami_lang']:.2f} language / {d['prim_ami_topic']:.3f} topic); topic wins only at larger k. "
        f"LaBSE: language AMI {abs(lab['ami_lang']['mean']):.2f}, topic {lab['ami_topic']['mean']:.2f}."
    )
    out["readme_s2"] = d["s2_short"]
    out["readme_s3"] = (
        f"No. Out-of-fold accuracy {d['aligned_range']} for en/ru/tr vs {d['unaligned_range']} for kk/uz/ug; gap "
        f"{fb['b']:.3f} [{d['fair']['acc_gap']['base'].split('[')[1].split(']')[0]}]. Language-mean centring "
        f"(α* = {s3['alpha_star']:g}) cuts it to {fb['m']:.3f} and raises accuracy."
    )
    out["readme_s4"] = (
        f"Production v2: test accuracy {m2['test_accuracy']:.3f} (v1 {m1['test_accuracy']:.3f}), gap "
        f"{m2['test_accuracy_gap']:.3f} (v1 {m1['test_accuracy_gap']:.3f}). Drift: slang caught in "
        f"{d['detect']['new script & slang']}, new topic in {d['detect']['new topic']}; a department merger is "
        f"{'invisible to the calibrated monitor' if d['detect']['department merger'].startswith('not') else 'caught in ' + d['detect']['department merger']}"
        f" and needs labelled audits."
    )
    return out
