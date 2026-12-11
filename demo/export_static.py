"""Assemble a static (browser-only) Hugging Face Space in ./space_static.

The router, the language-mean centring and the character n-gram language identifier are exported
to JSON and re-implemented in demo/static/router.js; the sentence encoder runs in the browser via
transformers.js (ONNX export of the same MiniLM). Static Spaces need no paid hardware.

python demo/export_static.py            # writes space_static/ and space_static/check_cases.json
node demo/static/check.mjs              # compares the JS port with the Python service
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "space_static"
STATIC = ROOT / "demo" / "static"

CHECK_TEXTS = [
    "The national football team won the championship final on penalties.",
    "Сборная по футболу выиграла финал чемпионата по пенальти.",
    "Футболдан ұлттық құрама чемпионат финалында пенальти сериясында жеңді.",
    "Futboldan ulttyq qurama chempionat finalynda penalti seriyasynda zhengdi.",
    "Doctors say the new vaccine should be given before the winter season.",
    "Врачи говорят, что новую вакцину нужно сделать до начала зимнего сезона.",
    "Дәрігерлер жаңа вакцинаны қыс маусымы басталғанға дейін салу керек дейді.",
    "Milliy futbol jamoasi chempionat finalida penaltilar seriyasida g'alaba qozondi.",
    "Milli futbol takımı şampiyonluk finalini penaltılarla kazandı.",
    "دوختۇرلار يېڭى ۋاكسىنىنى قىش پەسلىدىن بۇرۇن ئېلىش كېرەك دەيدۇ.",
    "The new metro line will connect the airport with the city centre next year.",
    "Parliament passed the new budget after a long debate.",
]

README = """---
title: Voices of the City
emoji: 🏙️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

Routes a citizen message (en, ru, tr, kk, uz, ug) to a city department and flags uncertain cases
for human review. Runs entirely in the browser: the multilingual MiniLM encoder through
transformers.js, the logistic-regression router, language-mean centring (model v2) and the
character n-gram language identifier exported from the trained scikit-learn models.
Research prototype trained on SIB-200 (CC BY-SA 4.0); see MODEL_CARD.md.
Source: https://github.com/akertaira/voices-of-the-city
"""


def r(a, nd: int = 6) -> list:
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def export_version(model_dir: Path) -> dict:
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    router = joblib.load(model_dir / "router.joblib")
    langid = joblib.load(model_dir / "langid.joblib")
    vec, clf = langid.named_steps["chars"], langid.named_steps["clf"]
    assert list(router.classes_) == list(range(len(meta["topics"])))
    assert list(clf.classes_) == list(range(len(meta["languages"])))
    assert vec.analyzer == "char_wb" and vec.lowercase and vec.sublinear_tf and vec.norm == "l2"
    vocab = sorted(vec.vocabulary_.items(), key=lambda kv: kv[1])
    alpha = float(meta.get("centering_alpha", 0.0))
    out = {
        "version": meta["version"],
        "topics": meta["topics"],
        "departments": meta["departments"],
        "languages": meta["languages"],
        "alpha": alpha,
        "review_threshold": meta["review_threshold"],
        "language_confidence_threshold": meta.get("language_confidence_threshold", 0.5),
        "router": {"coef": r(router.coef_), "intercept": r(router.intercept_)},
        "langid": {
            "ngram_range": list(vec.ngram_range),
            "vocab": [k for k, _ in vocab],
            "idf": r(vec.idf_),
            "coef": r(clf.coef_, 5),
            "intercept": r(clf.intercept_),
        },
    }
    if alpha:
        out["lang_means"] = r(np.load(model_dir / "lang_means.npy"))
        out["global_mean"] = r(np.load(model_dir / "global_mean.npy"))
    return out


def check_cases() -> list[dict]:
    """Reference answers of the Python service (both versions) plus raw embeddings."""
    from voices.api.service import RouterService

    cases = []
    services = {v: RouterService(ROOT / "models" / f"router-{v}") for v in ("v1", "v2")}
    emb = services["v2"].encoder.encode(CHECK_TEXTS)
    for i, text in enumerate(CHECK_TEXTS):
        case = {"text": text, "embedding": r(emb[i])}
        for v, svc in services.items():
            out = svc.predict(text)
            case[v] = {
                "topic": out["topic"],
                "confidence": out["confidence"],
                "language": out["detected_language"],
                "language_confidence": out["language_confidence"],
                "needs_human_review": out["needs_human_review"],
            }
        cases.append(case)
    return cases


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "models").mkdir(parents=True)
    registry = json.loads((ROOT / "models" / "registry.json").read_text(encoding="utf-8"))
    for v in registry["versions"]:
        data = export_version(ROOT / "models" / f"router-{v}")
        (OUT / "models" / f"{v}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (OUT / "models" / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    for name in ("index.html", "router.js", "app.js"):
        shutil.copy(STATIC / name, OUT / name)
    shutil.copy(ROOT / "MODEL_CARD.md", OUT / "MODEL_CARD.md")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / "check_cases.json").write_text(json.dumps(check_cases(), ensure_ascii=False), encoding="utf-8")
    print(f"Static Space assembled in {OUT}")


if __name__ == "__main__":
    main()
