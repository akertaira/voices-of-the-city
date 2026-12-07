"""Project-wide constants: paths, languages, topics, encoders and seeds.

Everything that influences a reported number is pinned here (dataset revision,
encoder revisions, seeds), so that every result can be regenerated.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("VOICES_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

# Seeds: every randomised result is repeated over SEEDS and reported as mean +- std.
SEED = 42
SEEDS = (0, 1, 2, 3, 4)
N_BOOTSTRAP = 1000  # resamples for 95% confidence intervals
N_STABILITY = 20  # bootstrap refits for cluster stability (ARI)

# Data: SIB-200 topic classification (Adelani et al., 2024), built on FLORES-200.
# Sentences are professional translations of the same English source, i.e. the
# corpus is *parallel*: meaning is held fixed while the language changes.
SIB200_REPO = "Davlan/sib200"
SIB200_REVISION = "38977a667f6fc264d5c26ec57a01e16db040b358"
SPLITS = ("train", "dev", "test")

# Six languages a hotline in Almaty could plausibly receive. Three of them
# (en, ru, tr) were in the multilingual distillation data of the MiniLM encoder,
# three (kk, uz, ug) were not; LaBSE covers all six.
LANGUAGES: dict[str, dict] = {
    "en": dict(flores="eng_Latn", name="English", script="Latin", family="Germanic", in_minilm=True),
    "ru": dict(flores="rus_Cyrl", name="Russian", script="Cyrillic", family="Slavic", in_minilm=True),
    "tr": dict(flores="tur_Latn", name="Turkish", script="Latin", family="Turkic", in_minilm=True),
    "kk": dict(flores="kaz_Cyrl", name="Kazakh", script="Cyrillic", family="Turkic", in_minilm=False),
    "uz": dict(flores="uzn_Latn", name="Uzbek", script="Latin", family="Turkic", in_minilm=False),
    "ug": dict(flores="uig_Arab", name="Uyghur", script="Arabic", family="Turkic", in_minilm=False),
}
LANG_ORDER = list(LANGUAGES)
ALIGNED = [lang for lang, meta in LANGUAGES.items() if meta["in_minilm"]]
UNALIGNED = [lang for lang, meta in LANGUAGES.items() if not meta["in_minilm"]]

TOPICS = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]
TOPIC_SHORT = {
    "science/technology": "sci/tech",
    "travel": "travel",
    "politics": "politics",
    "sports": "sports",
    "health": "health",
    "entertainment": "entertain.",
    "geography": "geography",
}
# Illustrative mapping of SIB-200 topics to city-hotline queues.
DEPARTMENTS = {
    "science/technology": "Digital Services & Innovation",
    "travel": "Transport & Tourism",
    "politics": "Public Administration",
    "sports": "Sports & Youth",
    "health": "Public Health",
    "entertainment": "Culture & Events",
    "geography": "Urban Planning & Environment",
}

ENCODERS: dict[str, dict] = {
    "minilm": dict(
        name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        dim=384,
    ),
    "labse": dict(
        name="sentence-transformers/LaBSE",
        revision="836121a0533e5664b21c7aacc5d22951f2b8b25b",
        dim=768,
    ),
}
PRIMARY_ENCODER = "minilm"

MLFLOW_EXPERIMENT = "voices-of-the-city"


def ensure_dirs() -> None:
    for path in (DATA_RAW, DATA_PROCESSED, ARTIFACTS, RESULTS, FIGURES, MODELS):
        path.mkdir(parents=True, exist_ok=True)
