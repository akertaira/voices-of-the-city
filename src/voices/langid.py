"""Language identification from the message text (character n-grams).

The router works on sentence embeddings, but the language of a message is identified from its text.
A multilingual encoder maps translations close together, so for the languages it was aligned on
(English, Russian, Turkish) the embedding hardly says which language a message is written in: a linear
probe on MiniLM embeddings confuses these three about half of the time (notebook 03). Character
n-grams are almost perfect on clean text and fail in an informative way on transliterated text
(Kazakh typed in Latin letters looks like Uzbek), which the drift monitor uses (notebook 04).
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def make_langid(c: float = 10.0) -> Pipeline:
    """TF-IDF over character 1-3-grams (inside word boundaries) + multinomial logistic regression."""
    return Pipeline(
        [
            (
                "chars",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(1, 3),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=50_000,
                    dtype="float32",
                ),
            ),
            ("clf", LogisticRegression(C=c, max_iter=3000)),
        ]
    )
