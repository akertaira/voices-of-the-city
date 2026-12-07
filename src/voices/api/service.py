"""Model loading and prediction logic, kept independent of FastAPI so it can be unit-tested."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np

DISCLAIMER = (
    "Automatic triage suggestion only. A human operator owns the final routing; "
    "emergencies must go to 112. Messages in Kazakh, Uzbek and Uyghur are routed less "
    "accurately than Russian, English and Turkish (see MODEL_CARD.md)."
)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class HashingEncoder:
    """Deterministic, dependency-free stand-in for the sentence encoder (tests and CI only)."""

    name = "hashing-test-encoder"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            padded = f"  {text.lower()}  "
            for j in range(len(padded) - 2):
                h = int.from_bytes(hashlib.md5(padded[j : j + 3].encode("utf-8")).digest()[:4], "little")
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        out[np.all(out == 0, axis=1), 0] = 1.0
        return _l2(out)


class SentenceEncoder:
    """The real multilingual encoder, loaded at the revision recorded in the model metadata."""

    def __init__(self, name: str, revision: str):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name, revision=revision, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ).astype(np.float32)


def resolve_model_dir(models_root: Path, version: str | None = None) -> Path:
    """Pick the model version: explicit argument > VOICES_MODEL_VERSION > registry 'production'."""
    version = version or os.environ.get("VOICES_MODEL_VERSION")
    if not version:
        registry = json.loads((models_root / "registry.json").read_text(encoding="utf-8"))
        version = registry["production"]
    path = models_root / f"router-{version}"
    if not path.exists():
        raise FileNotFoundError(f"model version {version!r} not found in {models_root}")
    return path


class RouterService:
    def __init__(self, model_dir: Path, encoder=None):
        self.model_dir = Path(model_dir)
        self.meta = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.router = joblib.load(self.model_dir / "router.joblib")
        self.langid = joblib.load(self.model_dir / "langid.joblib")
        self.topics: list[str] = self.meta["topics"]
        self.departments: dict[str, str] = self.meta["departments"]
        self.languages: list[str] = self.meta["languages"]
        self.alpha: float = float(self.meta.get("centering_alpha", 0.0))
        self.threshold: float = float(self.meta["review_threshold"])
        self.lang_threshold: float = float(self.meta.get("language_confidence_threshold", 0.5))
        if self.alpha:
            self.lang_means = np.load(self.model_dir / "lang_means.npy")
            self.global_mean = np.load(self.model_dir / "global_mean.npy")
        pca_path = self.model_dir / "monitor_pca.joblib"
        self.monitor_pca = joblib.load(pca_path) if pca_path.exists() else None
        if encoder is None:
            enc = self.meta["encoder"]
            encoder = SentenceEncoder(enc["name"], enc["revision"])
        self.encoder = encoder
        self.log_path = os.environ.get("VOICES_PREDICTION_LOG")
        # incident containment (README, rollback step 1): every message goes to a person, the API keeps answering
        self.human_only = os.environ.get("VOICES_HUMAN_ONLY") == "1"

    @classmethod
    def from_env(cls) -> RouterService:
        root = Path(os.environ.get("VOICES_MODELS_DIR", Path(__file__).resolve().parents[3] / "models"))
        model_dir = resolve_model_dir(root)
        encoder = HashingEncoder() if os.environ.get("VOICES_ENCODER") == "hashing" else None
        return cls(model_dir, encoder)

    @property
    def version(self) -> str:
        return self.meta["version"]

    def predict(self, text: str, language_hint: str | None = None) -> dict:
        x = self.encoder.encode([text])
        raw = x
        lang_proba = self.langid.predict_proba([text])[0]
        lang_idx = int(lang_proba.argmax())
        if language_hint is not None:
            lang_idx = self.languages.index(language_hint)
        if self.alpha:
            x = _l2(x - self.alpha * (self.lang_means[lang_idx] - self.global_mean))
        proba = self.router.predict_proba(x)[0]
        order = np.argsort(-proba)
        best = int(order[0])
        confidence = float(proba[best])
        lang_conf = float(lang_proba[lang_idx]) if language_hint is None else 1.0
        reasons = ["human-only mode is on (incident containment)"] if self.human_only else []
        if confidence < self.threshold:
            reasons.append(f"routing confidence {confidence:.2f} below threshold {self.threshold:.2f}")
        if lang_conf < self.lang_threshold:
            reasons.append("language not recognised with confidence (possible new script or slang)")
        topic = self.topics[best]
        result = {
            "department": self.departments[topic],
            "topic": topic,
            "confidence": confidence,
            "needs_human_review": bool(reasons),
            "review_reason": "; ".join(reasons) or None,
            "detected_language": self.languages[lang_idx],
            "language_confidence": lang_conf,
            "top3": [
                {
                    "topic": self.topics[i],
                    "department": self.departments[self.topics[i]],
                    "probability": float(proba[i]),
                }
                for i in order[:3]
            ],
            "model_version": self.version,
            "disclaimer": DISCLAIMER,
        }
        self._log(result, raw)
        return result

    def _log(self, result: dict, embedding: np.ndarray) -> None:
        """Append monitoring fields for offline drift checks: never the text, only 5 PCA scores."""
        if not self.log_path:
            return
        pcs = self.monitor_pca.transform(embedding)[0].round(4).tolist() if self.monitor_pca is not None else []
        record = {
            "ts": time.time(),
            "confidence": result["confidence"],
            "topic": result["topic"],
            "language": result["detected_language"],
            "language_confidence": result["language_confidence"],
            "pcs": pcs,
            "model_version": self.version,
        }
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
