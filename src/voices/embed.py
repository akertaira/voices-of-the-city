"""Sentence embeddings with pinned multilingual encoders, cached on disk."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from .config import DATA_PROCESSED, ENCODERS


@lru_cache(maxsize=2)
def load_encoder(key: str):
    """Load a SentenceTransformer at the revision pinned in config (CPU)."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(max(1, torch.get_num_threads()))
    spec = ENCODERS[key]
    return SentenceTransformer(spec["name"], revision=spec["revision"], device="cpu")


def _cache_key(texts: Sequence[str], key: str) -> str:
    h = hashlib.sha1()
    h.update(ENCODERS[key]["revision"].encode())
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embed_texts(texts: Sequence[str], key: str = "minilm", batch_size: int = 64, cache: bool = True) -> np.ndarray:
    """Encode texts into L2-normalised float32 vectors; results are cached by content hash."""
    texts = list(texts)
    path = DATA_PROCESSED / f"emb_{key}_{_cache_key(texts, key)}.npy"
    if cache and path.exists():
        return np.load(path)
    model = load_encoder(key)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)
    if cache:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
    return emb


@lru_cache(maxsize=2)
def tokenizer_for(key: str):
    """The encoder's tokenizer alone (same pinned revision), without loading the weights."""
    from transformers import AutoTokenizer

    spec = ENCODERS[key]
    return AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"])
