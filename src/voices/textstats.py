"""Surface statistics of messages: script, length and tokenizer fertility."""

from __future__ import annotations

import numpy as np
import pandas as pd


def script_of(text: str) -> str:
    """Dominant writing system of a string (Latin, Cyrillic, Arabic or Other)."""
    counts = {"Latin": 0, "Cyrillic": 0, "Arabic": 0}
    for ch in text:
        cp = ord(ch)
        if ch.isascii() and ch.isalpha() or 0x00C0 <= cp <= 0x024F:
            counts["Latin"] += 1
        elif 0x0400 <= cp <= 0x04FF or 0x0500 <= cp <= 0x052F:
            counts["Cyrillic"] += 1
        elif 0x0600 <= cp <= 0x06FF or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
            counts["Arabic"] += 1
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "Other"


def add_text_stats(df: pd.DataFrame, tokenizer=None) -> pd.DataFrame:
    """Add n_chars, n_words, script and, given a tokenizer, n_tokens and fertility (tokens per word)."""
    out = df.copy()
    out["n_chars"] = out["text"].str.len()
    out["n_words"] = out["text"].str.split().map(len)
    out["script"] = out["text"].map(script_of)
    if tokenizer is not None:
        enc = tokenizer(list(out["text"]), add_special_tokens=False)["input_ids"]
        out["n_tokens"] = [len(ids) for ids in enc]
        unk = tokenizer.unk_token_id
        out["unk_rate"] = [np.mean([i == unk for i in ids]) if ids else 0.0 for ids in enc]
        out["fertility"] = out["n_tokens"] / out["n_words"].clip(lower=1)
    return out
