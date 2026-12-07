"""Download and assemble the SIB-200 corpus for the six study languages.

The resulting table has one row per (sentence id, language). Because SIB-200 is
built on FLORES-200, every sentence id has a professional translation in every
language and the same topic label in all of them.
"""

from __future__ import annotations

import csv
import re
import unicodedata

import pandas as pd

from .config import DATA_PROCESSED, DATA_RAW, LANG_ORDER, LANGUAGES, SIB200_REPO, SIB200_REVISION, SPLITS, TOPICS

# Zero-width characters that FLORES occasionally carries (e.g. U+200B inside Kazakh text).
# U+200C (ZWNJ) is kept on purpose: it is orthographically meaningful in Arabic-script languages.
_ZERO_WIDTH = re.compile("[​⁠﻿]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Unicode NFC, drop zero-width spaces, collapse whitespace."""
    text = unicodedata.normalize("NFC", str(text))
    text = _ZERO_WIDTH.sub("", text)
    return _SPACES.sub(" ", text).strip()


def download_sib200(force: bool = False) -> None:
    """Fetch train/dev/test TSV files for the study languages at a pinned revision."""
    from huggingface_hub import hf_hub_download

    target = DATA_RAW / "sib200"
    for meta in LANGUAGES.values():
        for split in SPLITS:
            rel = f"data/{meta['flores']}/{split}.tsv"
            if (target / rel).exists() and not force:
                continue
            hf_hub_download(
                repo_id=SIB200_REPO,
                repo_type="dataset",
                filename=rel,
                revision=SIB200_REVISION,
                local_dir=target,
            )


def load_corpus(download: bool = True) -> pd.DataFrame:
    """Return the parallel corpus as a tidy DataFrame.

    Columns: uid, index_id, lang, split, topic, text. Rows are sorted by split,
    sentence id and language so that the row order is deterministic.
    """
    if download:
        download_sib200()
    frames = []
    for lang, meta in LANGUAGES.items():
        for split in SPLITS:
            path = DATA_RAW / "sib200" / "data" / meta["flores"] / f"{split}.tsv"
            part = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype={"index_id": int}, encoding="utf-8")
            part = part.rename(columns={"category": "topic"})
            part["lang"] = lang
            part["split"] = split
            frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].map(clean_text)
    _validate(df)

    df["lang"] = pd.Categorical(df["lang"], categories=LANG_ORDER, ordered=True)
    df["split"] = pd.Categorical(df["split"], categories=list(SPLITS), ordered=True)
    df = df.sort_values(["split", "index_id", "lang"]).reset_index(drop=True)
    df["lang"] = df["lang"].astype(str)
    df["split"] = df["split"].astype(str)
    df.insert(0, "uid", df["lang"] + "-" + df["index_id"].astype(str))
    return df[["uid", "index_id", "lang", "split", "topic", "text"]]


def _validate(df: pd.DataFrame) -> None:
    """Check the parallel structure the whole study relies on."""
    unknown = set(df["topic"]) - set(TOPICS)
    if unknown:
        raise ValueError(f"unexpected topics: {unknown}")
    for split, part in df.groupby("split"):
        ids = {lang: set(g["index_id"]) for lang, g in part.groupby("lang")}
        reference = ids[LANG_ORDER[0]]
        for lang, s in ids.items():
            if s != reference:
                raise ValueError(f"sentence ids differ between en and {lang} in split {split}")
    n_topics = df.groupby("index_id")["topic"].nunique()
    if (n_topics > 1).any():
        raise ValueError("a sentence id carries different topics across languages")
    if df["text"].str.len().eq(0).any():
        raise ValueError("empty text after cleaning")


def english_lookup(df: pd.DataFrame) -> dict[int, str]:
    """Map sentence id -> English text (used to describe clusters in any language)."""
    en = df[df["lang"] == "en"]
    return dict(zip(en["index_id"], en["text"], strict=True))


def save_corpus(df: pd.DataFrame) -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PROCESSED / "corpus.csv", index=False, encoding="utf-8")
