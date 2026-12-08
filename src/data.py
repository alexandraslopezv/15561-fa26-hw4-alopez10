"""Load the Stanford Large Movie Review Dataset (aclImdb).

Source: https://ai.stanford.edu/~amaas/data/sentiment/
Maas et al. (2011), "Learning Word Vectors for Sentiment Analysis", ACL.

The dataset ships with an OFFICIAL train/test split of 25,000 reviews each,
balanced 50/50 positive/negative. The authors constructed the split so that no
movie appears in both halves, which rules out the most obvious source of
leakage (a model memorising a film's name rather than learning sentiment).
We never merge and re-split: the official test half is held out untouched
until the single final evaluation in evaluate.py.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import numpy as np

from config import DATA_DIR, RANDOM_SEED

_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_text(raw: str) -> str:
    """Normalise one review.

    The raw files contain literal ``<br />`` tags and HTML entities. We strip
    markup and collapse whitespace but deliberately KEEP punctuation and case,
    because exclamation marks and ALL-CAPS carry sentiment and the vectoriser
    lowercases on its own terms.
    """
    if not isinstance(raw, str):
        raise TypeError(f"expected str, got {type(raw).__name__}")
    text = _BR.sub(" ", raw)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    return _WS.sub(" ", text).strip()


def _read_split(split_dir: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        folder = split_dir / label_name
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing {folder}. Run `python src/download_data.py` first."
            )
        for path in sorted(folder.glob("*.txt")):
            texts.append(clean_text(path.read_text(encoding="utf-8", errors="replace")))
            labels.append(label)
    if not texts:
        raise RuntimeError(f"No reviews found under {split_dir}")
    return texts, labels


def load_split(split: str, shuffle: bool = True):
    """Return (texts, labels) for ``train`` or ``test``.

    Files are read in a fixed sorted order and then shuffled with a fixed seed,
    so repeated runs produce byte-identical results.
    """
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    texts, labels = _read_split(DATA_DIR / split)
    X = np.array(texts, dtype=object)
    y = np.array(labels, dtype=int)
    if shuffle:
        rng = np.random.default_rng(RANDOM_SEED)
        order = rng.permutation(len(y))
        X, y = X[order], y[order]
    return X, y


if __name__ == "__main__":
    for split in ("train", "test"):
        X, y = load_split(split)
        print(f"{split}: {len(y):,} reviews, {y.mean():.1%} positive, "
              f"median length {int(np.median([len(t.split()) for t in X]))} words")
    sys.exit(0)
