"""Non-AI baseline: a hand-built sentiment lexicon with negation handling.

This is the "reasonable thing you would do without machine learning". It is a
deterministic rule, not a learned model: count how many words in a review
appear on a published list of positive words and how many appear on a list of
negative words, flip the sign of any opinion word sitting inside a negation
window, and call the review positive if the net score is >= 0.

Lexicon: Hu & Liu (2004), "Mining and Summarizing Customer Reviews", KDD.
  https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html
2,006 positive and 4,783 negative English opinion words, including common
misspellings. We vendor the two word lists in ./lexicon so the baseline is
reproducible without a network call.

Two refinements over naive word counting, both added because the naive version
was visibly broken on reviews containing "not good" / "no redeeming qualities":
  * NEGATION_WINDOW: an opinion word within 3 tokens after a negator has its
    polarity reversed.
  * Negative words are given weight NEG_WEIGHT, tuned on the TRAINING half
    only (see tune_threshold below). Reviewers use more positive vocabulary
    than negative vocabulary even when panning a film, so an unweighted count
    is biased toward predicting "positive".
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from config import LEXICON_DIR, RESULTS_DIR

NEGATORS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "cannot", "cant", "can't", "won't", "wont", "don't", "dont", "doesn't",
    "doesnt", "didn't", "didnt", "isn't", "isnt", "wasn't", "wasnt", "aren't",
    "arent", "weren't", "werent", "hardly", "barely", "scarcely", "without",
    "lacks", "lacking",
}
NEGATION_WINDOW = 3
_TOKEN = re.compile(r"[a-z']+")


@lru_cache(maxsize=1)
def load_lexicon() -> tuple[frozenset[str], frozenset[str]]:
    """Read the two vendored word lists, skipping their ';' comment headers."""
    def read(name: str) -> frozenset[str]:
        path = LEXICON_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Missing lexicon file {path}")
        words = {
            line.strip().lower()
            for line in path.read_text(encoding="latin-1").splitlines()
            if line.strip() and not line.startswith(";")
        }
        if len(words) < 500:
            raise RuntimeError(f"{path} looks truncated ({len(words)} words)")
        return frozenset(words)

    return read("positive-words.txt"), read("negative-words.txt")


def score_review(text: str, neg_weight: float = 1.0) -> float:
    """Net sentiment score. Positive means the rule leans 'positive'."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    pos_words, neg_words = load_lexicon()
    tokens = _TOKEN.findall(text.lower())

    score = 0.0
    negate_until = -1
    for i, tok in enumerate(tokens):
        if tok in NEGATORS:
            negate_until = i + NEGATION_WINDOW
            continue
        if tok in pos_words:
            value = 1.0
        elif tok in neg_words:
            value = -neg_weight
        else:
            continue
        if i <= negate_until:
            value = -value
        score += value
    return score


def predict(texts, neg_weight: float = 1.0, threshold: float = 0.0) -> np.ndarray:
    scores = np.array([score_review(t, neg_weight) for t in texts], dtype=float)
    return (scores >= threshold).astype(int)


def decision_scores(texts, neg_weight: float = 1.0) -> np.ndarray:
    """Continuous scores, so the baseline can get an ROC curve like the models."""
    return np.array([score_review(t, neg_weight) for t in texts], dtype=float)


def tune(X_train, y_train) -> dict:
    """Pick neg_weight and threshold on the TRAINING half only.

    Giving the rule this much tuning is deliberate: we want the comparison
    against the learned models to be a fair fight, not a straw man.
    """
    best = {"neg_weight": 1.0, "threshold": 0.0, "accuracy": -1.0}
    for neg_weight in (1.0, 1.25, 1.5, 1.75, 2.0):
        scores = decision_scores(X_train, neg_weight)
        for threshold in np.arange(-3.0, 3.01, 0.5):
            acc = float(((scores >= threshold).astype(int) == y_train).mean())
            if acc > best["accuracy"]:
                best = {
                    "neg_weight": float(neg_weight),
                    "threshold": float(threshold),
                    "accuracy": acc,
                }
    return best


if __name__ == "__main__":
    from data import load_split

    pos, neg = load_lexicon()
    print(f"Lexicon: {len(pos):,} positive words, {len(neg):,} negative words")

    X_train, y_train = load_split("train")
    best = tune(X_train, y_train)
    print(f"Tuned on train: neg_weight={best['neg_weight']}, "
          f"threshold={best['threshold']}, train accuracy={best['accuracy']:.4f}")
    (RESULTS_DIR / "baseline_params.json").write_text(json.dumps(best, indent=2))
