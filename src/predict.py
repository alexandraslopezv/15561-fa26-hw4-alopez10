"""Prediction interface with explicit handling of unexpected input.

A classifier that returns a confident label for an empty string, a stray
integer, or a 200,000-word paste is worse than useless in production: it fails
silently. This module wraps the trained pipeline in a validation layer that
either returns a well-formed result or raises a specific, catchable error, and
it flags inputs that are technically processable but outside the range the
model was trained on (so a caller can route them to a human instead).

Usage:
    python src/predict.py "the film was a tedious slog"
    echo "loved every minute" | python src/predict.py -
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache

from joblib import load

from config import MODELS_DIR
from data import clean_text

MIN_WORDS = 3           # below this there is not enough signal to be meaningful
MAX_CHARS = 200_000     # guards against a pathological paste exhausting memory
LOW_CONFIDENCE = 0.65    # below this we recommend human review


class PredictionError(ValueError):
    """Raised when an input cannot be scored at all."""


@dataclass
class Prediction:
    label: str
    probability_positive: float
    confidence: float
    reliable: bool
    warnings: list[str]


@lru_cache(maxsize=1)
def _model():
    path = MODELS_DIR / "logreg.joblib"
    if not path.exists():
        raise PredictionError(
            f"No trained model at {path}. Run `python src/train.py` first."
        )
    return load(path)


def predict_one(raw) -> Prediction:
    """Score a single review. Raises PredictionError on unusable input."""
    if raw is None:
        raise PredictionError("input is None")
    if not isinstance(raw, str):
        raise PredictionError(
            f"input must be a string, got {type(raw).__name__}"
        )
    if len(raw) > MAX_CHARS:
        raise PredictionError(
            f"input is {len(raw):,} characters; limit is {MAX_CHARS:,}"
        )

    text = clean_text(raw)
    if not text:
        raise PredictionError("input is empty after removing markup/whitespace")

    warnings: list[str] = []
    n_words = len(text.split())

    # Languages such as Japanese and Chinese are not space-delimited, so a long
    # non-Latin string tokenises to one "word". Reporting that as "too short"
    # would be actively misleading, so diagnose the real problem instead.
    latin_letters = sum(ch.isascii() and ch.isalpha() for ch in text)
    if len(text) >= 20 and latin_letters / len(text) < 0.5:
        raise PredictionError(
            "input does not appear to be English text (less than half of it is "
            "Latin letters); this model was trained only on English reviews"
        )

    if n_words < MIN_WORDS:
        raise PredictionError(
            f"input has {n_words} word(s); need at least {MIN_WORDS}"
        )
    if n_words < 10:
        warnings.append(
            "very short input: the model was trained on reviews with a median "
            "of 173 words and is less reliable here"
        )

    # Out-of-vocabulary check: if almost nothing in the text was seen during
    # training (another language, pure emoji, keyboard mash), the TF-IDF vector
    # is near-empty and the model falls back to the class prior. Say so.
    vectoriser = _model()["tfidf"]
    vector = vectoriser.transform([text])
    if vector.nnz == 0:
        raise PredictionError(
            "no recognised English vocabulary in input; the model cannot score it"
        )
    coverage = vector.nnz / max(n_words, 1)
    if coverage < 0.15:
        warnings.append(
            f"only {coverage:.0%} of the input matched the training vocabulary; "
            "the text may not be an English film review"
        )

    probability = float(_model().predict_proba([text])[0, 1])
    confidence = abs(probability - 0.5) * 2
    if confidence < LOW_CONFIDENCE:
        warnings.append(
            "low confidence: recommend routing this review to a human"
        )

    return Prediction(
        label="positive" if probability >= 0.5 else "negative",
        probability_positive=round(probability, 4),
        confidence=round(confidence, 4),
        reliable=confidence >= LOW_CONFIDENCE and not any(
            w.startswith("only") or w.startswith("very short") for w in warnings),
        warnings=warnings,
    )


def predict_many(texts) -> list[dict]:
    """Score a batch. One bad item does not abort the rest."""
    results = []
    for i, text in enumerate(texts):
        try:
            results.append({"index": i, "ok": True, **asdict(predict_one(text))})
        except PredictionError as exc:
            results.append({"index": i, "ok": False, "error": str(exc)})
    return results


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    raw = sys.stdin.read() if argv[1] == "-" else argv[1]
    try:
        print(json.dumps(asdict(predict_one(raw)), indent=2))
        return 0
    except PredictionError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
