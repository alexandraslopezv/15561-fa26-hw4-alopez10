"""Robustness and correctness tests.

Run with:  python -m pytest tests/ -v     (from the project root)

These are not accuracy tests -- accuracy is measured in evaluate.py on held-out
data. These check that the pipeline behaves sanely on inputs a real deployment
would actually receive, and that the evaluation code itself is not lying.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import pytest
except ImportError:  # no third-party packages required to run this suite
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _minipytest as pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import baseline  # noqa: E402
from data import clean_text  # noqa: E402
from evaluate import mcnemar  # noqa: E402
from predict import PredictionError, predict_many, predict_one  # noqa: E402


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [None, 42, 3.14, ["a review"], {"text": "x"}, b"bytes"])
def test_non_string_input_rejected(bad):
    with pytest.raises(PredictionError):
        predict_one(bad)


@pytest.mark.parametrize("bad", ["", "   ", "\n\t  \n", "<br /><br />", "<p></p>"])
def test_empty_or_markup_only_input_rejected(bad):
    with pytest.raises(PredictionError, match="empty"):
        predict_one(bad)


def test_too_short_input_rejected():
    with pytest.raises(PredictionError, match="at least"):
        predict_one("good film")


def test_oversized_input_rejected():
    with pytest.raises(PredictionError, match="limit"):
        predict_one("great movie " * 40_000)


def test_non_english_input_rejected():
    with pytest.raises(PredictionError, match="English"):
        predict_one("これは映画のレビューではありません。日本語のテキストです。")


def test_gibberish_rejected_not_silently_scored():
    with pytest.raises(PredictionError, match="vocabulary"):
        predict_one("zxqwv plkjhg mnbvcx qwertyu asdfghj zxcvbnm")


# --------------------------------------------------------------------------
# Batch behaviour: one bad item must not kill the batch
# --------------------------------------------------------------------------
def test_batch_isolates_failures():
    results = predict_many([
        "An absolutely wonderful film with a stunning, heartfelt performance.",
        None,
        "A dreary and painfully boring waste of two hours of my life.",
        "",
    ])
    assert [r["ok"] for r in results] == [True, False, True, False]
    assert results[0]["label"] == "positive"
    assert results[2]["label"] == "negative"
    assert all("error" in r for r in results if not r["ok"])


# --------------------------------------------------------------------------
# Sanity of the model's actual behaviour
# --------------------------------------------------------------------------
def test_clear_sentiment_is_classified_correctly():
    pos = predict_one(
        "One of the finest films I have ever seen. The direction is masterful, "
        "the script is razor sharp and the lead performance is extraordinary. "
        "I would happily watch it again tomorrow and recommend it to anyone."
    )
    neg = predict_one(
        "A complete waste of time. The plot makes no sense, the dialogue is "
        "wooden and lifeless, and the whole thing drags on far too long. "
        "I regret every minute I spent watching this dull mess."
    )
    assert pos.label == "positive" and pos.probability_positive > 0.8
    assert neg.label == "negative" and neg.probability_positive < 0.2


def test_output_schema_is_wellformed():
    p = predict_one(
        "A charming and thoughtful little film that earns its emotional ending."
    )
    assert p.label in {"positive", "negative"}
    assert 0.0 <= p.probability_positive <= 1.0
    assert 0.0 <= p.confidence <= 1.0
    assert isinstance(p.reliable, bool)
    assert isinstance(p.warnings, list)


def test_markup_is_stripped_before_scoring():
    plain = "A beautiful and moving film that I enjoyed enormously from start to end."
    marked = f"<br /><b>{plain}</b>&nbsp;<i></i>"
    assert clean_text(marked) == clean_text(plain)
    assert predict_one(marked).probability_positive == pytest.approx(
        predict_one(plain).probability_positive, abs=1e-9)


def test_low_confidence_is_flagged_for_human_review():
    ambiguous = (
        "It has some good moments and some bad ones. The acting is fine in "
        "places and weak in others. I neither loved it nor hated it, and I "
        "doubt I will remember much about it in a week or so from now."
    )
    p = predict_one(ambiguous)
    if p.confidence < 0.65:
        assert any("human" in w for w in p.warnings)
        assert p.reliable is False


# --------------------------------------------------------------------------
# The baseline must be a real baseline, not a broken one
# --------------------------------------------------------------------------
def test_baseline_handles_negation():
    assert baseline.score_review("this film was good") > 0
    assert baseline.score_review("this film was not good") < 0


def test_baseline_rejects_non_string():
    with pytest.raises(TypeError):
        baseline.score_review(123)


def test_baseline_lexicon_loaded_fully():
    pos, neg = baseline.load_lexicon()
    assert len(pos) > 1_500 and len(neg) > 4_000
    assert "excellent" in pos and "terrible" in neg


# --------------------------------------------------------------------------
# The evaluation code itself
# --------------------------------------------------------------------------
def test_mcnemar_identical_systems_gives_no_significance():
    y = np.array([0, 1, 0, 1, 1, 0])
    pred = np.array([0, 1, 1, 1, 0, 0])
    result = mcnemar(y, pred, pred)
    assert result["n01"] == 0 and result["n10"] == 0
    assert result["p_value"] == 1.0


def test_mcnemar_detects_a_one_sided_difference():
    y = np.zeros(200, dtype=int)
    good = np.zeros(200, dtype=int)          # perfect
    bad = np.ones(200, dtype=int)            # always wrong
    result = mcnemar(y, good, bad)
    assert result["n01"] == 200 and result["n10"] == 0
    assert result["p_value"] < 0.001
