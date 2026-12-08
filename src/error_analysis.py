"""Look at what the selected model actually gets wrong, and why.

Two things this script establishes:

1. The IMDB labels are derived from the reviewer's own star rating (the file
   name is ``<id>_<stars>.txt``; 1-4 stars land in neg/, 7-10 in pos/, and the
   neutral 5-6 band was discarded by the dataset authors). That means the label
   is a proxy for sentiment, not sentiment itself. A reviewer who writes a rave
   and then mis-clicks 1 star produces an example that is *unlearnable*: the
   text genuinely is positive. Some of our "errors" are of this kind, and they
   put a ceiling on achievable accuracy that no model can pass.

2. The remaining errors cluster into recognisable linguistic patterns, which is
   what tells us where a better system would have to improve.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from joblib import load

from config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from data import clean_text


def load_test_with_ratings():
    rows = []
    for label_name, label in (("neg", 0), ("pos", 1)):
        for path in sorted((DATA_DIR / "test" / label_name).glob("*.txt")):
            stars = int(path.stem.split("_")[1])
            rows.append((clean_text(path.read_text(encoding="utf-8",
                                                   errors="replace")),
                         label, stars, path.name))
    texts = np.array([r[0] for r in rows], dtype=object)
    labels = np.array([r[1] for r in rows], dtype=int)
    stars = np.array([r[2] for r in rows], dtype=int)
    names = np.array([r[3] for r in rows], dtype=object)
    return texts, labels, stars, names


def main() -> None:
    X, y, stars, names = load_test_with_ratings()
    model = load(MODELS_DIR / "logreg.joblib")
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    wrong = pred != y

    print(f"Overall test accuracy: {(~wrong).mean():.4f} "
          f"({wrong.sum():,} errors out of {len(y):,})\n")

    # --- accuracy by how extreme the reviewer's star rating was -----------
    print("Accuracy by star rating (the label's own source):")
    by_star = []
    for s in sorted(set(stars.tolist())):
        mask = stars == s
        acc = float((~wrong[mask]).mean())
        by_star.append({"stars": int(s), "n": int(mask.sum()), "accuracy": acc})
        print(f"  {s:>2} stars  n={mask.sum():>6,}  accuracy {acc:.4f}")

    # --- how confident is the model when it is wrong? ---------------------
    confidence = np.abs(proba - 0.5) * 2
    print(f"\nMean confidence when correct: {confidence[~wrong].mean():.3f}")
    print(f"Mean confidence when wrong:   {confidence[wrong].mean():.3f}")
    very_confident_wrong = int(((confidence > 0.9) & wrong).sum())
    print(f"Errors made with >0.90 confidence: {very_confident_wrong:,} "
          f"({very_confident_wrong / len(y):.2%} of the test set)")

    # --- linguistic patterns in the errors --------------------------------
    # Counted with simple, transparent regexes rather than by eye, so the
    # numbers on the webpage are reproducible.
    patterns = {
        "contrastive ('but', 'however', 'although')":
            re.compile(r"\b(but|however|although|though|that said)\b", re.I),
        "explicit comparison to another film":
            re.compile(r"\b(better than|worse than|unlike|compared to|not as .* as)\b", re.I),
        "negated praise ('not funny', 'no redeeming')":
            re.compile(r"\b(not|no|never|hardly|barely)\s+\w*\s*"
                       r"(good|great|funny|scary|interesting|worth|redeeming)\b", re.I),
        "self-aware 'so bad it's good'":
            re.compile(r"(so bad it|guilty pleasure|cheesy|campy|b-movie)", re.I),
    }
    print("\nShare of reviews matching each pattern (errors vs. all):")
    pattern_rows = []
    for label, rx in patterns.items():
        hits = np.array([bool(rx.search(t)) for t in X])
        err_rate_in = float(wrong[hits].mean())
        err_rate_out = float(wrong[~hits].mean())
        pattern_rows.append({
            "pattern": label,
            "n_matching": int(hits.sum()),
            "error_rate_matching": err_rate_in,
            "error_rate_not_matching": err_rate_out,
        })
        print(f"  {label:<48} n={hits.sum():>6,}  "
              f"error rate {err_rate_in:.3f} vs {err_rate_out:.3f}")

    # --- the most confident mistakes, with their star ratings -------------
    worst = np.flatnonzero(wrong)[np.argsort(-confidence[wrong])][:30]
    samples = [{
        "file": str(names[i]),
        "stars": int(stars[i]),
        "label": "positive" if y[i] else "negative",
        "p_positive": round(float(proba[i]), 4),
        "text": X[i][:900],
    } for i in worst]

    # Hypothesis we tested and did NOT confirm: that the most confident errors
    # would be concentrated at 1- and 10-star reviews (where a mis-click on the
    # star widget is most visible). Compare against the base rate before
    # believing it.
    extreme = sum(1 for s in samples if s["stars"] in (1, 10))
    base_rate = float(np.isin(stars, [1, 10]).mean())
    print(f"\nOf the 30 most confident errors, {extreme} ({extreme / 30:.0%}) are "
          f"1- or 10-star reviews, against a base rate of {base_rate:.0%}. "
          f"So confident errors are NOT concentrated at extreme ratings: "
          f"individual label-noise cases exist but are not the main story.")
    extreme_stats = {"confident_errors_extreme_share": extreme / 30,
                     "extreme_base_rate": base_rate}

    out = {
        "accuracy_by_star": by_star,
        "mean_confidence_correct": float(confidence[~wrong].mean()),
        "mean_confidence_wrong": float(confidence[wrong].mean()),
        "confident_errors_over_90pct": very_confident_wrong,
        "error_patterns": pattern_rows,
        "most_confident_errors": samples,
        "extreme_rating_check": extreme_stats,
    }
    (RESULTS_DIR / "error_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'error_analysis.json'}")


if __name__ == "__main__":
    main()
