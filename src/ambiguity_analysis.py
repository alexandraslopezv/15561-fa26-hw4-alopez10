"""Does the headline 90.7% overstate real-world performance?

The concern this script tests: aclImdb's labelled train/test sets EXCLUDE
reviews rated 5 and 6. The dataset's own README states it plainly --

    "In the labeled train/test sets, a negative review has a score <= 4 out
     of 10, and a positive review has a score >= 7 out of 10. Thus reviews
     with more neutral ratings are not included in the train/test sets."

So the 90.7% is measured on a deliberately polarised sample. Real review
streams contain the middle. If the model is much worse there, the headline
number flatters it.

We cannot measure accuracy on 5-6 star reviews directly: the only part of
aclImdb containing them is train/unsup, where all ratings are withheld (every
filename ends _0). So this script attacks the question three ways that do not
need those labels:

  1. BOUNDARY BAND. 4-star and 7-star reviews are the most ambiguous reviews
     that DO carry labels -- they sit directly against the excluded gap.
     Accuracy there is a defensible proxy, and a conservative one, for how the
     system would do on the 5-6 band.

  2. CONFIDENCE SHIFT ON A REALISTIC MIX. train/unsup contains reviews of
     every rating, with (per the README) an even split above and below 5. We
     cannot score accuracy on it, but we can compare the model's CONFIDENCE
     distribution against the polarised test set. More low-confidence cases on
     the realistic mix is direct evidence that the test set is easier than
     reality.

  3. SENSITIVITY. Given a share of neutral reviews in a real stream and an
     assumed accuracy on them, what does overall accuracy become? Reported as
     a table rather than one number, since the neutral share is unknown.

Crucially it also re-runs the AI-vs-non-AI comparison on the hard slice, to
check whether the project's main CONCLUSION survives even if the headline
number does not.
"""
from __future__ import annotations

import json

import numpy as np
from joblib import load

import baseline
from config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from data import clean_text
from error_analysis import load_test_with_ratings

BANDS = {
    "extreme (1 & 10 stars)": (1, 10),
    "strong (2 & 9 stars)": (2, 9),
    "moderate (3 & 8 stars)": (3, 8),
    "boundary (4 & 7 stars)": (4, 7),
}


def load_unsup(limit: int | None = None) -> np.ndarray:
    """The 50,000 unlabelled reviews -- the only part of aclImdb with 5s and 6s."""
    folder = DATA_DIR / "train" / "unsup"
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found; re-run src/download_data.py")
    paths = sorted(folder.glob("*.txt"))
    if limit:
        paths = paths[:limit]
    return np.array(
        [clean_text(p.read_text(encoding="utf-8", errors="replace")) for p in paths],
        dtype=object,
    )


def main() -> None:
    X, y, stars, _ = load_test_with_ratings()
    model = load(MODELS_DIR / "logreg.joblib")
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    confidence = np.abs(proba - 0.5) * 2

    params = json.loads((RESULTS_DIR / "baseline_params.json").read_text())
    lex_scores = baseline.decision_scores(X, params["neg_weight"])
    lex_pred = (lex_scores >= params["threshold"]).astype(int)

    report: dict = {}

    # ---- 1. how much of the headline comes from easy extremes? ----------
    print("1. ACCURACY BY DIFFICULTY BAND\n")
    print(f"   {'band':<26}{'n':>7}{'model':>9}{'rule':>8}{'gap':>8}{'conf':>8}")
    bands = []
    for label, (lo, hi) in BANDS.items():
        mask = np.isin(stars, [lo, hi])
        m_acc = float((pred[mask] == y[mask]).mean())
        l_acc = float((lex_pred[mask] == y[mask]).mean())
        row = {
            "band": label, "n": int(mask.sum()),
            "model_accuracy": m_acc, "lexicon_accuracy": l_acc,
            "gap": m_acc - l_acc,
            "mean_confidence": float(confidence[mask].mean()),
        }
        bands.append(row)
        print(f"   {label:<26}{mask.sum():>7,}{m_acc:>9.3f}{l_acc:>8.3f}"
              f"{m_acc - l_acc:>+8.3f}{confidence[mask].mean():>8.3f}")
    report["bands"] = bands

    overall = float((pred == y).mean())
    boundary = bands[-1]
    extreme = bands[0]
    print(f"\n   Headline (all bands):        {overall:.4f}")
    print(f"   Extremes only:               {extreme['model_accuracy']:.4f}")
    print(f"   Boundary only (4 & 7 stars): {boundary['model_accuracy']:.4f}")
    print(f"   => the headline sits {(overall - boundary['model_accuracy'])*100:.1f} "
          f"points above the hardest LABELLED slice.")

    # ---- 2. does the AI-vs-non-AI conclusion survive the hard slice? -----
    print("\n2. DOES THE MAIN CONCLUSION SURVIVE?\n")
    print(f"   Model beats rule by {extreme['gap']*100:>5.1f} pts on extremes")
    print(f"   Model beats rule by {boundary['gap']*100:>5.1f} pts on the boundary band")
    verdict = ("WIDENS" if boundary["gap"] > extreme["gap"] else "narrows")
    print(f"   => the advantage {verdict} on harder reviews.")
    report["conclusion_survives"] = bool(boundary["gap"] > 0)
    report["gap_extreme"] = extreme["gap"]
    report["gap_boundary"] = boundary["gap"]

    # ---- 3. confidence on a realistic mix that CONTAINS the middle -------
    print("\n3. CONFIDENCE ON A REALISTIC MIX (train/unsup, contains 5s and 6s)\n")
    X_unsup = load_unsup()
    p_unsup = model.predict_proba(X_unsup)[:, 1]
    c_unsup = np.abs(p_unsup - 0.5) * 2
    print(f"   polarised test set (n={len(X):,}):  mean confidence {confidence.mean():.3f}")
    print(f"   realistic mix     (n={len(X_unsup):,}):  mean confidence {c_unsup.mean():.3f}")
    rows = []
    for thr in (0.65, 0.50, 0.30):
        a = float((confidence < thr).mean())
        b = float((c_unsup < thr).mean())
        rows.append({"threshold": thr, "test_share": a, "unsup_share": b,
                     "relative_increase": (b - a) / a if a else None})
        print(f"   share below confidence {thr:.2f}:  test {a:>6.1%}   "
              f"realistic mix {b:>6.1%}   ({(b-a)/a:+.0%} relative)")
    report["confidence_shift"] = {
        "test_mean": float(confidence.mean()),
        "unsup_mean": float(c_unsup.mean()),
        "n_unsup": int(len(X_unsup)),
        "thresholds": rows,
    }

    # ---- 4. what would real-world accuracy be? --------------------------
    print("\n4. SENSITIVITY: accuracy if a real stream contains neutral reviews\n")
    acc_polar = overall
    print(f"   Assuming neutral reviews score like the 4/7-star band "
          f"({boundary['model_accuracy']:.3f}), or worse:\n")
    print(f"   {'neutral share':>14}" + "".join(
        f"{f'acc={a:.2f}':>12}" for a in (boundary["model_accuracy"], 0.75, 0.70, 0.65)))
    sens = []
    for share in (0.10, 0.20, 0.30, 0.40):
        line = f"   {share:>13.0%}"
        entry = {"neutral_share": share, "projected": {}}
        for a in (boundary["model_accuracy"], 0.75, 0.70, 0.65):
            proj = (1 - share) * acc_polar + share * a
            entry["projected"][f"{a:.3f}"] = proj
            line += f"{proj:>12.3f}"
        sens.append(entry)
        print(line)
    report["sensitivity"] = sens
    report["headline_accuracy"] = acc_polar

    (RESULTS_DIR / "ambiguity_analysis.json").write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'ambiguity_analysis.json'}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Follow-up: the confidence shift in step 3 came out near zero. That has TWO
# opposite explanations and they matter a great deal:
#
#   (a) genuinely ambiguous reviews are a SMALL share of a real stream, so the
#       headline is not badly inflated after all; or
#   (b) the model is just as confident on ambiguous reviews as on easy ones,
#       i.e. it is overconfident, and the abstention mechanism would NOT catch
#       the hard cases it is supposed to catch.
#
# These can be told apart. Within the labelled test set the model IS visibly
# less confident on 4/7-star reviews (0.636) than overall (0.753), so it does
# signal boundary difficulty when boundary reviews are present. That makes (b)
# unlikely and lets us estimate the ambiguous share directly: decompose the
# unlabelled set's confidence distribution as a mixture of the labelled set's
# "boundary" and "non-boundary" confidence distributions.
# ---------------------------------------------------------------------------

def mixture_estimate() -> None:
    import numpy as np
    from joblib import load

    from config import MODELS_DIR, RESULTS_DIR
    from error_analysis import load_test_with_ratings

    X, y, stars, _ = load_test_with_ratings()
    model = load(MODELS_DIR / "logreg.joblib")
    proba = model.predict_proba(X)[:, 1]
    conf = np.abs(proba - 0.5) * 2
    pred = (proba >= 0.5).astype(int)

    is_boundary = np.isin(stars, [4, 7])
    bins = np.linspace(0, 1, 26)

    h_bnd, _ = np.histogram(conf[is_boundary], bins=bins, density=False)
    h_non, _ = np.histogram(conf[~is_boundary], bins=bins, density=False)
    h_bnd = h_bnd / h_bnd.sum()
    h_non = h_non / h_non.sum()

    X_unsup = load_unsup()
    c_unsup = np.abs(model.predict_proba(X_unsup)[:, 1] - 0.5) * 2
    h_uns, _ = np.histogram(c_unsup, bins=bins, density=False)
    h_uns = h_uns / h_uns.sum()

    weights = np.linspace(0, 1, 1001)
    errors = [np.abs(w * h_bnd + (1 - w) * h_non - h_uns).sum() for w in weights]
    w_hat = float(weights[int(np.argmin(errors))])

    acc_bnd = float((pred[is_boundary] == y[is_boundary]).mean())
    acc_non = float((pred[~is_boundary] == y[~is_boundary]).mean())
    projected = w_hat * acc_bnd + (1 - w_hat) * acc_non

    print("\n5. HOW MUCH OF A REAL STREAM IS BOUNDARY-LIKE?\n")
    print("   Decomposing the unlabelled set's confidence distribution as a")
    print("   mixture of the labelled boundary / non-boundary distributions:\n")
    print(f"   estimated boundary-like share : {w_hat:.1%}")
    print(f"   accuracy on boundary reviews  : {acc_bnd:.3f}")
    print(f"   accuracy on non-boundary      : {acc_non:.3f}")
    print(f"   => projected accuracy on a realistic mix: {projected:.3f}")
    print(f"      (headline on the polarised test set:   {(pred == y).mean():.3f})")
    print(f"\n   Sanity check -- the model IS less confident on boundary reviews")
    print(f"   ({conf[is_boundary].mean():.3f}) than on the rest "
          f"({conf[~is_boundary].mean():.3f}), so it does signal this difficulty.")

    out = json.loads((RESULTS_DIR / "ambiguity_analysis.json").read_text())
    out["mixture"] = {
        "boundary_like_share": w_hat,
        "accuracy_boundary": acc_bnd,
        "accuracy_non_boundary": acc_non,
        "projected_realistic_accuracy": projected,
        "headline_accuracy": float((pred == y).mean()),
        "confidence_boundary": float(conf[is_boundary].mean()),
        "confidence_non_boundary": float(conf[~is_boundary].mean()),
    }
    (RESULTS_DIR / "ambiguity_analysis.json").write_text(json.dumps(out, indent=2))
