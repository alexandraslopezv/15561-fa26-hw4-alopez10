"""The single evaluation on the held-out test half.

This is the only file that loads `test`. Model choice and all hyper-parameters
were fixed in train.py using cross-validation inside the training half, and the
rule baseline was tuned on the training half too, so every number below is an
estimate of out-of-sample performance.

Reported per system:
  accuracy                 -- defensible here ONLY because the test half is
                              exactly 50/50, so chance is 50% and accuracy is
                              not inflated by a dominant class.
  precision / recall / F1   -- reported for the positive class, and macro-
                              averaged, so an asymmetric failure mode shows up.
  ROC-AUC                  -- threshold-free ranking quality.
  average precision        -- area under the precision-recall curve.
  Brier score / calibration -- do the predicted probabilities mean anything?
  McNemar's test           -- is the gap between two systems bigger than
                              sampling noise on these same 25,000 reviews?
"""
from __future__ import annotations

import json
import math

import numpy as np
from joblib import load
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

import baseline
from config import MODELS_DIR, RESULTS_DIR
from data import load_split


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact-ish McNemar test on the discordant pairs of two systems."""
    a_right, b_right = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(a_right & ~b_right))   # a right, b wrong
    n10 = int(np.sum(~a_right & b_right))   # a wrong, b right
    n = n01 + n10
    if n == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0}
    # continuity-corrected chi-square with 1 d.o.f.
    stat = (abs(n01 - n10) - 1) ** 2 / n
    p = math.erfc(math.sqrt(stat / 2))
    return {"n01": n01, "n10": n10, "statistic": round(stat, 2),
            "p_value": float(f"{p:.3g}")}


def metric_block(y_true, y_pred, scores, probabilities=None) -> dict:
    block = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_pos": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_pos": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if probabilities is not None:
        block["brier_score"] = float(brier_score_loss(y_true, probabilities))
    return block


def confidence_curve(y_true, probabilities, steps=21) -> dict:
    """Accuracy if the system only answers when it is confident.

    A deployed moderation or triage system does not have to answer every case.
    This asks: if we route the least-confident share to a human, how good is
    what is left? It is the main operational reason to prefer a model that
    outputs probabilities over one that only outputs a label.
    """
    confidence = np.abs(probabilities - 0.5) * 2
    out = {"min_confidence": [], "coverage": [], "accuracy": []}
    correct = (probabilities >= 0.5).astype(int) == y_true
    for threshold in np.linspace(0.0, 0.95, steps):
        keep = confidence >= threshold
        if keep.sum() < 50:
            break
        out["min_confidence"].append(round(float(threshold), 3))
        out["coverage"].append(float(keep.mean()))
        out["accuracy"].append(float(correct[keep].mean()))
    return out


def main() -> None:
    X_test, y_test = load_split("test")
    X_train, y_train = load_split("train")
    print(f"Held-out test half: {len(y_test):,} reviews "
          f"({y_test.mean():.1%} positive)\n")

    systems: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}
    curves: dict[str, dict] = {}

    # ---- non-AI baseline -------------------------------------------------
    params = json.loads((RESULTS_DIR / "baseline_params.json").read_text())
    scores = baseline.decision_scores(X_test, params["neg_weight"])
    pred = (scores >= params["threshold"]).astype(int)
    systems["lexicon_baseline"] = metric_block(y_test, pred, scores)
    systems["lexicon_baseline"]["params"] = params
    predictions["lexicon_baseline"] = pred
    fpr, tpr, _ = roc_curve(y_test, scores)
    curves["lexicon_baseline"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    # ---- learned models --------------------------------------------------
    for name in ("logreg", "naive_bayes"):
        model = load(MODELS_DIR / f"{name}.joblib")
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        systems[name] = metric_block(y_test, pred, proba, probabilities=proba)
        predictions[name] = pred
        fpr, tpr, _ = roc_curve(y_test, proba)
        curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        if name == "logreg":
            systems[name]["confidence_curve"] = confidence_curve(y_test, proba)
            precision, recall, _ = precision_recall_curve(y_test, proba)
            curves[name]["precision"] = precision.tolist()
            curves[name]["recall"] = recall.tolist()
            np.save(RESULTS_DIR / "logreg_test_proba.npy", proba)

    for name, block in systems.items():
        print(f"{name:<18} acc {block['accuracy']:.4f}  "
              f"F1 {block['f1_pos']:.4f}  AUC {block['roc_auc']:.4f}")

    # ---- is the difference real? ----------------------------------------
    comparisons = {
        "logreg_vs_lexicon": mcnemar(y_test, predictions["logreg"],
                                     predictions["lexicon_baseline"]),
        "logreg_vs_naive_bayes": mcnemar(y_test, predictions["logreg"],
                                         predictions["naive_bayes"]),
    }
    print()
    for label, res in comparisons.items():
        print(f"McNemar {label}: n01={res['n01']}, n10={res['n10']}, "
              f"chi2={res['statistic']}, p={res['p_value']}")

    # ---- where the winner still fails ------------------------------------
    model = load(MODELS_DIR / "logreg.joblib")
    proba = model.predict_proba(X_test)[:, 1]
    wrong = np.flatnonzero((proba >= 0.5).astype(int) != y_test)
    confidence = np.abs(proba[wrong] - 0.5)
    worst = wrong[np.argsort(-confidence)][:25]
    errors = [
        {
            "true_label": "positive" if y_test[i] else "negative",
            "predicted_probability_positive": round(float(proba[i]), 4),
            "length_words": len(X_test[i].split()),
            "text": X_test[i][:1200],
        }
        for i in worst
    ]
    (RESULTS_DIR / "confident_errors.json").write_text(json.dumps(errors, indent=2))

    # error rate by review length -- a fairness/robustness slice
    lengths = np.array([len(t.split()) for t in X_test])
    bins = [(0, 75), (75, 150), (150, 300), (300, 10_000)]
    by_length = []
    for lo, hi in bins:
        mask = (lengths >= lo) & (lengths < hi)
        by_length.append({
            "bucket": f"{lo}-{hi if hi < 10_000 else '+'} words",
            "n": int(mask.sum()),
            "logreg_accuracy": float(accuracy_score(y_test[mask],
                                                    predictions["logreg"][mask])),
            "lexicon_accuracy": float(accuracy_score(
                y_test[mask], predictions["lexicon_baseline"][mask])),
        })
    print("\nAccuracy by review length:")
    for row in by_length:
        print(f"  {row['bucket']:<14} n={row['n']:>6,}  "
              f"logreg {row['logreg_accuracy']:.3f}  "
              f"lexicon {row['lexicon_accuracy']:.3f}")

    report = {
        "test_set": {"n": int(len(y_test)), "positive_rate": float(y_test.mean()),
                     "source": "aclImdb official test split, untouched until now"},
        "systems": systems,
        "significance": comparisons,
        "accuracy_by_length": by_length,
    }
    (RESULTS_DIR / "test_results.json").write_text(json.dumps(report, indent=2))
    (RESULTS_DIR / "roc_curves.json").write_text(json.dumps(curves))
    print(f"\nWrote {RESULTS_DIR / 'test_results.json'}")
    print("\n" + classification_report(y_test, predictions["logreg"],
                                       target_names=["negative", "positive"],
                                       digits=4))


if __name__ == "__main__":
    main()
