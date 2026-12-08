"""Model selection on the TRAINING half only.

Everything in this file sees `train` and nothing else. Hyper-parameters are
chosen by 5-fold stratified cross-validation inside the 25,000 training
reviews. The official 25,000-review test half is not loaded here at all, so no
test information can leak into a modelling decision. evaluate.py runs the one
and only test-set evaluation.

Candidate models (both on the same TF-IDF features, so the comparison isolates
the classifier rather than the representation):

  Logistic Regression  -- learns one weight per n-gram by maximising likelihood,
      so it can discount a feature that is redundant given the others. Outputs
      calibrated probabilities, which we need for the confidence/abstention
      analysis. Slower to fit and needs regularisation tuning.

  Multinomial Naive Bayes -- closed-form counting, fits in under a second, and
      is known to be strong when training data is scarce. Its conditional
      independence assumption is plainly false for overlapping n-grams
      ("waste", "of time", "waste of time" are counted as independent
      evidence), which should cost it accuracy once data is plentiful.

A learning curve over training-set size tests exactly that tradeoff.
"""
from __future__ import annotations

import json
import time

import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR
from data import load_split

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


# For each tunable, which direction means "simpler / more regularised"?
#   logistic regression C: SMALLER C == stronger L2 penalty == simpler
#   Naive Bayes alpha:     LARGER alpha == more Laplace smoothing == simpler
SIMPLER_DIRECTION = {"clf__C": "min", "clf__alpha": "max"}


def one_se_choice(cv_results: dict, param: str) -> int:
    """Index of the most-regularised setting within 1 SE of the best score.

    Cross-validated accuracy for this problem is flat across a wide range of
    regularisation strengths, so picking the raw arg-max chases noise and can
    land on whatever value happens to sit at the edge of the grid. The
    one-standard-error rule (Hastie, Tibshirani & Friedman, *Elements of
    Statistical Learning*, s7.10) instead takes the simplest model whose score
    is statistically indistinguishable from the best one. For a penalised
    linear model, "simplest" means the smallest C (strongest penalty).
    """
    means = np.asarray(cv_results["mean_test_score"], dtype=float)
    stds = np.asarray(cv_results["std_test_score"], dtype=float)
    n_folds = CV.get_n_splits()
    best = int(means.argmax())
    cutoff = means[best] - stds[best] / np.sqrt(n_folds)
    values = np.asarray([p[param] for p in cv_results["params"]], dtype=float)
    eligible = np.flatnonzero(means >= cutoff)
    direction = SIMPLER_DIRECTION[param]
    pick = values[eligible].argmin() if direction == "min" else values[eligible].argmax()
    return int(eligible[pick])


def make_vectorizer() -> TfidfVectorizer:
    """Word 1- and 2-grams, sublinear tf, drop n-grams seen in < 2 documents.

    Bigrams matter here: "not funny" and "funny" must not be the same feature.
    min_df=2 removes the long tail of typos and proper nouns that would
    otherwise let the model memorise individual reviews.
    """
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def build_candidates() -> dict[str, tuple[Pipeline, dict]]:
    logreg = Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", LogisticRegression(max_iter=2000, solver="liblinear",
                                   random_state=RANDOM_SEED)),
    ])
    nb = Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", MultinomialNB()),
    ])
    return {
        "logreg": (logreg, {"clf__C": [0.5, 1.0, 4.0, 16.0, 64.0, 256.0]}),
        "naive_bayes": (nb, {"clf__alpha": [0.1, 0.3, 1.0, 3.0]}),
    }


def learning_curve(X, y, sizes=(250, 1000, 4000, 12000, 25000)) -> dict:
    """Accuracy vs. training-set size, 3-fold CV at each size, train data only."""
    rng = np.random.default_rng(RANDOM_SEED)
    curve: dict[str, list] = {"sizes": [], "logreg": [], "naive_bayes": []}
    for n in sizes:
        n = min(n, len(y))
        idx = rng.choice(len(y), size=n, replace=False)
        Xs, ys = X[idx], y[idx]
        curve["sizes"].append(int(n))
        for name in ("logreg", "naive_bayes"):
            pipe = build_candidates()[name][0]
            scores = cross_val_score(pipe, Xs, ys, cv=3, scoring="accuracy", n_jobs=-1)
            curve[name].append(float(scores.mean()))
            print(f"  n={n:>6,}  {name:<12} cv accuracy {scores.mean():.4f}")
    return curve


def main() -> None:
    X_train, y_train = load_split("train")
    print(f"Training half: {len(y_train):,} reviews "
          f"({y_train.mean():.1%} positive)\n")

    summary = {}
    for name, (pipe, grid) in build_candidates().items():
        t0 = time.time()
        search = GridSearchCV(pipe, grid, cv=CV, scoring="accuracy", n_jobs=-1,
                              refit=False)
        search.fit(X_train, y_train)
        param = next(iter(grid))
        chosen = one_se_choice(search.cv_results_, param)
        chosen_params = search.cv_results_["params"][chosen]
        pipe.set_params(**chosen_params)
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0
        n_features = len(pipe["tfidf"].vocabulary_)
        argmax = int(np.asarray(search.cv_results_["mean_test_score"]).argmax())
        print(f"{name}: arg-max {search.cv_results_['params'][argmax]} "
              f"({search.cv_results_['mean_test_score'][argmax]:.4f}) -> "
              f"1-SE choice {chosen_params} "
              f"({search.cv_results_['mean_test_score'][chosen]:.4f}), "
              f"{n_features:,} features, {elapsed:.1f}s")
        summary[name] = {
            "selected_params": {k: float(v) for k, v in chosen_params.items()},
            "selection_rule": "one-standard-error over 5-fold CV",
            "argmax_params": {k: float(v)
                              for k, v in search.cv_results_["params"][argmax].items()},
            "cv_accuracy_mean": float(search.cv_results_["mean_test_score"][chosen]),
            "cv_accuracy_std": float(search.cv_results_["std_test_score"][chosen]),
            "cv_accuracy_argmax": float(search.cv_results_["mean_test_score"][argmax]),
            "cv_grid": [
                {"params": {k: float(v) for k, v in p.items()},
                 "mean": float(m), "std": float(sd)}
                for p, m, sd in zip(search.cv_results_["params"],
                                    search.cv_results_["mean_test_score"],
                                    search.cv_results_["std_test_score"])
            ],
            "n_features": int(n_features),
            "fit_seconds": round(elapsed, 1),
        }
        dump(pipe, MODELS_DIR / f"{name}.joblib")

    winner = max(summary, key=lambda k: summary[k]["cv_accuracy_mean"])
    summary["selected_model"] = winner
    print(f"\nSelected on cross-validation: {winner}")

    print("\nLearning curve (training data only):")
    summary["learning_curve"] = learning_curve(X_train, y_train)

    (RESULTS_DIR / "model_selection.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'model_selection.json'}")


if __name__ == "__main__":
    main()
