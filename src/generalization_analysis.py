"""Is the model learning sentiment, or learning this corpus?

The suspicion that prompted this: `today` is among the strongest positive
features, which is not a sentiment word in any ordinary sense. If the model
leans on corpus artefacts like that, in-domain accuracy may be bought at the
cost of generalisation.

Testing it by eye does not work -- "which features look spurious to me" is not
reproducible. So this script uses two external references instead:

  1. The Hu & Liu opinion lexicon as a definition of "genuine sentiment
     vocabulary". A high-weight feature absent from a 6,789-word published
     sentiment lexicon is a candidate artefact. This is the same lexicon the
     non-AI baseline uses, so it is already part of the project and was not
     chosen to make the model look good or bad.

  2. An OUT-OF-DOMAIN test set: the Rotten Tomatoes polarity dataset
     (Pang & Lee 2005), 5,331 positive and 5,331 negative sentences from
     rottentomatoes.com. Same subject (films), different source, different
     register, and critic one-liners rather than long amateur reviews. The
     model never sees it in training. Accuracy there is the real measure of
     whether it learned sentiment or learned IMDB.

Ablations retrain from scratch with candidate artefact features removed, so we
can see whether dropping them costs in-domain accuracy, and whether it buys
anything out of domain. That is the actual trade-off in question.

Rotten Tomatoes data: https://www.cs.cornell.edu/people/pabo/movie-review-data/
  Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for
  sentiment categorization with respect to rating scales. ACL.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

import baseline
from config import PROJECT_ROOT, RANDOM_SEED, RESULTS_DIR
from data import clean_text, load_split
from train import make_vectorizer

RT_DIR = PROJECT_ROOT / "data" / "rt" / "rt-polaritydata"
C_CHOSEN = 16.0


def load_rotten_tomatoes():
    """5,331 + 5,331 critic sentences. Returns (texts, labels)."""
    if not RT_DIR.is_dir():
        raise FileNotFoundError(
            f"{RT_DIR} not found. Run `python src/download_data.py --rt` first."
        )
    texts, labels = [], []
    for fname, label in (("rt-polarity.neg", 0), ("rt-polarity.pos", 1)):
        raw = (RT_DIR / fname).read_text(encoding="latin-1")
        for line in raw.splitlines():
            line = clean_text(line)
            if line:
                texts.append(line)
                labels.append(label)
    rng = np.random.default_rng(RANDOM_SEED)
    X = np.array(texts, dtype=object)
    y = np.array(labels, dtype=int)
    order = rng.permutation(len(y))
    return X[order], y[order]


def fit_model(X, y, stop_words=None, vocabulary=None):
    vec = make_vectorizer()
    if stop_words is not None:
        vec.set_params(stop_words=list(stop_words))
    if vocabulary is not None:
        vec.set_params(vocabulary=sorted(vocabulary), min_df=1)
    pipe = Pipeline([
        ("tfidf", vec),
        ("clf", LogisticRegression(max_iter=2000, solver="liblinear",
                                   C=C_CHOSEN, random_state=RANDOM_SEED)),
    ])
    pipe.fit(X, y)
    return pipe


def main() -> None:
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    X_rt, y_rt = load_rotten_tomatoes()
    pos_lex, neg_lex = baseline.load_lexicon()
    sentiment_words = pos_lex | neg_lex

    print(f"In-domain test : {len(y_test):,} IMDB reviews")
    print(f"Out-of-domain  : {len(y_rt):,} Rotten Tomatoes sentences "
          f"({y_rt.mean():.1%} positive)\n")

    # ---- 1. how much of the model's weight sits on non-sentiment words? --
    full = fit_model(X_train, y_train)
    names = np.array(full["tfidf"].get_feature_names_out())
    coefs = full["clf"].coef_[0]
    is_unigram = np.array([" " not in n for n in names])
    in_lex = np.array([n in sentiment_words for n in names])

    uni = np.flatnonzero(is_unigram)
    order = uni[np.argsort(-np.abs(coefs[uni]))]
    print("1. TOP 25 UNIGRAM FEATURES, flagged against the sentiment lexicon\n")
    artefacts = []
    for rank, i in enumerate(order[:25], 1):
        tag = "sentiment word" if in_lex[i] else "NOT in lexicon"
        if not in_lex[i]:
            artefacts.append(names[i])
        print(f"   {rank:>2}. {names[i]:<16} {coefs[i]:>+7.2f}   {tag}")

    for k in (50, 200, 1000):
        top = order[:k]
        share = float((~in_lex[top]).mean())
        print(f"\n   Of the top {k:>4} unigrams, {share:.0%} are NOT sentiment-lexicon words")
    mass_total = float(np.abs(coefs[uni]).sum())
    mass_non = float(np.abs(coefs[uni][~in_lex[uni]]).sum())
    print(f"   Share of total unigram weight on non-lexicon words: {mass_non/mass_total:.0%}")

    # ---- 2. ablations ----------------------------------------------------
    top_non_lex = [names[i] for i in order if not in_lex[i]]
    variants = {
        "full model": {},
        "minus 'today'": {"stop_words": {"today"}},
        "minus top 100 non-lexicon words": {"stop_words": set(top_non_lex[:100])},
        "minus top 1000 non-lexicon words": {"stop_words": set(top_non_lex[:1000])},
        "sentiment-lexicon words ONLY": {"vocabulary": sentiment_words},
    }

    print("\n\n2. ABLATION: in-domain vs out-of-domain accuracy\n")
    print(f"   {'variant':<34}{'IMDB':>9}{'RT':>9}{'drop':>9}")
    rows = []
    for label, kwargs in variants.items():
        model = fit_model(X_train, y_train, **kwargs)
        acc_in = float(accuracy_score(y_test, model.predict(X_test)))
        acc_out = float(accuracy_score(y_rt, model.predict(X_rt)))
        rows.append({"variant": label, "imdb": acc_in, "rt": acc_out,
                     "transfer_drop": acc_in - acc_out,
                     "n_features": int(len(model["tfidf"].vocabulary_))})
        print(f"   {label:<34}{acc_in:>9.4f}{acc_out:>9.4f}{acc_in-acc_out:>+9.4f}")

    # ---- 3. the non-AI rule as a transfer reference ----------------------
    params = json.loads((RESULTS_DIR / "baseline_params.json").read_text())
    lex_in = float(accuracy_score(
        y_test, (baseline.decision_scores(X_test, params["neg_weight"])
                 >= params["threshold"]).astype(int)))
    lex_out = float(accuracy_score(
        y_rt, (baseline.decision_scores(X_rt, params["neg_weight"])
               >= params["threshold"]).astype(int)))
    print(f"   {'lexicon rule (non-AI)':<34}{lex_in:>9.4f}{lex_out:>9.4f}"
          f"{lex_in-lex_out:>+9.4f}")

    out = {
        "top_unigram_artefacts": artefacts,
        "non_lexicon_weight_share": mass_non / mass_total,
        "ablations": rows,
        "lexicon_rule": {"imdb": lex_in, "rt": lex_out,
                         "transfer_drop": lex_in - lex_out},
        "rt_n": int(len(y_rt)),
    }
    (RESULTS_DIR / "generalization_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {RESULTS_DIR / 'generalization_analysis.json'}")


if __name__ == "__main__":
    main()
