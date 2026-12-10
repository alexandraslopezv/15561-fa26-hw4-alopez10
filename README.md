# Sentiment classification of film reviews — 15.561 HW4

An AI/ML system that classifies the sentiment of a film review, evaluated against a
non-AI lexicon baseline on a held-out test set of 25,000 reviews.

**Webpage:** https://alexandraslopezv.github.io/15561-fa26-hw4-alopez10/

## Headline result

| System | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| Lexicon rule (non-AI baseline) | 73.85% | 0.774 | 0.674 | 0.721 | 0.804 | — |
| Multinomial Naive Bayes (alternative) | 87.23% | 0.897 | 0.842 | 0.868 | 0.947 | 0.097 |
| **Logistic regression (selected)** | **90.67%** | 0.906 | 0.907 | 0.907 | 0.967 | 0.071 |

All figures are on the 25,000-review official test split, which was loaded exactly once
after every modelling decision was frozen. McNemar's test: logistic regression vs.
lexicon *p* < 1e-300; vs. Naive Bayes *p* ≈ 9e-71.

**Important caveat on the headline number.** The labelled splits exclude reviews rated
5 and 6, so 90.67% is accuracy on a deliberately polarised sample, not a forecast of
real-world performance. On the most ambiguous labelled reviews (4 and 7 stars) the model
scores **80.6%**. Decomposing the unlabelled set's confidence distribution estimates a
realistic mix at ~22% boundary-like reviews, projecting **~90.4%** overall, with a
pessimistic floor near 80% if genuinely neutral reviews are harder than the 4/7-star band.
The advantage over the non-AI baseline holds at every difficulty level (15.0–20.3 points).
See `src/ambiguity_analysis.py`.

**Out-of-domain generalisation.** Tested against the Rotten Tomatoes polarity dataset
(Pang & Lee 2005; 10,662 critic sentences, never seen in training): accuracy falls to
**74.77%**, a 16-point drop, still 15.2 points ahead of the non-AI rule. Ablations show
this is NOT caused by corpus-specific features — removing suspected artefacts lowers
in-domain and out-of-domain accuracy together and slightly widens the transfer gap.
Notably `today`, the 8th strongest positive feature, is inert: deleting it moves accuracy
by 0.04 points. See `src/generalization_analysis.py`.

## Method in one paragraph

Input is one English film review as a string; output is a label plus a calibrated
probability. All systems share the same TF-IDF representation (word 1–2 grams,
`min_df=2`, sublinear tf; 436,550 features) so the comparison isolates the classifier.
Model and hyper-parameters were chosen by 5-fold stratified cross-validation **inside the
training half only**, using the one-standard-error rule rather than the raw arg-max
(cross-validated accuracy is flat above `C=16`, so the arg-max at the grid edge was
noise). The non-AI baseline was also tuned on the training half, so the comparison is not
a straw man.

## Reproducing the numbers and figures

Requires Python 3.9+ with `scikit-learn`, `numpy`, `joblib` and `matplotlib`
(see `requirements.txt`). No API keys, no secrets, no paid services.

```bash
python src/download_data.py    # fetch the IMDB dataset (~84 MB) into ./data
python src/baseline.py         # tune the non-AI rule on the training half
python src/train.py            # cross-validated model selection  (~2 min)
python src/evaluate.py         # the single held-out test evaluation
python src/error_analysis.py   # error breakdown by star rating and pattern
python src/ambiguity_analysis.py  # is the benchmark too easy? boundary + mixture analysis
python src/generalization_analysis.py  # artefact ablations + out-of-domain transfer test
python src/figures.py          # regenerate every figure on the webpage
python tests/run_tests.py      # 16 robustness tests (no pytest required)
```

Run them in that order — later scripts read the JSON written by earlier ones. A fixed
seed (`RANDOM_SEED = 561`) makes every number reproduce exactly.

Scoring a single review:

```bash
python src/predict.py "A beautifully made film with a devastating final act."
echo "a dull, lifeless mess" | python src/predict.py -
```

## Which file produces which figure

| Webpage figure | Produced by | Reads |
|---|---|---|
| `01_headline_accuracy.png` | `src/figures.py` | `results/test_results.json` |
| `02_roc_curves.png` | `src/figures.py` | `results/roc_curves.json` |
| `03_learning_curve.png` | `src/figures.py` | `results/model_selection.json` |
| `04_confusion_matrix.png` | `src/figures.py` | `results/test_results.json` |
| `05_top_features.png` | `src/figures.py` | `models/logreg.joblib` |
| `06_confidence_coverage.png` | `src/figures.py` | `results/test_results.json` |
| `07_accuracy_by_star.png` | `src/figures.py` | `results/error_analysis.json` |
| `08_accuracy_by_length.png` | `src/figures.py` | `results/test_results.json` |
| `09_difficulty_bands.png` | `src/figures.py` | `results/ambiguity_analysis.json` |
| `10_generalization.png` | `src/figures.py` | `results/generalization_analysis.json` |

## Layout

```
src/
  config.py          paths and the fixed random seed
  download_data.py   one-time dataset fetch
  data.py            loading and cleaning; keeps the official train/test split
  baseline.py        non-AI lexicon rule with negation handling
  train.py           cross-validated model selection (training half only)
  evaluate.py        the single held-out evaluation + McNemar significance
  error_analysis.py  accuracy by star rating, error patterns, confident errors
  ambiguity_analysis.py  tests whether excluding 5-6 star reviews inflates the headline
  generalization_analysis.py  artefact ablations + Rotten Tomatoes transfer test
  predict.py         prediction API with input validation
  figures.py         all webpage figures
tests/
  test_robustness.py 16 tests: input validation, batch isolation, eval correctness
  run_tests.py       runs the suite with or without pytest installed
  _minipytest.py     tiny shim so the suite needs no third-party packages
lexicon/             Hu & Liu opinion lexicon (vendored, see Data sources)
results/             JSON written by the scripts; every webpage number traces here
figures/             generated PNGs
index.html           the webpage
```

`data/` and `models/` are generated and git-ignored.

## Data sources

**Large Movie Review Dataset v1.0** — 50,000 IMDB reviews, 25,000 train / 25,000 test,
balanced. Downloaded by `src/download_data.py` from
<https://ai.stanford.edu/~amaas/data/sentiment/>.

> Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011).
> Learning Word Vectors for Sentiment Analysis. *Proceedings of ACL 2011.*

Two properties matter for the analysis: labels are derived from the reviewer's own star
rating (1–4 → negative, 7–10 → positive, the 5–6 band discarded), so the label is a proxy
for the text's sentiment and some examples are genuinely mislabelled; and no film appears
in both halves, which rules out title-memorisation leakage.

**Rotten Tomatoes polarity dataset v1.0** — 5,331 positive and 5,331 negative critic
sentences, used only as a held-out out-of-domain test set. Downloaded by
`src/download_data.py` from <https://www.cs.cornell.edu/people/pabo/movie-review-data/>.

> Pang, B., & Lee, L. (2005). Seeing stars: Exploiting class relationships for sentiment
> categorization with respect to rating scales. *Proceedings of ACL 2005.*

**Hu & Liu opinion lexicon** — 2,006 positive and 4,783 negative English opinion words,
vendored in `lexicon/` so the baseline reproduces without a network call.

> Hu, M., & Liu, B. (2004). Mining and Summarizing Customer Reviews. *Proceedings of KDD 2004.*
> <https://www.cs.uic.edu/~liub/FBS/sentiment-analysis.html>

## Known limitations

- Accuracy drops to 80% on 4-star and 82% on 7-star reviews — the errors concentrate at
  the threshold the dataset's labelling scheme imposed, not uniformly.
- The benchmark excludes neutral (5-6 star) reviews entirely, so the headline overstates
  performance on a realistic review stream. Quantified in `src/ambiguity_analysis.py`;
  measuring it properly would require hand-labelling neutral reviews.
- Some test examples are mislabelled at source (a 1-star review whose text reads
  "I give it 9.5/10"), placing a ceiling on achievable accuracy.
- `today` is the 8th strongest positive feature, which looks like a corpus artefact — but
  ablation shows it is inert (removing it moves accuracy 0.04 points). A large coefficient
  is not the same as a load-bearing feature.
- Accuracy falls to 74.8% on out-of-domain reviews (Rotten Tomatoes critic sentences).
  This is domain shift, not artefact contamination: it is not explained by vocabulary
  coverage (1.316 vs 1.308 matched features per word) or by sentence length.
- English-only, and trained on 2011 film reviews. Nothing here transfers automatically to
  product reviews, support tickets, or another language.
