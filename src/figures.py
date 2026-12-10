"""Generate every figure used on the webpage, from the saved result files.

Run after train.py / evaluate.py / error_analysis.py. Figures are written to
./figures as PNG at 160 dpi.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import load  # noqa: E402

from config import FIGURES_DIR, MODELS_DIR, RESULTS_DIR  # noqa: E402

INK = "#1b1b1f"
MUTED = "#6b6b76"
POS = "#2b6cb0"      # learned model
ALT = "#9f7aea"      # alternative model
BASE = "#dd6b20"     # non-AI baseline
GRID = "#e4e4ea"

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 10.5,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.name}")


def fig_headline(results):
    """The one chart that answers 'did AI beat the non-AI approach?'"""
    systems = [("Lexicon rule\n(non-AI baseline)", "lexicon_baseline", BASE),
               ("Naive Bayes\n(alternative)", "naive_bayes", ALT),
               ("Logistic regression\n(selected)", "logreg", POS)]
    labels = [s[0] for s in systems]
    acc = [results["systems"][s[1]]["accuracy"] * 100 for s in systems]
    colors = [s[2] for s in systems]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(labels, acc, color=colors, width=0.6)
    for bar, value in zip(bars, acc):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.2,
                f"{value:.1f}%", ha="center", fontweight="bold")
    ax.axhline(50, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(-0.44, 46.0, "chance (50%)", color=MUTED, fontsize=9, ha="left")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy on held-out test set (%)")
    ax.set_title("Accuracy on 25,000 unseen reviews")
    _grid(ax)
    _save(fig, "01_headline_accuracy.png")


def fig_roc(curves, results):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for name, label, color in (("logreg", "Logistic regression", POS),
                               ("naive_bayes", "Naive Bayes", ALT),
                               ("lexicon_baseline", "Lexicon rule", BASE)):
        auc = results["systems"][name]["roc_auc"]
        ax.plot(curves[name]["fpr"], curves[name]["tpr"], color=color,
                linewidth=2, label=f"{label} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.2)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _grid(ax, axis="both")
    _save(fig, "02_roc_curves.png")


def fig_learning_curve(selection):
    lc = selection["learning_curve"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(lc["sizes"], [v * 100 for v in lc["logreg"]], "o-",
            color=POS, linewidth=2, label="Logistic regression")
    ax.plot(lc["sizes"], [v * 100 for v in lc["naive_bayes"]], "s-",
            color=ALT, linewidth=2, label="Naive Bayes")
    ax.set_xscale("log")
    ax.set_xticks(lc["sizes"])
    ax.set_xticklabels([f"{n:,}" for n in lc["sizes"]])
    ax.set_xlabel("Training reviews (log scale)")
    ax.set_ylabel("Cross-validated accuracy (%)")
    ax.set_title("Why the model choice depends on how much data you have")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _grid(ax)
    _save(fig, "03_learning_curve.png")


def fig_confusion(results):
    cm = np.array(results["systems"]["logreg"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    names = ["negative", "positive"]
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]:,}\n{share:.1%}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else INK,
                    fontweight="bold")
    ax.set_xticks([0, 1], labels=[f"predicted\n{n}" for n in names])
    ax.set_yticks([0, 1], labels=[f"actually\n{n}" for n in names])
    ax.set_title("Logistic regression: confusion matrix")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, "04_confusion_matrix.png")


def fig_coefficients():
    model = load(MODELS_DIR / "logreg.joblib")
    names = np.array(model["tfidf"].get_feature_names_out())
    coefs = model["clf"].coef_[0]
    top_pos = np.argsort(-coefs)[:15][::-1]
    top_neg = np.argsort(coefs)[:15]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2))
    for ax, idx, color, title in (
            (axes[0], top_neg, BASE, "Strongest evidence for NEGATIVE"),
            (axes[1], top_pos, POS, "Strongest evidence for POSITIVE")):
        ax.barh(range(len(idx)), np.abs(coefs[idx]), color=color)
        ax.set_yticks(range(len(idx)), labels=names[idx])
        ax.set_xlabel("|weight|")
        ax.set_title(title, fontsize=11)
        _grid(ax, axis="x")
    fig.suptitle("What the model actually learned", fontweight="bold", y=1.0)
    _save(fig, "05_top_features.png")


def fig_confidence(results):
    curve = results["systems"]["logreg"]["confidence_curve"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot([c * 100 for c in curve["coverage"]],
            [a * 100 for a in curve["accuracy"]], "o-", color=POS, linewidth=2)
    full = results["systems"]["logreg"]["accuracy"] * 100
    ax.axhline(full, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(0.97, 0.06, f"answering every review: {full:.1f}%",
            transform=ax.transAxes, color=MUTED, fontsize=9,
            ha="right", va="bottom")
    for cov, acc in zip(curve["coverage"], curve["accuracy"]):
        if abs(cov - 0.8) < 0.015:
            ax.annotate(f"auto-handle {cov:.0%}\nat {acc:.1%} accuracy",
                        xy=(cov * 100, acc * 100), xytext=(cov * 100 - 26,
                                                           acc * 100 + 1.4),
                        fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))
            break
    ax.set_xlabel("Share of reviews the model answers (%)")
    ax.set_ylabel("Accuracy on those reviews (%)")
    ax.set_title("Letting the model abstain on its least confident cases")
    ax.invert_xaxis()
    _grid(ax)
    _save(fig, "06_confidence_coverage.png")


def fig_by_star(errors):
    rows = errors["accuracy_by_star"]
    stars = [r["stars"] for r in rows]
    acc = [r["accuracy"] * 100 for r in rows]
    colors = [BASE if s <= 4 else POS for s in stars]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    bars = ax.bar([str(s) for s in stars], acc, color=colors, width=0.65)
    for bar, value in zip(bars, acc):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8,
                f"{value:.0f}", ha="center", fontsize=9)
    ax.set_ylim(0, 122)
    ax.set_xlabel("Reviewer's own star rating (the source of the label)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Errors concentrate at 4 and 7 stars - the edge of the label")
    ax.axvline(3.5, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(1.5, 110, "labelled NEGATIVE", color=BASE, fontsize=9.5,
            ha="center", fontweight="bold")
    ax.text(5.5, 110, "labelled POSITIVE", color=POS, fontsize=9.5,
            ha="center", fontweight="bold")
    ax.annotate("", xy=(-0.4, 104), xytext=(3.4, 104),
                arrowprops=dict(arrowstyle="-", color=BASE, lw=1.4))
    ax.annotate("", xy=(3.6, 104), xytext=(7.4, 104),
                arrowprops=dict(arrowstyle="-", color=POS, lw=1.4))
    _grid(ax)
    _save(fig, "07_accuracy_by_star.png")


def fig_by_length(results):
    rows = results["accuracy_by_length"]
    labels = [r["bucket"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - 0.19, [r["logreg_accuracy"] * 100 for r in rows], 0.38,
           label="Logistic regression", color=POS)
    ax.bar(x + 0.19, [r["lexicon_accuracy"] * 100 for r in rows], 0.38,
           label="Lexicon rule", color=BASE)
    ax.set_xticks(x, labels=labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Review length")
    ax.set_title("The rule degrades on long reviews; the model does not")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _grid(ax)
    _save(fig, "08_accuracy_by_length.png")


def fig_difficulty(amb):
    """Accuracy by how polarised the review is -- the benchmark-difficulty check."""
    rows = amb["bands"]
    labels = [r["band"].split(" (")[0] for r in rows]
    sub = [r["band"].split("(")[1].rstrip(")") for r in rows]
    x = np.arange(len(rows))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.6, 6.4),
                                  gridspec_kw={"height_ratios": [2.4, 1]},
                                  sharex=True)

    ax.bar(x - 0.19, [r["model_accuracy"] * 100 for r in rows], 0.38,
           label="Logistic regression", color=POS)
    ax.bar(x + 0.19, [r["lexicon_accuracy"] * 100 for r in rows], 0.38,
           label="Lexicon rule", color=BASE)
    head = amb["headline_accuracy"] * 100
    ax.axhline(head, color=MUTED, linestyle=":", linewidth=1.3)
    ax.text(0.99, head + 1.5, f"headline, all reviews pooled: {head:.1f}%",
            transform=ax.get_yaxis_transform(), ha="right", fontsize=9, color=MUTED)
    for i, r in enumerate(rows):
        ax.text(i - 0.19, r["model_accuracy"] * 100 + 1.2,
                f"{r['model_accuracy']*100:.0f}", ha="center", fontsize=9)
        ax.text(i + 0.19, r["lexicon_accuracy"] * 100 + 1.2,
                f"{r['lexicon_accuracy']*100:.0f}", ha="center", fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy falls on ambiguous reviews - but the gap does not close")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _grid(ax)

    gaps = [(r["model_accuracy"] - r["lexicon_accuracy"]) * 100 for r in rows]
    ax2.plot(x, gaps, "o-", color=ALT, linewidth=2)
    for i, g in enumerate(gaps):
        ax2.text(i, g + 1.1, f"+{g:.1f}", ha="center", fontsize=9, color=ALT)
    ax2.set_ylim(0, max(gaps) + 7)
    ax2.set_ylabel("AI advantage\n(points)")
    ax2.set_xticks(x, labels=[f"{a}\n{b}" for a, b in zip(labels, sub)])
    _grid(ax2)
    _save(fig, "09_difficulty_bands.png")


def fig_generalization(gen):
    """In-domain vs out-of-domain accuracy for each ablation."""
    rows = list(gen["ablations"])
    rows.append({"variant": "lexicon rule (non-AI)",
                 "imdb": gen["lexicon_rule"]["imdb"],
                 "rt": gen["lexicon_rule"]["rt"]})
    labels = [r["variant"].replace(" non-lexicon words", "\nnon-lexicon words")
                          .replace("sentiment-lexicon words ONLY",
                                   "sentiment words\nONLY")
                          .replace(" (non-AI)", "\n(non-AI)") for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.bar(x - 0.19, [r["imdb"] * 100 for r in rows], 0.38,
           label="IMDB (in-domain)", color=POS)
    ax.bar(x + 0.19, [r["rt"] * 100 for r in rows], 0.38,
           label="Rotten Tomatoes (out-of-domain)", color=ALT)
    for i, r in enumerate(rows):
        ax.text(i - 0.19, r["imdb"] * 100 + 1.1, f"{r['imdb']*100:.1f}",
                ha="center", fontsize=8.5)
        ax.text(i + 0.19, r["rt"] * 100 + 1.1, f"{r['rt']*100:.1f}",
                ha="center", fontsize=8.5)
    ax.axhline(50, color=MUTED, linestyle=":", linewidth=1.1)
    ax.text(len(rows) - 0.5, 51.3, "chance", color=MUTED, fontsize=8.5, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x, labels=labels, fontsize=8.5)
    ax.set_title("Removing suspected artefacts lowers BOTH scores - "
                 "it buys no generalisation")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _grid(ax)
    _save(fig, "10_generalization.png")


def main() -> None:
    results = json.loads((RESULTS_DIR / "test_results.json").read_text())
    curves = json.loads((RESULTS_DIR / "roc_curves.json").read_text())
    selection = json.loads((RESULTS_DIR / "model_selection.json").read_text())
    errors = json.loads((RESULTS_DIR / "error_analysis.json").read_text())

    print("Generating figures:")
    fig_headline(results)
    fig_roc(curves, results)
    fig_learning_curve(selection)
    fig_confusion(results)
    fig_coefficients()
    fig_confidence(results)
    fig_by_star(errors)
    fig_by_length(results)
    amb_path = RESULTS_DIR / "ambiguity_analysis.json"
    if amb_path.exists():
        fig_difficulty(json.loads(amb_path.read_text()))
    gen_path = RESULTS_DIR / "generalization_analysis.json"
    if gen_path.exists():
        fig_generalization(json.loads(gen_path.read_text()))
    print("Done.")


if __name__ == "__main__":
    main()
