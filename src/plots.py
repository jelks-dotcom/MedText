"""
Result figures for MedText (matplotlib). Used by evaluate.py and the Colab notebook.

Every function draws one figure, saves it to `path` (if given) and returns it:
  plot_accuracy_comparison  MedText vs baseline on clean, typo and messy text
  plot_cv_alpha             cross-validated macro-F1 vs alpha, counts vs TF-IDF
  plot_baseline_keywords    cross-validated macro-F1 vs number of baseline keywords
  plot_per_class_f1         test-set F1 for each of the 22 conditions
  plot_ablations            accuracy when one design choice is switched off
  plot_example_output       one input traced through MedText: fixes, top 3, symptom terms
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score

BLUE = "#2563eb"
GREY = "#b6b6b6"
DARK = "#374151"


def _finish(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _clean_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_accuracy_comparison(groups, path=None):
    """groups: {"Clean test set\\n(212)": (medtext_acc, baseline_acc), ...}"""
    names = list(groups)
    nb = [groups[g][0] * 100 for g in names]
    base = [groups[g][1] * 100 for g in names]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4))
    b1 = ax.bar(x - w / 2, nb, w, label="MedText (our Naive Bayes)", color=BLUE)
    b2 = ax.bar(x + w / 2, base, w, label="Keyword baseline (tuned)", color=GREY)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                    f"{bar.get_height():.1f}%", ha="center", fontsize=10, color=DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MedText vs keyword baseline: accuracy on each test set")
    ax.legend(frameon=False, loc="upper right")
    _clean_axes(ax)
    return _finish(fig, path)


def plot_cv_alpha(cv_by_feature, chosen=None, path=None):
    """cv_by_feature: {"counts": {alpha: macro_f1, ...}, "tfidf": {...}}; chosen: (feature, alpha)"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    styles = {"counts": (BLUE, "o", "Raw word counts"), "tfidf": (GREY, "s", "TF-IDF")}
    for feat, scores in cv_by_feature.items():
        alphas = sorted(scores)
        color, marker, label = styles.get(feat, (DARK, "^", feat))
        ax.plot(alphas, [scores[a] for a in alphas], marker=marker, color=color, label=label)
    if chosen:
        feat, a = chosen
        ax.scatter([a], [cv_by_feature[feat][a]], s=160, facecolors="none",
                   edgecolors="black", zorder=5, label=f"Chosen: {feat}, alpha = {a}")
    ax.set_xscale("log")
    ax.set_xlabel("Laplace smoothing alpha (log scale)")
    ax.set_ylabel("5-fold CV macro-F1 (training set)")
    ax.set_title("Choosing features and alpha by cross-validation")
    ax.legend(frameon=False)
    _clean_axes(ax)
    return _finish(fig, path)


def plot_baseline_keywords(cv_by_n, chosen=None, path=None):
    """cv_by_n: {5: f1, 10: f1, ..., "all": f1}"""
    labels = [str(k) for k in cv_by_n]
    values = list(cv_by_n.values())
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(range(len(labels)), values, marker="o", color=GREY)
    if chosen is not None:
        i = labels.index(str(chosen))
        ax.scatter([i], [values[i]], s=160, facecolors="none", edgecolors="black",
                   zorder=5, label=f"Chosen: {chosen} keywords per class")
        ax.legend(frameon=False, loc="lower right")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Keywords per condition")
    ax.set_ylabel("5-fold CV macro-F1 (training set)")
    ax.set_title("Tuning the keyword baseline the same way")
    _clean_axes(ax)
    return _finish(fig, path)


def plot_per_class_f1(y_true, y_pred, path=None):
    labels = sorted(set(y_true))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = [BLUE if f1[i] < 0.85 else GREY for i in order]
    ax.barh([labels[i] for i in order], [f1[i] for i in order], color=colors)
    for y, i in enumerate(order):
        ax.text(f1[i] + 0.01, y, f"{f1[i]:.2f}", va="center", fontsize=9, color=DARK)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("F1 score (test set)")
    ax.set_title("F1 per condition (blue: below 0.85)")
    _clean_axes(ax)
    return _finish(fig, path)


def plot_ablations(results, path=None):
    """results: {"full system": {"accuracy": ...}, "no negation handling": {...}, ...}
    Drawn as dots, because the differences are small and bars would need a cut axis."""
    names = list(results)[::-1]
    acc = [results[n]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for y, (n, v) in enumerate(zip(names, acc)):
        ax.plot([v], [y], "o", markersize=9, color=BLUE if n == "full system" else GREY)
        ax.text(v + 0.15, y, f"{v:.1f}%", va="center", fontsize=10, color=DARK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(88, 95)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.grid(axis="x", color="#e5e7eb")
    ax.set_xlabel("Test-set accuracy (%)")
    ax.set_title("Ablations: switching off one choice at a time")
    _clean_axes(ax)
    return _finish(fig, path)


def plot_example_output(text, result, path=None):
    """result: the dict returned by MedText.predict_text(text)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 2.9),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    names = [c for c, _ in result["top_k"]][::-1]
    probs = [p * 100 for _, p in result["top_k"]][::-1]
    bars = ax1.barh(names, probs, color=[GREY] * (len(names) - 1) + [BLUE])
    for bar, p in zip(bars, probs):
        ax1.text(min(p, 100) + 1.5, bar.get_y() + bar.get_height() / 2,
                 f"{p:.1f}%" if p >= 0.1 else "<0.1%", va="center", fontsize=10, color=DARK)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Probability (%)")
    ax1.set_title("Top 3 conditions", fontsize=11)
    _clean_axes(ax1)

    terms = [t for t, _ in result["symptom_terms"]][::-1]
    scores = [s for _, s in result["symptom_terms"]][::-1]
    ax2.barh(terms, scores, color=BLUE)
    ax2.set_xlabel("Evidence for the predicted condition")
    ax2.set_title("Symptom terms that drove the answer", fontsize=11)
    _clean_axes(ax2)

    fixes = ", ".join(f"{a} -> {b}" for a, b in result["corrections"]) or "none"
    fig.suptitle(f'Input: "{text}"\nSpelling fixes: {fixes}', fontsize=10.5, color=DARK)
    return _finish(fig, path)
