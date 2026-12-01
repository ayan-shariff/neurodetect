"""
Matplotlib renderings for the Metrics dashboard (returned as base64 PNGs).

Rather than invent an epoch-by-epoch learning curve, we render honest,
directly-computed views of the real evaluation:
  * subject-level cross-validation score per fold  (model-evaluation curve)
  * ROC curve on the held-out test set
  * class-mean comparison for the most discriminative features (contribution)
  * confusion matrix heatmap (held-out test set)
"""
import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .constants import FEATURE_LABELS

_BG = "#0b1220"
_FG = "#e2e8f0"
_GRID = "#16233b"
_CYAN = "#22d3ee"
_PINK = "#f472b6"


def _style(ax, title):
    ax.set_facecolor(_BG)
    ax.set_title(title, color=_FG, fontsize=12, pad=10)
    ax.tick_params(colors="#94a3b8")
    for s in ax.spines.values():
        s.set_color("#1e293b")
    ax.grid(True, color=_GRID, lw=0.6)


def _to_uri(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=_BG, dpi=110)
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def cv_curve(m):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    fig.patch.set_facecolor(_BG)
    scores = m["cv_scores"]
    folds = list(range(1, len(scores) + 1))
    ax.plot(folds, scores, "-o", color=_CYAN, lw=2)
    ax.axhline(m["cv_mean"], color=_PINK, ls="--", lw=1.2,
               label=f"mean = {m['cv_mean']:.3f}")
    ax.set_xlabel("Cross-validation fold (subject-grouped)", color="#cbd5e1")
    ax.set_ylabel("Subject-level balanced accuracy", color="#cbd5e1")
    ax.set_ylim(max(0.0, min(scores) - 0.05), 1.0)
    ax.set_xticks(folds)
    ax.legend(facecolor=_BG, edgecolor="#1e293b", labelcolor=_FG)
    _style(ax, "Model Evaluation — Subject-Grouped Cross-Validation")
    return _to_uri(fig)


def roc_curve_img(m):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    fig.patch.set_facecolor(_BG)
    roc = m["roc"]
    ax.plot(roc["fpr"], roc["tpr"], color=_CYAN, lw=2,
            label=f"ROC (AUC = {roc['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#64748b", ls="--", lw=1)
    ax.set_xlabel("False Positive Rate", color="#cbd5e1")
    ax.set_ylabel("True Positive Rate", color="#cbd5e1")
    ax.legend(facecolor=_BG, edgecolor="#1e293b", labelcolor=_FG, loc="lower right")
    _style(ax, "ROC Curve (held-out test set)")
    return _to_uri(fig)


def feature_comparison(m):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    fig.patch.set_facecolor(_BG)
    # Show the most discriminative features (top-10) so the chart stays readable
    # even though the model uses the full ~32-dim vector.
    order = m.get("chart_feature_order") or m["feature_order"]
    labels = [FEATURE_LABELS.get(k, k) for k in order]
    ctrl = [m["class_feature_means"]["Control"][k] for k in order]
    abn = [m["class_feature_means"]["Abnormal"][k] for k in order]
    x = np.arange(len(order))
    w = 0.38
    ax.bar(x - w / 2, ctrl, w, label="Control", color=_CYAN)
    ax.bar(x + w / 2, abn, w, label="Abnormal", color=_PINK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", color="#cbd5e1", fontsize=8)
    ax.set_ylabel("Mean feature value", color="#cbd5e1")
    ax.legend(facecolor=_BG, edgecolor="#1e293b", labelcolor=_FG)
    _style(ax, "Feature Contribution — Most Discriminative Features")
    return _to_uri(fig)


def confusion_img(m):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    fig.patch.set_facecolor(_BG)
    cm = np.array(m["confusion_matrix"]["matrix"])
    im = ax.imshow(cm, cmap="cividis")
    labels = m["confusion_matrix"]["labels"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#cbd5e1")
    ax.set_yticklabels(labels, color="#cbd5e1")
    ax.set_xlabel("Predicted", color="#cbd5e1")
    ax.set_ylabel("Actual", color="#cbd5e1")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="#0b1220" if cm[i, j] > cm.max() / 2 else "#e2e8f0",
                    fontsize=15, fontweight="bold")
    ax.set_title("Confusion Matrix (held-out test set)", color=_FG, fontsize=12, pad=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _to_uri(fig)


def all_charts(m):
    return {
        "cv_curve": cv_curve(m),
        "roc": roc_curve_img(m),
        "feature_comparison": feature_comparison(m),
        "confusion": confusion_img(m),
    }
