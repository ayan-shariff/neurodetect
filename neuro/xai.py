"""Faithful explanations for the deployed Alzheimer's classifier.

The shipped estimator is currently a binary LogisticRegression operating after
StandardScaler + SelectKBest.  For a linear log-odds model, interventional SHAP
values are exactly ``coefficient * (value - background_mean)`` in the model's
transformed space.  When the optional ``shap`` package is installed we use
``shap.LinearExplainer`` with real training-feature background rows.  If SHAP is
unavailable, the module uses that mathematically exact linear identity—not a
surrogate model and never invented feature importance.
"""
from __future__ import annotations

import base64
import io
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .constants import ALZ_FEATURE_ORDER, CLASS_ABNORMAL, FEATURE_LABELS
from .features import alz_vector


class ExplanationUnavailable(RuntimeError):
    pass


def _selected_feature_names(preproc, transformed_width):
    names = list(ALZ_FEATURE_ORDER)
    steps = getattr(preproc, "named_steps", {})
    selector = steps.get("select") if steps else None
    if selector is not None and hasattr(selector, "get_support"):
        support = np.asarray(selector.get_support(), dtype=bool)
        names = [name for name, keep in zip(names, support) if keep]
    if len(names) != transformed_width:
        raise ExplanationUnavailable(
            "The saved preprocessor output width does not match its selected feature metadata."
        )
    return names


def _background(preproc, feature_csv=None, max_rows=256):
    source = "StandardScaler training mean (zero in transformed space)"
    X_bg_raw = None
    if feature_csv and os.path.exists(feature_csv):
        try:
            import pandas as pd
            frame = pd.read_csv(feature_csv, usecols=list(ALZ_FEATURE_ORDER))
            if len(frame):
                indexes = np.linspace(0, len(frame) - 1, min(max_rows, len(frame)), dtype=int)
                X_bg_raw = frame.iloc[indexes].to_numpy(dtype=float)
                source = f"{len(indexes)} deterministic rows from the real ds004504 feature cache"
        except Exception:
            X_bg_raw = None
    if X_bg_raw is not None:
        X_bg = np.asarray(preproc.transform(X_bg_raw), dtype=float)
        return X_bg, source

    # StandardScaler was fitted on the deployment training features, therefore
    # zero is its transformed training mean; SelectKBest only selects columns.
    probe = np.zeros((1, len(ALZ_FEATURE_ORDER)), dtype=float)
    width = int(np.asarray(preproc.transform(probe)).shape[1])
    return np.zeros((1, width), dtype=float), source


def _native_or_exact_shap(clf, Xs, background):
    classes = [int(c) for c in clf.classes_]
    if CLASS_ABNORMAL not in classes or len(classes) != 2:
        raise ExplanationUnavailable("Only the deployed binary Alzheimer classifier can be explained.")
    if not hasattr(clf, "coef_") or np.asarray(clf.coef_).shape[0] != 1:
        raise ExplanationUnavailable(
            "The deployed estimator is not a supported binary linear model; no surrogate explanation was generated."
        )

    abnormal_is_positive = int(clf.classes_[1]) == CLASS_ABNORMAL
    coef = np.asarray(clf.coef_[0], dtype=float)
    intercept = float(np.ravel(clf.intercept_)[0])
    if not abnormal_is_positive:
        coef = -coef
        intercept = -intercept

    # Prefer the official implementation when available and compatible.
    try:
        import shap
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.LinearExplainer(clf, masker)
        explanation = explainer(Xs)
        values = np.asarray(explanation.values, dtype=float)
        base = np.asarray(explanation.base_values, dtype=float)
        if values.ndim == 3:
            # Some SHAP releases expose an output axis for binary estimators.
            output_index = classes.index(CLASS_ABNORMAL)
            values = values[:, :, output_index]
            base = base[:, output_index] if base.ndim > 1 else base
        if not abnormal_is_positive:
            values = -values
            base = -base
        if values.shape != Xs.shape:
            raise ValueError("Unexpected SHAP output shape")
        if base.ndim == 0:
            base = np.repeat(float(base), len(Xs))
        return values, np.ravel(base), "shap.LinearExplainer"
    except Exception:
        mean = np.mean(background, axis=0)
        values = (Xs - mean) * coef
        expected = intercept + float(np.dot(mean, coef))
        return values, np.repeat(expected, len(Xs)), "Exact linear SHAP identity"


def _fig_uri(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def _importance_plot(names, mean_abs):
    count = min(12, len(names))
    idx = np.argsort(mean_abs)[-count:]
    labels = [FEATURE_LABELS.get(names[i], names[i]) for i in idx]
    values = mean_abs[idx]
    fig, ax = plt.subplots(figsize=(7.2, max(3.8, count * 0.34)))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    ax.barh(range(count), values, color="#22d3ee")
    ax.set_yticks(range(count)); ax.set_yticklabels(labels, color="#dbe6f5", fontsize=8)
    ax.set_xlabel("mean |SHAP value| (log-odds)", color="#cbd5e1")
    ax.set_title("Recording Feature Importance", color="#f1f6fc")
    ax.tick_params(colors="#94a3b8"); ax.grid(axis="x", color="#1e2b45", alpha=.7)
    for spine in ax.spines.values(): spine.set_color("#1e2b45")
    return _fig_uri(fig)


def _waterfall_plot(names, mean_values, base_value):
    count = min(10, len(names))
    order = np.argsort(np.abs(mean_values))[::-1]
    shown = order[:count]
    other = float(np.sum(mean_values[order[count:]])) if len(order) > count else 0.0
    labels = [FEATURE_LABELS.get(names[i], names[i]) for i in shown]
    vals = [float(mean_values[i]) for i in shown]
    if len(order) > count:
        labels.append("Other selected features")
        vals.append(other)
    labels = labels[::-1]; vals = vals[::-1]
    colors = ["#fb7185" if v >= 0 else "#22d3ee" for v in vals]
    fig, ax = plt.subplots(figsize=(7.4, max(4.0, len(vals) * .38)))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    ax.barh(range(len(vals)), vals, color=colors)
    ax.axvline(0, color="#94a3b8", lw=.8)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, color="#dbe6f5", fontsize=8)
    ax.set_xlabel("mean SHAP contribution to abnormal log-odds", color="#cbd5e1")
    output = base_value + float(np.sum(mean_values))
    ax.set_title(f"Recording Explanation — baseline {base_value:.2f} → mean output {output:.2f}", color="#f1f6fc")
    ax.tick_params(colors="#94a3b8"); ax.grid(axis="x", color="#1e2b45", alpha=.7)
    for spine in ax.spines.values(): spine.set_color("#1e2b45")
    return _fig_uri(fig)


def _summary_plot(names, shap_values, transformed):
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    count = min(12, len(names))
    order = np.argsort(mean_abs)[-count:]
    fig, ax = plt.subplots(figsize=(7.4, max(4.2, count * .36)))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    rng = np.random.default_rng(42)
    for row, idx in enumerate(order):
        vals = shap_values[:, idx]
        feature_vals = transformed[:, idx]
        lo, hi = np.percentile(feature_vals, [5, 95]) if len(feature_vals) > 1 else (feature_vals[0], feature_vals[0] + 1)
        colors = np.clip((feature_vals - lo) / (hi - lo + 1e-12), 0, 1)
        jitter = rng.normal(0, 0.08, size=len(vals))
        ax.scatter(vals, row + jitter, c=colors, cmap="coolwarm", s=18, alpha=.72, edgecolors="none")
    ax.axvline(0, color="#94a3b8", lw=.8)
    ax.set_yticks(range(count))
    ax.set_yticklabels([FEATURE_LABELS.get(names[i], names[i]) for i in order], color="#dbe6f5", fontsize=8)
    ax.set_xlabel("SHAP contribution per epoch (abnormal log-odds)", color="#cbd5e1")
    ax.set_title("SHAP Summary Across EEG Epochs (blue=low, red=high transformed value)", color="#f1f6fc", fontsize=10)
    ax.tick_params(colors="#94a3b8"); ax.grid(axis="x", color="#1e2b45", alpha=.65)
    for spine in ax.spines.values(): spine.set_color("#1e2b45")
    return _fig_uri(fig)


def explain_epochs(per_epoch_feats, preproc, clf, feature_csv=None):
    """Explain the real classifier's epoch inputs and aggregate the recording."""
    X = np.vstack([alz_vector(row) for row in per_epoch_feats])
    Xs = np.asarray(preproc.transform(X), dtype=float)
    names = _selected_feature_names(preproc, Xs.shape[1])
    background, background_source = _background(preproc, feature_csv)
    values, base_values, engine = _native_or_exact_shap(clf, Xs, background)
    if not np.all(np.isfinite(values)):
        raise ExplanationUnavailable("The explainer returned non-finite values.")

    mean_values = np.mean(values, axis=0)
    mean_abs = np.mean(np.abs(values), axis=0)
    mean_base = float(np.mean(base_values))
    ranked = np.argsort(mean_abs)[::-1]
    selected_original_indexes = [ALZ_FEATURE_ORDER.index(n) for n in names]
    original_means = np.mean(X[:, selected_original_indexes], axis=0)
    decision = np.ravel(clf.decision_function(Xs)).astype(float)
    if int(clf.classes_[1]) != CLASS_ABNORMAL:
        decision = -decision
    reconstructed = base_values + np.sum(values, axis=1)
    additivity_error = float(np.max(np.abs(decision - reconstructed)))

    feature_rows = []
    for idx in ranked:
        direction = "toward abnormal" if mean_values[idx] > 0 else "toward control" if mean_values[idx] < 0 else "neutral"
        feature_rows.append({
            "key": names[idx],
            "label": FEATURE_LABELS.get(names[idx], names[idx]),
            "mean_feature_value": round(float(original_means[idx]), 6),
            "mean_shap": round(float(mean_values[idx]), 6),
            "mean_abs_shap": round(float(mean_abs[idx]), 6),
            "direction": direction,
        })

    epoch_rows = []
    for epoch_idx in range(len(Xs)):
        top = np.argsort(np.abs(values[epoch_idx]))[::-1][:8]
        epoch_rows.append({
            "epoch": epoch_idx + 1,
            "base_log_odds": round(float(base_values[epoch_idx]), 6),
            "output_log_odds": round(float(base_values[epoch_idx] + np.sum(values[epoch_idx])), 6),
            "contributions": [
                {
                    "key": names[j],
                    "label": FEATURE_LABELS.get(names[j], names[j]),
                    "shap": round(float(values[epoch_idx, j]), 6),
                    "direction": "abnormal" if values[epoch_idx, j] > 0 else "control",
                }
                for j in top
            ],
        })

    return {
        "available": True,
        "estimator": f"{type(clf).__module__}.{type(clf).__name__}",
        "preprocessor": str(preproc),
        "engine": engine,
        "explained_class": "Abnormal (class 1)",
        "output_space": "log-odds",
        "background": background_source,
        "n_explained_epochs": int(len(Xs)),
        "selected_feature_count": len(names),
        "selected_features": names,
        "base_log_odds": round(mean_base, 6),
        "mean_output_log_odds": round(mean_base + float(np.sum(mean_values)), 6),
        "additivity_max_abs_error": round(additivity_error, 10),
        "feature_contributions": feature_rows,
        "epoch_explanations": epoch_rows,
        "charts": {
            "importance": _importance_plot(names, mean_abs),
            "waterfall": _waterfall_plot(names, mean_values, mean_base),
            "summary": _summary_plot(names, values, Xs),
        },
    }
