"""
Alzheimer's epoch classification (model-agnostic).

Loads the trained preprocessing pipeline (StandardScaler [+ SelectKBest]) and a
classifier chosen by cross-validation (see models/train_model.py), classifies
each 10-second epoch as Control/Abnormal, and summarises epoch-level results.

We report:
  * Abnormality Percentage = (abnormal epochs / total epochs) * 100  [headline]
  * Abnormal/Normal Score  = mean per-epoch class score (0-100, summing to 100).
    Depending on the selected model this is a calibrated-ish probability
    (predict_proba), a squashed decision score, or a centroid-distance closeness
    — it is a RELATIVE indication, not a clinical probability.
"""
import os

import joblib
import numpy as np

from .constants import (
    ALZ_FEATURE_ORDER, CLASS_ABNORMAL, CLASS_CONTROL, CLASS_NAMES,
    ABNORMAL_DECISION_THRESHOLD,
)
from .features import alz_vector


class ModelNotTrained(Exception):
    pass


def load_alz_model(model_path, scaler_path):
    """Return (preproc, clf). `preproc` is the fitted StandardScaler[+SelectKBest]
    pipeline; `clf` is the fitted classifier that runs on its output."""
    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        raise ModelNotTrained(
            "Alzheimer's model artifacts not found. Run: python models/train_model.py"
        )
    clf = joblib.load(model_path)
    preproc = joblib.load(scaler_path)
    return preproc, clf


def _epoch_scores(clf, Xs):
    """
    Per-epoch closeness to each class in scaled/selected space.
    Returns array (n, 2) with columns [control_score, abnormal_score]; rows
    sum to 1. Works for any scikit-learn classifier.
    """
    classes = [int(c) for c in clf.classes_]
    ci, ai = classes.index(CLASS_CONTROL), classes.index(CLASS_ABNORMAL)

    if hasattr(clf, "predict_proba"):
        proba = np.asarray(clf.predict_proba(Xs))
        return np.column_stack([proba[:, ci], proba[:, ai]])

    if hasattr(clf, "decision_function"):
        d = np.ravel(clf.decision_function(Xs))
        # decision_function is positive toward clf.classes_[1].
        p_pos = 1.0 / (1.0 + np.exp(-d))
        abn = p_pos if int(clf.classes_[1]) == CLASS_ABNORMAL else 1.0 - p_pos
        return np.column_stack([1.0 - abn, abn])

    if hasattr(clf, "centroids_"):
        cents = {int(c): clf.centroids_[i] for i, c in enumerate(clf.classes_)}
        d_ctrl = np.linalg.norm(Xs - cents[CLASS_CONTROL], axis=1)
        d_abn = np.linalg.norm(Xs - cents[CLASS_ABNORMAL], axis=1)
        denom = d_ctrl + d_abn + 1e-12
        return np.column_stack([d_abn / denom, d_ctrl / denom])

    # Last resort: hard labels -> 0/1 scores.
    pred = clf.predict(Xs)
    abn = (pred == CLASS_ABNORMAL).astype(float)
    return np.column_stack([1.0 - abn, abn])


def classify_epochs(per_epoch_feats, preproc, clf):
    """
    Classify each epoch's Alzheimer feature vector.

    Returns a dict with per-epoch labels, counts, abnormality percentage, the
    overall screening result and averaged class scores.
    """
    X = np.vstack([alz_vector(f) for f in per_epoch_feats])
    Xs = preproc.transform(X)
    labels = clf.predict(Xs).astype(int)
    scores = _epoch_scores(clf, Xs)

    total = int(len(labels))
    abnormal = int(np.sum(labels == CLASS_ABNORMAL))
    normal = total - abnormal
    abn_pct = (abnormal / total) * 100.0 if total else 0.0

    overall = CLASS_ABNORMAL if (abn_pct / 100.0) >= ABNORMAL_DECISION_THRESHOLD else CLASS_CONTROL

    return {
        "total_epochs": total,
        "abnormal_epochs": abnormal,
        "normal_epochs": normal,
        "abnormality_percentage": round(abn_pct, 1),
        "overall_class": overall,
        "overall_result": CLASS_NAMES[overall],
        "is_abnormal": overall == CLASS_ABNORMAL,
        "abnormal_score": round(float(np.mean(scores[:, 1])) * 100, 1),
        "normal_score": round(float(np.mean(scores[:, 0])) * 100, 1),
        "epoch_labels": labels.tolist(),
        "feature_order": ALZ_FEATURE_ORDER,
    }
