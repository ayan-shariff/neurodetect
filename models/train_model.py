"""
Train + evaluate the Alzheimer's screening model on REAL data, choosing the best
explainable classifier by leakage-free subject-level cross-validation.

DATA
----------------------------------
The model is trained on the OpenNeuro **ds004504** dataset — real resting-state
EEG recordings. We use only the Alzheimer's (group "A") and healthy-Control
(group "C") subjects; the Frontotemporal-dementia (group "F") subjects are NOT
used, because this is an "Alzheimer's vs Control" model.

The download + feature extraction is handled by models/ds004504.py, which reuses
the *exact same* preprocessing and feature functions the live web app uses on an
uploaded file. So "training" and "inference" see identical features.


------------------------------------
Each subject contributes many 10-second epochs. If epochs from the same person
appeared in both training and test, the score would be inflated. So:

  1. We split at the SUBJECT level (a subject is entirely in train OR test).
  2. The held-out TEST subjects are set aside and touched exactly ONCE, at the
     very end, for the final reported numbers.
  3. Model choice + feature selection + hyper-parameters are decided ONLY by
     repeated StratifiedGroupKFold cross-validation on the TRAINING subjects.
     Every transform (scaling, SelectKBest) lives inside an sklearn Pipeline, so
     it is re-fit within each fold — the validation fold never influences it.

WHAT IS SELECTED
----------------
Several explainable candidates (logistic regression, LDA, linear/RBF SVM,
random forest, kNN, nearest-centroid), each optionally with SelectKBest feature
selection. The winner is the one with the best SUBJECT-LEVEL balanced accuracy
in cross-validation (epoch-level AUC breaks ties) — i.e. the model that
generalises best to unseen people, not the one that memorises epochs.

WHAT IS SAVED
-------------
  * preprocessing Pipeline (StandardScaler [+ SelectKBest]) -> scaler.joblib
  * the winning fitted classifier                            -> alzheimer_centroid.joblib
  * models/model_metrics.json  -> honest, real metrics for the dashboard
The two-artifact split keeps the app's classifier.load_alz_model() contract
(returns (preproc, clf)); config.py / app.py need no changes. All reported
metrics come from the real held-out data — nothing is hand-typed.
"""
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_recall_fscore_support, roc_curve, roc_auc_score, auc,
)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from neuro.constants import (  # noqa: E402
    ALZ_FEATURE_ORDER, CLASS_CONTROL, CLASS_ABNORMAL, REQUIRED_CHANNELS,
)
from neuro.classifier import _epoch_scores  # reuse the SAME scoring as inference  # noqa: E402
from config import Config  # noqa: E402
from models import ds004504  # noqa: E402
from models.make_sample import make_sample_edf  # noqa: E402

SEED = 42            # fixed so the split + folds are reproducible
TEST_SIZE = 0.30     # 30% of SUBJECTS held out for the final test
N_FOLDS = 5          # cross-validation folds (grouped by subject)
N_REPEATS = 3        # repeat the grouped CV with different shuffles for stability
K_CHOICES = ["all", 16]   # SelectKBest options ("all" = no feature selection)


# --------------------------------------------------------------------------- #
# Candidate models — all explainable and appropriate for a small EEG dataset.
# --------------------------------------------------------------------------- #
def _candidates():
    return [
        ("LogisticRegression (C=0.3)",
         LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000)),
        ("LogisticRegression (C=1)",
         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)),
        ("LogisticRegression (C=3)",
         LogisticRegression(C=3.0, class_weight="balanced", max_iter=5000)),
        ("LinearDiscriminantAnalysis",
         LinearDiscriminantAnalysis()),
        ("LinearSVM (C=1)",
         LinearSVC(C=1.0, class_weight="balanced", max_iter=5000)),
        ("RBF-SVM (C=4)",
         SVC(C=4.0, gamma="scale", class_weight="balanced")),
        ("RandomForest (depth=None)",
         RandomForestClassifier(n_estimators=300, max_depth=None,
                                class_weight="balanced", random_state=SEED)),
        ("RandomForest (depth=8)",
         RandomForestClassifier(n_estimators=300, max_depth=8,
                                class_weight="balanced", random_state=SEED)),
        ("kNN (k=31)",
         KNeighborsClassifier(n_neighbors=31)),
        ("NearestCentroid",
         NearestCentroid()),
    ]


def make_pipe(est, k):
    """Wrap an estimator in scaling (+ optional SelectKBest) so every transform
    is fit INSIDE the training fold — this is what makes CV leakage-free."""
    steps = [("scaler", StandardScaler())]
    if k != "all":
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("clf", est))
    return Pipeline(steps)


def abnormal_scores(pipe, X):
    """Per-epoch 'abnormal' score in [0,1] for a fitted pipeline, using the SAME
    model-agnostic logic the app uses at inference (neuro.classifier._epoch_scores)."""
    Xs = pipe[:-1].transform(X)          # scaler [+ select] only
    return _epoch_scores(pipe[-1], Xs)[:, 1]   # column 1 = abnormal


def subject_vote(y_epoch, pred_epoch, groups_epoch):
    """Aggregate epoch predictions into ONE decision per subject (majority vote),
    mirroring how the app decides per recording. Returns (truths, votes)."""
    truths, votes = [], []
    for sid in np.unique(groups_epoch):
        m = groups_epoch == sid
        votes.append(int(np.round(pred_epoch[m].mean())))   # 1 if most epochs abnormal
        truths.append(int(y_epoch[m][0]))                    # the subject's real label
    return np.array(truths), np.array(votes)


def evaluate_config(est, k, X_tr, y_tr, g_tr):
    """Repeated subject-grouped CV on the TRAINING data only.

    Returns per-fold subject-level balanced accuracies and per-fold epoch AUCs.
    """
    fold_bacc, fold_auc = [], []
    for r in range(N_REPEATS):
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + r)
        for tr_idx, va_idx in sgkf.split(X_tr, y_tr, groups=g_tr):
            pipe = make_pipe(clone(est), k)
            pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
            pred = pipe.predict(X_tr[va_idx])
            truths, votes = subject_vote(y_tr[va_idx], pred, g_tr[va_idx])
            fold_bacc.append(float(balanced_accuracy_score(truths, votes)))
            if len(np.unique(y_tr[va_idx])) == 2:   # AUC needs both classes present
                sc = abnormal_scores(pipe, X_tr[va_idx])
                fold_auc.append(float(roc_auc_score(y_tr[va_idx], sc)))
    return fold_bacc, fold_auc


def main():
    os.makedirs(Config.MODELS_DIR, exist_ok=True)

    # ------------------------------------------------------------------ data
    df = ds004504.load_features()   # downloads ds004504 on the very first run
    X = df[list(ALZ_FEATURE_ORDER)].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    subjects = df["subject"].to_numpy()

    n_ad_subj = int(df[df["label"] == CLASS_ABNORMAL]["subject"].nunique())
    n_cn_subj = int(df[df["label"] == CLASS_CONTROL]["subject"].nunique())

    # ------------------------------------------------- subject-level split
    per_subject = df.drop_duplicates("subject")[["subject", "label"]]
    subj_ids = per_subject["subject"].to_numpy()
    subj_labels = per_subject["label"].to_numpy()

    train_subj, test_subj = train_test_split(
        subj_ids, test_size=TEST_SIZE, random_state=SEED, stratify=subj_labels
    )
    train_subj, test_subj = set(train_subj), set(test_subj)
    # Hard guarantee: the two subject sets never overlap (no data leakage).
    assert train_subj.isdisjoint(test_subj), "subject leakage between train and test!"

    is_train = np.array([s in train_subj for s in subjects])
    is_test = ~is_train
    X_tr, y_tr, g_tr = X[is_train], y[is_train], subjects[is_train]
    X_te, y_te, g_te = X[is_test], y[is_test], subjects[is_test]

    # ------------------------------------------- model + feature-set selection
    # NOTE: this whole block only ever looks at the TRAINING subjects.
    configs = [(name, est, k) for (name, est) in _candidates() for k in K_CHOICES]
    comparison, fold_bacc_all = [], []
    best_i, best_key = -1, None
    print(f"Comparing {len(configs)} configurations by subject-level CV "
          f"({N_REPEATS}x{N_FOLDS}-fold, grouped by subject, train only)...")
    for i, (name, est, k) in enumerate(configs):
        bacc, aucs = evaluate_config(est, k, X_tr, y_tr, g_tr)
        auc_mean = float(np.mean(aucs)) if aucs else None
        fold_bacc_all.append(bacc)
        comparison.append({
            "model": name,
            "features": "all" if k == "all" else f"top-{k}",
            "cv_subject_balanced_acc": round(float(np.mean(bacc)), 4),
            "cv_subject_balanced_acc_std": round(float(np.std(bacc)), 4),
            "cv_epoch_auc": round(auc_mean, 4) if auc_mean is not None else None,
        })
        key = (round(float(np.mean(bacc)), 6), auc_mean if auc_mean is not None else -1.0)
        if best_key is None or key > best_key:
            best_key, best_i = key, i
        print(f"  [{i + 1:>2}/{len(configs)}] {name:<28} feats={comparison[i]['features']:<7} "
              f"bal_acc={comparison[i]['cv_subject_balanced_acc']:.3f}"
              f"±{comparison[i]['cv_subject_balanced_acc_std']:.3f} "
              f"auc={comparison[i]['cv_epoch_auc']}")

    best_name, best_est, best_k = configs[best_i]
    for j, e in enumerate(comparison):
        e["is_best"] = (j == best_i)
    comparison_sorted = sorted(
        comparison, key=lambda e: e["cv_subject_balanced_acc"], reverse=True
    )
    cv_scores = [round(v, 4) for v in fold_bacc_all[best_i]]   # winner's per-fold scores
    print(f"\nBest configuration: {best_name}  (features={comparison[best_i]['features']})")

    # --------------------------------------------- final held-out evaluation
    # Refit the chosen config on ALL training subjects, then touch the test set ONCE.
    best_pipe = make_pipe(clone(best_est), best_k).fit(X_tr, y_tr)
    y_pred = best_pipe.predict(X_te)

    tr_acc = accuracy_score(y_tr, best_pipe.predict(X_tr))
    te_acc = accuracy_score(y_te, y_pred)                     # epoch-level
    cm = confusion_matrix(y_te, y_pred, labels=[CLASS_CONTROL, CLASS_ABNORMAL])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_te, y_pred, labels=[CLASS_ABNORMAL], average="binary",
        pos_label=CLASS_ABNORMAL, zero_division=0,
    )
    scores_te = abnormal_scores(best_pipe, X_te)
    fpr, tpr, _ = roc_curve(y_te, scores_te, pos_label=CLASS_ABNORMAL)
    roc_auc = float(auc(fpr, tpr))

    # Subject-level held-out accuracy (majority vote of each subject's epochs).
    truths, votes = subject_vote(y_te, y_pred, g_te)
    subject_level_acc = float(accuracy_score(truths, votes))
    subject_level_bacc = float(balanced_accuracy_score(truths, votes))

    # ------------------------------------------------ final deployed model
    # Standard practice: ship a model refit on ALL subjects (train + test). The
    # honest generalisation estimate is the held-out block above; this only makes
    # the deployed model use every available example.
    final_pipe = make_pipe(clone(best_est), best_k).fit(X, y)
    preproc = final_pipe[:-1]        # fitted StandardScaler [+ SelectKBest]
    clf = final_pipe[-1]             # fitted classifier

    if best_k == "all":
        selected_features = list(ALZ_FEATURE_ORDER)
    else:
        support = final_pipe.named_steps["select"].get_support()
        selected_features = [ALZ_FEATURE_ORDER[i] for i, s in enumerate(support) if s]

    # Standardised class-mean gap per feature (model-agnostic separability):
    #   |mean_abnormal - mean_control| / std(feature).  Bigger = more discriminative.
    mu_c = X[y == CLASS_CONTROL].mean(axis=0)
    mu_a = X[y == CLASS_ABNORMAL].mean(axis=0)
    sd = X.std(axis=0) + 1e-12
    std_diff = np.abs(mu_a - mu_c) / sd
    feature_separation = {ALZ_FEATURE_ORDER[i]: float(std_diff[i]) for i in range(len(std_diff))}
    top_idx = np.argsort(std_diff)[::-1][:10]
    chart_feature_order = [ALZ_FEATURE_ORDER[i] for i in top_idx]

    def means(label):
        mvals = X[y == label].mean(axis=0)
        return {ALZ_FEATURE_ORDER[i]: float(mvals[i]) for i in range(len(mvals))}

    sel_txt = "all features" if best_k == "all" else f"SelectKBest(f_classif, k={best_k})"
    scaler_str = "StandardScaler" + ("" if best_k == "all" else f" + SelectKBest(k={best_k})")

    metrics = {
        "generated_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        "model": f"{best_name}  [{sel_txt}]",
        "best_model": best_name,
        "scaler": scaler_str,
        "dataset": (
            "OpenNeuro ds004504 — real resting-state EEG (Alzheimer's vs healthy "
            "controls; FTD group excluded)."
        ),
        "channels": list(REQUIRED_CHANNELS),
        "n_features": len(ALZ_FEATURE_ORDER),
        "training_note": (
            f"Trained on the real OpenNeuro ds004504 dataset: {n_ad_subj} Alzheimer's "
            f"and {n_cn_subj} healthy-control subjects ({n_ad_subj + n_cn_subj} total; "
            "the frontotemporal-dementia group is excluded). Features are extracted per "
            "10-second epoch with the same preprocessing and feature code the app uses "
            f"at inference, over a curated {len(REQUIRED_CHANNELS)}-channel montage. "
            "Train/test is split at the SUBJECT level (no subject in both sets). The model, "
            "feature selection and hyper-parameters were chosen ONLY by repeated "
            "subject-grouped cross-validation on the training subjects; the held-out test "
            "subjects were evaluated exactly once. Every scaling / feature-selection step is "
            "fit inside each CV fold (no leakage). All metrics below are honest results on "
            "held-out data; the deployed model is refit on all subjects. ds004504 is an "
            "Alzheimer's/dementia dataset — it is NOT used for the separate alpha-asymmetry "
            "depression indicator."
        ),
        "feature_order": list(ALZ_FEATURE_ORDER),
        "selected_features": selected_features,
        "chart_feature_order": chart_feature_order,
        # counts below are EPOCH counts (the model classifies epochs)
        "n_samples": int(len(y)),
        "n_train": int(is_train.sum()),
        "n_test": int(is_test.sum()),
        # subject-level bookkeeping
        "n_subjects": int(len(subj_ids)),
        "n_subjects_train": int(len(train_subj)),
        "n_subjects_test": int(len(test_subj)),
        "n_ad_subjects": n_ad_subj,
        "n_control_subjects": n_cn_subj,
        "subject_level_test_accuracy": round(subject_level_acc, 4),
        "subject_level_test_balanced_accuracy": round(subject_level_bacc, 4),
        # held-out EPOCH-level metrics (positive class = Abnormal)
        "train_accuracy": round(float(tr_acc), 4),
        "test_accuracy": round(float(te_acc), 4),
        "error_rate": round(float(1 - te_acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": {
            "labels": ["Control", "Abnormal"],
            "matrix": [[tn, fp], [fn, tp]],
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        },
        # cross-validation = winning config's per-fold SUBJECT-LEVEL balanced accuracy
        "cv_metric": "subject-level balanced accuracy (repeated StratifiedGroupKFold, train only)",
        "cv_folds": N_FOLDS,
        "cv_repeats": N_REPEATS,
        "cv_scores": cv_scores,
        "cv_mean": round(float(np.mean(cv_scores)), 4),
        "cv_std": round(float(np.std(cv_scores)), 4),
        "roc": {"fpr": [round(float(v), 4) for v in fpr],
                "tpr": [round(float(v), 4) for v in tpr],
                "auc": round(roc_auc, 4)},
        "candidate_comparison": comparison_sorted,
        "feature_separation": feature_separation,
        "class_feature_means": {"Control": means(CLASS_CONTROL),
                                "Abnormal": means(CLASS_ABNORMAL)},
    }

    # Save the DEPLOYED model (refit on all subjects) + the metrics file.
    joblib.dump(clf, Config.ALZ_MODEL_PATH)
    joblib.dump(preproc, Config.SCALER_PATH)
    with open(Config.METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    # A small, valid EDF demo file so the app's "sample recording" upload works.
    # (This is only a format test fixture for the UI, not training data.)
    sample_path = os.path.join(Config.SAMPLE_DIR, "sample_eeg.edf")
    make_sample_edf(sample_path)

    print("\nSaved classifier ->", Config.ALZ_MODEL_PATH)
    print("Saved preproc    ->", Config.SCALER_PATH)
    print("Saved metrics    ->", Config.METRICS_PATH)
    print("Saved sample EDF ->", sample_path)
    print(f"\nBest model: {best_name}  [{sel_txt}]")
    print(f"Subjects: AD={n_ad_subj} Control={n_cn_subj} "
          f"(train {len(train_subj)} / test {len(test_subj)}); FTD excluded.")
    print(f"Epochs:   total={len(y)} train={int(is_train.sum())} test={int(is_test.sum())}")
    print(f"CV (train, subject-level balanced acc): {np.mean(cv_scores):.3f}±{np.std(cv_scores):.3f}")
    print(f"Held-out epoch-level : acc={te_acc:.3f} P={prec:.3f} R={rec:.3f} "
          f"F1={f1:.3f} AUC={roc_auc:.3f}")
    print(f"Held-out subject-level: acc={subject_level_acc:.3f} bal_acc={subject_level_bacc:.3f}")
    print(f"Confusion [TN={tn} FP={fp} FN={fn} TP={tp}]")





# my code

    print("\n========== FINAL METRICS ==========")
    print(f"Accuracy       : {te_acc:.4f}")
    print(f"Precision      : {prec:.4f}")
    print(f"Recall         : {rec:.4f}")
    print(f"F1 Score       : {f1:.4f}")
    print(f"ROC AUC        : {roc_auc:.4f}")
    print(f"Error Rate     : {1 - te_acc:.4f}")
    print(f"Subject Acc    : {subject_level_acc:.4f}")
    print(f"Subject BalAcc : {subject_level_bacc:.4f}")

    print("\n========== CONFUSION MATRIX ==========")
    print(f"TN = {tn}")
    print(f"FP = {fp}")
    print(f"FN = {fn}")
    print(f"TP = {tp}")

if __name__ == "__main__":
    main()
