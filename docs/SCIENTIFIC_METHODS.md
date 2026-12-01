# NeuroDetect Scientific Methods: Quality, Extended Analysis, and XAI

This document describes the **implemented calculations** added around the existing NeuroDetect pipeline. These additions do not change the fixed 32-feature Alzheimer's input, preprocessing behavior, trained artifacts, or depression thresholds.

## 1. EEG signal-quality score

Quality is assessed on the unfiltered required montage returned by MNE and converted from volts to microvolts. For computational safety, recordings longer than five minutes use the first five minutes for quality heuristics; the report explicitly states when this cap is applied. The full recording is still used by the established analysis pipeline.

### Hard processing checks

- All required electrodes must map through the same alias table used by inference.
- Sampling frequency must be greater than 90 Hz so that the existing 45 Hz high cutoff is below Nyquist.
- Samples must be finite; NaN or infinity blocks processing rather than being silently replaced.
- The recording must contain signal samples.

### Channel checks

| Check | Implemented method |
|---|---|
| Flatline | Overlapping 2-second windows; warning when standard deviation is below 0.5 µV or peak-to-peak range is below 2 µV. |
| Extreme amplitude | Channel peak-to-peak range above 500 µV. |
| Relative channel outlier | RMS greater than the channel median plus four robust MAD units and at least 2.5 times the median. |
| High-frequency noise | Welch 30–45 Hz power divided by 1–45 Hz power; warning threshold 0.35. |
| Line noise | Welch power around 50 and 60 Hz where the sampling rate permits it. This is measured on the original signal. |
| Possible eye blinks | Peaks in frontal 0.5–4 Hz signal, with robust amplitude/prominence and refractory-period criteria. More than 30 possible events/minute triggers a warning. |
| Possible muscle activity | One-second 20–45 Hz RMS windows exceeding a robust within-channel threshold; more than 10% elevated windows triggers a warning. |

The overall 0–100 score combines channel scores with montage, sampling-frequency, and duration penalties. Grades are **Excellent (≥90)**, **Good (≥75)**, **Caution (≥55)**, and **Poor (<55)**. This score is an acquisition heuristic—not a learned score, clinical grade, or diagnosis. Blink and muscle labels are deliberately phrased as *possible* artifacts.

## 2. Before/after signal comparison

The original mapped signal and the output of the existing `preprocessing.preprocess()` call are visualized side by side. RMS, peak-to-peak range, and high-frequency ratio are reported before and after filtering. A reduction is not described as proof that physiological artifacts were removed.

## 3. Extended brain-wave analysis

`neuro/advanced.py` receives the same artifact-screened epochs used for feature extraction. Welch PSD is computed per epoch and channel, then averaged across epochs. The following descriptive bands are integrated:

- Delta: 0.5–4 Hz
- Theta: 4–8 Hz
- Alpha: 8–12 Hz
- Beta: 12–30 Hz
- Gamma: 30–45 Hz

Both absolute power (µV²) and relative power are reported. Extended relative power uses a documented 0.5–45 Hz denominator. This is intentionally distinct from the fixed Alzheimer's features, whose original 1–40 Hz denominator remains unchanged.

Regional values average the existing frontal, central, temporal, parietal, and occipital channel groups. Left/right views use paired lateral electrodes; Fz is excluded from hemisphere comparisons. Theta/alpha ratios and `ln(alpha O2) − ln(alpha O1)` are derived from the measured band powers.

Scalp coordinates come from MNE's `standard_1020` montage. T5/T6 use their recognized modern P7/P8 positions if needed. A channel without a real montage position is omitted; no coordinate or brain activity is invented.

## 4. Explainable AI

Explanations apply **only** to the saved Alzheimer's estimator. The depression result remains a separate, transparent threshold heuristic and never receives Alzheimer's SHAP values.

The current artifacts are:

1. `StandardScaler`
2. `SelectKBest(k=16)`
3. Binary `LogisticRegression`

The explanation is calculated in the classifier's transformed 16-feature space. When the SHAP package is available, NeuroDetect uses `shap.LinearExplainer` with deterministic rows from the real cached ds004504 feature table as background. If SHAP cannot be imported, the exact linear interventional identity is used:

```text
SHAP_j = coefficient_j × (transformed_value_j − background_mean_j)
```

For linear log-odds models this is an exact additive decomposition, not a surrogate. Positive values move the estimator toward class 1 (Abnormal); negative values move it toward class 0 (Control). Aggregate plots explain mean epoch log-odds. The existing final recording decision remains its unchanged majority vote, so the UI states that these are related but not identical summaries.

SHAP explains the model's calculation. It does not establish biological causality, confirm disease, or make the model clinically validated.

## 5. Reproducibility and data provenance

- Advanced values are computed from uploaded measurements, never hard-coded examples.
- Metrics pages and reports read the existing `models/model_metrics.json` artifact.
- The model and scaler files are read only; application analysis does not retrain or overwrite them.
- Per-epoch CSV export preserves `ALZ_FEATURE_ORDER` exactly and appends the separate alpha-asymmetry value after the 32 model features.
