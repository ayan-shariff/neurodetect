# NeuroDetect — AI-Powered EEG Analysis for Early Screening of Alzheimer's & Depression

A Flask web application that runs a **real, end-to-end EEG screening pipeline**:

```
USER → LOGIN → EEG UPLOAD → VALIDATION → PREPROCESSING → VISUALIZATION
     → FEATURE EXTRACTION → DIAGNOSTIC MODULE → ML MODEL → RESULT → METRICS → PDF REPORT
```

It is a **research / decision-support prototype**, not a medical device, and does not
produce clinical diagnoses.

The research dashboard also provides transparent signal-quality checks,
interactive original/preprocessed waveform viewing, measured Delta–Gamma spectra,
PSD and MNE-montage scalp maps, exact per-epoch CSV export, and faithful SHAP
explanations for the deployed linear Alzheimer's classifier. These additions are
observational: they do **not** change the original preprocessing, 32-feature order,
trained artifacts, prediction behavior, or separate depression heuristic. See
[`docs/SCIENTIFIC_METHODS.md`](docs/SCIENTIFIC_METHODS.md) for thresholds and limits.

---

## What is real

* **Fully real:** EEG loading (MNE-Python), preprocessing/filtering, feature extraction
  (SciPy — regional relative band powers, theta/alpha slowing ratios, magnitude-squared
  coherence, alpha peak frequency, occipital alpha asymmetry), 10-second epoching,
  per-epoch abnormality percentage, the depression alpha-asymmetry heuristic, and every
  metric on the Metrics page.
* **Training data:** the Alzheimer's classifier is trained on the **real OpenNeuro
  ds004504 dataset** — its Alzheimer's and healthy-control subjects (the frontotemporal-
  dementia group is excluded). `models/ds004504.py` downloads the recordings from OpenNeuro
  and extracts the model features with the **same preprocessing/feature code used at
  inference**.
* **Model selection is honest, not hand-picked:** several explainable classifiers
  (logistic regression, LDA, linear/RBF SVM, random forest, k-NN, nearest-centroid) are
  compared by **repeated subject-grouped cross-validation on the training subjects only**;
  the winner is refit and evaluated **once** on the held-out test subjects. The reported
  accuracy/precision/recall/F1/AUC/confusion matrix are those true held-out numbers —
  nothing is targeted or hand-entered.
* **No data leakage:** train/test is split at the **subject level** (no subject appears in
  both sets), and every transform (scaling, feature selection) is fit *inside* each CV
  fold. ds004504 is an Alzheimer's/dementia dataset — it is **not** used for the separate
  alpha-asymmetry depression indicator.

Nothing in the UI is a hard-coded/fake prediction, accuracy, or confidence value.

---

## EEG background

NeuroDetect analyses a curated **11-channel 10–20 montage**, grouped into five regions:

| Region        | Channels     | Why it matters in AD                          |
|---------------|--------------|-----------------------------------------------|
| **Frontal**   | Fz, F3, F4   | Early slowing (↑ theta) and reduced coherence |
| **Central**   | C3, C4       | Sensorimotor reference                        |
| **Temporal**  | T5, T6       | Memory-network involvement                    |
| **Parietal**  | P3, P4       | Posterior slowing, ↓ alpha                    |
| **Occipital** | O1, O2       | Dominant resting alpha; asymmetry reference   |

* **Bands:** delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30 Hz.
* **Alzheimer's features (32):** per-region relative band power (5×4 = 20), per-region
  theta/alpha slowing ratio (5), alpha-band coherence for `O1–Fz, O2–Fz, F3–P3, F4–P4,
  T5–T6` (5), posterior relative alpha and mean alpha peak frequency (2). AD typically
  shows ↑ delta/theta, ↓ alpha/beta, and reduced long-range coherence.
* **Depression biomarker:** Alpha Asymmetry = `ln(alpha_O2) − ln(alpha_O1)` — an occipital
  feature feeding a transparent threshold heuristic, kept **out** of the Alzheimer's model.

---

## Setup

```bash
# 1. (recommended) create/activate an environment, then install deps
pip install -r requirements.txt

# 2. train the model (creates models/*.joblib + model_metrics.json + a sample EDF)
#    First run downloads the real ds004504 EEG recordings from OpenNeuro
#    (~1.5-2 GB, streamed one subject at a time) and caches the extracted
#    features to models/ds004504_features.csv, so later runs are fast.
python models/train_model.py

# 3. run the app
python app.py
```

Then open **http://127.0.0.1:5000**.

On the first local run, NeuroDetect creates an ignored random Flask session key
at `data/.secret_key`, so registration and login work without extra setup. For a
deployed instance, set the `SECRET_KEY` environment variable to a long random
value instead; it takes precedence over the local key file.

A ready-made test recording is written to `data/sample/sample_eeg.edf` — register an
account, log in, and upload it in the Analysis Workspace.

### Model / data files required

* `models/alzheimer_centroid.joblib` — trained Alzheimer's classifier (best model chosen by CV)
* `models/scaler.joblib` — fitted StandardScaler (+ any in-fold feature selector), fixed feature order
* `models/model_metrics.json` — honest metrics used by the Metrics page & report

All three are produced by `python models/train_model.py`.

---

## Project structure

```
neurodetect/
├── app.py                     # Flask routes wiring the browser to the pipeline
├── config.py                  # paths, secret key, upload limits, allowed extensions
├── requirements.txt
├── neuro/
│   ├── constants.py           # channels, bands, epoch length, feature order, thresholds
│   ├── eeg_io.py              # MNE loaders + channel mapping (11-channel montage + aliases)
│   ├── preprocessing.py       # band-pass filter + 10-second epoching + artifact rejection
│   ├── features.py            # regional band power / theta-alpha / coherence / asymmetry (SciPy)
│   ├── classifier.py          # model load (scaler+clf) + per-epoch classification
│   ├── depression.py          # transparent alpha-asymmetry risk heuristic
│   ├── viz.py                 # EEG waveform PNG (Matplotlib, base64)
│   ├── metrics_viz.py         # CV / ROC / feature / confusion charts
│   ├── quality.py             # channel quality + transparent artifact heuristics
│   ├── advanced.py            # Delta–Gamma PSD, regions, hemispheres, scalp data
│   ├── xai.py                 # faithful SHAP explanation of the saved classifier
│   ├── db.py                  # SQLite (users + analyses)
│   └── auth.py                # password hashing, sessions, login_required
├── models/
│   ├── ds004504.py            # downloads real ds004504 EEG + extracts features (CSV cache)
│   ├── train_model.py         # trains model on ds004504 + writes real metrics + sample EDF
│   └── make_sample.py         # standards-compliant EDF writer for a small UI demo fixture
├── templates/                 # base, index, about, login, register, analysis,
│                              # result, report, metrics, error
├── static/
│   ├── css/styles.css         # dark-navy / cyan / pink design system
│   └── js/                    # workflow + interactive EEG/spectral visualizations
├── docs/SCIENTIFIC_METHODS.md # methods, thresholds and scientific limitations
└── data/                      # uploads/ (transient), sample/sample_eeg.edf, neurodetect.db
```

---

## Security

* Passwords hashed with Werkzeug PBKDF2 (never stored or shown in plaintext / reports).
* Session-based auth; analysis routes are protected by `login_required`.
* Per-user ownership checks — a user cannot access another user's analysis (404 otherwise).
* Uploads validated by extension + size (200 MB), stored with `secure_filename` + UUID,
  and **deleted on logout**. Only metadata, features and results are persisted.
* Error handlers return friendly messages — no tracebacks or filesystem paths reach the client.

---

## Disclaimer

NeuroDetect is intended for academic research and screening support only. It is **not** a
substitute for professional medical diagnosis.
