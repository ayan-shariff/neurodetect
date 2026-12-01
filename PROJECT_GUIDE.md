# NeuroDetect — Complete Project Guide & Viva Q&A

*AI-Powered EEG Analysis for Early Screening of Alzheimer's & Depression*
MCA final-year project. This document is your end-to-end reference: what every file does, how data flows from upload to PDF, the ML model in depth, the real results, and ~80 likely viva questions with answers.

---

## PART 1 — THE PROJECT IN ONE PAGE

**What it is:** A Flask web application that takes a real EEG recording, runs a genuine signal-processing + machine-learning pipeline, and produces a *screening* (decision-support) indication for **Alzheimer's disease** (trained ML model) and **Depression** (transparent threshold heuristic), with a metrics dashboard and a downloadable PDF report.

**One-line workflow:**
```
LOGIN → UPLOAD EEG → VALIDATE → PREPROCESS → VISUALISE
      → EXTRACT FEATURES → ML MODEL (Alzheimer's) / HEURISTIC (Depression)
      → RESULTS → METRICS → PDF REPORT
```

**The single most important claim of the project:** *Nothing is faked.* Every number shown to the user is a real computed result. The Alzheimer's model is trained on the **real OpenNeuro ds004504** dataset with a strict no-data-leakage protocol, and the reported accuracy is the honest held-out result — **not** targeted to hit a nice number like 95%.

**Headline real results (Alzheimer's vs Control):**
- Best model: **Logistic Regression (C=0.3)** with **SelectKBest (top 16 features)**
- Subject-level cross-validation (training only): **85.9% ± 8.9%** balanced accuracy
- Held-out test (20 unseen subjects, evaluated once): **75.0% subject-level accuracy**, epoch-level accuracy 67.6%, precision 72.6%, recall 75.8%, F1 74.2%, **AUC 0.722**

---

## PART 2 — FOLDER & FILE STRUCTURE (every file, its job)

```
neurodetect/
├── app.py                     # Flask app: all routes, ties the web UI to the pipeline
├── config.py                  # All paths, secret key, upload limits, model-file locations
├── requirements.txt           # Exact Python package versions
├── README.md                  # Project overview / setup
├── PROJECT_GUIDE.md           # (this file) full study guide + Q&A
├── neurodetect.db             # SQLite database (users + analyses) — created on first run
│
├── neuro/                     # The real EEG + ML engine (importable package)
│   ├── constants.py           # Single source of truth: channels, regions, bands,
│   │                          #   feature order, thresholds, class labels
│   ├── eeg_io.py              # Load EEG (MNE) + map the montage by channel name
│   ├── preprocessing.py       # Band-pass filter + 10-s epoching + artifact rejection
│   ├── features.py            # Compute the 32 features (SciPy) per epoch
│   ├── classifier.py          # Load model + classify each epoch (model-agnostic)
│   ├── depression.py          # Alpha-asymmetry threshold heuristic (NOT ML)
│   ├── viz.py                 # EEG waveform → PNG (matplotlib, base64)
│   ├── metrics_viz.py         # 4 dashboard charts → PNG (CV, ROC, features, confusion)
│   ├── db.py                  # SQLite helpers (create/read users + analyses)
│   └── auth.py                # Password hashing (PBKDF2) + @login_required decorator
│
├── models/                    # Training + data acquisition (run offline, not by the web app)
│   ├── ds004504.py            # Downloads REAL ds004504 EEG, extracts features → CSV cache
│   ├── train_model.py         # Trains + selects best model, writes the 3 artifacts below
│   ├── make_sample.py         # Writes a small synthetic demo EDF (UI test fixture only)
│   ├── ds004504_features.csv  # ← THE DATASET on disk: 4,289 rows (epochs), 65 subjects
│   ├── alzheimer_centroid.joblib  # The trained classifier (name is historical; it's LogReg)
│   ├── scaler.joblib          # The fitted StandardScaler + SelectKBest (preprocessing)
│   ├── model_metrics.json     # All honest metrics the dashboard/report read
│   ├── train_run.log          # Console log of the last training run
│   └── _ds_tmp/               # Temp download folder (empty between runs)
│
├── templates/                 # Jinja2 HTML pages
│   ├── base.html              # Shared layout (nav, flash messages, footer)
│   ├── index.html             # Landing page
│   ├── about.html             # What-is-real / methodology / disclaimer
│   ├── register.html          # Sign-up form
│   ├── login.html             # Log-in form
│   ├── analysis.html          # The analysis workspace (upload + run modules)
│   ├── result.html            # Per-analysis results view
│   ├── report.html            # Printable report (feeds the PDF export)
│   ├── metrics.html           # Model-performance dashboard (4 charts + numbers)
│   └── error.html             # Friendly 404/500 page (no tracebacks)
│
├── static/
│   ├── css/styles.css         # Dark-navy / cyan / pink design system
│   └── js/
│       ├── main.js            # Small shared UI helpers
│       ├── analysis.js        # Drives upload → extract → analyze via fetch() calls
│       └── vendor/html2pdf.bundle.min.js  # Client-side HTML→PDF (report download)
│
└── data/
    ├── sample/sample_eeg.edf  # Synthetic 11-channel demo recording (safe to upload)
    ├── uploads/               # Transient user uploads (deleted on logout)
    └── (neurodetect.db lives in project root, not here)
```

**Key architectural idea:** everything the model needs to agree on (channel names, feature order, bands, thresholds) lives in **`neuro/constants.py`**. Both the training script and the live web app import the *same* functions from `neuro/`, which is exactly why "training features" and "inference features" are guaranteed identical.

---

## PART 3 — END-TO-END DATA FLOW (what happens on every click)

1. **Register / Login** (`app.py` → `auth.py`, `db.py`)
   Passwords are hashed with PBKDF2 and stored in SQLite. Login sets a session cookie.

2. **Upload EEG** (`POST /upload-eeg`)
   - File saved to `data/uploads/<uuid>_<name>` with `secure_filename`.
   - `eeg_io.load_raw()` reads it with the correct MNE reader (.edf/.set/.fif/…).
   - `eeg_io.map_channels()` finds the 11 required electrodes by name (with aliases). If any are missing → friendly `EEGError`.
   - `preprocessing.preprocess()` band-passes 0.5–45 Hz and converts to microvolts.
   - `viz.waveform_png()` renders the real signal as a base64 PNG.
   - Metadata + waveform saved to the DB; the analysis gets an `analysis_id`.

3. **Extract Features** (`POST /extract-features`)
   - Re-load → preprocess → `make_epochs()` (10-s windows, artifact epochs dropped).
   - `features.extract_all()` computes the 32 model features + `alpha_asymmetry` **per epoch**, and their averages.
   - Stored in the DB. A short, human-readable subset is shown in the UI table.

4. **Analyze → Alzheimer's** (`POST /analyze/alzheimer`)
   - `classifier.load_alz_model()` loads `scaler.joblib` (StandardScaler+SelectKBest) and `alzheimer_centroid.joblib` (the classifier).
   - `classify_epochs()` scales each epoch's 32-vector, predicts Control/Abnormal per epoch, and returns: total/abnormal/normal epoch counts, **abnormality percentage** (the headline), an overall Control/Abnormal decision (≥50% abnormal epochs → Abnormal), and averaged class scores.

5. **Analyze → Depression** (`POST /analyze/depression`)
   - `depression.depression_risk()` maps the averaged `alpha_asymmetry` to Low / Moderate / Elevated via fixed thresholds. This is a **heuristic**, not the ML model.

6. **Results / Report / Metrics**
   - `/results/<id>` shows the combined view.
   - `/report/<id>` renders a printable page; `html2pdf.js` turns it into a downloadable PDF in the browser.
   - `/metrics` renders 4 honest charts (`metrics_viz.py`) from `model_metrics.json`.

7. **Logout** deletes the user's transient uploaded files; only metadata/features/results remain.

---

## PART 4 — THE MACHINE-LEARNING MODEL IN DEPTH

### 4.1 The montage (11 EEG channels)
`O1, O2, Fz, F3, F4, C3, C4, T5, T6, P3, P4`, grouped into 5 scalp regions:

| Region | Channels | Why it matters in Alzheimer's |
|---|---|---|
| Frontal | Fz, F3, F4 | Early EEG slowing (↑ theta), reduced coherence |
| Central | C3, C4 | Sensorimotor reference |
| Temporal | T5, T6 | Memory-network involvement |
| Parietal | P3, P4 | Posterior slowing, ↓ alpha |
| Occipital | O1, O2 | Dominant resting alpha; asymmetry reference |

### 4.2 The 32 features (per 10-second epoch)
Computed from the **Welch power spectral density** (and SciPy coherence):
- **20** — regional **relative band power** = 5 regions × 4 bands. Bands (as coded): delta 0.5–4, theta 4–8, **alpha 8–12**, **beta 12–30 Hz**. "Relative" = band power ÷ total 1–40 Hz power.
- **5** — regional **theta/alpha ratio** (an EEG "slowing" marker; rises in AD).
- **5** — **alpha-band coherence** for pairs `O1–Fz, O2–Fz, F3–P3, F4–P4, T5–T6` (functional connectivity; drops in AD).
- **2** — **posterior relative alpha** and **mean alpha peak frequency** (the alpha peak slows in AD).

`alpha_asymmetry = ln(alpha_O2) − ln(alpha_O1)` is also computed but **kept out** of the Alzheimer's vector — it feeds only the depression heuristic.

### 4.3 How the best model was chosen (the honest part)
- **65 subjects** (36 Alzheimer's "A" + 29 Control "C"; the 23 FTD "F" subjects excluded).
- **Split by subject** 70/30 → **45 train / 20 test**, stratified by group, fixed seed 42. `assert train.isdisjoint(test)` guarantees no subject is in both.
- **20 candidate configurations** compared = 10 explainable classifiers (LogReg ×3 C values, LDA, linear SVM, RBF SVM, RandomForest ×2, kNN, NearestCentroid) × {all 32 features, top-16}.
- Each candidate is an sklearn `Pipeline(StandardScaler → [SelectKBest] → classifier)`, scored by **repeated (3×5) StratifiedGroupKFold** cross-validation **on the training subjects only**. Because every transform lives in the Pipeline, scaling/feature-selection is refit *inside each fold* — no leakage.
- Selection metric: **subject-level balanced accuracy** (epoch predictions → per-subject majority vote), AUC breaks ties.
- Winner: **LogisticRegression(C=0.3) + top-16**. NearestCentroid (the original baseline) was worst (0.673) — which justifies replacing it.
- Winner is refit on all 45 train subjects, evaluated **once** on the 20 test subjects → the reported held-out numbers.
- For **deployment**, the same configuration is refit on all 65 subjects (standard "use all your data in production"); the honest generalisation estimate remains the held-out block.

### 4.4 The 16 features the model actually kept (SelectKBest)
`frontal_rel_alpha, temporal_rel_theta, temporal_rel_alpha, temporal_rel_beta, parietal_rel_alpha, occipital_rel_delta, occipital_rel_alpha, occipital_rel_beta, frontal_theta_alpha, central_theta_alpha, temporal_theta_alpha, parietal_theta_alpha, occipital_theta_alpha, coh_F3_P3, posterior_rel_alpha, alpha_peak_freq`

### 4.5 Two-artifact deployment
- `scaler.joblib` = the fitted `StandardScaler + SelectKBest` (the pipeline minus its last step).
- `alzheimer_centroid.joblib` = the fitted classifier (the last step). *The filename is historical — it now holds a LogisticRegression, not a NearestCentroid.*
- `load_alz_model()` returns `(preproc, clf)` so `config.py`/`app.py` never had to change.

---

## PART 5 — THE REAL RESULTS (memorise these)

| Metric | Value |
|---|---|
| Best model | LogisticRegression (C=0.3) + SelectKBest(k=16) |
| Subjects | 65 total = 36 AD + 29 Control (FTD excluded) |
| Train / Test subjects | 45 / 20 (disjoint) |
| Epochs | 4,289 total = 2,889 train / 1,400 test |
| **CV (train, subject-level balanced acc)** | **0.859 ± 0.089** |
| Held-out epoch-level accuracy | 0.676 |
| Held-out precision / recall / F1 | 0.726 / 0.758 / 0.742 |
| Held-out AUC | 0.722 |
| **Held-out subject-level accuracy** | **0.750** (15/20 subjects) |
| Held-out subject-level balanced acc | 0.732 |
| Train accuracy | 0.803 |

**Confusion matrix (held-out, epoch-level, n = 1,400):**

|              | Predicted Control | Predicted Abnormal |
|--------------|-------------------|--------------------|
| **Actual Control**  | TN = 297 | FP = 245 |
| **Actual Abnormal** | FN = 208 | TP = 650 |

**No-leakage guarantees:** subject-level split with a runtime `assert` that the sets are disjoint; all scaling/feature-selection fit inside each CV fold; the 20 test subjects touched exactly once; deployment model refit on all 65.

---

## PART 6 — COMPREHENSIVE VIVA Q&A

### A. General / conceptual
**Q1. What is NeuroDetect in one sentence?**
A Flask web app that runs a real EEG signal-processing + machine-learning pipeline to give a *screening* indication for Alzheimer's (trained model) and depression (heuristic), with honest, reproducible metrics.

**Q2. Is this a medical diagnostic tool?**
No. It is a research/decision-support *screening* prototype, not a medical device, and it never claims to diagnose. This wording is deliberate and appears on the About page, Metrics page and every PDF.

**Q3. What is the biggest strength of the project?**
Scientific honesty: real public data, a strict no-leakage protocol, transparent model selection, and metrics that are reported truthfully even though they are below a "nice" 95%.

**Q4. Why two conditions (Alzheimer's and depression) with two different methods?**
Alzheimer's has a labelled public dataset, so a supervised ML model is appropriate. Depression uses a single well-known EEG biomarker (frontal/occipital alpha asymmetry) with transparent thresholds — presented honestly as a heuristic, not a trained classifier.

**Q5. What technologies did you use and why?**
Flask (lightweight Python web framework, easy to wire to the ML code), Jinja2 templates + vanilla JS/CSS (no heavy frontend framework needed), MNE-Python (the standard EEG library), SciPy (spectral features), scikit-learn (models + leakage-safe pipelines), Matplotlib (server-side charts), SQLite (zero-config database), joblib (save/load models), html2pdf.js (client-side PDF).

### B. EEG domain knowledge
**Q6. What is EEG?**
Electroencephalography — recording the brain's electrical activity via scalp electrodes. It has excellent time resolution and is cheap and non-invasive, which makes it attractive for screening.

**Q7. What are the frequency bands and what do they mean?**
Delta (0.5–4 Hz, deep sleep/pathology), theta (4–8 Hz, drowsiness), alpha (8–12 Hz, relaxed wakefulness, strongest at the back of the head with eyes closed), beta (12–30 Hz, active thinking).

**Q8. What does Alzheimer's do to the EEG?**
"Slowing": more delta/theta power, less alpha/beta power, a slower alpha peak frequency, and reduced long-range coherence (connectivity). These are exactly the effects the 32 features capture.

**Q9. Why these 11 channels and not all 19?**
With only 65 subjects, using every channel and derived feature would overfit. A curated 11-channel montage across all five regions keeps good spatial coverage while limiting dimensionality. O1/O2/Fz are always kept so the depression asymmetry and occipito-frontal coherence still work.

**Q10. What is "relative" band power and why use it instead of absolute?**
Relative power = band power ÷ total 1–40 Hz power. It normalises away differences in overall amplitude (electrode impedance, skull thickness, scaling), so subjects are comparable. That normalisation is what makes the feature robust.

**Q11. What is the theta/alpha ratio?**
Theta power divided by alpha power in a region. It goes up when the brain "slows", so it is a compact marker of the AD slowing pattern.

**Q12. What is coherence here?**
Magnitude-squared coherence in the alpha band between an electrode pair — a measure of how synchronised two regions are (functional connectivity). AD tends to reduce long-range coherence.

**Q13. What is alpha peak frequency and why include it?**
The frequency of maximum power in the alpha range over posterior sites. It typically slows in AD, so its value carries diagnostic signal.

### C. Data & dataset
**Q14. What dataset did you use?**
OpenNeuro **ds004504** (Miltiadous et al., 2023): real resting-state, eyes-closed EEG stored as EEGLAB `.set` files. 88 subjects total — 36 Alzheimer's (A), 23 frontotemporal dementia (F), 29 healthy control (C).

**Q15. Which subjects did you actually use?**
Only the 65 A + C subjects. The 23 FTD subjects are excluded because this is a binary "Alzheimer's vs Control" problem.

**Q16. Where is the dataset stored on disk?**
The processed dataset is `models/ds004504_features.csv` (4,289 rows = epochs, 65 subjects). The raw recordings are **not** kept — `models/ds004504.py` streams each subject's file from OpenNeuro's public S3 mirror, extracts features, and deletes the file. The CSV is your local copy.

**Q17. Isn't `sample_eeg.edf` the dataset?**
No — that's a small **synthetic** 11-channel demo file (`make_sample.py`) so the upload flow can be demonstrated. It is a UI fixture, never training data.

**Q18. How big is the raw dataset and how did you handle it?**
~1.5–2 GB. It's downloaded one subject at a time (6 parallel workers) — download → extract features → delete — so disk stays tiny and later runs read instantly from the CSV.

**Q19. How do you know training and inference use the same features?**
`models/ds004504.py` imports and calls the *exact same* `eeg_io`, `preprocessing`, and `features` functions the live app uses. There is only one implementation of the pipeline.

### D. Preprocessing & features
**Q20. Walk me through preprocessing.**
Pick the 11 montage channels in fixed order → band-pass filter 0.5–45 Hz (FIR) → convert to microvolts → cut into 10-second non-overlapping epochs → drop artifact epochs.

**Q21. Why 10-second epochs?**
Long enough for a stable Welch spectral estimate at these frequencies, short enough to yield many samples per subject. 10 s is a common resting-EEG choice.

**Q22. How does artifact rejection work, and is it leakage-safe?**
An epoch is dropped if any channel's peak-to-peak amplitude exceeds 250 µV (movement/blink bursts). It depends only on that epoch's own signal — no labels — so it is applied identically in training and inference and adds no leakage. A floor keeps at least 3 of the cleanest epochs so a noisy upload still returns a result.

**Q23. What is the Welch method?**
A way to estimate the power spectral density by averaging periodograms over overlapping windows — it reduces variance versus a single FFT, giving stable band-power numbers.

**Q24. Why keep `alpha_asymmetry` out of the Alzheimer's model?**
It is a depression biomarker, not an AD one. Mixing it in would blur the story and risk the "ds004504 is a depression dataset" error. It is computed once and routed only to the depression module.

### E. ML model & training
**Q25. What is the final model?**
Logistic Regression (C=0.3, class-weight balanced) on a StandardScaler + SelectKBest(k=16) pipeline.

**Q26. Why Logistic Regression over Random Forest / SVM?**
It won the subject-level cross-validation (0.859 balanced accuracy) and is explainable, linear, well-regularised, and well-suited to a small, wide dataset. Random forests scored lower and are more prone to overfitting here.

**Q27. What is `C` in logistic regression?**
The inverse of regularisation strength. Smaller C = stronger regularisation = simpler model. C=0.3 (fairly strong) won, which fits a small dataset that needs regularisation to generalise.

**Q28. What does `class_weight="balanced"` do?**
It up-weights the minority class so the model isn't biased by the 36-vs-29 (and uneven epoch-count) imbalance.

**Q29. What is SelectKBest and why k=16?**
A univariate feature selector (ANOVA F-test) that keeps the k most individually-informative features. k∈{all, 16} was itself chosen by cross-validation; top-16 generalised better than all 32.

**Q30. Why StandardScaler?**
Logistic regression and SVMs are scale-sensitive; standardising each feature to mean 0 / variance 1 puts them on equal footing and helps convergence.

**Q31. Why balanced accuracy instead of plain accuracy for selection?**
Because of class imbalance. Balanced accuracy is the average of sensitivity and specificity, so a model can't win just by favouring the larger class.

**Q32. Why majority-vote epochs into a subject decision?**
The clinical unit is the *person*, not a 10-second window. Aggregating epochs into one per-subject decision matches how the app reports a recording and how you'd actually screen someone.

**Q33. Why refit on all 65 subjects for deployment?**
Once the honest estimate is obtained from the held-out test, standard practice is to train the shipped model on all available data so it's as good as possible. The reported metrics still come from the held-out split, clearly labelled.

### F. Data leakage & validation (examiners love this)
**Q34. What is data leakage?**
When information from the test set influences training/selection, inflating the score. Here the danger is epochs from the same person in both train and test.

**Q35. How exactly did you prevent it? (four defences)**
(1) Split at the **subject** level with `assert train.isdisjoint(test)`. (2) Choose model/features/hyper-parameters using CV on **training subjects only**. (3) Put every scaler/SelectKBest **inside** an sklearn Pipeline so it's refit within each fold. (4) Touch the test subjects exactly **once**, at the very end.

**Q36. What is StratifiedGroupKFold?**
A cross-validation splitter that keeps each *group* (subject) entirely within one fold (group) while keeping the class ratio balanced across folds (stratified). Perfect for grouped, imbalanced data.

**Q37. Why repeat CV 3×?**
With few subjects, a single 5-fold split is noisy. Repeating with 3 different shuffles (15 folds total) gives a more stable estimate and a meaningful ± standard deviation.

**Q38. Why is the held-out accuracy (75%) lower than the CV score (85.9%)?**
Honesty about small-sample variance. Only 20 test subjects means each subject is worth 5 percentage points, so the single held-out number is high-variance; CV averages over many folds and reads higher. Both are reported; neither is tuned away.

**Q39. Did you pick the model by looking at the test set?**
No. The test set was never consulted during selection — only training-subject CV was. That's the whole point of the protocol.

### G. Web application & architecture
**Q40. Why Flask and not Django?**
The app is small and needs tight, direct coupling to Python ML code. Flask is minimal and gets out of the way; Django would be heavyweight here.

**Q41. How does the browser talk to the server?**
`analysis.js` makes `fetch()` AJAX calls to JSON endpoints (`/upload-eeg`, `/extract-features`, `/analyze/*`) and updates the page without reloads.

**Q42. Why render charts server-side as base64 PNGs?**
Matplotlib (headless Agg backend) produces the charts from the real metrics and embeds them directly as data-URIs in HTML — so they also survive into the client-side PDF with no JS charting dependency.

**Q43. How is the PDF generated?**
The `report.html` page is converted to a PDF in the browser by the vendored `html2pdf.js`. Because charts and the waveform are embedded PNGs, the PDF is self-contained.

**Q44. Why SQLite?**
Zero configuration, single file, perfect for a single-machine academic project. The schema is two tables: `users` and `analyses`.

**Q45. What is stored in the database vs deleted?**
Stored: user account, analysis metadata, extracted features, results. Deleted: the raw uploaded EEG file (removed on logout) — for privacy and disk economy.

**Q46. How do the model files get read at runtime — do I restart the app after retraining?**
No. `app.py` reads `model_metrics.json` and loads the joblib artifacts *per request*, so a fresh `train_model.py` run is picked up without restarting Flask. (You only restart after editing HTML templates when debug is off.)

**Q47. What is the `@login_required` decorator?**
A wrapper on protected routes; if there's no session user it returns 401 JSON for API calls or redirects pages to the login screen.

### H. Security
**Q48. How are passwords stored?**
Hashed with Werkzeug's PBKDF2-SHA256; plaintext is never stored or shown.

**Q49. What other security measures are there?**
HttpOnly + SameSite=Lax session cookies; per-user ownership checks (you get a 404 for someone else's analysis); uploads validated by extension + 200 MB size cap, stored with `secure_filename` + a UUID; custom error pages so no traceback or filesystem path ever leaks (debug is off by default).

**Q50. Can one user see another user's data?**
No. `_owned_analysis_or_404` checks the analysis belongs to the logged-in user and returns 404 otherwise.

### I. Results & metrics interpretation
**Q51. What does the confusion matrix tell you?**
Of 1,400 held-out epochs: 297 controls correctly called control (TN), 650 abnormal correctly called abnormal (TP), 245 controls wrongly flagged (FP), 208 abnormal missed (FN).

**Q52. Precision vs recall here?**
Precision (72.6%) = of epochs flagged abnormal, how many really were. Recall/sensitivity (75.8%) = of truly abnormal epochs, how many we caught. For screening, recall matters — you'd rather not miss a case.

**Q53. What is AUC and why report it?**
Area under the ROC curve (0.722) — the probability the model ranks a random abnormal epoch above a random control one. It's threshold-independent, so it summarises ranking quality regardless of the 50% cut-off.

**Q54. What is the "abnormality percentage" shown to the user?**
The fraction of the recording's epochs classified abnormal. If ≥50%, the overall screening result is "Abnormal". It's the headline number on the results page.

**Q55. Are the abnormal/normal "scores" probabilities?**
They're a *relative* indication (from `predict_proba`/decision score), clearly labelled as not a clinical probability.

**Q56. What are the four charts on the Metrics page?**
(1) Subject-grouped CV score per fold, (2) ROC curve on the held-out test, (3) class-mean comparison of the most discriminative features, (4) the held-out confusion-matrix heatmap.

### J. Depression module
**Q57. How does depression screening work?**
It computes occipital alpha asymmetry = ln(alpha_O2) − ln(alpha_O1) and maps it to Low / Moderate / Elevated with fixed thresholds (≤ −0.20 elevated, ≤ −0.05 moderate). Reduced left-hemisphere alpha is treated as elevated indication.

**Q58. Why a heuristic and not an ML model for depression?**
There was no labelled depression EEG dataset in scope, and alpha asymmetry is a well-known, transparent biomarker. Presenting it as an honest heuristic is better than training a fake-labelled classifier.

**Q59. Is ds004504 a depression dataset?**
**No — it is an Alzheimer's/dementia dataset.** Depression uses only the separate alpha-asymmetry heuristic. Never conflate the two.

### K. Honesty, limitations, future work
**Q60. What are the project's limitations?**
Small sample (65 subjects); a single dataset (no external validation site); 75% held-out accuracy is screening-grade, not diagnostic; the depression module is a heuristic; performance depends on recording quality and the 11 required channels being present.

**Q61. Why not just report the higher CV number as "the accuracy"?**
Because the honest, conservative generalisation estimate is the held-out result. Reporting only the flattering number would be misleading — exactly what the project's ethics forbid.

**Q62. How would you improve it?**
More subjects / multi-site data; richer connectivity features; subject-level probability calibration; external validation; possibly a properly labelled depression dataset; nested CV for an even cleaner selection estimate.

**Q63. If accuracy is only 75%, why is the project valuable?**
It demonstrates a complete, correct, honest ML pipeline end-to-end — the methodology (no leakage, subject-level evaluation, transparent reporting) is the real deliverable, and 75%/0.72 AUC is a realistic result for resting-EEG AD screening at this scale.

### L. Tricky / rapid-fire
**Q64. Why is a file called `alzheimer_centroid.joblib` if it's logistic regression?**
Historical naming from when the baseline was NearestCentroid. The loader is model-agnostic, so the name was kept to avoid touching `config.py`; the content is whatever model won.

**Q65. What makes `classifier.py` "model-agnostic"?**
`_epoch_scores` derives per-class scores from whatever the model supports: `predict_proba` → else `decision_function` (logistic-squashed) → else centroid distance → else hard labels. So swapping the classifier needs no other code changes.

**Q66. What happens if the uploaded EEG is missing a required channel?**
`map_channels` raises an `EEGError` listing exactly which electrodes are missing and what montage is required; the UI shows that message instead of crashing.

**Q67. What is the fixed random seed for and does it bias results?**
Seed 42 makes the split and folds reproducible. It doesn't bias the result — the protocol is fixed *before* seeing the test set; it just makes the experiment repeatable.

**Q68. Why base the overall decision on 50% of epochs?**
It's a simple, defensible majority rule mirroring subject-level voting. The threshold is a named constant and could be tuned if a clinical sensitivity target demanded it.

**Q69. How many total configurations did you evaluate and how?**
20 (10 classifiers × 2 feature-set sizes), each via repeated 3×5 subject-grouped CV on the training subjects — 300 fits per config's evaluation loop, all leakage-safe.

**Q70. Where do the metrics on the dashboard come from?**
`model_metrics.json`, written by `train_model.py` from the real held-out evaluation. The app only reads and visualises them; it never invents numbers.

---

## PART 7 — HOW TO RUN IT (and a demo script for the examiner)

**Run the app (model already trained):**
```
cd C:\Users\ayans\Desktop\claude\neurodetect
python app.py
```
Open http://127.0.0.1:5000 and log in with `demo@neurodetect.local` / `DemoPass123`.
*(If `python` isn't found, use `C:\Users\ayans\anaconda3\python.exe app.py`.)*

**Re-train from scratch (optional; first run downloads ds004504):**
```
python models/train_model.py
```

**Live demo flow to show an examiner:**
1. Log in → go to **Analysis Workspace**.
2. Upload `data\sample\sample_eeg.edf` → point out the real waveform and the 11 mapped channels.
3. Click **Extract Features** → show the feature table.
4. Click **Analyze Alzheimer's** → show abnormality % and result.
5. Click **Analyze Depression** → show the alpha-asymmetry indication.
6. Open **Results** → **Download PDF**.
7. Open **Metrics** → walk through the 4 charts and state the honest held-out numbers.

---

## PART 8 — MINI GLOSSARY

- **Epoch** — a fixed-length slice of the signal (here 10 s).
- **PSD / Welch** — power spectral density; how signal power is distributed over frequency.
- **Relative band power** — a band's share of total power (unit-free, comparable across people).
- **Coherence** — frequency-domain correlation between two channels (connectivity).
- **Balanced accuracy** — mean of sensitivity and specificity (fair under class imbalance).
- **Precision / Recall / F1** — correctness of positive calls / coverage of true positives / their harmonic mean.
- **AUC / ROC** — ranking quality of the classifier across all thresholds.
- **Data leakage** — test information contaminating training; the cardinal sin this project guards against.
- **StratifiedGroupKFold** — CV that groups by subject and stratifies by class.
- **Pipeline** — an sklearn object chaining transforms + model so they're fit together (leakage-safe).
- **StandardScaler** — standardises features to mean 0, variance 1.
- **SelectKBest** — keeps the k most informative features by a statistical test.
- **PBKDF2** — the password-hashing algorithm used for stored credentials.
```
```

*Every number in this guide is the real result from the current trained model (`models/model_metrics.json`, 2026-09-02). Nothing is targeted or fabricated.*
