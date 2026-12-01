# Literature Review — NeuroDetect

### EEG-based screening for Alzheimer's disease and depression using signal processing and machine learning

**Scope of comparison:** recent peer-reviewed work (2020–2026) on EEG + signal processing + machine learning for
Alzheimer's/dementia and for depression. All papers below are real, indexed works; each DOI resolves at
`https://doi.org/<DOI>` (full links in the last section).

---

## Table 1 — Reviewed papers (2020–2026)

| No. | Author(s)                             | Title                                                                                                                                                      | Year | Description                                                                                                                                                                                                                                                                                                               |
| --- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Pirrone D., Weitschek E., et al.      | EEG Signal Processing and Supervised Machine Learning to Early Diagnose Alzheimer's Disease                                                                | 2022 | Extracts band-power biomarkers from resting EEG using FIR filtering and classifies Alzheimer's disease (AD), mild cognitive impairment (MCI) and healthy controls (105 subjects) with supervised ML, reaching up to ~97% accuracy on binary tasks. Closest in spirit to NeuroDetect's supervised-ML Alzheimer's pipeline. |
| 2   | Kim M., Youn Y., Paik J.              | Deep learning-based EEG analysis to classify normal, mild cognitive impairment, and dementia: Algorithms and dataset                                       | 2023 | Proposes deep-learning models and releases an EEG dataset to separate healthy, MCI and dementia subjects from resting-state EEG.                                                                                                                                                                                          |
| 3   | Saeed F., Aldera S.                   | Explainable EEG-based machine learning for early diagnosis of Alzheimer's disease and frontotemporal dementia                                              | 2026 | Builds an _explainable_ ML pipeline on resting EEG to distinguish AD, frontotemporal dementia (FTD) and controls, emphasising interpretability of the predictive features (same AD/FTD/HC resting-EEG design family that NeuroDetect's Alzheimer's model is trained on).                                                  |
| 4   | Aljalal M., Molinas M., et al.        | Mild cognitive impairment detection with optimally selected EEG channels based on variational mode decomposition and supervised machine learning           | 2024 | Detects MCI (an early Alzheimer's stage) by decomposing EEG with variational mode decomposition, selecting optimal channels, and applying supervised ML classifiers.                                                                                                                                                      |
| 5   | Vo T., Ibrahim A., et al.             | Extraction and interpretation of EEG features for diagnosis and severity prediction of Alzheimer's Disease and Frontotemporal dementia using deep learning | 2026 | Extracts and interprets EEG features with deep-learning models to both diagnose and grade the severity of AD and FTD.                                                                                                                                                                                                     |
| 6   | Sharma G., Joshi A., et al.           | DepCap: A Smart Healthcare Framework for EEG Based Depression Detection Using Time-Frequency Response and Deep Neural Network                              | 2023 | Converts EEG into time–frequency representations and classifies depression with a deep neural network inside a proposed "smart healthcare" processing framework.                                                                                                                                                          |
| 7   | Nikjeh M., Dehghani M., et al.        | Depression Identification Using Asymmetry Matrix and Machine Learning Algorithms                                                                           | 2023 | Computes an _interhemispheric EEG asymmetry_ matrix (theta/beta power, theta-to-alpha ratio, individual alpha frequency) from 24 depressed + 24 healthy subjects and classifies with SVM, logistic regression and MLP. Methodologically the closest paper to NeuroDetect's alpha-asymmetry depression indicator.          |
| 8   | Suzuki K., Laohakangvalvit T., et al. | Machine-Learning-Based Depression Detection Model from EEG Data Obtained by Consumer-Grade EEG Device                                                      | 2024 | Detects depression from low-cost consumer-grade EEG by computing power-spectrum, asymmetry, complexity and connectivity indices, selecting features, and training a LightGBM model.                                                                                                                                       |
| 9   | Boby K., Veerasingam S.               | Depression diagnosis: EEG-based cognitive biomarkers and machine learning                                                                                  | 2025 | Derives EEG cognitive biomarkers and uses machine learning to discriminate depressed from healthy individuals.                                                                                                                                                                                                            |
| 10  | Mohammed H., Diykh M.                 | Improving EEG major depression disorder classification using FBSE coupled with domain adaptation method based machine learning algorithms                  | 2023 | Classifies major depressive disorder from EEG using Fourier–Bessel series expansion for feature extraction, combined with domain-adaptation ML to improve cross-subject robustness.                                                                                                                                       |

---

## Table 2 — Feature / capability comparison

**Feature legend** (each F is a technology/capability; ✓ = present or reported, ✗ = not present / not reported):

| Code   | Feature                                                                                |
| ------ | -------------------------------------------------------------------------------------- |
| **F1** | EEG-based signal acquisition / analysis                                                |
| **F2** | Automated preprocessing (filtering, epoching, artifact handling)                       |
| **F3** | Explicit quantitative biomarker features (band power / spectral / asymmetry / entropy) |
| **F4** | Machine-learning or deep-learning classifier                                           |
| **F5** | Alzheimer's disease / dementia / MCI screening                                         |
| **F6** | Depression screening                                                                   |
| **F7** | Interactive web / software application interface                                       |
| **F8** | Automated clinical report generation (e.g. PDF)                                        |
| **F9** | Multi-user patient-record management with per-doctor data isolation                    |

| No.    | Title (paper)                                               | F1    | F2    | F3    | F4    | F5    | F6    | F7    | F8    | F9    | ✓ total |
| ------ | ----------------------------------------------------------- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | :-----: |
| 1      | EEG + supervised ML for early AD (Pirrone, 2022)            | ✓     | ✓     | ✓     | ✓     | ✓     | ✗     | ✗     | ✗     | ✗     |    5    |
| 2      | Deep-learning EEG for MCI/dementia (Kim, 2023)              | ✓     | ✓     | ✗     | ✓     | ✓     | ✗     | ✗     | ✗     | ✗     |    4    |
| 3      | Explainable EEG ML for AD/FTD (Saeed, 2026)                 | ✓     | ✓     | ✓     | ✓     | ✓     | ✗     | ✗     | ✗     | ✗     |    5    |
| 4      | VMD + channel-selection ML for MCI (Aljalal, 2024)          | ✓     | ✓     | ✓     | ✓     | ✓     | ✗     | ✗     | ✗     | ✗     |    5    |
| 5      | Deep-learning EEG features for AD/FTD (Vo, 2026)            | ✓     | ✓     | ✓     | ✓     | ✓     | ✗     | ✗     | ✗     | ✗     |    5    |
| 6      | DepCap time–frequency DNN for depression (Sharma, 2023)     | ✓     | ✓     | ✓     | ✓     | ✗     | ✓     | ✗     | ✗     | ✗     |    5    |
| 7      | Asymmetry-matrix ML for depression (Nikjeh, 2023)           | ✓     | ✓     | ✓     | ✓     | ✗     | ✓     | ✗     | ✗     | ✗     |    5    |
| 8      | Consumer-grade EEG + LightGBM for depression (Suzuki, 2024) | ✓     | ✓     | ✓     | ✓     | ✗     | ✓     | ✗     | ✗     | ✗     |    5    |
| 9      | EEG cognitive biomarkers + ML for depression (Boby, 2025)   | ✓     | ✓     | ✓     | ✓     | ✗     | ✓     | ✗     | ✗     | ✗     |    5    |
| 10     | FBSE + domain-adaptation ML for MDD (Mohammed, 2023)        | ✓     | ✓     | ✓     | ✓     | ✗     | ✓     | ✗     | ✗     | ✗     |    5    |
| **11** | **NeuroDetect (my system)**                                 | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** |  **9**  |

### Where NeuroDetect gains its extra weightage (and an honesty note)

NeuroDetect scores highest **not by claiming a better algorithm**, but by being an **end-to-end, deployable
screening application** rather than a single research algorithm:

- **Dual-condition coverage (F5 + F6):** every reviewed paper targets _either_ dementia/Alzheimer's _or_ depression.
  NeuroDetect screens for **both** in one pipeline.
- **Clinical-workflow integration (F7 + F8 + F9):** the reviewed works are research models/scripts — none ship an
  interactive web interface, automated PDF reporting, or multi-doctor patient management with data isolation.
  NeuroDetect provides all three.

**Important fairness/honesty points (do not overstate these in your report):**

- Several reviewed papers use **more sophisticated models** (deep neural networks, transformers) than NeuroDetect's
  **Logistic Regression**, and some report high accuracy on curated datasets. The comparison axis above is
  _capability/coverage of a usable screening tool_, **not** raw diagnostic accuracy.
- NeuroDetect's **F4 (machine-learning classifier)** refers specifically to its **Alzheimer's screening**, which is a
  **supervised ML model (Logistic Regression) trained on the real OpenNeuro ds004504 Alzheimer's/dementia EEG dataset**.
- NeuroDetect's **F6 (depression screening)** is a **transparent occipital alpha-asymmetry threshold heuristic — it is
  NOT machine learning** and is not trained on labelled depression data. The ✓ marks only that the tool _screens_ for
  depression, by a documented rule-based method.
- NeuroDetect is a **research / educational screening prototype, not a clinical diagnostic device.**

---

## Paper links

1. Pirrone D., Weitschek E., et al. (2022). _EEG Signal Processing and Supervised Machine Learning to Early Diagnose Alzheimer's Disease._ **Applied Sciences.** https://doi.org/10.3390/app12115413
2. Kim M., Youn Y., Paik J. (2023). _Deep learning-based EEG analysis to classify normal, mild cognitive impairment, and dementia: Algorithms and dataset._ **NeuroImage.** https://doi.org/10.1016/j.neuroimage.2023.120054
3. Saeed F., Aldera S. (2026). _Explainable EEG-based machine learning for early diagnosis of Alzheimer's disease and frontotemporal dementia._ **Scientific Reports.** https://doi.org/10.1038/s41598-026-57069-1
4. Aljalal M., Molinas M., et al. (2024). _Mild cognitive impairment detection with optimally selected EEG channels based on variational mode decomposition and supervised machine learning._ **Biomedical Signal Processing and Control.** https://doi.org/10.1016/j.bspc.2023.105462
5. Vo T., Ibrahim A., et al. (2026). _Extraction and interpretation of EEG features for diagnosis and severity prediction of Alzheimer's Disease and Frontotemporal dementia using deep learning._ **Biomedical Signal Processing and Control.** https://doi.org/10.1016/j.bspc.2025.108667
6. Sharma G., Joshi A., et al. (2023). _DepCap: A Smart Healthcare Framework for EEG Based Depression Detection Using Time-Frequency Response and Deep Neural Network._ **IEEE Access.** https://doi.org/10.1109/access.2023.3275024
7. Nikjeh M., Dehghani M., et al. (2023). _Depression Identification Using Asymmetry Matrix and Machine Learning Algorithms._ **Frontiers in Biomedical Technologies.** https://doi.org/10.18502/fbt.v11i1.14514
8. Suzuki K., Laohakangvalvit T., et al. (2024). _Machine-Learning-Based Depression Detection Model from Electroencephalograph (EEG) Data Obtained by Consumer-Grade EEG Device._ **Brain Sciences.** https://doi.org/10.3390/brainsci14111107
9. Boby K., Veerasingam S. (2025). _Depression diagnosis: EEG-based cognitive biomarkers and machine learning._ **Behavioural Brain Research.** https://doi.org/10.1016/j.bbr.2024.115325
10. Mohammed H., Diykh M. (2023). _Improving EEG major depression disorder classification using FBSE coupled with domain adaptation method based machine learning algorithms._ **Biomedical Signal Processing and Control.** https://doi.org/10.1016/j.bspc.2023.104923

---

_All bibliographic details (authors, titles, years, venues, DOIs) were retrieved and verified against the CrossRef
registry. Feature marks reflect each paper's primary reported scope; a paper may address additional aspects in
supplementary material._
