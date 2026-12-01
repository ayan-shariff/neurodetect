"""
NeuroDetect signal-processing + ML package.

Modules
-------
constants      : channel names, feature order, band definitions, epoch length
eeg_io         : MNE-based loading, validation and O1/O2/Fz channel mapping
preprocessing  : filtering + 10-second epoching
features       : alpha power, coherence and alpha asymmetry (SciPy)
classifier     : model-agnostic per-epoch Alzheimer's classification
depression     : alpha-asymmetry based depression-risk indication
viz            : matplotlib EEG waveform rendering (base64 PNG)
db             : lightweight SQLite persistence
auth           : password hashing + session helpers
quality        : transparent channel and artifact quality heuristics
advanced       : model-independent Delta-Gamma, PSD and scalp measurements
xai            : faithful linear SHAP explanations for the saved estimator
"""
