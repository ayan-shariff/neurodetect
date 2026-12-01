"""
Shared constants for the NeuroDetect EEG pipeline.

Keeping these in one place guarantees that feature extraction, model training
and inference all agree on channel names, feature order and band limits.

The Alzheimer's model uses a CURATED ~10-channel montage (frontal, central,
temporal, parietal and occipital representatives) and a set of regional,
connectivity and complexity features. O1/O2/Fz are always kept so the separate
occipital alpha-asymmetry depression heuristic still works.
"""

# --- EEG electrodes used by the project ------------------------------------
# Curated 11-channel 10-20 montage. O1/O2/Fz stay first so the depression
# alpha-asymmetry (O2 vs O1) and the occipito-frontal coherence story survive.
#   Frontal : Fz, F3, F4      Central : C3, C4
#   Temporal: T5, T6          Parietal: P3, P4      Occipital: O1, O2
REQUIRED_CHANNELS = ["O1", "O2", "Fz", "F3", "F4", "C3", "C4", "T5", "T6", "P3", "P4"]


def _aliases(name, *extra):
    """Common vendor spellings for one electrode.

    map_channels() normalises labels (uppercases, drops spaces and a leading
    'EEG'), so we mainly need the bare name plus the usual reference suffixes.
    """
    variants = [name, f"EEG {name}", f"{name}-REF", f"{name}-LE",
                f"{name}-A1", f"{name}-A2", f"CH {name}"]
    return variants + list(extra)


# T5/T6 are the old 10-20 names for P7/P8 — accept both so modern files map too.
CHANNEL_ALIASES = {
    "O1": _aliases("O1"),
    "O2": _aliases("O2"),
    "Fz": _aliases("FZ"),
    "F3": _aliases("F3"),
    "F4": _aliases("F4"),
    "C3": _aliases("C3"),
    "C4": _aliases("C4"),
    "T5": _aliases("T5", "P7", "EEG P7", "P7-REF", "P7-LE"),
    "T6": _aliases("T6", "P8", "EEG P8", "P8-REF", "P8-LE"),
    "P3": _aliases("P3"),
    "P4": _aliases("P4"),
}

# --- Scalp regions (used to aggregate per-channel features) -----------------
# Insertion order defines the feature order below — do not reorder casually.
REGIONS = {
    "frontal":   ["Fz", "F3", "F4"],
    "central":   ["C3", "C4"],
    "temporal":  ["T5", "T6"],
    "parietal":  ["P3", "P4"],
    "occipital": ["O1", "O2"],
}
_REGION_ORDER = list(REGIONS.keys())
POSTERIOR_REGIONS = ["parietal", "occipital"]   # posterior alpha / peak-alpha sites

# --- Frequency bands (Hz) ---------------------------------------------------
ALPHA_BAND = (8.0, 12.0)          # kept for coherence + depression asymmetry
TOTAL_BAND = (1.0, 40.0)          # denominator for RELATIVE band powers
BANDPASS = (0.5, 45.0)            # preprocessing band-pass
NOTCH_FREQ = None                 # set to 50/60 if line noise is a problem

# Bands used for the regional relative-power features (contiguous, no gaps).
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta":  (12.0, 30.0),
}
_BAND_ORDER = list(BANDS.keys())
ALPHA_PEAK_SEARCH = (6.0, 13.0)   # search window for the individual alpha peak

# Electrode pairs for alpha-band coherence (functional connectivity).
COHERENCE_PAIRS = [("O1", "Fz"), ("O2", "Fz"), ("F3", "P3"), ("F4", "P4"), ("T5", "T6")]

# --- Epoching ---------------------------------------------------------------
EPOCH_SECONDS = 10.0              # presentation: "10-second epochs"

# --- Artifact handling (per-epoch, leakage-free) ----------------------------
# Drop an epoch if ANY channel's peak-to-peak amplitude exceeds this (µV) after
# band-passing — a simple guard against movement/blink bursts. A floor keeps a
# few of the cleanest epochs even for very noisy uploads. Identical in training
# and inference (based only on that epoch's own signal — no labels, no leakage).
ARTIFACT_PTP_UV = 250.0
ARTIFACT_MIN_EPOCHS = 3

# --- Alzheimer's model feature order (DO NOT reorder) ----------------------
# The preprocessing pipeline + classifier are trained on EXACTLY this order.
# Built programmatically so the labels below can never drift out of sync.
ALZ_FEATURE_ORDER = (
    [f"{r}_rel_{b}" for r in _REGION_ORDER for b in _BAND_ORDER]   # 5 regions x 4 bands
    + [f"{r}_theta_alpha" for r in _REGION_ORDER]                  # slowing ratio / region
    + [f"coh_{a}_{b}" for (a, b) in COHERENCE_PAIRS]               # alpha coherence pairs
    + ["posterior_rel_alpha", "alpha_peak_freq"]                   # global summaries
)

# --- Human-readable labels for the UI / report ------------------------------
_REGION_LABEL = {"frontal": "Frontal", "central": "Central", "temporal": "Temporal",
                 "parietal": "Parietal", "occipital": "Occipital"}
_BAND_LABEL = {"delta": "Delta", "theta": "Theta", "alpha": "Alpha", "beta": "Beta"}

FEATURE_LABELS = {}
for _r in _REGION_ORDER:
    for _b in _BAND_ORDER:
        FEATURE_LABELS[f"{_r}_rel_{_b}"] = f"{_REGION_LABEL[_r]} {_BAND_LABEL[_b]} (rel)"
for _r in _REGION_ORDER:
    FEATURE_LABELS[f"{_r}_theta_alpha"] = f"{_REGION_LABEL[_r]} Theta/Alpha"
for _a, _b in COHERENCE_PAIRS:
    FEATURE_LABELS[f"coh_{_a}_{_b}"] = f"Coherence ({_a}-{_b})"
FEATURE_LABELS["posterior_rel_alpha"] = "Posterior Alpha (rel)"
FEATURE_LABELS["alpha_peak_freq"] = "Alpha Peak (Hz)"
FEATURE_LABELS["alpha_asymmetry"] = "Alpha Asymmetry"

# A small, curated subset of headline biomarkers shown in the UI feature table
# and the "features used" list (the full ~32-dim vector still drives the model).
DISPLAY_FEATURES = [
    "occipital_rel_alpha",
    "frontal_rel_theta",
    "parietal_theta_alpha",
    "temporal_rel_alpha",
    "coh_O1_Fz",
    "posterior_rel_alpha",
    "alpha_peak_freq",
]

# Plain-English descriptions for the display features (shown in the UI table).
FEATURE_DESCRIPTIONS = {
    "occipital_rel_alpha": "Relative alpha power (8-12 Hz) over occipital O1/O2",
    "frontal_rel_theta": "Relative theta power (4-8 Hz) over frontal Fz/F3/F4",
    "parietal_theta_alpha": "Theta/alpha power ratio over parietal P3/P4 (slowing)",
    "temporal_rel_alpha": "Relative alpha power over temporal T5/T6",
    "coh_O1_Fz": "Alpha-band coherence between O1 and Fz",
    "posterior_rel_alpha": "Mean relative alpha over posterior (parietal + occipital)",
    "alpha_peak_freq": "Peak alpha frequency (Hz) over posterior sites",
    "alpha_asymmetry": "ln(alpha O2) - ln(alpha O1) — occipital asymmetry (depression)",
}

# --- Class labels -----------------------------------------------------------
CLASS_CONTROL = 0
CLASS_ABNORMAL = 1
CLASS_NAMES = {CLASS_CONTROL: "Control", CLASS_ABNORMAL: "Abnormal"}

# Overall screening decision: recording is flagged "Abnormal" when at least
# this fraction of epochs are classified abnormal.
ABNORMAL_DECISION_THRESHOLD = 0.50

# --- Depression (alpha-asymmetry) heuristic thresholds ----------------------
# Transparent, literature-informed thresholds on occipital alpha asymmetry
# ln(alpha_O2) - ln(alpha_O1). This is a screening heuristic, NOT a trained
# diagnostic model (see neuro/depression.py).
DEPRESSION_THRESHOLDS = {
    "elevated": -0.20,   # asymmetry <= -0.20  -> Elevated indication
    "moderate": -0.05,   # -0.20 < asym <= -0.05 -> Moderate indication
    # asymmetry > -0.05 -> Low indication
}
