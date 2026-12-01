"""
Feature extraction (SciPy).

Alzheimer's features (per 10-second epoch, fixed order in
constants.ALZ_FEATURE_ORDER). Computed per channel from the Welch PSD, then
aggregated by scalp region:
    <region>_rel_<band>   -> relative band power (band / total 1-40 Hz)
                             for delta/theta/alpha/beta over each region
    <region>_theta_alpha  -> theta/alpha power ratio (EEG "slowing" marker)
    coh_<a>_<b>           -> mean alpha-band coherence between an electrode pair
    posterior_rel_alpha   -> mean relative alpha over parietal + occipital
    alpha_peak_freq       -> mean posterior peak-alpha frequency (Hz)

Depression feature (kept separate, NOT fed to the Alzheimer's model):
    alpha_asymmetry -> ln(absolute alpha O2) - ln(absolute alpha O1)  (right - left)

All values are genuinely computed from the signal; nothing is fabricated.
"""
import numpy as np
from scipy import signal, integrate

from .constants import (
    ALPHA_BAND, TOTAL_BAND, BANDS, ALPHA_PEAK_SEARCH, REGIONS, POSTERIOR_REGIONS,
    COHERENCE_PAIRS, REQUIRED_CHANNELS, ALZ_FEATURE_ORDER,
)

_EPS = 1e-12


def _welch_psd(x, sfreq):
    nperseg = int(min(len(x), max(sfreq * 2, 256)))
    nperseg = max(nperseg, 64)
    f, pxx = signal.welch(x, fs=sfreq, nperseg=nperseg, detrend="constant")
    return f, pxx


def _bandpower(f, pxx, band):
    lo, hi = band
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return 0.0
    return float(integrate.trapezoid(pxx[mask], f[mask]))


def _relative_bandpowers(f, pxx):
    """Relative power (band / total 1-40 Hz) for every band in BANDS -> dict."""
    total = _bandpower(f, pxx, TOTAL_BAND) + _EPS
    return {name: _bandpower(f, pxx, band) / total for name, band in BANDS.items()}


def _peak_alpha_freq(f, pxx):
    """Frequency (Hz) of maximum PSD within the alpha-peak search window."""
    lo, hi = ALPHA_PEAK_SEARCH
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return 0.0
    fa, pa = f[mask], pxx[mask]
    return float(fa[int(np.argmax(pa))])


def relative_alpha_power(x, sfreq):
    """Alpha (8-12 Hz) power divided by total (1-40 Hz) power -> [0, 1]."""
    f, pxx = _welch_psd(x, sfreq)
    return _bandpower(f, pxx, ALPHA_BAND) / (_bandpower(f, pxx, TOTAL_BAND) + _EPS)


def absolute_alpha_power(x, sfreq):
    """Absolute alpha-band power (µV²) — used for the asymmetry log-ratio."""
    f, pxx = _welch_psd(x, sfreq)
    return _bandpower(f, pxx, ALPHA_BAND)


def alpha_coherence(x, y, sfreq):
    """Mean magnitude-squared coherence between x and y across 8-12 Hz -> [0, 1]."""
    nperseg = int(min(len(x), max(sfreq * 2, 256)))
    nperseg = max(nperseg, 64)
    f, cxy = signal.coherence(x, y, fs=sfreq, nperseg=nperseg)
    lo, hi = ALPHA_BAND
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.mean(cxy[mask]))


def epoch_features(epoch, sfreq):
    """
    Compute all features for one epoch.

    `epoch` is an (n_channels, n_samples) array whose rows are ordered exactly
    as constants.REQUIRED_CHANNELS. Returns a dict with every key in
    ALZ_FEATURE_ORDER plus `alpha_asymmetry`.
    """
    idx = {ch: i for i, ch in enumerate(REQUIRED_CHANNELS)}

    # --- one Welch PSD per channel (reused for every band) ------------------
    psd = {}          # channel -> (f, pxx)
    rel = {}          # channel -> {band: relative power}
    peak = {}         # channel -> peak alpha frequency
    for ch in REQUIRED_CHANNELS:
        f, pxx = _welch_psd(epoch[idx[ch]], sfreq)
        psd[ch] = (f, pxx)
        rel[ch] = _relative_bandpowers(f, pxx)
        peak[ch] = _peak_alpha_freq(f, pxx)

    feats = {}

    # Regional relative band powers (mean over the region's electrodes).
    for region, chans in REGIONS.items():
        for band in BANDS:
            feats[f"{region}_rel_{band}"] = float(np.mean([rel[c][band] for c in chans]))

    # Regional theta/alpha ratio (EEG slowing marker).
    for region in REGIONS:
        theta = feats[f"{region}_rel_theta"]
        alpha = feats[f"{region}_rel_alpha"]
        feats[f"{region}_theta_alpha"] = float(theta / (alpha + _EPS))

    # Alpha-band coherence for the configured electrode pairs.
    for a, b in COHERENCE_PAIRS:
        feats[f"coh_{a}_{b}"] = alpha_coherence(epoch[idx[a]], epoch[idx[b]], sfreq)

    # Global posterior summaries.
    post = [c for r in POSTERIOR_REGIONS for c in REGIONS[r]]
    feats["posterior_rel_alpha"] = float(np.mean([rel[c]["alpha"] for c in post]))
    feats["alpha_peak_freq"] = float(np.mean([peak[c] for c in post]))

    # Depression biomarker (occipital alpha asymmetry, right - left). Reuses the
    # per-channel PSDs already computed for O1/O2 so nothing is recomputed.
    abs_o1 = _bandpower(psd["O1"][0], psd["O1"][1], ALPHA_BAND)
    abs_o2 = _bandpower(psd["O2"][0], psd["O2"][1], ALPHA_BAND)
    feats["alpha_asymmetry"] = float(np.log(abs_o2 + _EPS) - np.log(abs_o1 + _EPS))

    return feats


def alz_vector(feats):
    """Ordered numpy vector for the Alzheimer's model (pipeline input)."""
    return np.array([feats[k] for k in ALZ_FEATURE_ORDER], dtype=float)


def extract_all(epochs, sfreq):
    """
    Compute per-epoch features and their averages.

    Returns
    -------
    per_epoch : list[dict]
    averaged  : dict   (mean of every feature across epochs)
    """
    per_epoch = [epoch_features(ep, sfreq) for ep in epochs]
    keys = per_epoch[0].keys()
    averaged = {k: float(np.mean([e[k] for e in per_epoch])) for k in keys}
    return per_epoch, averaged




    #          Clean 10-sec EEG epoch
    #                    │
    #                    ▼
    #           ┌─────────────────┐
    #           │   Welch PSD      │
    #           │  for 11 channels │
    #           └────────┬────────┘
    #                    │
    #       ┌────────────┼──────────────┐
    #       │            │              │
    #       ▼            ▼              ▼
    #  Band powers    Alpha peak     Coherence
    #       │            │              │
    #       ▼            ▼              ▼
    # 5 regions      Posterior      5 electrode
    # × 4 bands      peak alpha        pairs
    #       │
    #       ▼
    #    20 features
    #       │
    #       ├── 5 theta/alpha ratios
    #       │
    #       ├── posterior_rel_alpha
    #       │
    #       └── alpha_peak_freq
    #                    │
    #                    ▼
    #           32 Alzheimer features
    #                    │
    #                    ▼
    #              ML classifier
    #                    │
    #             Control/Abnormal


    #    O1 alpha ─────┐
    #                  ├── ln(O2) - ln(O1)
    #    O2 alpha ─────┘
    #                  │
    #                  ▼
    #           Alpha asymmetry
    #                  │
    #                  ▼
    #        Depression screening

#     Q1. What is PSD?

# "PSD, or Power Spectral Density, represents how signal power is distributed across frequencies. We estimate it using Welch's method."

# Q2. Why use Welch's method?

# "We use Welch's method from SciPy to estimate the PSD of each EEG channel for frequency-domain feature extraction."

# Q3. What is relative band power?

# "It is the power in a specific frequency band divided by the total power from 1 to 40 Hz."

# Q4. What frequency bands do you use?

# "Delta, theta, alpha and beta. In our configuration they are 0.5–4, 4–8, 8–12 and 12–30 Hz."

# Q5. How many regional power features?

# "Twenty: five scalp regions multiplied by four frequency bands."

# Q6. How many total Alzheimer's features?

# "32 features."

# Q7. How do you get 32?

# "20 regional band-power features, 5 regional theta/alpha ratios, 5 coherence features, 1 posterior relative-alpha feature, and 1 alpha peak-frequency feature."

# Q8. What is coherence?

# "It measures the frequency-specific relationship between two EEG signals. We calculate mean magnitude-squared coherence in the alpha band for five configured electrode pairs."

# Q9. What is alpha peak frequency?

# "It is the frequency with the maximum PSD within the 6–13 Hz alpha-peak search window, averaged over the posterior channels."

# Q10. Is alpha asymmetry part of the Alzheimer's model?

# "No. Alpha asymmetry is kept separate and is used as a depression screening biomarker. The Alzheimer's model receives only the 32 features in ALZ_FEATURE_ORDER."