"""
Preprocessing + epoching.

It performs 3 major jobs:

Selects the required 11 EEG channels
Cleans the signal using a 0.5–45 Hz band-pass filter
Divides the recording into 10-second pieces and removes very noisy pieces

raw
 ↓
pick the curated montage
 ↓
band-pass 0.5–45 Hz
 ↓
microvolts
 ↓
10-second non-overlapping epochs
 ↓
drop artifact epochs
"""
import numpy as np

from .constants import (
    BANDPASS, NOTCH_FREQ, EPOCH_SECONDS, REQUIRED_CHANNELS,
    ARTIFACT_PTP_UV, ARTIFACT_MIN_EPOCHS,
)
from .eeg_io import EEGError


def mapped_data_uv(raw, mapping):
    """Return the unfiltered required montage in microvolts.

    This read-only companion to :func:`preprocess` exists for quality checks and
    before/after visualisation.  It deliberately performs no filtering,
    resampling, referencing, interpolation or artifact removal and therefore
    cannot alter the established model pipeline.
    """
    ordered = [mapping[c] for c in REQUIRED_CHANNELS]
    data = raw.get_data(picks=ordered) * 1e6
    return data, float(raw.info["sfreq"])


def preprocess(raw, mapping):
    """
    Band-pass filter and return (data, sfreq) where `data` is shape
    (n_channels, n_samples) with rows ordered as constants.REQUIRED_CHANNELS,
    in microvolts.
    """
    raw = raw.copy()
    ordered = [mapping[c] for c in REQUIRED_CHANNELS]  # curated montage, fixed order
    raw.pick(ordered)

    # Band-pass; optional notch for line noise.
    raw.filter(BANDPASS[0], BANDPASS[1], fir_design="firwin", verbose="ERROR")
    if NOTCH_FREQ:
        raw.notch_filter(NOTCH_FREQ, verbose="ERROR")

    data = raw.get_data()  # volts, shape (n_channels, n)
    data = data * 1e6      # -> microvolts
    sfreq = float(raw.info["sfreq"])
    return data, sfreq


def _reject_artifact_epochs(epochs):
    """
    Drop epochs whose worst-channel peak-to-peak amplitude exceeds
    ARTIFACT_PTP_UV (µV). Purely per-epoch (no labels) so it is applied
    identically in training and inference and introduces no leakage.

    A floor keeps at least ARTIFACT_MIN_EPOCHS of the cleanest epochs so a noisy
    upload still produces a result instead of failing.
    """
    if len(epochs) <= ARTIFACT_MIN_EPOCHS:
        return epochs
    ptp = np.array([float(np.max(np.ptp(ep, axis=1))) for ep in epochs])
    keep = [ep for ep, p in zip(epochs, ptp) if p <= ARTIFACT_PTP_UV]
    if len(keep) >= ARTIFACT_MIN_EPOCHS:
        return keep
    # Everything looks noisy: fall back to the cleanest few by peak-to-peak.
    order = np.argsort(ptp)[:ARTIFACT_MIN_EPOCHS]
    return [epochs[i] for i in order]


def make_epochs(data, sfreq, epoch_seconds=EPOCH_SECONDS):
    """
    Split (n_channels, n) data into a list of (n_channels, epoch_len) arrays of
    `epoch_seconds`, then drop artifact epochs.

    If the recording is shorter than one epoch, the whole recording is used as
    a single epoch (handled gracefully rather than erroring).
    """
    n = data.shape[1]
    epoch_len = int(round(epoch_seconds * sfreq))
    if epoch_len <= 0:
        raise EEGError("Invalid sampling rate; cannot epoch the signal.")

    if n < epoch_len:
        # Too short for a full epoch: use the entire recording once.
        return [data]

    n_epochs = n // epoch_len
    epochs = [data[:, i * epoch_len:(i + 1) * epoch_len] for i in range(n_epochs)]
    return _reject_artifact_epochs(epochs)
