"""


eeg_io.py takes an EEG file uploaded by the user, reads it using MNE, checks that it contains the required EEG channels, and gives the rest of NeuroDetect a usable EEG object.
"""
import os
import warnings

import mne
import numpy as np

from .constants import REQUIRED_CHANNELS, CHANNEL_ALIASES

mne.set_log_level("ERROR")  # keep MNE quiet; we surface our own messages


class EEGError(Exception):
    """User-facing EEG problem (invalid file, missing channels, ...)."""


_READERS = {
    ".edf": lambda p: mne.io.read_raw_edf(p, preload=True, verbose="ERROR"),
    ".bdf": lambda p: mne.io.read_raw_bdf(p, preload=True, verbose="ERROR"),
    ".gdf": lambda p: mne.io.read_raw_gdf(p, preload=True, verbose="ERROR"),
    ".fif": lambda p: mne.io.read_raw_fif(p, preload=True, verbose="ERROR"),
    ".set": lambda p: mne.io.read_raw_eeglab(p, preload=True, verbose="ERROR"),
    ".vhdr": lambda p: mne.io.read_raw_brainvision(p, preload=True, verbose="ERROR"),
}




# file path👇👇👇👇
#    ↓
# identify format
#    ↓
# choose MNE reader
#    ↓
# read EEG
#    ↓
# validate
#    ↓
# return Raw
def load_raw(path):
    """Load an EEG file into an MNE Raw object. Raises EEGError on failure."""
    ext = os.path.splitext(path)[1].lower()
    reader = _READERS.get(ext)
    if reader is None:
        raise EEGError(
            f"Unsupported file type '{ext}'. Supported: "
            + ", ".join(sorted(_READERS))
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = reader(path)
    except Exception as exc:  # noqa: BLE001 - convert any reader error to friendly text
        raise EEGError(f"Could not read EEG file: {exc}") from exc
# loading the eeg file sampeing how frquetly The EEG was sampled 500 times per second. raw.n_times =Number of recorded time samples.
# Raw
# ├── EEG signal data
# ├── channel names
# ├── sampling frequency
# ├── number of samples
# ├── measurement information
# └── other metadata


    if raw.info["sfreq"] <= 0 or raw.n_times == 0:
        raise EEGError("EEG file contains no usable signal data.")
    return raw


def _normalise(label):
    """Uppercase, drop spaces and a leading 'EEG' token for matching.
    "EEG O1"
       ↓
uppercase
       ↓
"EEG O1"
       ↓
remove spaces
       ↓
"EEGO1"
       ↓
remove EEG
       ↓
"O1"
    """
    s = label.upper().replace(" ", "")
    if s.startswith("EEG"):
        s = s[3:]
    return s


def find_channels(raw):
    """Return ``(mapping, missing)`` for the required montage.

    Unlike :func:`map_channels`, this helper does not raise when electrodes are
    absent.  It is used by the signal-quality layer so a rejected upload can
    still receive a truthful missing-channel report.  Alias matching is shared
    with inference, so quality validation and the model can never disagree
    about which physical channel was selected.
    """
    present = {_normalise(ch): ch for ch in raw.ch_names}
    mapping, missing = {}, []
    for canonical in REQUIRED_CHANNELS:
        found = None
        for alias in CHANNEL_ALIASES[canonical]:
            key = _normalise(alias)
            if key in present:
                found = present[key]
                break
        if found is None:
            missing.append(canonical)
        else:
            mapping[canonical] = found
    return mapping, missing


def map_channels(raw):
    """
    Return a mapping {canonical: actual_channel_name} for every electrode in
    constants.REQUIRED_CHANNELS, matched against the names present in the file.

    Raises EEGError listing exactly which electrodes are missing so the UI can
    explain the problem instead of silently substituting a different channel.
    """
    mapping, missing = find_channels(raw)
    if missing:
        raise EEGError(
            "Required electrode(s) not found in this recording: "
            + ", ".join(missing)
            + ". NeuroDetect needs the montage: "
            + ", ".join(REQUIRED_CHANNELS)
            + ". Channels available: "
            + ", ".join(raw.ch_names[:24])
            + (" ..." if len(raw.ch_names) > 24 else "")
        )
    return mapping


def describe(raw, mapping):
    """Small metadata dict for the UI / stored session."""
    return {
        "sfreq": float(raw.info["sfreq"]),
        "n_channels": len(raw.ch_names),
        "duration_sec": float(raw.n_times / raw.info["sfreq"]),
        "channel_map": mapping,
        "all_channels": list(raw.ch_names),
    }
