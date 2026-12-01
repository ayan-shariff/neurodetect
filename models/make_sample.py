"""
Generate a VALID EDF test recording with the project's curated montage.

This writes a standards-compliant EDF file (readable by mne.io.read_raw_edf)
so the full pipeline can be exercised end-to-end. The signal is synthetic
(region-appropriate alpha/theta oscillations + pink-ish noise) but the FILE
FORMAT and everything the pipeline does with it are real. It is only a UI test
fixture — NOT training data.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from neuro.constants import REQUIRED_CHANNELS, REGIONS  # noqa: E402


def _edf_field(text, width):
    b = str(text).encode("ascii", "replace")[:width]
    return b + b" " * (width - len(b))


def write_edf(path, data_uv, sfreq, ch_names, phys_min=-500.0, phys_max=500.0):
    """
    data_uv : (n_channels, n_samples) float array in microvolts
    sfreq   : integer samples/second
    ch_names: list of channel labels
    """
    sfreq = int(round(sfreq))
    n_ch, n_samp = data_uv.shape
    rec_dur = 1  # seconds per data record
    samples_per_rec = sfreq
    n_records = n_samp // samples_per_rec
    usable = n_records * samples_per_rec
    data_uv = data_uv[:, :usable]

    dig_min, dig_max = -32768, 32767

    def to_digital(x):
        x = np.clip(x, phys_min, phys_max)
        scale = (dig_max - dig_min) / (phys_max - phys_min)
        d = (x - phys_min) * scale + dig_min
        return np.round(d).astype("<i2")

    with open(path, "wb") as f:
        # ---- main header (256 bytes) ----
        f.write(_edf_field("0", 8))                       # version
        f.write(_edf_field("X X X NeuroDetect_sample", 80))  # patient id (anonymised)
        f.write(_edf_field("Startdate 01-JAN-2024 X X NeuroDetect", 80))  # recording id
        f.write(_edf_field("01.01.24", 8))                # start date dd.mm.yy
        f.write(_edf_field("00.00.00", 8))                # start time hh.mm.ss
        f.write(_edf_field(str(256 * (n_ch + 1)), 8))     # header bytes
        f.write(_edf_field("EDF+C", 44))                  # reserved
        f.write(_edf_field(str(n_records), 8))            # number of data records
        f.write(_edf_field(str(rec_dur), 8))              # duration of a data record (s)
        f.write(_edf_field(str(n_ch), 4))                 # number of signals

        # ---- per-signal headers ----
        for ch in ch_names:
            f.write(_edf_field(ch, 16))                   # label
        for _ in ch_names:
            f.write(_edf_field("AgAgCl electrode", 80))   # transducer
        for _ in ch_names:
            f.write(_edf_field("uV", 8))                  # physical dimension
        for _ in ch_names:
            f.write(_edf_field(f"{phys_min:.1f}", 8))     # physical minimum
        for _ in ch_names:
            f.write(_edf_field(f"{phys_max:.1f}", 8))     # physical maximum
        for _ in ch_names:
            f.write(_edf_field(str(dig_min), 8))          # digital minimum
        for _ in ch_names:
            f.write(_edf_field(str(dig_max), 8))          # digital maximum
        for _ in ch_names:
            f.write(_edf_field("HP:0.5Hz LP:45Hz", 80))   # prefiltering
        for _ in ch_names:
            f.write(_edf_field(str(samples_per_rec), 8))  # samples per record
        for _ in ch_names:
            f.write(_edf_field("", 32))                   # reserved

        # ---- data records (record-major, channel-major within record) ----
        digital = [to_digital(data_uv[c]) for c in range(n_ch)]
        for r in range(n_records):
            s0 = r * samples_per_rec
            s1 = s0 + samples_per_rec
            for c in range(n_ch):
                f.write(digital[c][s0:s1].tobytes())


def _region_of(ch):
    for region, chans in REGIONS.items():
        if ch in chans:
            return region
    return "other"


def synth_eeg(sfreq=256, duration=60, seed=7):
    """
    Synthesize a resting-state-like recording for the curated montage, in
    microvolts, ordered as constants.REQUIRED_CHANNELS.

    Posterior channels carry strong alpha (~10 Hz); frontal channels carry more
    theta; a shared alpha component gives realistic occipito-frontal coherence.
    """
    rng = np.random.default_rng(seed)
    n = sfreq * duration
    t = np.arange(n) / sfreq

    def pink(nn):
        w = rng.standard_normal(nn)
        x = np.cumsum(w)  # simple 1/f-ish shaping via cumulative smoothing
        x = x - np.convolve(x, np.ones(sfreq) / sfreq, mode="same")
        return x / (np.std(x) + 1e-9)

    # Alpha amplitude decreases front-to-back-inverted (strong occipital/parietal).
    alpha_w = {"occipital": 22.0, "parietal": 16.0, "temporal": 10.0,
               "central": 8.0, "frontal": 6.0}
    theta_w = {"frontal": 10.0, "temporal": 6.0, "central": 4.0,
               "parietal": 3.0, "occipital": 3.0}

    alpha_common = np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi))

    sigs = {}
    for ch in REQUIRED_CHANNELS:
        region = _region_of(ch)
        a = alpha_w.get(region, 8.0)
        th = theta_w.get(region, 3.0)
        fa = 10.0 + rng.uniform(-0.4, 0.4)  # small individual-alpha jitter
        alpha = a * (0.6 * np.sin(2 * np.pi * fa * t + rng.uniform(0, 2 * np.pi))
                     + 0.4 * alpha_common)
        theta = th * np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 2 * np.pi))
        sigs[ch] = alpha + theta + 12 * pink(n) + 6 * rng.standard_normal(n)

    data = np.vstack([sigs[ch] for ch in REQUIRED_CHANNELS]).astype(float)
    return data, sfreq, list(REQUIRED_CHANNELS)


def make_sample_edf(path, seed=7):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data, sfreq, chs = synth_eeg(seed=seed)
    write_edf(path, data, sfreq, chs)
    return path


if __name__ == "__main__":
    here = os.path.abspath(os.path.dirname(__file__))
    out = os.path.join(here, "..", "data", "sample", "sample_eeg.edf")
    make_sample_edf(os.path.normpath(out))
    print("wrote", os.path.normpath(out))
