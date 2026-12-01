"""Extended, model-independent EEG spectral and spatial analysis.

This module adds research visualisation measurements without changing the fixed
32-feature Alzheimer's pipeline.  It consumes the *same cleaned epochs* already
created for inference, computes one Welch PSD per epoch/channel, and derives
absolute/relative Delta, Theta, Alpha, Beta and Gamma power from those measured
spectra.  None of these additional values are supplied to the trained model.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, signal
import mne

from .constants import REGIONS, REQUIRED_CHANNELS


EXTENDED_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma": (30.0, 45.0),
}
SPECTRAL_TOTAL_BAND = (0.5, 45.0)
LEFT_CHANNELS = ["F3", "C3", "T5", "P3", "O1"]
RIGHT_CHANNELS = ["F4", "C4", "T6", "P4", "O2"]


def _bandpower(freqs, psd, band):
    lo, hi = band
    mask = (freqs >= lo) & (freqs <= hi)
    if np.count_nonzero(mask) < 2:
        return 0.0
    return float(integrate.trapezoid(psd[mask], freqs[mask]))


def _channel_positions():
    """Project genuine MNE standard_1020 coordinates into a 2-D head view."""
    montage = mne.channels.make_standard_montage("standard_1020")
    available = montage.get_positions()["ch_pos"]
    aliases = {"T5": "P7", "T6": "P8"}
    rows = {}
    for ch in REQUIRED_CHANNELS:
        source = ch if ch in available else aliases.get(ch)
        if not source or source not in available:
            continue
        xyz = np.asarray(available[source], dtype=float)
        # MNE head coordinates: x is left/right, y is posterior/anterior.  A
        # radial projection preserves measured montage direction without
        # inventing coordinates for absent electrodes.
        radial = float(np.hypot(xyz[0], xyz[1]))
        rows[ch] = {
            "montage_channel": source,
            "x": float(xyz[0]),
            "y": float(xyz[1]),
            "z": float(xyz[2]),
            "radial": radial,
        }
    scale = max((v["radial"] for v in rows.values()), default=1.0) or 1.0
    for row in rows.values():
        row["plot_x"] = round(row["x"] / scale, 6)
        row["plot_y"] = round(row["y"] / scale, 6)
        row["x"] = round(row["x"], 8)
        row["y"] = round(row["y"], 8)
        row["z"] = round(row["z"], 8)
        row.pop("radial", None)
    return rows


def _round_dict(values, digits=8):
    return {k: round(float(v), digits) for k, v in values.items()}


def analyze_epochs(epochs, sfreq):
    """Return spectral, regional, hemispheric and electrode-level measurements.

    ``epochs`` must retain ``constants.REQUIRED_CHANNELS`` row order.  Welch
    spectra are averaged across epochs before band integration, avoiding a
    fabricated spectrum and ensuring every chart and number shares one source.
    """
    if not epochs:
        raise ValueError("At least one EEG epoch is required for spectral analysis.")
    sfreq = float(sfreq)
    nyquist = sfreq / 2.0
    max_hz = min(SPECTRAL_TOTAL_BAND[1], nyquist - 1e-6)
    if max_hz <= SPECTRAL_TOTAL_BAND[0]:
        raise ValueError("Sampling frequency is too low for spectral analysis.")

    psd_epochs = []
    freqs_ref = None
    for epoch in epochs:
        epoch = np.asarray(epoch, dtype=float)
        nperseg = int(min(epoch.shape[1], max(round(sfreq * 2), 256)))
        nperseg = max(64, nperseg)
        freqs, psd = signal.welch(
            epoch, fs=sfreq, nperseg=nperseg, detrend="constant", axis=-1,
        )
        mask = (freqs >= 0.0) & (freqs <= max_hz)
        f_this = freqs[mask]
        p_this = psd[:, mask]
        if freqs_ref is None:
            freqs_ref = f_this
        elif f_this.shape != freqs_ref.shape or not np.allclose(f_this, freqs_ref):
            p_this = np.vstack([np.interp(freqs_ref, f_this, row) for row in p_this])
        psd_epochs.append(p_this)

    freqs = np.asarray(freqs_ref, dtype=float)
    mean_psd = np.mean(np.stack(psd_epochs, axis=0), axis=0)
    positions = _channel_positions()

    channel_absolute = {}
    channel_relative = {}
    channel_ratios = {}
    electrodes = []
    for idx, ch in enumerate(REQUIRED_CHANNELS):
        spectrum = mean_psd[idx]
        total = _bandpower(freqs, spectrum, (SPECTRAL_TOTAL_BAND[0], max_hz)) + 1e-18
        absolute = {}
        relative = {}
        for band, limits in EXTENDED_BANDS.items():
            if limits[0] >= max_hz:
                power = 0.0
            else:
                power = _bandpower(freqs, spectrum, (limits[0], min(limits[1], max_hz)))
            absolute[band] = power
            relative[band] = power / total
        ratio = absolute["theta"] / (absolute["alpha"] + 1e-18)
        channel_absolute[ch] = absolute
        channel_relative[ch] = relative
        channel_ratios[ch] = ratio
        electrode = {
            "channel": ch,
            "position": positions.get(ch),
            "absolute_power_uv2": _round_dict(absolute),
            "relative_power": _round_dict(relative),
            "theta_alpha_ratio": round(float(ratio), 6),
        }
        electrodes.append(electrode)

    regional = {}
    for region, channels in REGIONS.items():
        regional[region] = {
            "absolute_power_uv2": {
                band: round(float(np.mean([channel_absolute[ch][band] for ch in channels])), 8)
                for band in EXTENDED_BANDS
            },
            "relative_power": {
                band: round(float(np.mean([channel_relative[ch][band] for ch in channels])), 8)
                for band in EXTENDED_BANDS
            },
            "theta_alpha_ratio": round(float(np.mean([channel_ratios[ch] for ch in channels])), 6),
            "channels": list(channels),
        }

    hemispheres = {}
    for band in EXTENDED_BANDS:
        left_abs = float(np.mean([channel_absolute[ch][band] for ch in LEFT_CHANNELS]))
        right_abs = float(np.mean([channel_absolute[ch][band] for ch in RIGHT_CHANNELS]))
        left_rel = float(np.mean([channel_relative[ch][band] for ch in LEFT_CHANNELS]))
        right_rel = float(np.mean([channel_relative[ch][band] for ch in RIGHT_CHANNELS]))
        hemispheres[band] = {
            "left_absolute_uv2": round(left_abs, 8),
            "right_absolute_uv2": round(right_abs, 8),
            "left_relative": round(left_rel, 8),
            "right_relative": round(right_rel, 8),
            "normalized_difference": round((right_rel - left_rel) / (right_rel + left_rel + 1e-18), 6),
        }

    global_summary = {}
    for band in EXTENDED_BANDS:
        global_summary[band] = {
            "absolute_power_uv2": round(float(np.mean([channel_absolute[c][band] for c in REQUIRED_CHANNELS])), 8),
            "relative_power": round(float(np.mean([channel_relative[c][band] for c in REQUIRED_CHANNELS])), 8),
        }

    alpha_o1 = channel_absolute["O1"]["alpha"]
    alpha_o2 = channel_absolute["O2"]["alpha"]
    alpha_asymmetry = float(np.log(alpha_o2 + 1e-18) - np.log(alpha_o1 + 1e-18))

    # Keep the browser payload compact while preserving the actual Welch curve.
    if len(freqs) > 220:
        target_f = np.linspace(float(freqs[0]), float(freqs[-1]), 220)
        display_psd = np.vstack([np.interp(target_f, freqs, row) for row in mean_psd])
        display_freqs = target_f
    else:
        display_psd = mean_psd
        display_freqs = freqs

    return {
        "method": "Welch PSD averaged across artifact-screened 10-second epochs",
        "n_epochs": int(len(epochs)),
        "sampling_frequency_hz": sfreq,
        "frequency_resolution_hz": round(float(freqs[1] - freqs[0]), 6) if len(freqs) > 1 else None,
        "relative_power_denominator_hz": [SPECTRAL_TOTAL_BAND[0], round(max_hz, 6)],
        "band_order": list(EXTENDED_BANDS),
        "bands": {k: list(v) for k, v in EXTENDED_BANDS.items()},
        "global": global_summary,
        "regional": regional,
        "hemispheres": hemispheres,
        "alpha_asymmetry": round(alpha_asymmetry, 8),
        "electrodes": electrodes,
        "psd": {
            "frequencies_hz": [round(float(v), 5) for v in display_freqs],
            "channels": {
                ch: [round(float(v), 10) for v in display_psd[i]]
                for i, ch in enumerate(REQUIRED_CHANNELS)
            },
            "unit": "µV²/Hz",
            "display_decimated": bool(len(freqs) > len(display_freqs)),
        },
    }
