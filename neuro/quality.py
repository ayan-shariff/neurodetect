"""Transparent EEG signal-quality assessment.

The checks in this module are deterministic signal heuristics, not a learned
medical-quality model.  They inspect the uploaded signal before the established
NeuroDetect preprocessing pipeline and report measurable acquisition concerns:
missing/flat channels, invalid values, extreme amplitude, high-frequency and
line-noise ratios, possible blink transients and possible muscle contamination.

No channel is repaired, interpolated or silently removed.  Quality findings are
advisory unless a recording cannot be processed safely (for example missing
required channels, non-finite data, or a Nyquist frequency below the 45 Hz
pipeline cutoff).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import integrate, signal

from .constants import BANDPASS, REQUIRED_CHANNELS


METHOD_VERSION = "1.0"
MAX_ASSESSMENT_SECONDS = 300.0
FLAT_STD_UV = 0.5
FLAT_PTP_UV = 2.0
EXTREME_PTP_UV = 500.0
HIGH_FREQUENCY_WARN = 0.35
MUSCLE_WINDOW_WARN_PERCENT = 10.0


def methodology():
    """Machine-readable documentation displayed by the UI and report."""
    return [
        {
            "name": "Montage completeness",
            "method": "All 11 required 10–20 electrodes are resolved with the same alias map used by inference.",
        },
        {
            "name": "Sampling and duration",
            "method": "Sampling must place 45 Hz below Nyquist; recordings under 10 s are severe and under 60 s are cautioned.",
        },
        {
            "name": "Numerical validity",
            "method": "Every assessed sample is checked for NaN and infinity before filtering.",
        },
        {
            "name": "Flatline",
            "method": "Two-second windows are flagged when standard deviation < 0.5 µV or peak-to-peak range < 2 µV.",
        },
        {
            "name": "Amplitude and noise",
            "method": "Peak-to-peak amplitude, robust channel RMS outliers, 30–45 Hz power ratio, and 50/60 Hz line-power ratios are measured.",
        },
        {
            "name": "Potential artifacts",
            "method": "Frontal 0.5–4 Hz transients indicate possible blinks; elevated 20–45 Hz one-second windows indicate possible muscle activity.",
        },
    ]


def _bandpower(freqs, psd, lo, hi):
    mask = (freqs >= lo) & (freqs <= hi)
    if np.count_nonzero(mask) < 2:
        return 0.0
    return float(integrate.trapezoid(psd[mask], freqs[mask]))


def _safe_bandpass(x, sfreq, lo, hi):
    nyq = sfreq / 2.0
    lo = max(float(lo), 0.01)
    hi = min(float(hi), nyq * 0.95)
    if hi <= lo or x.size < 32:
        return np.zeros_like(x, dtype=float)
    try:
        sos = signal.butter(4, (lo, hi), btype="bandpass", fs=sfreq, output="sos")
        return signal.sosfiltfilt(sos, x)
    except (ValueError, np.linalg.LinAlgError):
        return np.zeros_like(x, dtype=float)


def _window_values(x, size, step, reducer):
    if x.size == 0:
        return np.array([], dtype=float)
    if x.size <= size:
        return np.array([float(reducer(x))])
    starts = range(0, x.size - size + 1, max(1, step))
    return np.array([float(reducer(x[s:s + size])) for s in starts], dtype=float)


def _warning(code, severity, message, channels: Iterable[str] | None = None):
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "channels": list(channels or []),
    }


def _grade(score):
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 55:
        return "Caution"
    return "Poor"


def assess_raw(raw, mapping=None, missing=None, max_seconds=MAX_ASSESSMENT_SECONDS):
    """Assess an already-loaded MNE Raw object without modifying it.

    Parameters
    ----------
    raw
        MNE Raw instance. Values returned by MNE are converted from volts to µV.
    mapping
        Canonical-to-source channel map from ``eeg_io.find_channels``.
    missing
        Required canonical channels not found in the recording.
    max_seconds
        At most the first five minutes are inspected for computational safety;
        the report states the assessed duration when this cap is applied.
    """
    mapping = dict(mapping or {})
    missing = list(missing or [c for c in REQUIRED_CHANNELS if c not in mapping])
    sfreq = float(raw.info.get("sfreq") or 0.0)
    duration = float(raw.n_times / sfreq) if sfreq > 0 else 0.0
    warnings = []

    if missing:
        warnings.append(_warning(
            "missing_channels", "critical",
            "Required montage electrodes are missing: " + ", ".join(missing) + ".",
            missing,
        ))
    if sfreq <= 2 * BANDPASS[1]:
        warnings.append(_warning(
            "sampling_too_low", "critical",
            f"Sampling frequency {sfreq:.1f} Hz is too low for the 45 Hz analysis cutoff.",
        ))
    elif sfreq < 128.0:
        warnings.append(_warning(
            "sampling_low", "warning",
            f"Sampling frequency {sfreq:.1f} Hz is valid but low for detailed high-frequency analysis.",
        ))
    if duration < 10.0:
        warnings.append(_warning(
            "duration_critical", "critical",
            f"Recording duration is only {duration:.1f} s; at least one complete 10-second epoch is recommended.",
        ))
    elif duration < 60.0:
        warnings.append(_warning(
            "duration_short", "warning",
            f"Recording duration is {duration:.1f} s; estimates from less than one minute may be unstable.",
        ))

    assessed_seconds = min(duration, float(max_seconds)) if duration else 0.0
    stop = min(raw.n_times, int(round(assessed_seconds * sfreq))) if sfreq > 0 else 0
    canonical = [c for c in REQUIRED_CHANNELS if c in mapping]
    source_names = [mapping[c] for c in canonical]
    if source_names and stop > 0:
        data = raw.get_data(picks=source_names, start=0, stop=stop) * 1e6
    else:
        data = np.empty((0, 0), dtype=float)

    channel_rows = []
    rms_values = []
    for i, ch in enumerate(canonical):
        x = np.asarray(data[i], dtype=float)
        finite = np.isfinite(x)
        invalid_percent = float(100.0 * (1.0 - finite.mean())) if x.size else 100.0
        issues = []
        score = 100.0
        if not np.all(finite):
            issues.append("Contains NaN or infinity")
            score -= min(100.0, 40.0 + invalid_percent)
        xf = x[finite]
        if xf.size < 16:
            xf = np.zeros(16, dtype=float)
            issues.append("Insufficient finite samples")
            score = 0.0

        std_uv = float(np.std(xf))
        rms_uv = float(np.sqrt(np.mean(np.square(xf))))
        ptp_uv = float(np.ptp(xf))
        rms_values.append(rms_uv)

        win = max(8, int(round(2.0 * sfreq))) if sfreq else 8
        step = max(4, win // 2)
        win_std = _window_values(xf, win, step, np.std)
        win_ptp = _window_values(xf, win, step, np.ptp)
        flat = (win_std < FLAT_STD_UV) | (win_ptp < FLAT_PTP_UV)
        flat_percent = float(100.0 * np.mean(flat)) if flat.size else 100.0
        if std_uv < FLAT_STD_UV or flat_percent >= 50.0:
            issues.append("Flat or near-flat signal")
            score -= 60.0
        elif flat_percent >= 10.0:
            issues.append(f"Intermittent flatline ({flat_percent:.1f}% of windows)")
            score -= min(30.0, flat_percent * 0.5)

        if ptp_uv > EXTREME_PTP_UV:
            issues.append(f"Extreme amplitude range ({ptp_uv:.0f} µV peak-to-peak)")
            score -= 18.0

        nperseg = min(xf.size, max(128, int(round(sfreq * 4)))) if sfreq else min(xf.size, 256)
        freqs, psd = signal.welch(xf, fs=max(sfreq, 1.0), nperseg=max(16, nperseg))
        total = _bandpower(freqs, psd, 1.0, min(45.0, sfreq / 2.0 - 0.01)) + 1e-12
        hf_power = _bandpower(freqs, psd, 30.0, min(45.0, sfreq / 2.0 - 0.01))
        high_frequency_ratio = float(hf_power / total)
        if high_frequency_ratio > HIGH_FREQUENCY_WARN:
            issues.append(f"High 30–45 Hz power ratio ({high_frequency_ratio:.2f})")
            score -= min(22.0, 8.0 + 25.0 * (high_frequency_ratio - HIGH_FREQUENCY_WARN))

        line_candidates = []
        for line_hz in (50.0, 60.0):
            if sfreq / 2.0 > line_hz + 2.0:
                line_candidates.append((line_hz, _bandpower(freqs, psd, line_hz - 1.0, line_hz + 1.0) / total))
        if line_candidates:
            line_hz, line_ratio = max(line_candidates, key=lambda item: item[1])
        else:
            line_hz, line_ratio = None, 0.0
        if line_ratio > 0.10:
            issues.append(f"Possible {line_hz:.0f} Hz line noise ({line_ratio:.2f} ratio)")
            score -= min(12.0, line_ratio * 30.0)

        muscle = _safe_bandpass(xf, sfreq, 20.0, 45.0) if sfreq else np.zeros_like(xf)
        muscle_win = max(8, int(round(sfreq))) if sfreq else 8
        muscle_rms = _window_values(muscle, muscle_win, muscle_win, lambda v: np.sqrt(np.mean(v * v)))
        if muscle_rms.size:
            med = float(np.median(muscle_rms))
            mad = float(1.4826 * np.median(np.abs(muscle_rms - med))) + 1e-9
            muscle_threshold = max(15.0, med + 4.0 * mad)
            muscle_percent = float(100.0 * np.mean(muscle_rms > muscle_threshold))
        else:
            muscle_percent = 0.0
        if muscle_percent > MUSCLE_WINDOW_WARN_PERCENT:
            issues.append(f"Possible muscle artifact ({muscle_percent:.1f}% of 1 s windows)")
            score -= min(20.0, muscle_percent * 0.25)

        blink_events = 0
        blink_rate = 0.0
        if ch.upper().startswith("F") and sfreq > 8 and xf.size >= sfreq:
            low = _safe_bandpass(xf, sfreq, 0.5, 4.0)
            med = float(np.median(low))
            robust_sigma = float(1.4826 * np.median(np.abs(low - med))) + 1e-9
            blink_threshold = max(75.0, 6.0 * robust_sigma)
            peaks, _ = signal.find_peaks(
                np.abs(low - med),
                height=blink_threshold,
                prominence=max(20.0, blink_threshold / 3.0),
                distance=max(1, int(0.25 * sfreq)),
            )
            blink_events = int(len(peaks))
            blink_rate = float(blink_events / max(assessed_seconds / 60.0, 1e-9))
            if blink_rate > 30.0:
                issues.append(f"Frequent possible blink transients ({blink_rate:.1f}/min)")
                score -= min(12.0, 3.0 + (blink_rate - 30.0) * 0.15)

        channel_rows.append({
            "channel": ch,
            "source_channel": mapping[ch],
            "score": 0,  # populated after robust cross-channel outlier checks
            "status": "",
            "issues": issues,
            "metrics": {
                "std_uv": round(std_uv, 3),
                "rms_uv": round(rms_uv, 3),
                "peak_to_peak_uv": round(ptp_uv, 3),
                "invalid_percent": round(invalid_percent, 3),
                "flatline_percent": round(flat_percent, 2),
                "high_frequency_ratio": round(high_frequency_ratio, 4),
                "line_noise_hz": line_hz,
                "line_noise_ratio": round(float(line_ratio), 4),
                "possible_blink_events": blink_events,
                "possible_blinks_per_min": round(blink_rate, 2),
                "possible_muscle_percent": round(muscle_percent, 2),
            },
            "_raw_score": score,
        })

    # Detect channels whose RMS is a robust outlier relative to the same file.
    if rms_values:
        rms_arr = np.asarray(rms_values, dtype=float)
        med = float(np.median(rms_arr))
        mad = float(1.4826 * np.median(np.abs(rms_arr - med))) + 1e-9
        for row, rms_uv in zip(channel_rows, rms_arr):
            if len(rms_arr) >= 4 and rms_uv > med + 4.0 * mad and rms_uv > max(20.0, med * 2.5):
                row["issues"].append("RMS amplitude is an outlier relative to other electrodes")
                row["_raw_score"] -= 15.0

    for row in channel_rows:
        value = int(round(max(0.0, min(100.0, row.pop("_raw_score")))))
        row["score"] = value
        row["status"] = "good" if value >= 80 else "caution" if value >= 55 else "poor"
        if row["issues"]:
            severity = "warning" if value >= 55 else "critical"
            warnings.append(_warning(
                "channel_quality", severity,
                f"{row['channel']}: " + "; ".join(row["issues"]) + ".",
                [row["channel"]],
            ))

    channel_mean = float(np.mean([r["score"] for r in channel_rows])) if channel_rows else 0.0
    score = channel_mean
    score -= min(44.0, 8.0 * len(missing))
    if sfreq <= 2 * BANDPASS[1]:
        score -= 25.0
    elif sfreq < 128.0:
        score -= 5.0
    if duration < 10.0:
        score -= 25.0
    elif duration < 60.0:
        score -= 8.0
    score = int(round(max(0.0, min(100.0, score))))

    has_nonfinite = any(r["metrics"]["invalid_percent"] > 0 for r in channel_rows)
    analysis_allowed = not missing and sfreq > 2 * BANDPASS[1] and duration > 0 and not has_nonfinite
    severe_quality = any(r["score"] < 35 for r in channel_rows)
    is_valid = analysis_allowed and duration >= 10.0 and not severe_quality

    return {
        "method_version": METHOD_VERSION,
        "score": score,
        "grade": _grade(score),
        "is_valid": bool(is_valid),
        "analysis_allowed": bool(analysis_allowed),
        "duration_sec": round(duration, 3),
        "sampling_frequency_hz": round(sfreq, 3),
        "nyquist_hz": round(sfreq / 2.0, 3),
        "assessed_duration_sec": round(assessed_seconds, 3),
        "assessment_capped": bool(duration > assessed_seconds + 1e-6),
        "required_channels": list(REQUIRED_CHANNELS),
        "mapped_channels": mapping,
        "missing_channels": missing,
        "valid_channels": len(mapping),
        "channels": channel_rows,
        "warning_details": warnings,
        "warnings": [w["message"] for w in warnings],
        "methodology": methodology(),
    }


def processing_comparison(original_uv, processed_uv, sfreq):
    """Numerical before/after summary; does not claim artifacts were removed."""
    original_uv = np.asarray(original_uv, dtype=float)
    processed_uv = np.asarray(processed_uv, dtype=float)

    def summary(data):
        finite = data[np.isfinite(data)]
        if not finite.size:
            return {"rms_uv": 0.0, "peak_to_peak_uv": 0.0, "high_frequency_ratio": 0.0}
        rms = float(np.sqrt(np.mean(finite * finite)))
        ptp = float(np.ptp(finite))
        ratios = []
        for row in data:
            row = row[np.isfinite(row)]
            if row.size < 32:
                continue
            nperseg = min(row.size, max(128, int(round(sfreq * 4))))
            f, p = signal.welch(row, fs=sfreq, nperseg=nperseg)
            total = _bandpower(f, p, 1.0, min(45.0, sfreq / 2.0 - 0.01)) + 1e-12
            ratios.append(_bandpower(f, p, 30.0, min(45.0, sfreq / 2.0 - 0.01)) / total)
        return {
            "rms_uv": round(rms, 3),
            "peak_to_peak_uv": round(ptp, 3),
            "high_frequency_ratio": round(float(np.mean(ratios)) if ratios else 0.0, 4),
        }

    return {
        "original": summary(original_uv),
        "preprocessed": summary(processed_uv),
    }


def assess_eeg_quality(filepath):
    """Backward-compatible file entry point used by external callers."""
    from .eeg_io import find_channels, load_raw

    try:
        raw = load_raw(filepath)
        mapping, missing = find_channels(raw)
        return assess_raw(raw, mapping, missing)
    except Exception as exc:  # user-facing compatibility wrapper
        return {
            "method_version": METHOD_VERSION,
            "score": 0,
            "grade": "Poor",
            "is_valid": False,
            "analysis_allowed": False,
            "duration_sec": 0.0,
            "sampling_frequency_hz": 0.0,
            "valid_channels": 0,
            "missing_channels": list(REQUIRED_CHANNELS),
            "channels": [],
            "warning_details": [_warning("file_read_error", "critical", f"File read error: {exc}")],
            "warnings": [f"File read error: {exc}"],
            "methodology": methodology(),
        }
