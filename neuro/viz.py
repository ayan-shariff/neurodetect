"""
EEG waveform visualisation -> base64 PNG (data URI) for the browser/PDF.

Renders the ACTUAL preprocessed signals for the curated montage
(constants.REQUIRED_CHANNELS), stacked with vertical offsets (dark theme to
match the UI).
"""
import base64
import io

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

from .constants import REQUIRED_CHANNELS


def _channel_colors(n):
    """A distinct colour per channel from a perceptually spread colormap."""
    cmap = matplotlib.colormaps["cool"]
    if n == 1:
        return [cmap(0.5)]
    return [cmap(i / (n - 1)) for i in range(n)]


def _to_uri(fig, dpi=110):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), dpi=dpi,
                bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


def waveform_png(data, sfreq, start_sec=0.0, window_sec=10.0,
                 title="EEG Signal — 11-channel montage"):
    """
    Plot a time window of every channel in `data` and return a base64 PNG data
    URI. `data` is (n_channels, n) in microvolts, ordered as REQUIRED_CHANNELS.
    """
    n_ch = data.shape[0]
    n = data.shape[1]
    i0 = int(max(0, start_sec) * sfreq)
    i1 = int(min(n, i0 + window_sec * sfreq))
    if i1 <= i0:
        i0, i1 = 0, min(n, int(window_sec * sfreq))
    seg = data[:, i0:i1]
    t = np.arange(i0, i1) / sfreq

    # Vertical offsets so the traces don't overlap.
    spread = np.nanmax(np.abs(seg)) if seg.size else 1.0
    spread = spread if spread > 0 else 1.0
    offset = 2.5 * spread

    colors = _channel_colors(n_ch)
    fig, ax = plt.subplots(figsize=(7.6, max(4.2, 0.42 * n_ch)), dpi=110)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")

    for idx in range(n_ch):
        ch = REQUIRED_CHANNELS[idx] if idx < len(REQUIRED_CHANNELS) else f"ch{idx}"
        row = (n_ch - 1 - idx)
        y = seg[idx] + row * offset
        ax.plot(t, y, color=colors[idx], lw=0.8)
        ax.text(t[0], row * offset + 0.6 * spread, ch, color=colors[idx],
                fontsize=9, fontweight="bold", va="bottom")

    ax.set_xlabel("Time (seconds)", color="#cbd5e1")
    ax.set_ylabel("Amplitude (µV, offset per channel)", color="#cbd5e1")
    ax.set_title(title, color="#e2e8f0", fontsize=12, pad=10)
    ax.set_yticks([])
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    ax.grid(True, axis="x", color="#16233b", lw=0.6)
    ax.margins(x=0)

    return _to_uri(fig)


def comparison_waveform_png(original, processed, sfreq, window_sec=10.0):
    """Static, measured before/after view used in results and PDF reports."""
    n = min(original.shape[1], processed.shape[1], int(round(window_sec * sfreq)))
    t = np.arange(n) / sfreq
    # Five spatially distributed channels keep a report page readable; the
    # interactive viewer exposes all eleven.
    picks = [0, 2, 5, 7, 9]
    picks = [p for p in picks if p < original.shape[0]]
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 6.0), sharex=True, dpi=110)
    fig.patch.set_facecolor("#0b1220")
    for ax, source, label in zip(axes, (original, processed),
                                 ("Original mapped signal", "Preprocessed 0.5–45 Hz")):
        ax.set_facecolor("#0b1220")
        seg = source[picks, :n]
        spread = float(np.nanpercentile(np.abs(seg), 98)) if seg.size else 1.0
        offset = max(spread * 2.5, 1.0)
        for row, idx in enumerate(picks):
            y = seg[row] + (len(picks) - row - 1) * offset
            ax.plot(t, y, lw=.65, color=_channel_colors(len(picks))[row])
            ax.text(t[0] if len(t) else 0, (len(picks) - row - 1) * offset,
                    REQUIRED_CHANNELS[idx], color="#e2e8f0", fontsize=8)
        ax.set_title(label, color="#e2e8f0", fontsize=10)
        ax.set_yticks([]); ax.tick_params(colors="#94a3b8")
        ax.grid(axis="x", color="#16233b", lw=.5)
        for spine in ax.spines.values(): spine.set_color("#1e293b")
    axes[-1].set_xlabel("Time (seconds)", color="#cbd5e1")
    return _to_uri(fig)


def signal_preview(original, processed, sfreq, max_points=2400):
    """Compact actual-sample payload for the browser waveform viewer.

    Full-resolution arrays remain the source for analysis.  Only rendering is
    decimated, using deterministic sample indexes over the entire recording.
    """
    n = int(min(original.shape[1], processed.shape[1]))
    if n <= max_points:
        indexes = np.arange(n, dtype=int)
    else:
        indexes = np.linspace(0, n - 1, max_points, dtype=int)
    return {
        "channels": list(REQUIRED_CHANNELS[:original.shape[0]]),
        "sampling_frequency_hz": float(sfreq),
        "duration_sec": round(n / float(sfreq), 6),
        "full_sample_count": n,
        "display_sample_count": int(len(indexes)),
        "display_decimated": bool(n > len(indexes)),
        "time_sec": [round(float(i / sfreq), 6) for i in indexes],
        "original_uv": [
            [round(float(v), 4) for v in row[indexes]] for row in original
        ],
        "preprocessed_uv": [
            [round(float(v), 4) for v in row[indexes]] for row in processed
        ],
    }


def quality_chart_png(report):
    rows = report.get("channels") or []
    if not rows:
        return None
    names = [r["channel"] for r in rows][::-1]
    scores = [r["score"] for r in rows][::-1]
    colors = ["#34d399" if v >= 80 else "#fbbf24" if v >= 55 else "#fb7185" for v in scores]
    fig, ax = plt.subplots(figsize=(7.2, max(3.5, len(rows) * .31)))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    ax.barh(range(len(names)), scores, color=colors)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, color="#dbe6f5")
    ax.set_xlim(0, 100); ax.set_xlabel("Channel quality score", color="#cbd5e1")
    ax.set_title("Channel-wise Signal Quality", color="#e2e8f0")
    ax.axvline(80, color="#34d399", ls="--", lw=.8); ax.axvline(55, color="#fbbf24", ls="--", lw=.8)
    ax.tick_params(colors="#94a3b8"); ax.grid(axis="x", color="#16233b", lw=.6)
    for spine in ax.spines.values(): spine.set_color("#1e293b")
    return _to_uri(fig)


def psd_png(advanced):
    freqs = np.asarray(advanced["psd"]["frequencies_hz"], dtype=float)
    spectra = np.asarray(list(advanced["psd"]["channels"].values()), dtype=float)
    mean = np.mean(spectra, axis=0)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    band_colors = {"delta": "#38bdf8", "theta": "#2dd4bf", "alpha": "#a78bfa",
                   "beta": "#fbbf24", "gamma": "#fb7185"}
    for band, limits in advanced["bands"].items():
        ax.axvspan(limits[0], limits[1], color=band_colors.get(band, "#64748b"), alpha=.10,
                   label=f"{band.title()} {limits[0]:g}–{limits[1]:g} Hz")
    ax.semilogy(freqs, np.maximum(mean, 1e-12), color="#e2e8f0", lw=1.8, label="11-channel mean")
    ax.set_xlim(.5, min(45, float(freqs[-1])))
    ax.set_xlabel("Frequency (Hz)", color="#cbd5e1"); ax.set_ylabel("PSD (µV²/Hz, log scale)", color="#cbd5e1")
    ax.set_title("Welch Power Spectral Density", color="#e2e8f0")
    ax.tick_params(colors="#94a3b8"); ax.grid(color="#16233b", lw=.6)
    ax.legend(facecolor="#0b1220", edgecolor="#1e293b", labelcolor="#dbe6f5", fontsize=7, ncol=2)
    for spine in ax.spines.values(): spine.set_color("#1e293b")
    return _to_uri(fig)


def regional_power_png(advanced):
    regions = list(advanced["regional"])
    bands = list(advanced["bands"])
    x = np.arange(len(regions)); width = .15
    colors = ["#38bdf8", "#2dd4bf", "#a78bfa", "#fbbf24", "#fb7185"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    for i, band in enumerate(bands):
        vals = [advanced["regional"][r]["relative_power"][band] for r in regions]
        ax.bar(x + (i - 2) * width, vals, width, label=band.title(), color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels([r.title() for r in regions], color="#dbe6f5")
    ax.set_ylabel("Relative power (0.5–45 Hz denominator)", color="#cbd5e1")
    ax.set_title("Regional Frequency-band Distribution", color="#e2e8f0")
    ax.tick_params(colors="#94a3b8"); ax.grid(axis="y", color="#16233b", lw=.6)
    ax.legend(facecolor="#0b1220", edgecolor="#1e293b", labelcolor="#dbe6f5", fontsize=8, ncol=5)
    for spine in ax.spines.values(): spine.set_color("#1e293b")
    return _to_uri(fig)


def hemisphere_png(advanced):
    bands = list(advanced["bands"])
    left = [advanced["hemispheres"][b]["left_relative"] for b in bands]
    right = [advanced["hemispheres"][b]["right_relative"] for b in bands]
    x = np.arange(len(bands)); width = .38
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    ax.bar(x - width / 2, left, width, label="Left", color="#22d3ee")
    ax.bar(x + width / 2, right, width, label="Right", color="#f472b6")
    ax.set_xticks(x); ax.set_xticklabels([b.title() for b in bands], color="#dbe6f5")
    ax.set_ylabel("Mean relative power", color="#cbd5e1")
    ax.set_title("Left / Right Hemisphere Comparison", color="#e2e8f0")
    ax.tick_params(colors="#94a3b8"); ax.grid(axis="y", color="#16233b", lw=.6)
    ax.legend(facecolor="#0b1220", edgecolor="#1e293b", labelcolor="#dbe6f5")
    for spine in ax.spines.values(): spine.set_color("#1e293b")
    return _to_uri(fig)


def topomap_png(advanced, band):
    rows = [e for e in advanced.get("electrodes", []) if e.get("position")]
    if len(rows) < 4:
        return None
    values = np.asarray([e["relative_power"][band] for e in rows], dtype=float)
    pos = np.asarray([[e["position"]["plot_x"], e["position"]["plot_y"]] for e in rows], dtype=float) * .88
    names = [e["channel"] for e in rows]
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    fig.patch.set_facecolor("#0b1220"); ax.set_facecolor("#0b1220")
    try:
        import mne
        image, _ = mne.viz.plot_topomap(
            values, pos, axes=ax, show=False, names=names,
            contours=5, cmap="viridis", sphere=(0.0, 0.0, 0.0, 1.0),
        )
        cbar = fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
        cbar.ax.tick_params(colors="#cbd5e1")
    except Exception:
        plt.close(fig)
        return None
    ax.set_title(f"{band.title()} Relative-power Topography", color="#e2e8f0", fontsize=11)
    return _to_uri(fig)


def advanced_charts(advanced):
    return {
        "psd": psd_png(advanced),
        "regional_power": regional_power_png(advanced),
        "hemisphere": hemisphere_png(advanced),
        "topomaps": {band: topomap_png(advanced, band) for band in advanced["bands"]},
    }
