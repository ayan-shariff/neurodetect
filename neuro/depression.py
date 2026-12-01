"""
Depression risk indication from occipital alpha asymmetry.

Alpha asymmetry is an EEG-derived FEATURE/biomarker (not an algorithm):
    asymmetry = ln(alpha_power_O2) - ln(alpha_power_O1)   (right - left)

This module maps the averaged asymmetry to a qualitative risk INDICATION using
transparent, literature-informed thresholds. It is a screening heuristic, not a
trained diagnostic classifier, and is labelled as such everywhere in the UI.
"""
from .constants import DEPRESSION_THRESHOLDS


def depression_risk(mean_asymmetry):
    """
    Return a dict describing the depression-risk indication.

    Relatively reduced left-hemisphere alpha (more negative right-minus-left
    asymmetry) is treated as an elevated indication.
    """
    a = float(mean_asymmetry)
    elevated = DEPRESSION_THRESHOLDS["elevated"]
    moderate = DEPRESSION_THRESHOLDS["moderate"]

    if a <= elevated:
        level, explanation = "Elevated", (
            "Occipital alpha asymmetry is markedly shifted (reduced left-hemisphere "
            "alpha), a pattern some studies associate with depression risk."
        )
    elif a <= moderate:
        level, explanation = "Moderate", (
            "Occipital alpha asymmetry shows a mild shift. Interpret with caution."
        )
    else:
        level, explanation = "Low", (
            "Occipital alpha asymmetry is within a balanced range; no asymmetry-based "
            "indication of elevated depression risk."
        )

    # Transparent normalised index in [0,100] for display only (heuristic, not a
    # probability): map asymmetry from +0.3 (0) .. -0.5 (100), clamped.
    hi, lo = 0.3, -0.5
    idx = (hi - a) / (hi - lo) * 100.0
    idx = max(0.0, min(100.0, idx))

    return {
        "alpha_asymmetry": round(a, 4),
        "risk_level": level,
        "risk_index": round(idx, 1),      # heuristic index, clearly labelled in UI
        "explanation": explanation,
        "is_elevated": level == "Elevated",
        "method": "Occipital alpha-asymmetry threshold assessment.",
    }
