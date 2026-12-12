"""Prediction-only interval repair; never inspect current or future labels."""
from __future__ import annotations

import numpy as np


def repair_interval(lower, upper, min_width: float = 0.0):
    """Leave ordered intervals alone; widen short/crossed ones about their midpoint.

    Repair moves each boundary outwards relative to the signed candidate.
    With min_width=0 a crossed candidate becomes a singleton, not a sorted pair.
    Missing prediction cells remain missing and must retain their original mask.
    """
    if not np.isfinite(min_width) or min_width < 0.0:
        raise ValueError("min_width must be finite and nonnegative.")
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if lower.shape != upper.shape:
        raise ValueError("Interval endpoints must share shape.")
    # Repair only insufficient widths; min_width=0 collapses crossings to their midpoint.
    # Use the same prediction-only repair for evaluation and subsequent feedback.
    width = upper - lower
    repair = width < min_width
    center = lower / 2.0 + upper / 2.0
    half = min_width / 2.0
    return (
        np.where(repair, np.minimum(lower, center - half), lower),
        np.where(repair, np.maximum(upper, center + half), upper),
        repair,
    )
