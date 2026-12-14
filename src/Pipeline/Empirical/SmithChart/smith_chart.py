"""Smith (1965) total-to-total efficiency contours on the stage flow factor and stage loading factor plane."""
from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

__all__ = [
    "CSV_PATH",
    "contour_curves",
    "efficiency_range",
    "iso_efficiency_line",
]

CSV_PATH = Path(__file__).with_name("smith_eta_tt_contours.csv")
LEVEL_TOLERANCE = 1e-9


@cache
def contour_curves() -> dict[float, np.ndarray]:
    """Return {eta_tt: (n, 2) array of (flow coefficient, loading coefficient)}, every curve sampled at equal arc length."""
    table = np.genfromtxt(CSV_PATH, delimiter=",", skip_header=1)
    levels = np.unique(table[:, 0])
    return {float(level): table[table[:, 0] == level][:, 1:] for level in levels}


def efficiency_range() -> tuple[float, float]:
    """Return the (lowest, highest) total-to-total efficiency covered by the chart."""
    levels = sorted(contour_curves())
    return levels[0], levels[-1]


def iso_efficiency_line(efficiency: float) -> np.ndarray | None:
    """Return the (n, 2) iso-efficiency line blended between the two published contours bracketing it, or None outside the chart."""
    lowest, highest = efficiency_range()
    if not lowest - LEVEL_TOLERANCE <= efficiency <= highest + LEVEL_TOLERANCE:
        return None

    curves = contour_curves()
    levels = np.array(sorted(curves))
    upper_index = int(np.clip(np.searchsorted(levels, efficiency), 1, len(levels) - 1))
    lower_level, upper_level = levels[upper_index - 1], levels[upper_index]
    upper_weight = float(np.clip((efficiency - lower_level) / (upper_level - lower_level), 0.0, 1.0))
    return (1.0 - upper_weight) * curves[float(lower_level)] + upper_weight * curves[float(upper_level)]
