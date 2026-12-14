from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from Pipeline.Empirical.SmithChart import contour_curves, efficiency_range, iso_efficiency_line


class SmithChartTests(unittest.TestCase):
    def test_published_contour_levels_are_reproduced(self) -> None:
        for level, curve in contour_curves().items():
            np.testing.assert_allclose(iso_efficiency_line(level), curve)

    def test_contours_are_nested_by_efficiency(self) -> None:
        curves = contour_curves()
        levels = sorted(curves)
        peak_loading = [curves[level][:, 1].max() for level in levels]
        self.assertEqual(peak_loading, sorted(peak_loading, reverse=True))

    def test_intermediate_efficiency_lies_between_its_neighbouring_contours(self) -> None:
        curves = contour_curves()
        line = iso_efficiency_line(0.915)
        expected = 0.5 * (curves[0.91] + curves[0.92])
        np.testing.assert_allclose(line, expected, atol=1e-9)

    def test_efficiency_outside_the_chart_has_no_line(self) -> None:
        lowest, highest = efficiency_range()
        self.assertIsNone(iso_efficiency_line(lowest - 0.01))
        self.assertIsNone(iso_efficiency_line(highest + 0.01))


if __name__ == "__main__":
    unittest.main()
