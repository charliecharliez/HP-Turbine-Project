import math
import sys
import threading
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Pipeline.Airfoil.airfoil import Airfoil, BladeRow, BladeSection, ProfileShape, SectionFlow
from Pipeline.Airfoil.airfoil_space import AirfoilSearchBounds, RotorAirfoilCandidate, repitched_row
from Pipeline.Airfoil.camberline import Camberline
from Pipeline.CFD.airfoil_optimizer import (
    AirfoilEvaluation, airfoil_objective, evaluation_budget, optimize_rotor_airfoil, resolve_workers,
)
from Pipeline.CFD.leo_results import SurfaceSide
from Pipeline.CFD.separation import suction_side_flow

START = RotorAirfoilCandidate(ProfileShape(), stagger=30.0, exit_metal_angle=-65.0, zweifel=0.9)


def suction_side(friction: list[float], mach: list[float] | None = None) -> SurfaceSide:
    count = len(friction)
    position = np.linspace(0.0, 1.0, count)
    return SurfaceSide(
        name="suction", axial_fraction=position,
        isentropic_mach=np.array(mach if mach is not None else np.linspace(0.5, 1.2, count)),
        static_pressure_pa=np.full(count, 1e5), y_plus=np.ones(count), skin_friction=np.array(friction),
    )


class SeparationTests(unittest.TestCase):
    def test_separated_share_and_start_come_from_nonpositive_skin_friction(self) -> None:
        friction = [0.004] * 5 + [-0.002] * 4 + [0.003] * 11
        flow = suction_side_flow(suction_side(friction))
        self.assertTrue(flow.separated)
        self.assertAlmostEqual(flow.separated_fraction, 3 / 19)
        self.assertAlmostEqual(flow.separation_start, 5 / 19)

    def test_attached_flow_and_stagnation_sign_change_are_not_separation(self) -> None:
        friction = [-0.001] + [0.004] * 19
        flow = suction_side_flow(suction_side(friction))
        self.assertFalse(flow.separated)
        self.assertIsNone(flow.separation_start)

    def test_peak_mach_is_reported_with_its_position(self) -> None:
        flow = suction_side_flow(suction_side([0.003] * 5, mach=[0.4, 1.8, 1.1, 1.0, 0.9]))
        self.assertEqual(flow.peak_mach, 1.8)
        self.assertEqual(flow.peak_mach_position, 0.25)


class SearchSpaceTests(unittest.TestCase):
    def test_vector_round_trip_keeps_the_start_and_clips_into_the_ranges(self) -> None:
        bounds = AirfoilSearchBounds()
        vector = bounds.vector(START, START)
        restored = bounds.candidate(START, vector)
        self.assertEqual(restored.stagger, START.stagger)
        self.assertEqual(restored.exit_metal_angle, START.exit_metal_angle)
        self.assertEqual(restored.shape.suction.alpha, START.shape.suction.alpha)
        far = replace(START, zweifel=1.2, shape=replace(START.shape, le_radius=0.5))
        self.assertEqual(bounds.vector(START, far)[bounds.names.index("le_radius")], bounds.le_radius[1])

    def test_invalid_ranges_are_rejected(self) -> None:
        for name, limits in (("zweifel", (0.7, 1.0)), ("le_radius", (0.1, 0.1)), ("suction_alpha", (0.0, 95.0)),
                             ("suction_epsilon_chord_ratio", (0.2, 1.0)), ("te_diam", (0.0, float("nan")))):
            with self.assertRaisesRegex(ValueError, name):
                AirfoilSearchBounds(**{name: limits})


class ObjectiveTests(unittest.TestCase):
    def test_separation_and_overspeed_cost_more_than_loss_differences(self) -> None:
        attached = airfoil_objective(0.12, 0.0, 1.2, 1.2, 0.0, True)
        separated = airfoil_objective(0.10, 0.3, 1.2, 1.2, 0.0, True)
        overspeed = airfoil_objective(0.12, 0.0, 1.8, 1.2, 0.0, True)
        self.assertGreater(separated, attached)
        self.assertGreater(overspeed, attached)

    def test_exit_angle_error_is_free_within_tolerance_and_unconverged_is_penalized(self) -> None:
        reference = airfoil_objective(0.1, 0.0, 1.2, 1.2, 0.0, True)
        self.assertEqual(airfoil_objective(0.1, 0.0, 1.2, 1.2, 0.9, True), reference)
        self.assertGreater(airfoil_objective(0.1, 0.0, 1.2, 1.2, 3.0, True), reference)
        self.assertGreater(airfoil_objective(0.1, 0.0, 1.2, 1.2, 0.0, False), reference)


class RepitchTests(unittest.TestCase):
    def row(self) -> BladeRow:
        shape = ProfileShape()
        foil = Airfoil(Camberline(1.0, -25.0, 0.0, -60.0), shape.le_radius, shape.te_diam, shape.suction, shape.pressure)
        flow = SectionFlow(0.5, 0.3, 0.0, -60.0, 0.5)
        section = BladeSection(flow, foil, 0.05, 0.05, 0.02, 60.0)
        return BladeRow("rotor", 38, 0.06, section, section, section, 1.2, 0.8, 0.05, 1.0, 0.0)

    def test_zweifel_sets_pitch_and_blade_count_at_the_fixed_axial_chord(self) -> None:
        row = self.row()
        low, high = repitched_row(row, 0.8), repitched_row(row, 1.2)
        self.assertGreater(low.blade_count, high.blade_count)
        for repitched in (low, high):
            midspan = repitched.midspan
            self.assertAlmostEqual(midspan.pitch * repitched.blade_count, 2 * math.pi * midspan.flow.radius)
            self.assertEqual(midspan.axial_chord, row.midspan.axial_chord)
        self.assertEqual(low.target_zweifel, 0.8)


class SearchTests(unittest.TestCase):
    def evaluator(self, calls: list[int], lock: threading.Lock):
        def evaluate(candidate: RotorAirfoilCandidate, index: int) -> AirfoilEvaluation:
            with lock:
                calls.append(index)
            objective = (candidate.stagger - 33.0) ** 2 + (candidate.zweifel - 1.0) ** 2
            return AirfoilEvaluation(candidate, objective, "evaluated", loss_coefficient=objective, converged=True)
        return evaluate

    def test_search_improves_on_the_starting_airfoil_within_its_budget(self) -> None:
        calls: list[int] = []
        reports: list[tuple[int, int]] = []
        result = optimize_rotor_airfoil(
            START, self.evaluator(calls, threading.Lock()), workers=3, population=8, generations=2,
            progress=lambda completed, total: reports.append((completed, total)),
        )
        self.assertEqual(len(calls), evaluation_budget(8, 2))
        self.assertEqual(reports[0], (0, 25))
        self.assertEqual(reports[-1], (25, 25))
        self.assertEqual(result.baseline.candidate, START)
        self.assertEqual(len(result.evaluations), evaluation_budget(8, 2))
        self.assertTrue(result.improved)
        self.assertLess(result.best.objective, result.baseline.objective)

    def test_start_outside_the_ranges_is_still_evaluated_exactly(self) -> None:
        calls: list[int] = []
        outside = replace(START, shape=replace(START.shape, le_radius=0.5))
        result = optimize_rotor_airfoil(outside, self.evaluator(calls, threading.Lock()), population=6, generations=1)
        self.assertEqual(len(calls), evaluation_budget(6, 1) + 1)
        self.assertEqual(result.baseline.candidate, outside)

    def test_search_fails_loudly_when_no_airfoil_can_be_solved(self) -> None:
        def failing(candidate: RotorAirfoilCandidate, index: int) -> AirfoilEvaluation:
            return AirfoilEvaluation(candidate, 10.0, "failed", detail="ADS not installed")

        with self.assertRaisesRegex(RuntimeError, "ADS not installed"):
            optimize_rotor_airfoil(START, failing, population=6, generations=0)

    def test_invalid_search_settings_are_rejected(self) -> None:
        evaluate = self.evaluator([], threading.Lock())
        for changes in ({"workers": 0}, {"population": 4}, {"generations": -1}):
            with self.assertRaises(ValueError):
                optimize_rotor_airfoil(START, evaluate, **changes)

    def test_all_cores_resolves_to_the_machine_core_count(self) -> None:
        self.assertEqual(resolve_workers(3), 3)
        self.assertGreaterEqual(resolve_workers(-1), 1)


if __name__ == "__main__":
    unittest.main()
