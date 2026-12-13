import csv
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Pipeline.Airfoil.airfoil import (
    Airfoil, AirfoilSide, BladeRow, BladeSection, MidspanAirfoilDesign, ProfileShape, SectionFlow,
    edited_midspan_section, isentropic_area_ratio, row_total_pressure_ratio, throat_exit_angle,
)
from Helpers.stage_solver import reconcile_row_geometry
from Pipeline.Meanline.gas_props import AirState
from Pipeline.Airfoil.bezier import bezier_curvature, bezier_curvature_slope, bezier_derivative
from Pipeline.Airfoil.camberline import Camberline
from Pipeline.Airfoil.geometry_validation import GeometryCheck, _outline_checks, validate_section
from Pipeline.Losses.losses_solver import RowKind
from Pipeline.CFD.row_geometry_3d import FlowPath
from Runner.geometry_outputs import (
    evaluate_row_geometry,
    plot_row_channel,
    plot_row_geometry,
    show_geometry_plots,
    write_geometry_outputs,
)
from Runner.turbine_reports import _blade_section_snapshot


def example_row(kind: RowKind = "stator") -> BladeRow:
    shape = ProfileShape()
    airfoil = Airfoil(Camberline(1.0, 25.0, 0.0, 60.0), shape.le_radius, shape.te_diam,
                      shape.suction, shape.pressure)
    pitch = 0.05
    radius = 20 * pitch / (2 * math.pi)
    flow = SectionFlow(0.5, radius, 0.0, 60.0, 0.5)
    section = BladeSection(flow, airfoil, 0.05, pitch, 0.02, 60.0)
    hub = replace(section, flow=replace(flow, span_fraction=0.0))
    tip = replace(section, flow=replace(flow, span_fraction=1.0))
    return BladeRow(kind, 20, 0.1, hub, section, tip, 2.0, 0.8, pitch, 1.0, 0.0)


def statuses(checks: tuple[GeometryCheck, ...]) -> dict[str, bool]:
    return {check.name: check.passed for check in checks}


class ThroatContinuityTests(unittest.TestCase):
    def test_lossless_throat_keeps_the_cosine_and_area_ratio_rules(self) -> None:
        self.assertAlmostEqual(throat_exit_angle(0.5, 0.8, 1.3), 60.0)
        supersonic_throat = math.cos(math.radians(70.0)) / isentropic_area_ratio(1.25, 1.3)
        self.assertAlmostEqual(throat_exit_angle(supersonic_throat, 1.25, 1.3), 70.0)

    def test_row_loss_shrinks_the_throat_by_the_total_pressure_ratio(self) -> None:
        total_pressure_ratio = 0.91
        lossless_throat = math.cos(math.radians(70.0)) / isentropic_area_ratio(1.25, 1.3)
        lossy_throat = lossless_throat * total_pressure_ratio
        self.assertAlmostEqual(throat_exit_angle(lossy_throat, 1.25, 1.3, total_pressure_ratio), 70.0)
        self.assertAlmostEqual(throat_exit_angle(0.5 * total_pressure_ratio, 0.8, 1.3, total_pressure_ratio), 60.0)

    def test_row_total_pressure_ratio_follows_the_entropy_rise(self) -> None:
        inlet = AirState.from_temperature_pressure(1850.0, 20e5)
        lossless_exit = AirState.isentropic_from_temperature_pressure(1850.0, 20e5, 8e5)
        lossy_exit = AirState.from_enthalpy_pressure(lossless_exit.enthalpy_j_kg + 20e3, 8e5)
        lossy_ratio = row_total_pressure_ratio(inlet, lossy_exit)
        expected_ratio = math.exp(-(lossy_exit.entropy_j_kg_k - inlet.entropy_j_kg_k) / lossy_exit.gas_constant_j_kg_k)
        self.assertAlmostEqual(row_total_pressure_ratio(inlet, lossless_exit), 1.0, places=6)
        self.assertAlmostEqual(lossy_ratio, expected_ratio)
        self.assertLess(lossy_ratio, 1.0)
        self.assertEqual(row_total_pressure_ratio(None, lossy_exit), 1.0)

    def test_section_flow_rejects_a_total_pressure_gain(self) -> None:
        with self.assertRaises(ValueError):
            SectionFlow(0.5, 0.3, 0.0, 70.0, 1.2, 1.3, 1.05)

    def test_edited_section_reports_throat_flow_mismatch(self) -> None:
        row = example_row()
        edit = MidspanAirfoilDesign(stagger=25.0, inlet_metal_angle=None, exit_metal_angle=None)
        section = edited_midspan_section(row.midspan, edit, ProfileShape())
        row = replace(row, midspan=section)
        geometry = SimpleNamespace(
            pitch_chord=section.pitch_chord,
            chord=section.chord,
            axial_chord=section.axial_chord,
            height=row.height,
            max_thickness_chord=section.max_thickness_chord,
            trailing_edge_throat=section.trailing_edge_throat,
            throat_m=section.throat,
            trailing_edge_thickness_m=section.trailing_edge_thickness,
            inlet_metal_angle=section.airfoil.camberline.inlet_metal_angle,
        )
        closure = reconcile_row_geometry(row, SimpleNamespace(geometry=geometry))
        throat_check = next(check for check in closure.checks if check.name == "throat_exit_flow_angle_deg")
        self.assertAlmostEqual(throat_check.generated_value, section.throat_exit_angle)
        self.assertFalse(throat_check.passed)
        self.assertFalse(closure.passed)
        matched_flow = replace(section.flow, exit_angle=section.throat_exit_angle)
        matched = replace(section, flow=matched_flow)
        closure = reconcile_row_geometry(replace(row, midspan=matched), SimpleNamespace(geometry=geometry))
        self.assertTrue(closure.passed)


class GeometryValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.row = example_row()

    def test_generated_section_passes_and_rejects_inconsistent_pitch(self) -> None:
        self.assertTrue(validate_section(self.row.midspan, self.row.blade_count).passed)
        section = replace(self.row.midspan, pitch=self.row.midspan.pitch * 1.01)
        checks = statuses(validate_section(section, self.row.blade_count).checks)
        self.assertFalse(checks["pitch_consistency"])
        self.assertTrue(checks["periodic_clearance"])

    def test_invalid_physical_scale_is_reported(self) -> None:
        for value in (0.0, float("nan")):
            section = replace(self.row.midspan)
            object.__setattr__(section, "axial_chord", value)
            with self.subTest(axial_chord=value):
                result = validate_section(section, self.row.blade_count)
                self.assertFalse(statuses(result.checks)["coordinate_scale"])
                self.assertFalse(statuses(result.checks)["periodic_clearance"])

    def test_nonfinite_coordinates_remain_reportable(self) -> None:
        coordinates = self.row.midspan.airfoil.coordinates()
        coordinates[5, 0] = float("nan")
        with patch.object(Airfoil, "coordinates", return_value=coordinates):
            result = validate_section(self.row.midspan, self.row.blade_count)
        snapshot = _blade_section_snapshot(self.row.midspan, result)
        self.assertIsNone(snapshot["profile"]["coordinates_axial_chords"][5][0])
        json.dumps(snapshot, allow_nan=False)

    def test_open_crossing_degenerate_and_nonfinite_outlines_fail(self) -> None:
        examples = (
            ([(0, 0), (1, 0), (1, 1), (0, 1)], "closed_outline"),
            ([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)], "self_intersection"),
            ([(0, 0), (1, 0), (2, 0), (0, 0)], "nondegenerate_area"),
            ([(0, 0), (1, 0), (float("nan"), 1), (0, 0)], "finite_coordinates"),
            ([(0, 0), (2, 0), (1, 0), (1, 1), (0, 0)], "self_intersection"),
        )
        for points, failing_check in examples:
            with self.subTest(failing_check=failing_check):
                self.assertFalse(statuses(_outline_checks(np.array(points, dtype=float)))[failing_check])

    def test_neighbor_overlap_and_small_positive_clearance(self) -> None:
        square = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)], dtype=float)
        for normalized_pitch, expected in ((0.5, False), (1.0, False), (1.0001, True)):
            pitch = normalized_pitch * self.row.midspan.axial_chord
            radius = self.row.blade_count * pitch / (2 * math.pi)
            flow = replace(self.row.midspan.flow, radius=radius)
            section = replace(self.row.midspan, pitch=pitch, flow=flow)
            with self.subTest(pitch=normalized_pitch), patch.object(Airfoil, "coordinates", return_value=square):
                result = validate_section(section, self.row.blade_count)
                self.assertEqual(statuses(result.checks)["periodic_clearance"], expected)

    def test_disconnected_trailing_edge_blocks_export(self) -> None:
        original_arc = Airfoil.trailing_edge_arc

        def disconnected(airfoil: Airfoil, n_points: int = 30) -> np.ndarray:
            return original_arc(airfoil, n_points) + np.array([0.01, 0.0])

        with patch.object(Airfoil, "trailing_edge_arc", disconnected):
            result = validate_section(self.row.midspan, self.row.blade_count)
        self.assertFalse(result.passed)
        self.assertFalse(statuses(result.checks)["surface_joins"])

    def test_non_tangent_trailing_edge_is_reported(self) -> None:
        airfoil = self.row.midspan.airfoil
        circle = airfoil.te_circle
        turn = math.radians(10.0)
        rotation = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        point_off_tangency = circle.center + rotation @ (airfoil.suction_te_point - circle.center)

        with patch.object(Airfoil, "suction_te_point", property(lambda _: point_off_tangency)):
            result = validate_section(self.row.midspan, self.row.blade_count)
        checks = statuses(result.checks)
        self.assertTrue(checks["surface_joins"])
        self.assertFalse(checks["surface_tangency"])

    def test_bezier_bent_off_its_straight_line_is_reported(self) -> None:
        airfoil = self.row.midspan.airfoil
        bent_control_points = airfoil.suction_control_points.copy()
        epsilon_point_normal = airfoil.camberline.suction_normals(airfoil.suction.epsilon_chord_ratio)[0]
        bent_control_points[-4] += 0.01 * epsilon_point_normal
        object.__setattr__(airfoil, "suction_control_points", bent_control_points)
        checks = statuses(validate_section(self.row.midspan, self.row.blade_count).checks)
        self.assertTrue(checks["line_junction_tangency"])
        self.assertFalse(checks["line_junction_curvature"])

    def test_sharp_trailing_edge_is_accepted(self) -> None:
        airfoil = replace(self.row.midspan.airfoil, te_diam=0.0)
        section = replace(self.row.midspan, airfoil=airfoil)
        result = validate_section(section, self.row.blade_count)
        self.assertTrue(result.passed)
        self.assertTrue(statuses(result.checks)["surface_joins"])
        self.assertTrue(statuses(result.checks)["surface_tangency"])


class StraightTrailingEdgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.airfoil = example_row().midspan.airfoil
        self.sides = (
            (self.airfoil.suction, self.airfoil.suction_control_points, self.airfoil.suction_te_point,
             self.airfoil.suction_side()),
            (self.airfoil.pressure, self.airfoil.pressure_control_points, self.airfoil.pressure_te_point,
             self.airfoil.pressure_side()),
        )

    def test_bezier_meets_its_straight_line_with_zero_curvature_and_curvature_slope(self) -> None:
        for _, control_points, te_point, _ in self.sides:
            line = te_point - control_points[-1]
            end_derivative = bezier_derivative(control_points, 1.0)[0]
            np.testing.assert_allclose(end_derivative / np.linalg.norm(end_derivative),
                                       line / np.linalg.norm(line), atol=1e-12)
            self.assertAlmostEqual(float(bezier_curvature(control_points, 1.0)[0]), 0.0, places=10)
            self.assertAlmostEqual(float(bezier_curvature_slope(control_points, 1.0)[0]), 0.0, places=8)

    def test_straight_lines_touch_the_trailing_edge_circle_at_angle_epsilon(self) -> None:
        circle = self.airfoil.te_circle
        te_tangent = self.airfoil.camberline.unit_tangents(1.0)[0]
        for side, control_points, te_point, side_points in self.sides:
            radial = te_point - circle.center
            line = te_point - control_points[-1]
            line_angle = math.degrees(math.acos(line @ te_tangent / np.linalg.norm(line)))
            self.assertAlmostEqual(float(np.linalg.norm(radial)), circle.radius)
            self.assertAlmostEqual(float(radial @ line), 0.0)
            self.assertAlmostEqual(line_angle, abs(side.epsilon))
            np.testing.assert_allclose(side_points[-1], te_point)

    def test_point_count_does_not_depend_on_the_geometry(self) -> None:
        shape = ProfileShape()
        counts = set()
        for camberline in (Camberline(1.0, 25.0, 0.0, 60.0), Camberline(1.0, -33.0, 53.0, -68.0)):
            for te_diam in (0.0, 0.03, 0.2):
                airfoil = Airfoil(camberline, shape.le_radius, te_diam, shape.suction, shape.pressure)
                counts.add(len(airfoil.coordinates(100, 30)))
        self.assertEqual(counts, {100 + 28 + 100})

    def test_straight_line_must_start_after_the_epsilon_point(self) -> None:
        with self.assertRaises(ValueError):
            AirfoilSide(alpha=25.0, epsilon=8.0, alpha_chord_ratio=0.10, epsilon_chord_ratio=0.70,
                        line_start_chord_ratio=0.60)


class GeometryOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stator = example_row()
        self.rotor = example_row("rotor")
        self.stage = SimpleNamespace(final=SimpleNamespace(stator=self.stator, rotor=self.rotor))
        flow_path = FlowPath(0.0, 0.05, 0.06, 0.11, 0.30, 0.40, 0.29, 0.43)
        flow_path_patch = patch("Runner.geometry_outputs.stage_flow_path", return_value=flow_path)
        flow_path_patch.start()
        self.addCleanup(flow_path_patch.stop)

    def test_channel_plot_spans_each_rows_axial_extent_between_hub_and_tip(self) -> None:
        for kind, (start, end) in (("stator", (0.0, 0.05)), ("rotor", (0.06, 0.11))):
            figure = plot_row_channel(self.stage, kind, 1)
            try:
                axis = figure.axes[0]
                tip_line, _, hub_line = axis.lines[:3]
                np.testing.assert_allclose([tip_line.get_xdata()[0], tip_line.get_xdata()[-1]], [start, end])
                self.assertTrue(np.all(tip_line.get_ydata() > hub_line.get_ydata()))
            finally:
                plt.close(figure)

    def test_plot_uses_all_section_outlines_and_periodic_pitch(self) -> None:
        geometry = evaluate_row_geometry(self.stator)
        figure = plot_row_geometry(self.stator, geometry, 2)
        try:
            self.assertEqual(len(figure.axes), 1)
            axis = figure.axes[0]
            self.assertEqual(axis.get_aspect(), 1.0)
            for index, (name, section) in enumerate(self.stator.sections.items()):
                outline, neighbor = axis.lines[2 * index], axis.lines[2 * index + 1]
                self.assertIn(name.capitalize(), outline.get_label())
                np.testing.assert_array_equal(outline.get_xydata(), geometry.sections[name].coordinates)
                difference = neighbor.get_xydata() - outline.get_xydata()
                np.testing.assert_allclose(difference[:, 1], section.pitch / section.axial_chord)
        finally:
            plt.close(figure)

    def test_two_stage_outputs_match_source_and_invalid_export_removes_stale_file(self) -> None:
        invalid_section = replace(self.rotor.midspan, pitch=self.rotor.midspan.pitch * 1.01)
        invalid_rotor = replace(self.rotor, midspan=invalid_section)
        second_stage = SimpleNamespace(final=SimpleNamespace(stator=self.stator, rotor=invalid_rotor))
        solution = SimpleNamespace(stages=(self.stage, second_stage))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            stale = output / "stage_2_rotor_midspan.csv"
            stale.write_text("stale", encoding="utf-8")
            records = write_geometry_outputs(solution, output)
            self.assertFalse(stale.exists())
            self.assertIsNone(records[(2, "rotor")].csv_filename)
            for (stage_index, kind), record in records.items():
                self.assertTrue((output / record.plot_filename).is_file())
                self.assertTrue((output / record.channel_plot_filename).is_file())
                if record.csv_filename is None:
                    continue
                with (output / record.csv_filename).open(encoding="utf-8", newline="") as stream:
                    reader = csv.reader(stream)
                    self.assertEqual(next(reader), ["x/c", "y/c"])
                    coordinates = np.array([[float(value) for value in row] for row in reader])
                np.testing.assert_array_equal(coordinates, record.sections["midspan"].coordinates)
                self.assertEqual(record.csv_filename, f"stage_{stage_index}_{kind}_midspan.csv")

    def test_saved_plots_are_shown_interactively(self) -> None:
        def verify_live_plots() -> None:
            figures = [plt.figure(number) for number in plt.get_fignums()]
            self.assertEqual(len(figures), 4)
            self.assertEqual(len(figures[0].axes), 1)
            self.assertEqual(figures[0].axes[0].get_xlabel(), "Axial x/c")
            self.assertEqual(len(figures[0].axes[0].lines), 6)

        with patch("Runner.geometry_outputs.plt.show", side_effect=verify_live_plots) as show:
            show_geometry_plots(SimpleNamespace(stages=(self.stage,)))
        show.assert_called_once()
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
