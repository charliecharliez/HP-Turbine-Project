import math
import re
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Helpers.turbine_solver import solve_turbine
from Pipeline.CFD.blade_to_blade import midspan_cases
from Pipeline.CFD.leo_files import (COARSE_MESH, STREAM_TUBE_SPAN_BAND, STREAM_TUBE_SPAN_PLANES, SolverSettings,
                                    stream_tube_case, write_case_files)
from Pipeline.CFD.leo_results import read_mixed_out_stations, read_performance_history, read_surface
from Pipeline.CFD.leo_runner import ads_cfd_available
from Pipeline.CFD.row_geometry_3d import (AXIAL_GAP_RATIO, FlowPath, agf_3d_text, area_centroid, smoothstep,
                                          stacked_sections, stage_flow_path)
from Pipeline.CFD.stage_3d import isolated_rows, run_isolated_row
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import FREE_VORTEX
from Runner.main import SELECTED_DESIGN

FLOW_PATH = FlowPath(
    vane_leading_edge=0.0, vane_trailing_edge=0.02, rotor_leading_edge=0.026, rotor_trailing_edge=0.056,
    hub_radius_vane=0.36, tip_radius_vane=0.38, hub_radius_rotor_exit=0.35, tip_radius_rotor_exit=0.39,
)

CYLINDRICAL_LOAD_TEXT = """ BLADE LOADING FOR MAIN BLADE
       X          R*THETA      R           S          PS          PS/PT       Cp          M-Isen    Twall       Tadb          Cf      Stn         Htc             Yplus      Kplane       CP2
""" + "".join(
    f"     {x:.4f}      {y:.4f}  373.0000  0.0  {pressure:.1f}  0.4  -24.0  {mach:.3f}  1800.0  1800.0  0.01  0.0  0.0"
    f"  1.0  {plane:.4f}  0.9\n"
    for plane in (3.0, 6.0, 9.0)
    for x, y, pressure, mach in ((20.0, 0.0, 800.0, plane / 10), (0.0, 0.0, 1900.0, 0.1), (10.0, -2.0, 1500.0, 0.6))
)


def mixed_station_rows(label: str, spans: tuple[float, ...]) -> str:
    header = ("Cx Cu Cw Wu Mrel Span Mabs Ttab Ptab Alpha* Beta* Phi Ps Xav Rav GA Ts PTmass Kval Twu %_FLOW")
    rows = "".join(
        f"    {index}  " + "  ".join(f"{value:.5E}" for value in (
            300.0, 800.0, 0.0, 800.0, span / 100, span, span / 100, 1840.0, 1790.0, 68.0, 68.0, 0.0, 750.0,
            28.0, 373.0, 1.31, 1500.0, 1790.0, 0.1, 0.01, span)) + "\n"
        for index, span in enumerate(spans, start=1)
    )
    return f" {label}    {header}\n STATION  M/s\n{rows} \n"


class FlowPathTests(unittest.TestCase):
    def test_smoothstep_is_flat_outside_and_c1_at_both_ends(self) -> None:
        self.assertEqual(smoothstep(-1.0), 0.0)
        self.assertEqual(smoothstep(2.0), 1.0)
        self.assertAlmostEqual(float(smoothstep(0.5)), 0.5)
        step = 1e-6
        self.assertLess(float(smoothstep(step)) / step, 1e-5)
        self.assertLess((1 - float(smoothstep(1 - step))) / step, 1e-5)

    def test_annulus_is_constant_up_to_the_rotor_and_flares_across_it(self) -> None:
        upstream_positions = np.linspace(-0.01, FLOW_PATH.rotor_leading_edge, 5)
        np.testing.assert_allclose(FLOW_PATH.hub_radius(upstream_positions), 0.36)
        np.testing.assert_allclose(FLOW_PATH.tip_radius(upstream_positions), 0.38)
        self.assertAlmostEqual(float(FLOW_PATH.hub_radius(FLOW_PATH.rotor_trailing_edge)), 0.35)
        self.assertAlmostEqual(float(FLOW_PATH.tip_radius(0.2)), 0.39)
        flare = FLOW_PATH.height(np.linspace(FLOW_PATH.rotor_leading_edge, FLOW_PATH.rotor_trailing_edge, 50))
        self.assertTrue(np.all(np.diff(flare) > 0))
        self.assertAlmostEqual(FLOW_PATH.interface, 0.023)


class Row3DFileTests(unittest.TestCase):
    def test_stream_tube_follows_the_row_blade_height_from_inlet_to_exit(self) -> None:
        from test_cfd_blade_to_blade import example_case

        case = replace(example_case(), inlet_blade_height_m=0.02, exit_blade_height_m=0.036)
        row = stream_tube_case(case, SolverSettings(), "S1RotorCoarse")
        band = STREAM_TUBE_SPAN_BAND[1] - STREAM_TUBE_SPAN_BAND[0]
        heights = row.tip_radius - row.hub_radius
        upstream = row.endwall_x <= 0
        downstream = row.endwall_x >= case.axial_chord_m
        np.testing.assert_allclose(heights[upstream], band * 0.02)
        np.testing.assert_allclose(heights[downstream], band * 0.036)
        np.testing.assert_allclose((row.tip_radius + row.hub_radius) / 2, case.mean_radius_m)
        self.assertAlmostEqual(heights[downstream][0] / heights[upstream][0], case.meanline_height_ratio)
        self.assertEqual(row.shaft_speed_rpm, 0.0)
        self.assertFalse(row.viscous_endwalls)
        self.assertLess(row.sections[0].radius, row.hub_radius.min())
        self.assertGreater(row.sections[-1].radius, row.tip_radius.max())

    def test_every_division_and_section_is_complete(self) -> None:
        from test_cfd_blade_to_blade import example_case

        row = stream_tube_case(example_case(), SolverSettings(), "S1StatorCoarse")
        lines = agf_3d_text(row, 0.05, 1e-4).splitlines()
        for index, line in enumerate(lines[:-1]):
            if line.startswith(" *"):
                self.assertEqual(len(line[2:].split()), len(lines[index + 1].split()), line)
        self.assertEqual(lines.count("*ENDWALL"), 1)
        self.assertEqual(sum(line.startswith("*SECTION") for line in lines), 3)
        section_points = [line for line in lines if line.count("\t") == 2 and not line.startswith("*")]
        self.assertEqual(len(section_points), 3 * len(row.sections[0].x))

    def test_stream_tube_is_the_default_model(self) -> None:
        from test_cfd_blade_to_blade import example_case

        with tempfile.TemporaryDirectory() as directory:
            stem = write_case_files(example_case(), COARSE_MESH, SolverSettings(), Path(directory))
            setup = (Path(directory) / f"{stem}.WAND").read_text()
            self.assertIn(f" {STREAM_TUBE_SPAN_PLANES}", setup)
            self.assertIn("EWALTYPE", setup)
            self.assertIn("*ENDWALL", (Path(directory) / f"{stem}.AGF").read_text())


class CylindricalOutputTests(unittest.TestCase):
    def test_surface_comes_from_the_middle_printed_span_plane(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.LOAD"
            path.write_text(CYLINDRICAL_LOAD_TEXT, encoding="latin-1")
            surface = read_surface(path)
            self.assertEqual(len(surface.x_m), 3)
            self.assertAlmostEqual(float(surface.isentropic_mach[0]), 0.6)
            self.assertAlmostEqual(float(surface.y_m[2]), -0.002)

    def test_mixed_out_state_comes_from_the_span_plane_nearest_midspan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case.MIXEDAVG"
            spans = (0.0, 20.0, 47.0, 80.0, 100.0)
            text = "".join(mixed_station_rows(label, spans)
                           for label in ("UPSTREAM", "DWSTREAM", "LEAD-EDGE", "TRAIL-EDGE"))
            path.write_text(text, encoding="latin-1")
            self.assertAlmostEqual(read_mixed_out_stations(path)["downstream"].mach, 0.47)


class StageGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        stages = tuple(replace(stage, vortex_exponent=FREE_VORTEX) for stage in SELECTED_DESIGN.stages)
        cls.stage = solve_turbine(replace(SELECTED_DESIGN, stages=stages)).stages[0]
        cls.rows = isolated_rows(cls.stage, SolverSettings())

    def test_flow_path_places_the_rotor_one_gap_behind_the_vane(self) -> None:
        flow_path = stage_flow_path(self.stage)
        vane_axial_chord = self.stage.final.stator.midspan.axial_chord
        self.assertAlmostEqual(flow_path.rotor_leading_edge - flow_path.vane_trailing_edge,
                               AXIAL_GAP_RATIO * vane_axial_chord)
        meanline = self.stage.final.meanline
        self.assertAlmostEqual(float(flow_path.height(flow_path.vane_trailing_edge)), meanline.blade_height_2)
        self.assertAlmostEqual(float(flow_path.height(flow_path.rotor_trailing_edge)), meanline.blade_height_3)

    def test_sections_are_stacked_on_their_centroids(self) -> None:
        flow_path = stage_flow_path(self.stage)
        sections = stacked_sections(self.stage.final.rotor, flow_path.rotor_leading_edge)
        centroids = [area_centroid(np.column_stack((section.x, section.r_theta))) for section in sections]
        angles = [centroid[1] / section.radius for centroid, section in zip(centroids, sections)]
        np.testing.assert_allclose([centroid[0] for centroid in centroids], centroids[1][0], atol=1e-12)
        np.testing.assert_allclose(angles, angles[1], atol=1e-12)
        self.assertAlmostEqual(float(sections[1].x.min()), flow_path.rotor_leading_edge)

    def test_isolated_rotor_turns_with_tip_clearance_and_sees_the_vane_exit(self) -> None:
        rotor = self.rows.rotor
        meanline = self.stage.final.meanline
        self.assertGreater(rotor.shaft_speed_rpm, 0)
        self.assertAlmostEqual(rotor.tip_clearance_m, 0.01 * meanline.blade_height_3)
        self.assertAlmostEqual(rotor.inlet.flow_angle_deg, meanline.alpha_2, places=6)
        self.assertEqual(self.rows.vane.shaft_speed_rpm, 0.0)
        self.assertEqual(self.rows.vane.tip_clearance_m, 0.0)

    @unittest.skipUnless(ads_cfd_available(), "ADS CFD is not installed")
    def test_full_span_rows_mesh_and_start_solving(self) -> None:
        settings = SolverSettings(iterations=20, print_interval=10, restart_interval=20)
        with tempfile.TemporaryDirectory() as directory:
            for row in (self.rows.vane, self.rows.rotor):
                row_directory = Path(directory) / row.name
                stem = run_isolated_row(row, COARSE_MESH, settings, row_directory, span_planes=17)
                convergence = (row_directory / f"{stem}.CONVERGENCE").read_text(encoding="latin-1")
                spacing = re.search(r"MIN\. MESH SPACING IS\s+(\S+)", convergence).group(1)
                self.assertTrue(math.isfinite(float(spacing)), row.name)
                history = read_performance_history(row_directory / f"{stem}.OVERALL")
                self.assertTrue(np.all(np.isfinite(history.loss_coefficient)), row.name)


if __name__ == "__main__":
    unittest.main()
