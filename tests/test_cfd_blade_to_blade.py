import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Helpers.turbine_solver import TurbineDesign, solve_turbine
from Pipeline.CFD.blade_to_blade import BladeToBladeCase, MeanlinePrediction, isentropic_mach, midspan_cases
from Pipeline.CFD.leo_files import (COARSE_MESH, FINE_MESH, MeshResolution, SolverSettings, leo_text,
                                    write_case_files)
from Pipeline.CFD.leo_results import (BladeToBladeResult, read_mixed_out_stations, read_node_count,
                                      read_performance_history, read_residual_history, read_surface)
from Pipeline.CFD.leo_runner import CaseRun, ads_cfd_available
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import FREE_VORTEX
from Helpers.design_config import SELECTED_DESIGN


def example_case() -> BladeToBladeCase:
    angles = np.linspace(0.0, 2 * math.pi, 40, endpoint=False)
    profile = np.column_stack((0.01 * (1 - np.cos(angles)), 0.002 * np.sin(angles)))
    return BladeToBladeCase(
        name="S1Stator",
        stage_index=1,
        row_kind="stator",
        profile_m=profile,
        pitch_m=0.017,
        axial_chord_m=0.02,
        inlet_total_pressure_pa=2.0e6,
        inlet_total_temperature_k=1850.0,
        inlet_mach=0.18,
        inlet_flow_angle_deg=0.0,
        exit_static_pressure_pa=7.5e5,
        gamma=1.3,
        molecular_weight_kg_kmol=28.965,
        prediction=MeanlinePrediction(70.0, 1.23, 1.3, 0.16, 0.10, 0.09, 0.06),
        blade_count=140,
        mean_radius_m=0.37,
        inlet_blade_height_m=0.02,
        exit_blade_height_m=0.02,
    )


LOAD_TEXT = """ BLADE LOADING FOR MAIN BLADE
       X             Y          Z          S          PS          PS/PT       Cp          M-Isen    Twall       Tadb          Cf      Stn         Htc             Yplus      Kplane        CP2
      mm          mm          mm          mm         kPa           -           -           -         K           K             -       -           -               -          -            -
     20.0000      0.0000      7.0771      0.0000    800.0000      0.4000    -24.0000      1.2000   1800.0000   1800.0000      0.0100  0.0  0.0      1.5000      1.0000      0.9000
     10.0000      2.0000      7.0771      1.0000    600.0000      0.3000    -26.0000      1.4000   1800.0000   1800.0000      0.0100  0.0  0.0      2.5000      1.0000      0.9000
      0.0000      0.0000      7.0771      2.0000   1900.0000      0.9500     -1.0000      0.1000   1800.0000   1800.0000      0.0100  0.0  0.0      0.5000      1.0000      0.9000
     10.0000     -2.0000      7.0771      3.0000   1500.0000      0.7500     -5.0000      0.6000   1800.0000   1800.0000      0.0100  0.0  0.0      3.5000      1.0000      0.9000
"""

MIXED_HEADER = ("Vx-a        Vy-a        Vz-a        Vy-r        Mrel        Span        Mabs        Ttab        "
                "Ptab      Alpha*       Beta*        Phi*          Ps         Xav         Zav          GA          "
                "Ts      PTmass        Kval         Twu      %_FLOW")


def mixed_station(label: str, mach: float, angle: float, total_kpa: float, static_kpa: float, x_mm: float) -> str:
    row = [3.0e2, 8.0e2, 0.0, 8.0e2, mach, 0.0, mach, 1840.0, total_kpa, angle, angle, 0.0, static_kpa,
           x_mm, 7.0, 1.31, 1500.0, total_kpa, 0.1, 0.01, 0.0]
    values = "  ".join(f"{value:.5E}" for value in row)
    return (f" {label}    {MIXED_HEADER}\n STATION      M/s  M/s  M/s  M/s  --  %  --  Deg.K  KN/M^2  Deg  Deg  Deg"
            f"  KN/M^2  MM  MM  Gamma  Deg  KN/M^2\n    1  {values}\n    2  {values}\n \n")


MIXED_TEXT = (
    " FULLY MIXED AVERAGE IN TANGENTIAL DIRECTION FOR EACH K PLANE\n"
    + mixed_station("UPSTREAM", 0.18, 0.0, 1990.0, 1945.0, -10.0)
    + mixed_station("DWSTREAM", 1.2, 68.0, 1790.0, 750.0, 28.0)
    + mixed_station("LEAD-EDGE", 0.18, 0.0, 1990.0, 1945.0, -2.0)
    + mixed_station("TRAIL-EDGE", 1.2, 68.0, 1780.0, 750.0, 14.0)
)

OVERALL_TEXT = """ OVERALL PERFORMANCE:
   ITS    FLOW-UP     FLOW-DW       TT-UP       TT-DW       PT-UP       PT-DW       PS-UP       PS-DW      Enthalpy       PT   Efficiency       PT-PS   EFF-PT/PS    Mass-ADD      Tt-ADD  EFF-COOLED       Ga-UP       Ga-DW      Omg-UP      Omg_DW
    #       Kg/s        Kg/s        Deg.K       Deg.K       KN/M^2      KN/M^2      KN/M^2      KN/M^2     Ratio       Ratio         %         RATIO         %         Kg/s        Deg.K         %
   50      0.1500      0.1400   1840.0000   1840.0000   1990.0000   1700.0000   1945.0000    750.0000      1.0000      1.1700      0.0000      2.6500      0.0000      0.0000      0.0000      0.0000      1.3000      1.3100      6.0000      0.3000
  100      0.1440      0.1439   1840.0000   1840.0000   1990.0000   1790.0000   1945.0000    750.0000      1.0000      1.1100      0.0000      2.6500      0.0000      0.0000      0.0000      0.0000      1.3000      1.3100      4.4000      0.1920
  150      0.1440      0.1439   1840.0000   1840.0000   1990.0000   1790.0000   1945.0000    750.0000      1.0000      1.1100      0.0000      2.6500      0.0000      0.0000      0.0000      0.0000      1.3000      1.3100      4.4000      0.1923
  200      0.1440      0.1439   1840.0000   1840.0000   1990.0000   1790.0000   1945.0000    750.0000      1.0000      1.1100      0.0000      2.6500      0.0000      0.0000      0.0000      0.0000      1.3000      1.3100      4.4000      0.1923
"""

CONVERGENCE_TEXT = """ LEO INPUTS:
   ITS     RHO        RHO*U      RHO*V       RHO*W      RHO*E        X          Y           Z       NODE#    RHO-RMS     RU-RMS     RV-RMS    RW-RMS     RE-RMS
     1    0.03536    0.40745    0.24331    0.00000    3.47460     14.7315     19.0539     21.2313      4636   0.01468    0.15108    0.17327    0.00000    1.67656
 ELEMENT LIMIT
           0
     2    0.05751    0.26204    0.17312    0.00000    5.31866      5.2465      0.4151     21.2313      7588   0.05464    0.12821    0.07762    0.00000    4.86777
   ITS     RHO        RHO*U      RHO*V       RHO*W      RHO*E        X          Y           Z       NODE#    RHO-RMS     RU-RMS     RV-RMS    RW-RMS     RE-RMS
     3    0.04877    0.18749    0.35449    0.00000    4.57451     13.9653     18.7581      7.0771      5093   0.00837    0.16069    0.23171    0.00000    0.27450
"""


class LeoInputFileTests(unittest.TestCase):
    def test_every_division_lists_one_value_per_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            stem = write_case_files(example_case(), COARSE_MESH, SolverSettings(), Path(directory))
            texts = ((Path(directory) / f"{stem}.WAND").read_text(), leo_text(f"{stem}.REST", SolverSettings()))
        for text in texts:
            lines = text.splitlines()
            for index, line in enumerate(lines[:-1]):
                if line.startswith(" *"):
                    self.assertEqual(len(line[2:].split()), len(lines[index + 1].split()), line)

    def test_each_model_meshes_the_stream_tube_on_its_span_planes(self) -> None:
        for model, planes in (("2d", 2), ("quasi_3d", 5)):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                stem = write_case_files(example_case(), COARSE_MESH, SolverSettings(model=model), Path(directory))
                lines = (Path(directory) / f"{stem}.WAND").read_text().splitlines()
                division = next(index for index, line in enumerate(lines) if line.split()[:2] == ["*MBLD", "KSPAN"])
                self.assertEqual(int(lines[division + 1].split()[1]), planes)
                self.assertIn("*ENDWALL", (Path(directory) / f"{stem}.AGF").read_text())
        self.assertEqual(SolverSettings().model, "2d")
        with self.assertRaises(ValueError):
            SolverSettings(model="cascade")

    def test_case_files_share_one_stem(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            stem = write_case_files(example_case(), FINE_MESH, SolverSettings(), Path(directory))
            self.assertEqual(stem, "S1StatorFine")
            for extension in ("AGF", "WAND", "LEO"):
                self.assertTrue((Path(directory) / f"{stem}.{extension}").is_file())
            self.assertIn("S1StatorFine.AGF", (Path(directory) / f"{stem}.WAND").read_text())

    def test_names_with_spaces_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            replace(example_case(), name="S1 Stator")
        with self.assertRaises(ValueError):
            MeshResolution("very fine")


class LeoResultTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        for extension, text in (("LOAD", LOAD_TEXT), ("MIXEDAVG", MIXED_TEXT), ("OVERALL", OVERALL_TEXT),
                                ("CONVERGENCE", CONVERGENCE_TEXT)):
            (root / f"S1StatorCoarse.{extension}").write_text(text, encoding="latin-1")
        self.run_files = CaseRun(example_case(), COARSE_MESH, root, "S1StatorCoarse")

    def test_surface_splits_at_the_leading_edge_with_suction_side_at_low_pressure(self) -> None:
        surface = read_surface(self.run_files.output("LOAD"))
        suction, pressure = surface.sides(axial_chord_m=0.02)
        np.testing.assert_allclose(suction.axial_fraction, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(suction.isentropic_mach, [0.1, 1.4, 1.2])
        np.testing.assert_allclose(pressure.axial_fraction, [0.0, 0.5])
        self.assertAlmostEqual(surface.x_m[0], 0.02)
        self.assertAlmostEqual(surface.static_pressure_pa[0], 8.0e5)

    def test_mixed_out_stations_are_read_in_si_units(self) -> None:
        stations = read_mixed_out_stations(self.run_files.output("MIXEDAVG"))
        self.assertEqual(set(stations), {"upstream", "leading_edge", "trailing_edge", "downstream"})
        self.assertAlmostEqual(stations["downstream"].total_pressure_pa, 1.79e6)
        self.assertAlmostEqual(stations["downstream"].flow_angle_deg, 68.0)
        self.assertAlmostEqual(stations["upstream"].axial_position_m, -0.01)

    def test_histories_skip_units_and_interleaved_lines(self) -> None:
        performance = read_performance_history(self.run_files.output("OVERALL"))
        residuals = read_residual_history(self.run_files.output("CONVERGENCE"))
        np.testing.assert_array_equal(performance.iterations, [50, 100, 150, 200])
        self.assertAlmostEqual(performance.loss_coefficient[-1], 0.1923)
        np.testing.assert_array_equal(residuals.iterations, [1, 2, 3])
        self.assertAlmostEqual(residuals.energy[-1], 0.2745)

    def test_result_loss_matches_the_kacker_okapuu_definition_and_settles(self) -> None:
        result = BladeToBladeResult(
            run=self.run_files,
            surface=read_surface(self.run_files.output("LOAD")),
            stations=read_mixed_out_stations(self.run_files.output("MIXEDAVG")),
            performance=read_performance_history(self.run_files.output("OVERALL")),
            residuals=read_residual_history(self.run_files.output("CONVERGENCE")),
            node_count=100,
        )
        self.assertAlmostEqual(result.loss_coefficient, (1990.0 - 1790.0) / (1790.0 - 750.0))
        self.assertAlmostEqual(result.mass_flow_imbalance, (0.1440 - 0.1439) / 0.1440)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.isentropic_exit_mach, isentropic_mach(1990.0 / 750.0, 1.31))
        self.assertFalse(result.diverged)
        exponent = 0.31 / 1.31
        expected_kinetic_loss = 1 - (1 - (750.0 / 1790.0) ** exponent) / (1 - (750.0 / 1990.0) ** exponent)
        self.assertAlmostEqual(result.kinetic_loss_coefficient, expected_kinetic_loss)

    def test_node_count_is_per_blade_to_blade_plane(self) -> None:
        convergence = self.run_files.output("CONVERGENCE")
        convergence.write_text(" TOTAL NUMBER OF NODES FOR THIS CASE             =        10254\n",
                               encoding="latin-1")
        self.assertEqual(read_node_count(convergence, 2), 5127)
        self.assertEqual(read_node_count(convergence, 17), 603)

    def test_diverged_run_is_flagged_and_its_report_stays_valid_json(self) -> None:
        from Pipeline.CFD.cfd_study import CfdStudy, RowStudy
        from Runner.cfd_outputs import write_cfd_report

        overall = self.run_files.output("OVERALL")
        lines = OVERALL_TEXT.splitlines()
        lines[-1] = lines[-1].replace("0.1923", "NaN").replace("1790.0000", "Infinity")
        overall.write_text("\n".join(lines) + "\n", encoding="latin-1")
        result = BladeToBladeResult(
            run=self.run_files,
            surface=read_surface(self.run_files.output("LOAD")),
            stations=read_mixed_out_stations(self.run_files.output("MIXEDAVG")),
            performance=read_performance_history(overall),
            residuals=read_residual_history(self.run_files.output("CONVERGENCE")),
            node_count=100,
        )
        self.assertTrue(result.diverged)
        self.assertFalse(result.converged)
        study = CfdStudy(rows=(RowStudy(example_case(), (result,)),), meshes=(COARSE_MESH,),
                         settings=SolverSettings(), directory=self.run_files.directory)
        self.assertEqual(study.diverged_runs, ("S1Stator coarse",))
        report_path = write_cfd_report(self.run_files.directory / "cfd_report.json", study, {"S1Stator": {}})
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(report["rows"][0]["grids"][0]["diverged"])
        self.assertIsNone(report["rows"][0]["grids"][0]["loss_change_last_quarter"])


class StudyExecutionTests(unittest.TestCase):
    def test_study_requires_a_case(self) -> None:
        from Pipeline.CFD.cfd_study import run_study

        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            run_study((), Path(directory))

    def test_failed_solve_stops_the_queued_solves(self) -> None:
        from Pipeline.CFD.cfd_study import run_study

        started: list[str] = []

        def failing_case(case: BladeToBladeCase, mesh: MeshResolution, *arguments: object) -> object:
            started.append(mesh.name)
            raise RuntimeError("LEO.exe failed")

        with tempfile.TemporaryDirectory() as directory, \
                patch("Pipeline.CFD.cfd_study.run_case", side_effect=failing_case):
            with self.assertRaisesRegex(RuntimeError, "LEO.exe failed"):
                run_study((example_case(),) * 4, Path(directory), (COARSE_MESH, FINE_MESH), workers=1)
        self.assertLess(len(started), 8)

    def test_stale_mesh_and_solution_do_not_pass_for_new_output(self) -> None:
        from Pipeline.CFD import leo_runner

        with tempfile.TemporaryDirectory() as directory:
            case_directory = Path(directory)
            for name in ("Stale.REST", "Stale#.REST"):
                (case_directory / name).write_text("old")
            with patch.object(leo_runner, "ads_bin_directory", return_value=case_directory), \
                    patch.object(leo_runner, "_run_tool"):
                with self.assertRaisesRegex(RuntimeError, "wrote no mesh"):
                    leo_runner.execute_case_files(case_directory, "Stale")


class MidspanCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        stages = tuple(replace(stage, vortex_exponent=FREE_VORTEX) for stage in SELECTED_DESIGN.stages)
        cls.solution = solve_turbine(replace(SELECTED_DESIGN, stages=stages))
        cls.stator, cls.rotor = midspan_cases(cls.solution)

    def test_stator_runs_in_the_absolute_frame_from_the_turbine_inlet(self) -> None:
        meanline = self.solution.stages[0].final.meanline
        self.assertEqual(self.stator.row_kind, "stator")
        self.assertAlmostEqual(self.stator.inlet_total_pressure_pa, meanline.P_01 * 1e5)
        self.assertAlmostEqual(self.stator.inlet_total_temperature_k, meanline.T_01)
        self.assertAlmostEqual(self.stator.prediction.exit_flow_angle_deg, meanline.alpha_2, places=6)

    def test_rotor_runs_in_the_relative_frame(self) -> None:
        meanline = self.solution.stages[0].final.meanline
        self.assertEqual(self.rotor.row_kind, "rotor")
        self.assertAlmostEqual(self.rotor.inlet_flow_angle_deg, meanline.beta_2, places=6)
        self.assertAlmostEqual(self.rotor.inlet_mach, meanline.M_2rel, places=6)
        self.assertLess(self.rotor.inlet_total_temperature_k, meanline.T_01)
        self.assertGreater(self.rotor.inlet_total_pressure_pa, meanline.P_s2 * 1e5)
        self.assertAlmostEqual(self.rotor.meanline_height_ratio, meanline.blade_height_3 / meanline.blade_height_2)

    def test_profiles_start_at_the_most_upstream_point_without_a_repeated_end(self) -> None:
        for case in (self.stator, self.rotor):
            self.assertAlmostEqual(float(case.profile_m[:, 0].min()), 0.0)
            self.assertFalse(np.allclose(case.profile_m[0], case.profile_m[-1]))
            self.assertAlmostEqual(case.axial_chord_m, float(np.ptp(case.profile_m[:, 0])))

    def test_two_dimensional_loss_excludes_the_secondary_loss(self) -> None:
        stator_loss = self.solution.stages[0].final.stator_loss
        self.assertAlmostEqual(self.stator.prediction.profile_loss_coefficient,
                               stator_loss.total - stator_loss.secondary)
        self.assertAlmostEqual(self.stator.prediction.kinetic_loss_coefficient, stator_loss.kinetic_loss)
        for case in (self.stator, self.rotor):
            self.assertLess(case.prediction.profile_kinetic_loss_coefficient,
                            case.prediction.kinetic_loss_coefficient)

    @unittest.skipUnless(ads_cfd_available(), "ADS CFD is not installed")
    def test_short_leo_run_produces_a_readable_result(self) -> None:
        from Pipeline.CFD.cfd_study import run_study

        with tempfile.TemporaryDirectory() as directory:
            study = run_study((self.stator,), Path(directory), (COARSE_MESH,),
                              SolverSettings(iterations=60, print_interval=20, restart_interval=60))
            result = study.rows[0].finest
            self.assertEqual(int(result.performance.iterations[-1]), 60)
            self.assertTrue(math.isfinite(result.loss_coefficient))
            self.assertGreater(len(result.surface.x_m), 2 * COARSE_MESH.blade_points - 10)


class TwoStageCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        stage = replace(SELECTED_DESIGN.stages[0], vortex_exponent=FREE_VORTEX)
        cls.solution = solve_turbine(TurbineDesign(stages=(stage, stage), expansion_shares=(0.5, 0.5)))
        cls.cases = midspan_cases(cls.solution)

    def test_every_stage_is_simulated_by_default(self) -> None:
        self.assertEqual([case.name for case in self.cases], ["S1Stator", "S1Rotor", "S2Stator", "S2Rotor"])
        self.assertEqual(len(midspan_cases(self.solution, stage_count=1)), 2)

    def test_second_vane_takes_the_first_stage_exit_flow(self) -> None:
        first_stage = self.solution.stages[0].final.meanline
        second_vane = self.cases[2]
        self.assertAlmostEqual(second_vane.inlet_total_pressure_pa, first_stage.P_03 * 1e5)
        self.assertAlmostEqual(second_vane.inlet_total_temperature_k, first_stage.T_03)
        self.assertAlmostEqual(second_vane.inlet_flow_angle_deg, first_stage.alpha_3, places=6)
        self.assertLess(second_vane.inlet_total_pressure_pa, self.cases[0].inlet_total_pressure_pa)


if __name__ == "__main__":
    unittest.main()
