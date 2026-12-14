import csv
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Helpers.stage_solver import StageDesign, stage_constraints
from Helpers.turbine_reporting import (
    StageReport,
    build_spanwise_triangle_reports,
    build_stage_reports,
)
from Helpers.turbine_solver import TurbineDesign, TurbineSolution, print_turbine_report, solve_turbine
from Pipeline.Losses.losses_solver import classify_mach
from Pipeline.Meanline.solve_meanline import Inputs, plot_velocity_triangles
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import EXPONENTIAL
from Helpers.design_config import SELECTED_DESIGN
from Runner.turbine_reports import CSV_FIELDS, RUNS_DIRECTORY, _span_profile_snapshot, write_turbine_reports


class TurbineReportingTests(unittest.TestCase):
    solution: TurbineSolution
    stage_reports: tuple[StageReport, ...]

    @classmethod
    def setUpClass(cls) -> None:
        stage = StageDesign(
            vortex_exponent=EXPONENTIAL,
            inputs=Inputs(
                degree_of_reaction=0.4,
                N_shaft=11000,
                radius_2=0.4339,
                radius_3=0.4339,
                alpha_2=65.0,
                beta_3=-60.0,
                loss_kinetic_stator=0.08,
                loss_kinetic_rotor=0.1,
            )
        )
        cls.solution = solve_turbine(
            TurbineDesign(stages=(stage, stage), expansion_shares=(0.5, 0.5))
        )
        cls.stage_reports = build_stage_reports(cls.solution.stages)

    def test_spanwise_triangle_reports_close_and_match_radial_states(self) -> None:
        for stage_index, stage in enumerate(self.solution.stages, start=1):
            reports = build_spanwise_triangle_reports(stage)
            self.assertEqual(
                [(report.span_name, report.station_index) for report in reports],
                [
                    ("hub", 2),
                    ("hub", 3),
                    ("midspan", 2),
                    ("midspan", 3),
                    ("tip", 2),
                    ("tip", 3),
                ],
            )
            for report in reports:
                with self.subTest(stage=stage_index, span=report.span_name, station=report.station_index):
                    state = (
                        getattr(stage.final.spanwise_flow, report.span_name).stator_exit
                        if report.station_index == 2
                        else getattr(stage.final.spanwise_flow, report.span_name).rotor_exit
                    )
                    self.assertAlmostEqual(report.radius_m, state.radius)
                    self.assertAlmostEqual(report.absolute_speed_m_s**2,
                                           report.absolute_axial_velocity_m_s**2 +
                                           report.absolute_tangential_velocity_m_s**2)
                    relative_tangential = report.absolute_tangential_velocity_m_s - report.blade_speed_m_s
                    self.assertAlmostEqual(report.relative_tangential_velocity_m_s, relative_tangential)
                    self.assertAlmostEqual(report.relative_speed_m_s**2,
                                           report.relative_axial_velocity_m_s**2 +
                                           relative_tangential**2)
                    self.assertAlmostEqual(report.absolute_mach, state.mach)
                    self.assertAlmostEqual(report.relative_mach, state.relative_mach)

    def test_station_records_are_stage_qualified_and_close_velocity_triangles(self) -> None:
        self.assertEqual(
            tuple(report.stage_index for report in self.stage_reports),
            (1, 2),
        )

        for stage_report in self.stage_reports:
            stage = self.solution.stages[stage_report.stage_index - 1]
            meanline = stage.final.meanline
            inputs = stage.final.inputs
            station_2, station_3 = stage_report.stations
            self.assertEqual(station_2.station_id, f"({stage_report.stage_index}, 2)")
            self.assertEqual(station_2.location, "stator_exit_rotor_inlet")
            self.assertEqual(station_3.station_id, f"({stage_report.stage_index}, 3)")
            self.assertEqual(station_3.location, "rotor_exit")

            for station in stage_report.stations:
                absolute = station.absolute_velocity
                relative = station.relative_velocity
                with self.subTest(station=station.station_id):
                    self.assertAlmostEqual(
                        absolute.speed_m_s**2,
                        absolute.axial_velocity_m_s**2 + absolute.tangential_velocity_m_s**2,
                    )
                    self.assertAlmostEqual(
                        relative.speed_m_s**2,
                        relative.axial_velocity_m_s**2 + relative.tangential_velocity_m_s**2,
                    )
                    self.assertAlmostEqual(
                        station.annulus.tip_radius_m - station.annulus.hub_radius_m,
                        station.annulus.blade_height_m,
                    )

            self.assertAlmostEqual(station_2.absolute_velocity.mach, meanline.M_2)
            self.assertAlmostEqual(station_2.relative_velocity.mach, meanline.M_2rel)
            self.assertAlmostEqual(station_3.absolute_velocity.mach, meanline.M_3)
            self.assertAlmostEqual(station_3.relative_velocity.mach, meanline.M_3rel)
            self.assertAlmostEqual(
                station_2.annulus.area_m2,
                2 * math.pi * inputs.radius_2 * meanline.blade_height_2,
            )
            self.assertAlmostEqual(station_3.annulus.area_m2, meanline.area_3)
            self.assertAlmostEqual(station_2.annulus.hub_diameter_m, meanline.D_hub_2)
            self.assertAlmostEqual(station_2.annulus.tip_diameter_m, meanline.D_tip_2)
            self.assertAlmostEqual(station_3.annulus.hub_diameter_m, meanline.D_hub_3)
            self.assertAlmostEqual(station_3.annulus.tip_diameter_m, meanline.D_tip_3)

    def test_single_stage_report_uses_stage_one_station_ids(self) -> None:
        single_stage_reports = build_stage_reports((self.solution.stages[0],))

        self.assertEqual(
            tuple(station.station_id for station in single_stage_reports[0].stations),
            ("(1, 2)", "(1, 3)"),
        )

    def test_console_report_identifies_stations_units_and_frames(self) -> None:
        report = StringIO()

        with patch("sys.stdout", report):
            print_turbine_report(self.solution)

        output = report.getvalue()
        self.assertIn("Stage 1 of 2", output)
        self.assertIn("Stage 2 of 2", output)
        self.assertIn("(1, 2)", output)
        self.assertIn("(2, 3)", output)
        self.assertIn("Hub radius [m]", output)
        self.assertIn("C absolute; W rotor-relative", output)
        self.assertIn("M_C abs", output)
        self.assertIn("M_W rel", output)
        self.assertIn("M_2rel rotor-relative", output)
        self.assertIn("Hub degree of reaction", output)
        self.assertIn("Radial consistency does not determine stage feasibility", output)
        self.assertIn("T_2 [K]", output)
        self.assertIn("T_3 [K]", output)

    def test_triangle_plot_title_includes_stage_label(self) -> None:
        meanline = self.solution.stages[1].final.meanline

        with patch("Pipeline.Meanline.solve_meanline.VelocityTriangle.plot_combined") as plot_combined, patch(
            "Pipeline.Meanline.solve_meanline.plt.show"
        ):
            plot_velocity_triangles(meanline, stage_label="Stage 2 of 2")

        self.assertIn("Stage 2 of 2", plot_combined.call_args.kwargs["title"])

    def test_json_and_csv_exports_are_nested_flattened_and_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            csv_path, json_path = write_turbine_reports(self.solution, output_directory)

            self.assertEqual(csv_path.name, "turbine_report.csv")
            self.assertEqual(json_path.name, "turbine_report.json")
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 3)
            self.assertEqual(len(payload["stages"]), 2)
            for stage_index, stage in enumerate(self.solution.stages):
                reported_stage = payload["stages"][stage_index]
                closure = reported_stage["geometry_loss_closure"]
                self.assertTrue(closure["converged"])
                for row_name in ("stator", "rotor"):
                    reported_row_closure = closure[row_name]
                    self.assertTrue(reported_row_closure["passed"])
                    self.assertGreater(reported_row_closure["blade_count"], 0)
                    self.assertTrue(all(
                        check["passed"]
                        for check in reported_row_closure["checks"]
                    ))
                for row_name, row in (
                    ("stator_row", stage.final.stator),
                    ("rotor_row", stage.final.rotor),
                ):
                    reported_row = reported_stage[row_name]
                    geometry_output = reported_row["geometry_output"]
                    self.assertTrue((output_directory / geometry_output["plot_png"]).is_file())
                    midspan_validation = reported_row["sections"]["midspan"]["geometry_validation"]
                    self.assertEqual(
                        geometry_output["midspan_export_status"],
                        "written" if midspan_validation["passed"] else "blocked",
                    )
                    if midspan_validation["passed"]:
                        geometry_path = output_directory / geometry_output["midspan_csv"]
                        with geometry_path.open(encoding="utf-8", newline="") as geometry_file:
                            geometry_reader = csv.reader(geometry_file)
                            self.assertEqual(next(geometry_reader), ["x/c", "y/c"])
                            exported = [[float(value) for value in point] for point in geometry_reader]
                        self.assertEqual(
                            exported,
                            reported_row["sections"]["midspan"]["profile"]["coordinates_axial_chords"],
                        )
                    else:
                        self.assertIsNone(geometry_output["midspan_csv"])
                    self.assertEqual(
                        reported_row["angle_assumptions"]["inlet_incidence_deg"],
                        0.0,
                    )
                    self.assertEqual(
                        tuple(reported_row["sections"]),
                        ("hub", "midspan", "tip"),
                    )
                    for span_name, section in row.sections.items():
                        reported_section = reported_row["sections"][span_name]
                        self.assertIn("periodic_clearance", {
                            check["name"] for check in reported_section["geometry_validation"]["checks"]
                        })
                        reported_profile = reported_section["profile"]
                        profile_parameters = reported_profile["parameters"]
                        self.assertEqual(
                            reported_section["inlet_flow_angle_deg"],
                            section.flow.inlet_angle,
                        )
                        self.assertEqual(
                            reported_section["inlet_metal_angle_deg"],
                            section.airfoil.camberline.inlet_metal_angle,
                        )
                        self.assertAlmostEqual(
                            reported_section["incidence_metal_minus_flow_deg"],
                            0.0,
                        )
                        self.assertAlmostEqual(
                            reported_section["deviation_metal_minus_flow_deg"],
                            section.airfoil.camberline.exit_metal_angle - section.flow.exit_angle,
                        )
                        self.assertEqual(reported_section["axial_chord_m"], section.axial_chord)
                        self.assertEqual(reported_section["pitch_m"], section.pitch)
                        self.assertEqual(
                            reported_profile["coordinate_frame"],
                            {
                                "origin": "leading_edge",
                                "x_axis": "axial",
                                "y_axis": "tangential_positive_with_shaft_rotation",
                                "length_unit": "axial_chords",
                            },
                        )
                        self.assertEqual(
                            profile_parameters["camberline"],
                            {
                                "axial_chord": section.airfoil.camberline.axial_chord,
                                "stagger_deg": section.airfoil.camberline.stagger,
                                "inlet_metal_angle_deg": section.airfoil.camberline.inlet_metal_angle,
                                "exit_metal_angle_deg": section.airfoil.camberline.exit_metal_angle,
                            },
                        )
                        self.assertEqual(
                            profile_parameters["leading_edge_radius_axial_chords"],
                            section.airfoil.le_radius,
                        )
                        self.assertEqual(
                            profile_parameters["trailing_edge_diameter_axial_chords"],
                            section.airfoil.te_diam,
                        )
                        for side_name, side in (
                            ("suction_side", section.airfoil.suction),
                            ("pressure_side", section.airfoil.pressure),
                        ):
                            reported_side = profile_parameters[side_name]
                            self.assertEqual(reported_side["alpha_deg"], side.alpha)
                            self.assertEqual(reported_side["epsilon_deg"], side.epsilon)
                            self.assertEqual(
                                reported_side["alpha_chord_ratio"],
                                side.alpha_chord_ratio,
                            )
                            self.assertEqual(
                                reported_side["epsilon_chord_ratio"],
                                side.epsilon_chord_ratio,
                            )
                            self.assertEqual(
                                reported_side["line_start_chord_ratio"],
                                side.line_start_chord_ratio,
                            )
                            self.assertEqual(
                                reported_side["interior_points"],
                                [
                                    {
                                        "chord_ratio": point.chord_ratio,
                                        "offset_axial_chords": point.offset,
                                    }
                                    for point in side.interior_points
                                ],
                            )
                        self.assertEqual(
                            reported_profile["sampling"],
                            {"points_per_side": 100, "trailing_edge_arc_samples": 30},
                        )
                        self.assertEqual(
                            reported_profile["coordinates_axial_chords"],
                            section.airfoil.coordinates(
                                n_points_per_side=100,
                                n_trailing_edge_arc_samples=30,
                            ).tolist(),
                        )
            self.assertEqual(
                payload["velocity_sign_convention"]["axial_positive"],
                "downstream",
            )
            json_stations = [
                station
                for stage in payload["stages"]
                for station in stage["stations"]
            ]
            self.assertEqual(
                [station["station_id"] for station in json_stations],
                ["(1, 2)", "(1, 3)", "(2, 2)", "(2, 3)"],
            )
            self.assertIn("hub_radius_m", json_stations[0]["annulus"])
            self.assertIn("mach", json_stations[0]["absolute_velocity"])
            transonic = payload["stages"][0]["transonic_assessment"]
            self.assertEqual(
                [span["span_location"] for span in transonic["spans"]],
                ["hub", "midspan", "tip"],
            )
            self.assertEqual(
                len(transonic["spans"][0]["mach_values"]),
                4,
            )
            self.assertEqual(
                transonic["spans"][0]["stator_proxy"]["source"],
                "preliminary_spanwise_proxy",
            )
            stator_loss = payload["stages"][0]["stator_loss"]
            rotor_loss = payload["stages"][0]["rotor_loss"]
            self.assertEqual(stator_loss["coolant_mixing_status"], "uncooled")
            self.assertIn("profile_base", stator_loss["pressure_loss_components"])
            self.assertIn("supersonic_increment", rotor_loss["pressure_loss_components"])
            stage_loss = payload["stages"][0]["stage_loss_breakdown"]
            self.assertIn("profile_base", stage_loss["component_totals"])
            self.assertNotIn("coolant_mixing", stage_loss["component_totals"])
            self.assertAlmostEqual(stage_loss["accounting_residual"], 0.0, places=12)
            vortex_comparison = payload["stages"][0]["vortex_law_comparison"]
            self.assertEqual(
                [candidate["name"] for candidate in vortex_comparison["candidates"]],
                ["free_vortex", "exponential", "first_power"],
            )
            self.assertIn("suggested_law", vortex_comparison)
            self.assertEqual(vortex_comparison["selected_law"], "exponential")
            span_profile = payload["stages"][0]["spanwise_profile"]
            self.assertEqual(span_profile["selected_law"], "exponential")
            self.assertEqual(
                tuple(span_profile["positions"]),
                ("hub", "midspan", "tip"),
            )
            for index, stage in enumerate(self.solution.stages):
                profile = payload["stages"][index]["spanwise_profile"]
                flow = stage.final.spanwise_flow
                hub_check = profile["hub_reaction_check"]
                self.assertEqual(hub_check["value"], flow.hub.degree_of_reaction)
                self.assertEqual(hub_check["limit"], 0.0)
                self.assertEqual(hub_check["satisfied"], flow.hub.degree_of_reaction >= 0)
                self.assertFalse(profile["consistency"]["affects_feasibility"])
                for name in ("hub", "midspan", "tip"):
                    position = getattr(flow, name)
                    reported = profile["positions"][name]
                    self.assertEqual(reported["degree_of_reaction"], position.degree_of_reaction)
                    self.assertEqual(reported["specific_work_j_kg"], position.specific_work)
                    self.assertEqual(
                        reported["stator_exit"]["static_temperature_k"],
                        position.stator_exit.static_temperature,
                    )
                    self.assertEqual(
                        reported["rotor_exit"]["static_temperature_k"],
                        position.rotor_exit.static_temperature,
                    )
                    for station_name, state in (
                        ("stator_exit", position.stator_exit),
                        ("rotor_exit", position.rotor_exit),
                    ):
                        station_profile = reported[station_name]
                        self.assertEqual(station_profile["absolute_mach"], state.mach)
                        self.assertEqual(station_profile["relative_mach"], state.relative_mach)
                        triangle = station_profile["velocity_triangle"]
                        self.assertEqual(triangle["radius_m"], state.radius)
                        self.assertEqual(triangle["blade_speed_m_s"], state.blade_speed)
                        self.assertEqual(
                            triangle["absolute_axial_velocity_m_s"],
                            state.axial_velocity,
                        )
                        self.assertEqual(
                            triangle["absolute_tangential_velocity_m_s"],
                            state.tangential_velocity,
                        )
                        self.assertEqual(
                            triangle["relative_tangential_velocity_m_s"],
                            state.relative_tangential_velocity,
                        )
                        self.assertEqual(station_profile["absolute_mach_regime"], classify_mach(state.mach))
                        self.assertEqual(
                            station_profile["relative_mach_regime"], classify_mach(state.relative_mach)
                        )
            self.assertIn("selection_policy", vortex_comparison)
            self.assertIn("Radial-equilibrium comparison only", vortex_comparison["limitations"][0])
            self.assertAlmostEqual(
                stator_loss["accounting_residual"],
                0.0,
                places=12,
            )
            self.assertIn("mach", json_stations[0]["relative_velocity"])

            with csv_path.open(encoding="utf-8", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                rows = list(reader)
                self.assertEqual(tuple(reader.fieldnames), CSV_FIELDS)
            self.assertEqual(
                [row["station_id"] for row in rows],
                ["(1, 2)", "(1, 3)", "(2, 2)", "(2, 3)"],
            )
            self.assertIn("absolute_axial_velocity_m_s", CSV_FIELDS)
            self.assertIn("relative_flow_angle_deg", CSV_FIELDS)
            self.assertIn("annulus_area_m2", CSV_FIELDS)
            self.assertTrue(math.isfinite(float(rows[0]["absolute_mach"])))
            self.assertNotEqual(rows[0]["span_hub_absolute_mach"], rows[1]["span_hub_absolute_mach"])
            for row in rows:
                stage = self.solution.stages[int(row["stage_index"]) - 1]
                flow = stage.final.spanwise_flow
                self.assertEqual(
                    row["span_hub_reaction_satisfied"], str(flow.hub.degree_of_reaction >= 0)
                )
                self.assertEqual(row["span_finite_state_values"], str(stage.final.spanwise_consistency.finite_state_values))
                for name in ("hub", "midspan", "tip"):
                    position = getattr(flow, name)
                    state = position.stator_exit if row["station_index"] == "2" else position.rotor_exit
                    self.assertAlmostEqual(float(row[f"span_{name}_absolute_mach"]), state.mach)
                    self.assertAlmostEqual(float(row[f"span_{name}_relative_mach"]), state.relative_mach)
                    self.assertAlmostEqual(
                        float(row[f"span_{name}_static_temperature_k"]), state.static_temperature
                    )
                    self.assertAlmostEqual(float(row[f"span_{name}_work_j_kg"]), position.specific_work)
                    self.assertAlmostEqual(
                        float(row[f"span_{name}_degree_of_reaction"]), position.degree_of_reaction
                    )

            csv_path.write_text("stale CSV\n", encoding="utf-8")
            json_path.write_text('{"stale": true}\n', encoding="utf-8")
            write_turbine_reports(self.solution, output_directory)

            refreshed_payload = json.loads(json_path.read_text(encoding="utf-8"))
            with csv_path.open(encoding="utf-8", newline="") as csv_file:
                refreshed_rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(refreshed_payload["stages"]), 2)
            self.assertEqual(len(refreshed_rows), 4)
            self.assertEqual(refreshed_payload["schema_version"], 3)
            self.assertEqual(refreshed_payload["stage_count"], 2)
            self.assertAlmostEqual(
                refreshed_payload["performance"]["power_w"],
                self.solution.performance.power_w,
            )
            self.assertEqual(
                refreshed_payload["expansion_shares"],
                [0.5, 0.5],
            )
            self.assertIn("loading_coefficient", refreshed_payload["stages"][0])
            self.assertIn("stator_row", refreshed_payload["stages"][0])
            self.assertIn("rotor_row", refreshed_payload["stages"][0])
            self.assertTrue(
                all("satisfied" in constraint for constraint in refreshed_payload["constraints"])
            )
            self.assertIn(
                "No validated total mass or axial-length model",
                refreshed_payload["comparison_notes"]["weight_and_length"],
            )

    def test_default_export_directory_is_repository_runs(self) -> None:
        self.assertEqual(RUNS_DIRECTORY, Path(__file__).resolve().parents[1] / "runs")

    def test_hub_reaction_limit_and_consistency_do_not_change_feasibility_policy(self) -> None:
        stage = self.solution.stages[0]
        meanline = stage.final.meanline
        for reaction, expected in ((-0.01, False), (0.0, True), (0.01, True)):
            constraints = stage_constraints(meanline, stage.final.inputs.N_shaft, reaction, 0)
            hub = next(c for c in constraints if c.name == "Hub degree of reaction")
            self.assertEqual(hub.satisfied, expected)
            self.assertEqual(
                {constraint.name for constraint in constraints},
                {
                    "Rotor mean blade speed [m/s]",
                    "Rotor exit AN^2 [m^2 rpm^2]",
                    "Hub degree of reaction",
                    "KO chart extrapolations",
                },
            )

        passing_stage = replace(
            stage, constraints=tuple(replace(constraint, value=constraint.limit) for constraint in stage.constraints)
        )
        self.assertTrue(passing_stage.feasible)
        inconsistent = replace(stage.final.spanwise_consistency, finite_state_values=False)
        final = replace(stage.final, spanwise_consistency=inconsistent)
        changed_stage = replace(passing_stage, evaluations=stage.evaluations[:-1] + (final,))
        self.assertFalse(changed_stage.final.spanwise_consistency.converged)
        self.assertTrue(changed_stage.feasible)
        profile = _span_profile_snapshot(changed_stage)
        self.assertFalse(profile["consistency"]["finite_state_values"])
        self.assertFalse(profile["consistency"]["converged"])
        self.assertFalse(profile["consistency"]["affects_feasibility"])
        without_hub = replace(
            stage, constraints=tuple(c for c in stage.constraints if c.name != "Hub degree of reaction")
        )
        with self.assertRaisesRegex(ValueError, "exactly one hub"):
            _span_profile_snapshot(without_hub)

    def test_single_stage_export_has_spanwise_evidence(self) -> None:
        solution = solve_turbine(SELECTED_DESIGN)
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path, json_path = write_turbine_reports(solution, Path(temporary_directory))
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            with csv_path.open(encoding="utf-8", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))
        self.assertEqual(len(payload["stages"]), 1)
        self.assertEqual([row["station_id"] for row in rows], ["(1, 2)", "(1, 3)"])
        self.assertEqual(
            payload["stages"][0]["spanwise_profile"]["hub_reaction_check"]["value"],
            solution.stages[0].final.spanwise_flow.hub.degree_of_reaction,
        )
        for row_name in ("stator_row", "rotor_row"):
            row = payload["stages"][0][row_name]
            for section_name in ("hub", "midspan", "tip"):
                section = row["sections"][section_name]
                self.assertIn("throat_m", section)
                self.assertIn("throat_pitch", section)
                self.assertIn("trailing_edge_thickness_m", section)
                self.assertIn("trailing_edge_throat", section)
                self.assertIn("geometry_warnings", section)
        for row in rows:
            self.assertIn("span_hub_absolute_speed_m_s", row)
            self.assertIn("span_midspan_relative_flow_angle_deg", row)
            self.assertIn("span_tip_relative_tangential_velocity_m_s", row)


if __name__ == "__main__":
    unittest.main()
