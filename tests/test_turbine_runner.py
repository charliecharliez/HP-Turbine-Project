import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC_DIRECTORY = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIRECTORY))

from Helpers.design_config import SELECTED_DESIGN, load_turbine_design
from Helpers.turbine_solver import TurbineDesign
from Helpers.stage_solver import Constraint
from Runner.main import (
    default_output_directory,
    geometry_exports_succeeded,
    main,
)
from Runner.turbine_run_records import turbine_report_warnings


class TurbineRunnerTests(unittest.TestCase):
    @staticmethod
    def fake_solution(
        feasible: bool,
        stage_count: int = 1,
        converged: bool = True,
    ) -> SimpleNamespace:
        stage = SimpleNamespace(
            design=SimpleNamespace(cooling=None, vortex_exponent=0.0),
            final=SimpleNamespace(meanline=object()),
            constraints=(
                (Constraint("sample constraint", 1.0, 0.5),)
                if not feasible
                else (Constraint("sample constraint", 0.25, 0.5),)
            ),
        )
        return SimpleNamespace(
            feasible=feasible,
            converged=converged,
            stages=(stage,) * stage_count,
            performance=SimpleNamespace(
                specific_work=100_000.0,
                power_w=3_000_000.0,
                total_to_total=0.9,
                total_to_static=0.85,
                exit_kinetic_energy_j_kg=10_000.0,
                exit_swirl_kinetic_energy_j_kg=1_000.0,
                work_shares=(1.0,) if stage_count == 1 else (0.5, 0.5),
            ),
            rig_constraints=(),
        )

    def test_config_selects_stage_count_before_solving(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "two-stage.json"
            config_path.write_text(
                json.dumps(
                    {
                        "stage_count": 2,
                        "expansion_shares": [0.4, 0.6],
                        "stages": [
                            {"degree_of_reaction": 0.35},
                            {"degree_of_reaction": 0.45},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            design = load_turbine_design(config_path)

        self.assertIsInstance(design, TurbineDesign)
        self.assertEqual(len(design.stages), 2)
        self.assertEqual(design.expansion_shares, (0.4, 0.6))
        self.assertEqual(
            tuple(stage.inputs.degree_of_reaction for stage in design.stages),
            (0.35, 0.45),
        )

    def test_config_accepts_and_rejects_per_stage_vortex_laws(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "valid.json"
            config_path.write_text(
                json.dumps({
                    "stage_count": 2,
                    "stages": [
                        {"vortex_law": "exponential"},
                        {"vortex_law": "first_power"},
                    ],
                }),
                encoding="utf-8",
            )
            design = load_turbine_design(config_path)

        self.assertEqual(tuple(stage.vortex_exponent for stage in design.stages), (0.0, 1.0))

        with tempfile.TemporaryDirectory() as temporary_directory:
            invalid_path = Path(temporary_directory) / "invalid.json"
            invalid_path.write_text(
                json.dumps({
                    "stage_count": 1,
                    "stages": [{"vortex_law": "invalid_law"}],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_turbine_design(invalid_path)

    def test_config_accepts_independent_g01_row_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "g01.json"
            config_path.write_text(
                json.dumps({
                    "stage_count": 1,
                    "stages": [{
                        "stator_midspan_aspect_ratio": 1.25,
                        "stator_zweifel": 0.85,
                        "rotor_midspan_aspect_ratio": 1.45,
                        "rotor_zweifel": 1.10,
                    }],
                }),
                encoding="utf-8",
            )

            design = load_turbine_design(config_path)

        stage = design.stages[0]
        self.assertEqual(stage.stator.aspect_ratio, 1.25)
        self.assertEqual(stage.stator.zweifel, 0.85)
        self.assertEqual(stage.rotor.aspect_ratio, 1.45)
        self.assertEqual(stage.rotor.zweifel, 1.10)

    def test_config_requires_one_or_two_matching_stage_entries(self) -> None:
        configurations = (
            {"stage_count": True, "stages": [{}]},
            {"stage_count": 0, "stages": []},
            {"stage_count": 3, "stages": [{}, {}, {}]},
            {"stage_count": 1.0, "stages": [{}]},
            {"stage_count": 2, "stages": [{}]},
        )
        for configuration in configurations:
            with self.subTest(configuration=configuration), tempfile.TemporaryDirectory() as temporary_directory:
                config_path = Path(temporary_directory) / "invalid.json"
                config_path.write_text(json.dumps(configuration), encoding="utf-8")

                with self.assertRaises(ValueError):
                    load_turbine_design(config_path)

    def test_config_rejects_unknown_fields_and_invalid_expansion_shares(self) -> None:
        configurations = (
            {"stage_count": 1, "stages": [{}], "unexpected": 1},
            {"stage_count": 1, "stages": [{"unexpected": 1}]},
            {"stage_count": 1, "stages": [{}], "expansion_shares": [0.9]},
        )
        for configuration in configurations:
            with self.subTest(configuration=configuration), tempfile.TemporaryDirectory() as temporary_directory:
                config_path = Path(temporary_directory) / "invalid.json"
                config_path.write_text(json.dumps(configuration), encoding="utf-8")

                with self.assertRaises(ValueError):
                    load_turbine_design(config_path)

    def test_default_outputs_are_separate_for_each_stage_count(self) -> None:
        one_stage = default_output_directory(1)
        two_stage = default_output_directory(2)

        self.assertEqual(one_stage.name, "one-stage")
        self.assertEqual(two_stage.name, "two-stage")
        self.assertNotEqual(one_stage, two_stage)

    def test_cli_writes_selected_design_to_its_stage_count_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "two-stage.json"
            config_path.write_text(
                json.dumps(
                    {
                        "stage_count": 2,
                        "expansion_shares": [0.4, 0.6],
                        "stages": [
                            {"vortex_law": "exponential"},
                            {"vortex_law": "first_power"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            solution = self.fake_solution(feasible=True, stage_count=2)

            with patch("Runner.main.solve_turbine", return_value=solution) as solve, patch(
                "Runner.main.write_turbine_reports", return_value=(Path("report.csv"), Path("report.json"))
            ) as write_reports, patch("Runner.main.print_turbine_report"), patch(
                "Runner.main.plot_velocity_triangles"
            ), patch(
                "Runner.main.plot_spanwise_velocity_triangles"
            ), patch("Runner.main.show_geometry_plots"), patch(
                "Runner.main.geometry_exports_succeeded", return_value=True
            ), patch("Runner.main.turbine_report_warnings", return_value=()):
                exit_code = main([
                    "--config", str(config_path),
                    "--output-directory", temporary_directory,
                ])
            run_record = json.loads(
                (Path(temporary_directory) / "turbine_run_record.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(solve.call_args.args[0].stages), 2)
        self.assertEqual(write_reports.call_args.args[1], Path(temporary_directory))
        self.assertIs(write_reports.call_args.args[0], solution)
        self.assertEqual(run_record["input_snapshot"]["expansion_shares"], [0.4, 0.6])
        self.assertEqual(run_record["result"]["stage_count"], 2)
        self.assertEqual(run_record["result"]["performance"]["power_w"], 3_000_000.0)

    def test_cli_writes_infeasible_results_before_returning_failure(self) -> None:
        solution = self.fake_solution(feasible=False)

        with tempfile.TemporaryDirectory() as output_directory:
            with patch("Runner.main.solve_turbine", return_value=solution), patch(
                "Runner.main.write_turbine_reports",
                return_value=(Path("report.csv"), Path("report.json")),
            ) as write_reports, patch("Runner.main.print_turbine_report"), patch(
                "Runner.main.show_geometry_plots"
            ), patch("Runner.main.geometry_exports_succeeded", return_value=True), patch(
                "Runner.main.turbine_report_warnings", return_value=()
            ):
                exit_code = main(["--output-directory", output_directory])
            run_record = json.loads(
                (Path(output_directory) / "turbine_run_record.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 2)
        write_reports.assert_called_once()
        self.assertEqual(run_record["status"], "succeeded")
        self.assertTrue(run_record["converged"])
        self.assertFalse(run_record["result"]["feasible"])
        self.assertFalse(run_record["result"]["constraints"][0]["passed"])
        self.assertTrue(any("wetted area" in warning for warning in run_record["warnings"]))
        self.assertIsNone(run_record["result"]["cooling_penalty"])

    def test_nonconverged_run_is_recorded_and_returns_failure(self) -> None:
        solution = self.fake_solution(feasible=False, converged=False)
        with tempfile.TemporaryDirectory() as output_directory:
            with patch("Runner.main.solve_turbine", return_value=solution), patch(
                "Runner.main.write_turbine_reports",
                return_value=(Path("report.csv"), Path("report.json")),
            ), patch("Runner.main.print_turbine_report"), patch(
                "Runner.main.show_geometry_plots"
            ), patch("Runner.main.geometry_exports_succeeded", return_value=True), patch(
                "Runner.main.turbine_report_warnings", return_value=()
            ):
                exit_code = main(["--output-directory", output_directory])
            run_record = json.loads(
                (Path(output_directory) / "turbine_run_record.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 2)
        self.assertEqual(run_record["status"], "non_converged")
        self.assertFalse(run_record["converged"])
        self.assertFalse(run_record["result"]["feasible"])

    def test_cli_returns_failure_when_midspan_export_is_blocked(self) -> None:
        solution = self.fake_solution(feasible=True)
        with tempfile.TemporaryDirectory() as output_directory:
            with patch("Runner.main.solve_turbine", return_value=solution), patch(
                "Runner.main.write_turbine_reports",
                return_value=(Path("report.csv"), Path("report.json")),
            ), patch("Runner.main.print_turbine_report"), patch(
                "Runner.main.show_geometry_plots"
            ), patch("Runner.main.geometry_exports_succeeded", return_value=False), patch(
                "Runner.main.turbine_report_warnings", return_value=()
            ):
                self.assertEqual(main(["--output-directory", output_directory]), 2)
            run_record = json.loads(
                (Path(output_directory) / "turbine_run_record.json").read_text(encoding="utf-8")
            )
        self.assertFalse(run_record["result"]["geometry_exports_succeeded"])

    def test_batch_run_without_vortex_choice_writes_failure_record(self) -> None:
        solution = self.fake_solution(feasible=True)
        solution.stages[0].design = SELECTED_DESIGN.stages[0]
        with tempfile.TemporaryDirectory() as output_directory:
            with patch("Runner.main.solve_turbine", return_value=solution), patch(
                "Runner.main.sys.stdin"
            ) as stdin:
                stdin.isatty.return_value = False
                exit_code = main(["--output-directory", output_directory])
            run_record = json.loads(
                (Path(output_directory) / "turbine_run_record.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 2)
        self.assertEqual(run_record["status"], "failed")
        self.assertIn("vortex law must be selected", run_record["error"])
        self.assertIsNone(run_record["result"])

    def test_solver_failure_writes_a_failed_run_record_and_raises(self) -> None:
        with tempfile.TemporaryDirectory() as output_directory:
            with patch("Runner.main.solve_turbine", side_effect=ValueError("solver rejected design")):
                with self.assertRaisesRegex(ValueError, "solver rejected design"):
                    main(["--output-directory", output_directory])
            run_record = json.loads(
                (Path(output_directory) / "turbine_run_record.json").read_text(encoding="utf-8")
            )

        self.assertEqual(run_record["status"], "failed")
        self.assertIsNone(run_record["result"])
        self.assertEqual(run_record["error"], "solver rejected design")
        self.assertEqual(run_record["input_snapshot"]["stages"][0]["vortex_law"], None)

    def test_export_status_is_checked_for_each_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            row = {"geometry_output": {"midspan_export_status": "written"}}
            stage = {"stator_row": row, "rotor_row": row}
            path.write_text(json.dumps({"stages": [stage]}), encoding="utf-8")
            self.assertTrue(geometry_exports_succeeded(path))
            stage["rotor_row"] = {"geometry_output": {"midspan_export_status": "blocked"}}
            path.write_text(json.dumps({"stages": [stage]}), encoding="utf-8")
            self.assertFalse(geometry_exports_succeeded(path))
            path.write_text(json.dumps({"stages": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                geometry_exports_succeeded(path)

    def test_run_record_includes_chart_and_geometry_warnings(self) -> None:
        stage = {
            "stator_loss": {"chart_warnings": ["chart warning"]},
            "rotor_loss": {"chart_warnings": []},
            "stator_row": {
                "sections": {
                    "hub": {"geometry_warnings": ["section warning"]},
                    "midspan": {"geometry_warnings": []},
                }
            },
            "rotor_row": {"sections": {"tip": {"geometry_warnings": []}}},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps({"stages": [stage]}), encoding="utf-8")

            warnings = turbine_report_warnings(path)

        self.assertIn("stage 1 stator loss chart: chart warning", warnings)
        self.assertIn("stage 1 stator hub geometry: section warning", warnings)

    def test_missing_config_uses_existing_default_design(self) -> None:
        self.assertIs(load_turbine_design(None), SELECTED_DESIGN)


if __name__ == "__main__":
    unittest.main()
