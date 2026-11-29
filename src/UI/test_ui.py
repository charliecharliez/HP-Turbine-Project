from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from UI import jobs
from UI.app import FIELDS, compare_runs, create_app, render_run, velocity_figure


def sample_design(stage_count: int = 1) -> dict:
    values = {key: value for key, _, value, _ in FIELDS}
    values["vortex_law"] = "free_vortex"
    return {
        "stage_count": stage_count,
        "shaft_speed_rpm": 12790,
        "first_share": 0.4,
        "stage_1": dict(values),
        "stage_2": dict(values),
    }


class DesignInputTests(unittest.TestCase):
    def test_two_stage_design_uses_one_shaft_speed_and_expansion_shares(self) -> None:
        configuration = jobs.design_configuration(sample_design(2))
        self.assertEqual(configuration["expansion_shares"], [0.4, 0.6])
        self.assertEqual([stage["shaft_speed_rpm"] for stage in configuration["stages"]], [12790, 12790])
        self.assertEqual([stage["vortex_law"] for stage in configuration["stages"]],
                         ["free_vortex", "free_vortex"])

    def test_invalid_inputs_are_explicit(self) -> None:
        values = sample_design()
        values["stage_1"]["radius_2_m"] = None
        with self.assertRaisesRegex(ValueError, "Stage 1.*radius_2_m"):
            jobs.design_configuration(values)
        values = sample_design(2)
        values["first_share"] = 1.0
        with self.assertRaisesRegex(ValueError, "positive"):
            jobs.design_configuration(values)
        values = sample_design()
        values["stage_1"]["vortex_law"] = None
        with self.assertRaisesRegex(ValueError, "vortex"):
            jobs.design_configuration(values)


class JobTests(unittest.TestCase):
    def test_failure_is_persisted_and_visible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            jobs.write_json(directory / "request.json", {"kind": "design", "design": sample_design()})
            jobs.write_json(directory / "status.json", {"id": run_id, "kind": "design", "status": "queued"})
            log = io.StringIO()
            with patch.object(jobs, "execute_design", side_effect=ValueError("Invalid design")), \
                    redirect_stderr(log):
                jobs.worker(run_id)
            record = jobs.read_json(directory / "status.json")
            self.assertEqual(record["status"], "failed")
            self.assertIn("Invalid design", record["error"])
            self.assertIn("Invalid design", log.getvalue())
            self.assertIn("Invalid design", str(render_run(run_id)))

    def test_unique_jobs_and_existing_results_are_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            with patch.object(jobs.subprocess, "Popen"), patch.object(jobs.threading, "Thread"):
                first = jobs.start_job({"kind": "design", "design": sample_design()})
                second = jobs.start_job({"kind": "design", "design": sample_design()})
            self.assertNotEqual(first, second)
            self.assertEqual(len(jobs.list_runs()), 2)
            self.assertTrue((jobs.run_directory(first) / "request.json").exists())

    def test_worker_exit_without_result_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            jobs.write_json(directory / "status.json", {"status": "running"})
            process = SimpleNamespace(wait=lambda: 7)
            jobs.watch_worker(process, directory)
            status = jobs.read_json(directory / "status.json")
            self.assertEqual(status["status"], "failed")
            self.assertIn("code 7", status["error"])

    def test_rejects_noncanonical_run_identifiers(self) -> None:
        with self.assertRaises(ValueError):
            jobs.run_directory("../another-file")


class ResultTests(unittest.TestCase):
    def test_triangles_use_selected_report_velocity_components(self) -> None:
        triangle = {"absolute_axial_velocity_m_s": 200, "absolute_tangential_velocity_m_s": 500,
                    "relative_tangential_velocity_m_s": 100}
        position = {"stator_exit": {"velocity_triangle": triangle},
                    "rotor_exit": {"velocity_triangle": triangle}}
        stage = {"spanwise_profile": {"positions": {name: position for name in ("hub", "midspan", "tip")}}}
        figure = velocity_figure(stage)
        self.assertEqual(len(figure.data), 18)
        self.assertEqual(list(figure.data[0].x), [0, 500])
        self.assertEqual(list(figure.data[1].x), [0, 100])
        self.assertEqual(list(figure.data[2].x), [100, 500])

    def test_saved_run_comparison_loads_both_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            ids = [str(uuid4()), str(uuid4())]
            for run_id, power in zip(ids, (10, 20)):
                directory = jobs.run_directory(run_id)
                directory.mkdir()
                jobs.write_json(directory / "turbine_report.json", {
                    "stage_count": 1, "converged": True, "feasible": True,
                    "performance": {"total_to_static_efficiency": 0.8, "total_to_total_efficiency": 0.9,
                                    "power_w": power, "specific_work_j_kg": 100},
                })
            self.assertIn("20", str(compare_runs(*ids)))

    def test_dash_app_serves_layout_and_rejects_invalid_artifact(self) -> None:
        app = create_app()
        client = app.server.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/_dash-layout").status_code, 200)
        self.assertEqual(client.get("/_dash-dependencies").status_code, 200)
        self.assertEqual(client.get("/ui-artifact/not-a-uuid/request.json").status_code, 404)
        layout = json.loads(client.get("/_dash-layout").data)
        self.assertIn("Run design", json.dumps(layout))

    def test_sweep_persists_candidate_inputs_and_verification(self) -> None:
        from Helpers.stage_solver import Constraint

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            design = jobs.validate_design(directory, sample_design())
            stage = design.stages[0]
            constraint = Constraint("speed", 400, 500)
            screened = SimpleNamespace(
                design=stage, total_to_static=0.8, feasible=True, error="", constraints=(constraint,)
            )
            verified = SimpleNamespace(
                design=stage, converged=True, feasible=True,
                efficiency=SimpleNamespace(total_to_static=0.79), constraints=(constraint,),
            )
            result = SimpleNamespace(screened=(screened,), verified=(verified,), verification_errors=())
            request = {"design": sample_design(), "sweep_values": {"reactions": "0.27"}}
            with patch("Helpers.design_sweep.run_sweep", return_value=result):
                jobs.execute_sweep(directory, request)
            candidate = jobs.read_json(directory / "exploration.json")["candidates"][0]
            self.assertEqual(candidate["verification"], "verified")
            self.assertEqual(candidate["verified_efficiency"], 0.79)
            self.assertEqual(candidate["design"]["stages"][0]["degree_of_reaction"], 0.27)
            self.assertTrue(candidate["constraints"][0]["passed"])
            request["sweep_values"]["reactions"] = "0.2, invalid"
            with self.assertRaisesRegex(ValueError, "reactions"):
                jobs.execute_sweep(directory, request)

    def test_pareto_search_retains_verified_candidate_details(self) -> None:
        from Helpers.design_optimizer import CandidateStatus, OptimizerCandidate
        from Helpers.stage_solver import Constraint

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            design = jobs.validate_design(directory, sample_design())
            candidate = OptimizerCandidate(
                candidate_id="1-1", stage_count=1, status=CandidateStatus.FEASIBLE,
                efficiency=0.8, power_w=1000, design=design, variables=(1.0,),
                constraints=(Constraint("speed", 400, 500),), converged=True,
            )

            def search(space: object, mode: str, **kwargs: object) -> SimpleNamespace:
                return SimpleNamespace(
                    mode=mode, generations=1, evaluations=2, message="test",
                    verification_errors=(), candidates=(candidate,),
                )

            request = {"design": sample_design(), "mode": "pareto", "generations": 1}
            with patch("Helpers.design_optimizer.optimize_turbine", side_effect=search), \
                    patch("Helpers.design_optimizer.pareto_frontier", return_value=(candidate,)):
                jobs.execute_optimization(directory, request)
            result = jobs.read_json(directory / "exploration.json")
            self.assertEqual({item["mode"] for item in result["searches"]}, {"efficiency", "power"})
            self.assertEqual(result["pareto"][0]["verification"], "verified")
            self.assertTrue(result["pareto"][0]["constraints"][0]["passed"])
            self.assertEqual(result["pareto"][0]["design"]["stages"][0]["vortex_law"], "free_vortex")


def sample_cfd_report(plot_directory: Path) -> dict:
    grid = {"mesh": {"name": "coarse"}, "converged": True, "loss_coefficient": 0.12,
            "exit_flow_angle_deg": 69.1, "exit_mach": 1.2, "isentropic_exit_mach": 1.29, "maximum_y_plus": 2.1,
            "node_count": 5000, "inlet_mach": 0.19, "kinetic_loss_coefficient": 0.07}
    plots = {name: str(plot_directory / f"S1Stator_{name}.png")
             for name in ("isentropic_mach", "mach_field", "convergence", "mesh", "y_plus")}
    return {
        "solver": "ADS CFD Code Leo", "converged": True, "settings": {"iterations": 12000},
        "assumptions": ["Constant stream-tube height."],
        "rows": [{
            "case": "S1Stator", "grids": [grid], "plots": plots,
            "warnings": ["off design"],
            "inputs": {"frame": "absolute", "inlet_mach": 0.18, "meanline_prediction": {
                "kacker_okapuu_loss_coefficient_without_secondary": 0.10, "exit_flow_angle_deg": 70.0,
                "exit_mach": 1.23, "isentropic_exit_mach": 1.3,
                "kinetic_loss_coefficient_without_secondary": 0.06}},
        }],
    }


class CfdOptionTests(unittest.TestCase):
    def test_unrequested_cfd_needs_no_solver(self) -> None:
        with patch("Pipeline.CFD.leo_runner.ads_cfd_available", return_value=False):
            self.assertIsNone(jobs.cfd_request(False, None, None))

    def test_requested_cfd_is_validated(self) -> None:
        with patch("Pipeline.CFD.leo_runner.ads_cfd_available", return_value=True):
            self.assertEqual(jobs.cfd_request(True, 8000, 2),
                             {"iterations": 8000, "workers": 2, "model": "stream_tube"})
            self.assertEqual(jobs.cfd_request(True, 8000, 2, "cascade")["model"], "cascade")
            with self.assertRaisesRegex(ValueError, "model"):
                jobs.cfd_request(True, 8000, 2, "full_3d")
            with self.assertRaisesRegex(ValueError, "iterations"):
                jobs.cfd_request(True, 0, 2)
            with self.assertRaisesRegex(ValueError, "Simultaneous"):
                jobs.cfd_request(True, 8000, 1.5)
        with patch("Pipeline.CFD.leo_runner.ads_cfd_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "not found"):
                jobs.cfd_request(True, 8000, 2)

    def test_cfd_outcomes_keep_the_design_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            jobs.write_json(directory / "status.json", {"status": "running"})
            options = {"iterations": 100, "workers": 1}
            self.assertEqual(jobs.execute_cfd(directory, None, False, options)["cfd_status"], "skipped")
            log = io.StringIO()
            with patch("Runner.cfd_outputs.run_cfd_stage", side_effect=RuntimeError("LEO.exe failed")), \
                    redirect_stderr(log):
                failed = jobs.execute_cfd(directory, None, True, options)
            self.assertEqual(failed["cfd_status"], "failed")
            self.assertIn("LEO.exe failed", failed["cfd_message"])
            self.assertEqual(jobs.read_json(directory / "status.json")["phase"], "cfd")
            settled = SimpleNamespace(converged=True, diverged_runs=())
            with patch("Runner.cfd_outputs.run_cfd_stage", return_value=settled) as run:
                self.assertEqual(jobs.execute_cfd(directory, None, True, options)["cfd_status"], "converged")
            diverged = SimpleNamespace(converged=False, diverged_runs=("S1Rotor fine",))
            with patch("Runner.cfd_outputs.run_cfd_stage", return_value=diverged):
                outcome = jobs.execute_cfd(directory, None, True, options)
            self.assertEqual(outcome["cfd_status"], "diverged")
            self.assertIn("S1Rotor fine", outcome["cfd_message"])
            self.assertEqual(run.call_args.kwargs["settings"].iterations, 100)
            self.assertEqual(run.call_args.kwargs["workers"], 1)
            self.assertEqual(run.call_args.kwargs["settings"].model, "stream_tube")

    def test_worker_passes_cfd_options_to_the_design_job(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            options = {"iterations": 100, "workers": 2}
            jobs.write_json(directory / "request.json",
                            {"kind": "design", "design": sample_design(), "cfd": options})
            jobs.write_json(directory / "status.json", {"id": run_id, "kind": "design", "status": "queued"})
            result = {"status": "completed", "cfd_status": "not_converged", "cfd_message": "raise iterations"}
            with patch.object(jobs, "execute_design", return_value=result) as execute:
                jobs.worker(run_id)
            self.assertEqual(execute.call_args.args[2], options)
            status = jobs.read_json(directory / "status.json")
            self.assertEqual(status["cfd_status"], "not_converged")
            self.assertIn("CFD not converged", str(render_run(run_id)))

    def test_cfd_results_and_plots_are_served(self) -> None:
        from UI.app import cfd_results

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            plot_directory = jobs.run_directory(run_id) / "cfd" / "plots"
            plot_directory.mkdir(parents=True)
            (plot_directory / "S1Stator_mesh.png").write_bytes(b"png")
            jobs.write_json(plot_directory.parent / "cfd_report.json", sample_cfd_report(plot_directory))
            rendered = str(cfd_results(run_id, jobs.run_directory(run_id)))
            self.assertIn("S1Stator", rendered)
            self.assertIn(f"/ui-cfd-artifact/{run_id}/S1Stator_isentropic_mach.png", rendered)
            client = create_app().server.test_client()
            self.assertEqual(client.get(f"/ui-cfd-artifact/{run_id}/S1Stator_mesh.png").status_code, 200)
            self.assertEqual(client.get(f"/ui-cfd-artifact/{run_id}/cfd_report.json").status_code, 200)
            jobs.write_json(jobs.run_directory(run_id) / "request.json", {"kind": "design"})
            self.assertEqual(client.get(f"/ui-cfd-artifact/{run_id}/request.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()
