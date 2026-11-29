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


if __name__ == "__main__":
    unittest.main()
