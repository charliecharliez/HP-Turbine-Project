from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import uuid4

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from UI import jobs
from dash import no_update

from UI.app import (
    DEFAULT_SHAFT_SPEED, FIELDS, OPTIMIZER_BOUND_FIELDS, STAGE_FORM_KEYS, candidate_form_values, compare_runs,
    create_app, design_results, optimization_results, render_run, selected_candidate_results, span_triangles,
    velocity_triangle_figures,
)
from Helpers.design_models import ProgressCallback


def find_component(node: object, key: str, value: str) -> dict | None:
    if isinstance(node, dict):
        props = node.get("props", {})
        if props.get(key) == value:
            return node
        return find_component(props.get("children"), key, value)
    if isinstance(node, list):
        for child in node:
            found = find_component(child, key, value)
            if found is not None:
                return found
    return None


def sample_design(stage_count: int = 1) -> dict:
    values = {key: value for key, _, value, _ in FIELDS}
    values["vortex_law"] = "free_vortex"
    values["cooled"] = True
    return {
        "stage_count": stage_count,
        "shaft_speed_rpm": DEFAULT_SHAFT_SPEED,
        "first_share": 0.4,
        "stage_1": dict(values),
        "stage_2": dict(values),
    }


class DesignInputTests(unittest.TestCase):
    def test_nonconverged_design_does_not_run_cfd(self) -> None:
        solution = SimpleNamespace(converged=False)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch("UI.jobs.validate_design", return_value=object()), \
                    patch("Helpers.turbine_solver.solve_turbine", return_value=solution), \
                    patch("Runner.turbine_reports.write_turbine_reports",
                          return_value=(directory / "report.csv", directory / "report.json")), \
                    patch("Runner.turbine_run_records.geometry_exports_succeeded", return_value=True), \
                    patch("Runner.turbine_run_records.turbine_report_warnings", return_value=[]), \
                    patch("Runner.turbine_run_records.turbine_run_record", return_value={}), \
                    patch("Runner.run_records.write_run_record"), \
                    patch("UI.jobs.execute_cfd") as execute_cfd:
                result = jobs.execute_design(directory, sample_design(), {"iterations": 1000})
        self.assertEqual(result["status"], "non_converged")
        self.assertEqual(result["cfd_status"], "skipped")
        self.assertIn("did not converge", result["cfd_message"])
        execute_cfd.assert_not_called()

    def test_optimizer_range_editor_and_submission(self) -> None:
        app = create_app()
        client = app.server.test_client()
        layout = client.get("/_dash-layout").get_json()
        objective = find_component(layout, "id", "optimization-mode")["props"]
        self.assertEqual(objective["value"], "efficiency")
        self.assertIn({"label": "Total-to-total efficiency", "value": "efficiency_total_to_total"},
                      objective["options"])
        key = next(key for key in app.callback_map if key.startswith("..run-selector.options"))
        callback = app.callback_map[key]
        outputs = [{"id": name, "property": prop} for name, prop in (
            ("run-selector", "options"), ("run-selector", "value"), ("compare-a", "options"),
            ("compare-b", "options"), ("submit-message", "children"),
        )]
        inputs = [{**item, "value": 0} for item in callback["inputs"]]
        state = []
        for item in callback["state"]:
            component = find_component(layout, "id", item["id"])
            self.assertIsNotNone(component, item["id"])
            state.append({**item, "value": component["props"].get(item["property"])})
        state_by_id = {item["id"]: item for item in state}
        for name, _ in OPTIMIZER_BOUND_FIELDS:
            self.assertIn(f"optimizer-{name}-minimum", state_by_id)
            self.assertIn(f"optimizer-{name}-maximum", state_by_id)
        state_by_id["optimizer-stator_aspect_ratio-minimum"]["value"] = 0.75
        state_by_id["optimizer-stator_zweifel-maximum"]["value"] = 1.1
        state_by_id["optimization-mode"]["value"] = "efficiency_total_to_total"
        payload = {"output": key, "outputs": outputs, "inputs": inputs, "state": state,
                   "changedPropIds": ["run-optimization.n_clicks"]}
        with patch("UI.app.start_job", return_value="0123456789") as start, \
                patch("UI.app.list_runs", return_value=[]):
            response = client.post("/_dash-update-component", json=payload)
            self.assertEqual(response.status_code, 200)
            request = start.call_args.args[0]
            self.assertEqual(request["mode"], "efficiency_total_to_total")
            self.assertEqual(request["bounds"]["stator_aspect_ratio"], (0.75, 1.6))
            self.assertEqual(request["bounds"]["stator_zweifel"], (0.8, 1.1))
            start.reset_mock()
            state_by_id["optimizer-stator_zweifel-maximum"]["value"] = 1.3
            response = client.post("/_dash-update-component", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertIn("stator_zweifel", str(response.get_json()))
            start.assert_not_called()
            payload["changedPropIds"] = ["run-design.n_clicks"]
            response = client.post("/_dash-update-component", json=payload)
            self.assertEqual(response.status_code, 200)
            design_request = start.call_args.args[0]
            self.assertEqual(design_request["kind"], "design")
            self.assertTrue(design_request["compare_uncooled"])
            self.assertTrue(design_request["design"]["stage_1"]["cooled"])
            start.reset_mock()
            state_by_id["design-cooling"]["value"] = ["compare"]
            response = client.post("/_dash-update-component", json=payload)
            self.assertEqual(response.status_code, 200)
            uncooled_request = start.call_args.args[0]
            self.assertFalse(uncooled_request["compare_uncooled"])
            self.assertFalse(uncooled_request["design"]["stage_1"]["cooled"])
            state_by_id["design-cooling"]["value"] = ["cooled", "compare"]
            start.reset_mock()
            payload["changedPropIds"] = ["run-sweep.n_clicks"]
            response = client.post("/_dash-update-component", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(start.call_args.args[0]["kind"], "sweep")
            start.reset_mock()
            payload["changedPropIds"] = ["run-optimization.n_clicks"]
            state_by_id["stage-count"]["value"] = 2
            state_by_id["optimizer-stator_zweifel-maximum"]["value"] = 1.1
            state_by_id["optimizer-expansion_share-minimum"]["value"] = 0.1
            state_by_id["optimizer-expansion_share-maximum"]["value"] = 0.2
            response = client.post("/_dash-update-component", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertIn("expansion_share", str(response.get_json()))
            start.assert_not_called()

    def test_cooling_results_show_coolant_rows_and_penalty(self) -> None:
        from UI.app import cooling_penalty_view, stage_cooling_view

        row = {
            "stage_index": 1, "row_kind": "stator", "coolant_mass_flow_kg_s": 1.37, "main_flow_percentage": 4.57,
            "historical_percentage_range": [9.0, 12.0], "limiting_gas_temperature_k": 2290.0,
            "coolant_temperature_k": 750.0, "peak_mass_ratio": 1.81, "exceeds_historical_mass_ratio": False,
            "heat_transfer_coefficient_w_m2_k": 5975.0, "stanton_number": 0.003, "wetted_area_m2": 0.165,
            "supply_pressure_ratio": 1.05, "mixing_pressure_loss_coefficient": 0.048, "ejection_speed_m_s": 900.0,
        }
        cooling = {"vane_heat_pickup_j_kg": 3.4e5, "rotor_heat_pickup_j_kg": 4.0e5,
                   "rotor_ejection_relative_swirl_m_s": -170.0, "rotor_coolant_pumping_work_j_kg": -6.9e4,
                   "rows": [row]}
        performance = {"specific_work_j_kg": 5.0e5, "power_w": 1.5e7, "total_to_total_efficiency": 0.85,
                       "total_to_static_efficiency": 0.79, "converged": True, "feasible": True}
        penalty = {"basis": "per kg of main flow", "uncooled": performance,
                   "cooled": {**performance, "total_to_total_efficiency": 0.83},
                   "coolant_mass_flow_kg_s": 1.37, "coolant_main_flow_percentage": 4.57,
                   "compressor_delivery_mass_flow_kg_s": 31.37, "rows": [row]}

        stage_rendered = str(stage_cooling_view(cooling))
        penalty_rendered = str(cooling_penalty_view({"cooling_penalty": penalty}))

        self.assertIn("Stage 1 stator", stage_rendered)
        self.assertIn("9–12", stage_rendered)
        self.assertIn("not checked", str(stage_cooling_view(None)))
        self.assertIn("Cooling penalty", penalty_rendered)
        self.assertIn("-0.02", penalty_rendered)
        self.assertEqual(cooling_penalty_view({"cooling_penalty": None}), [])

    def test_uncooled_comparison_runs_only_for_cooled_solutions(self) -> None:
        uncooled = SimpleNamespace(stages=(SimpleNamespace(design=SimpleNamespace(cooling=None)),))
        cooled = SimpleNamespace(stages=(SimpleNamespace(design=SimpleNamespace(cooling=object())),))

        self.assertEqual(jobs.uncooled_comparison(uncooled), (None, ""))
        with patch("Helpers.cooling_penalty.cooling_penalty", return_value="penalty") as penalty:
            self.assertEqual(jobs.uncooled_comparison(cooled), ("penalty", ""))
        penalty.assert_called_once_with(cooled)
        with patch("Helpers.cooling_penalty.cooling_penalty", side_effect=ValueError("no solution")):
            result, message = jobs.uncooled_comparison(cooled)
        self.assertIsNone(result)
        self.assertIn("no solution", message)

    def test_aspect_ratio_starts_new_row_for_each_stage(self) -> None:
        layout = create_app().server.test_client().get("/_dash-layout").get_json()
        for index in (1, 2):
            stage = find_component(layout, "id", f"stage-{index}")
            grid = stage["props"]["children"][1]
            fields = grid["props"]["children"]
            self.assertEqual(len(fields), 9)
            self.assertEqual(fields[5]["props"]["className"], "field stage-geometry-start")
            self.assertIsNotNone(find_component(fields[5], "id", f"s{index}-stator_midspan_aspect_ratio"))
            self.assertIsNotNone(find_component(fields[6], "id", f"s{index}-rotor_midspan_aspect_ratio"))

    def test_two_stage_design_uses_one_shaft_speed_and_expansion_shares(self) -> None:
        configuration = jobs.design_configuration(sample_design(2))
        self.assertEqual(configuration["expansion_shares"], [0.4, 0.6])
        self.assertEqual([stage["shaft_speed_rpm"] for stage in configuration["stages"]],
                         [DEFAULT_SHAFT_SPEED, DEFAULT_SHAFT_SPEED])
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


def save_optimization_candidate(directory: Path, values: dict, point_id: str) -> None:
    from Runner.turbine_run_records import turbine_input_snapshot

    design = jobs.validate_design(directory, values)
    candidate = {"point_id": point_id, "design": turbine_input_snapshot(design, None)}
    jobs.write_json(directory / "exploration.json", {"kind": "optimization", "candidates": [candidate]})


class CandidateInputTests(unittest.TestCase):
    def test_candidate_inputs_round_trip_into_a_design(self) -> None:
        for stage_count in (1, 2):
            with self.subTest(stage_count=stage_count), tempfile.TemporaryDirectory() as temporary, \
                    patch.object(jobs, "RUNS", Path(temporary)):
                run_id = str(uuid4())
                directory = jobs.run_directory(run_id)
                directory.mkdir()

                original = sample_design(stage_count)
                original["stage_1"]["degree_of_reaction"] = 0.34
                original["stage_1"]["vortex_law"] = "exponential"
                save_optimization_candidate(directory, original, "efficiency-1-12")

                values = jobs.candidate_design_values(run_id, "efficiency-1-12")

                self.assertEqual(jobs.design_configuration(values), jobs.design_configuration(original))
                self.assertEqual(values["stage_1"]["vortex_law"], "exponential")
                self.assertEqual("stage_2" in values, stage_count == 2)

    def test_form_values_follow_the_form_outputs_and_keep_hidden_stage_two(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            save_optimization_candidate(directory, sample_design(1), "power-1-3")

            form_values = candidate_form_values(run_id, "power-1-3")

            stage_length = len(STAGE_FORM_KEYS)
            self.assertEqual(form_values[:2], [1, DEFAULT_SHAFT_SPEED])
            self.assertIs(form_values[2], no_update)
            self.assertEqual(form_values[3:3 + stage_length][-1], "free_vortex")
            self.assertTrue(all(value is no_update for value in form_values[3 + stage_length:]))

    def test_unknown_candidate_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            save_optimization_candidate(directory, sample_design(1), "efficiency-1-12")
            with self.assertRaisesRegex(ValueError, "efficiency-1-99"):
                jobs.candidate_design_values(run_id, "efficiency-1-99")


class JobTests(unittest.TestCase):
    def test_optimization_job_uses_and_saves_bounds_with_legacy_defaults(self) -> None:
        from Helpers.design_space import VariableBounds

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            request = {"design": sample_design(), "mode": "efficiency", "generations": 1,
                       "bounds": {"stator_aspect_ratio": [0.75, 1.4], "rotor_zweifel": [0.9, 1.1]}}

            def search(space: Any, mode: str, **kwargs: Any) -> SimpleNamespace:
                self.assertEqual(space.bounds.stator_aspect_ratio, (0.75, 1.4))
                self.assertEqual(space.bounds.rotor_zweifel, (0.9, 1.1))
                return SimpleNamespace(mode=mode, generations=1, evaluations=1, message="test",
                                       verification_errors=(), candidates=(), verified=())

            with patch("Helpers.design_optimizer.optimize_turbine", side_effect=search):
                jobs.execute_optimization(directory, request)
            saved = jobs.read_json(directory / "exploration.json")
            self.assertEqual(saved["bounds"]["stator_aspect_ratio"], [0.75, 1.4])
            self.assertEqual(saved["bounds"]["rotor_zweifel"], [0.9, 1.1])

            del request["bounds"]
            result = SimpleNamespace(mode="efficiency", generations=1, evaluations=1, message="test",
                                     verification_errors=(), candidates=(), verified=())
            with patch("Helpers.design_optimizer.optimize_turbine", return_value=result) as optimize:
                jobs.execute_optimization(directory, request)
            self.assertEqual(optimize.call_args.args[0].bounds, VariableBounds())

            request["bounds"] = {"rotor_zweifel": [0.7, 1.1]}
            with self.assertRaisesRegex(ValueError, "rotor_zweifel"):
                jobs.execute_optimization(directory, request)

    def test_worker_preserves_progress_and_cfd_phase(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            jobs.write_json(directory / "request.json", {"kind": "design", "design": sample_design()})
            jobs.write_json(directory / "status.json", {"id": run_id, "kind": "design", "status": "queued"})

            def execute(directory: Path, values: dict, cfd: object, progress: ProgressCallback,
                        compare_uncooled: bool) -> dict:
                self.assertFalse(compare_uncooled)
                progress("Solving design stages", 1, 2)
                self.assertEqual(jobs.read_json(directory / "status.json")["progress"]["completed"], 1)
                jobs.mark_phase(directory, "cfd")
                return {"status": "completed", "cfd_status": "converged"}

            with patch.object(jobs, "execute_design", side_effect=execute):
                jobs.worker(run_id)
            status = jobs.read_json(directory / "status.json")
            self.assertEqual(status["phase"], "cfd")
            self.assertEqual(status["progress"]["completed"], 1)
            self.assertEqual(status["status"], "completed")

    def test_failure_retains_latest_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            jobs.write_json(directory / "request.json", {"kind": "sweep", "design": sample_design()})
            jobs.write_json(directory / "status.json", {"id": run_id, "kind": "sweep", "status": "queued"})

            def execute(directory: Path, request: dict, progress: ProgressCallback) -> dict:
                progress("Screening sweep candidates", 1, 2)
                raise ValueError("Screening failed")

            with patch.object(jobs, "execute_sweep", side_effect=execute), redirect_stderr(io.StringIO()):
                jobs.worker(run_id)
            status = jobs.read_json(directory / "status.json")
            self.assertEqual(status["progress"]["completed"], 1)
            self.assertEqual(status["status"], "failed")
            self.assertIn("Screening failed", status["error"])
            self.assertNotIn("Progress(", str(render_run(run_id)))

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
            jobs.write_json(directory / "status.json", {
                "status": "running", "progress": {"phase": "Screening", "completed": 1, "total": 2},
            })
            process = SimpleNamespace(wait=lambda: 7)
            jobs.watch_worker(process, directory)
            status = jobs.read_json(directory / "status.json")
            self.assertEqual(status["status"], "failed")
            self.assertIn("code 7", status["error"])
            self.assertEqual(status["progress"]["completed"], 1)

    def test_rejects_noncanonical_run_identifiers(self) -> None:
        with self.assertRaises(ValueError):
            jobs.run_directory("../another-file")


class ResultTests(unittest.TestCase):
    def test_combined_annulus_channel_uses_shared_flow_path(self) -> None:
        import numpy as np
        from UI.app import annulus_channel_figure

        def row(chord: float, left: float, right: float) -> dict:
            return {"sections": {"midspan": {"axial_chord_m": chord, "profile": {
                "coordinates_axial_chords": [[left, 0.0], [right, 0.1]],
            }}}}

        stage = {"stage_index": 2, "stator_row": row(0.1, -0.1, 0.9), "rotor_row": row(0.2, 0.0, 0.5),
                 "spanwise_profile": {"positions": {
                     "hub": {"stator_exit": {"radius_m": 0.3}, "rotor_exit": {"radius_m": 0.29}},
                     "tip": {"stator_exit": {"radius_m": 0.4}, "rotor_exit": {"radius_m": 0.43}},
                 }}}
        figure = annulus_channel_figure(stage)
        self.assertIsNotNone(figure)
        self.assertEqual([trace.name for trace in figure.data], ["Hub", "Tip", "Mean"])
        np.testing.assert_allclose([shape.x0 for shape in figure.layout.shapes], [0.0, 0.1, 0.13, 0.23])
        hub, tip, mean = figure.data
        self.assertAlmostEqual(hub.y[0], 0.3)
        self.assertAlmostEqual(tip.y[0], 0.4)
        self.assertAlmostEqual(hub.y[-1], 0.29)
        self.assertAlmostEqual(tip.y[-1], 0.43)
        np.testing.assert_allclose(mean.y, (np.asarray(hub.y) + np.asarray(tip.y)) / 2)
        gap = (np.asarray(hub.x) >= 0.1) & (np.asarray(hub.x) <= 0.13)
        np.testing.assert_allclose(np.asarray(hub.y)[gap], 0.3)
        self.assertEqual(figure.layout.yaxis.scaleanchor, "x")
        self.assertEqual([annotation.text for annotation in figure.layout.annotations],
                         ["Stator LE", "Stator TE", "Rotor LE", "Rotor TE"])
        del stage["rotor_row"]["sections"]["midspan"]["profile"]
        self.assertIsNone(annulus_channel_figure(stage))

    def test_design_and_candidate_results_show_each_stage_rotor_reaction_by_span(self) -> None:
        row_keys = (
            "blade_count", "height_m", "midspan_chord_m", "midspan_axial_chord_m",
            "target_midspan_aspect_ratio", "target_zweifel", "actual_midspan_pitch_m",
            "actual_midspan_pitch_chord",
        )
        section_keys = (
            "radius_m", "axial_chord_m", "pitch_m", "inlet_flow_angle_deg", "inlet_metal_angle_deg",
            "exit_flow_angle_deg", "exit_metal_angle_deg", "stagger_deg", "throat_m",
            "trailing_edge_thickness_m",
        )
        section = {**{key: 1 for key in section_keys}, "geometry_validation": {"passed": True}}
        row = {**{key: 1 for key in row_keys},
               "sections": {location: section for location in ("hub", "midspan", "tip")}}
        state = {"radius_m": 1, "static_temperature_k": 1000, "absolute_mach": 0.5, "relative_mach": 0.6,
                 "velocity_triangle": {"absolute_speed_m_s": 200, "relative_speed_m_s": 300}}

        def stage(index: int, reactions: tuple[float, float, float]) -> dict:
            return {
                "stage_index": index, "degree_of_reaction": 0.25, "flow_coefficient": 0.5,
                "loading_coefficient": 1.2, "specific_work_j_kg": 100,
                "total_to_static_efficiency": 0.8, "total_to_total_efficiency": 0.9, "iteration_count": 1,
                "stator_loss": {"pressure_loss_components": {}}, "rotor_loss": {"pressure_loss_components": {}},
                "stator_row": row, "rotor_row": row,
                "spanwise_profile": {"positions": {
                    location: {"degree_of_reaction": reaction, "stator_exit": state, "rotor_exit": state}
                    for location, reaction in zip(("hub", "midspan", "tip"), reactions)
                }},
            }

        report = {"performance": {"total_to_static_efficiency": 0.8, "total_to_total_efficiency": 0.9,
                                  "power_w": 1000, "specific_work_j_kg": 100},
                  "converged": True, "feasible": True, "constraints": [],
                  "stages": [stage(1, (0.11, 0.22, 0.33)), stage(2, (0.44, 0.55, 0.66))]}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            jobs.write_json(directory / "turbine_report.json", report)
            with patch("UI.app.velocity_triangle_figures", return_value=[]), \
                    patch("UI.app.airfoil_overlay_figure", return_value=None), \
                    patch("UI.app.artifact_links"):
                for candidate_id in (None, "efficiency-1-1"):
                    content = design_results("run", directory, candidate_id)
                    tables = [content[index + 1] for index, item in enumerate(content)
                              if getattr(item, "children", None) == "Rotor degree of reaction"]
                    self.assertEqual(len(tables), 2)
                    rows = [[[cell.children for cell in row.children]
                             for row in item.children.children[1].children] for item in tables]
                    self.assertEqual(rows, [[["Hub", "0.11"], ["Midspan", "0.22"], ["Tip", "0.33"]],
                                            [["Hub", "0.44"], ["Midspan", "0.55"], ["Tip", "0.66"]]])
                del report["stages"][1]["spanwise_profile"]["positions"]["tip"]["degree_of_reaction"]
                jobs.write_json(directory / "turbine_report.json", report)
                content = design_results("run", directory)
                tables = [content[index + 1] for index, item in enumerate(content)
                          if getattr(item, "children", None) == "Rotor degree of reaction"]
                tip = tables[1].children.children[1].children[2]
                self.assertEqual([cell.children for cell in tip.children], ["Tip", "Unavailable"])
                for kind in ("stator", "rotor"):
                    (directory / f"stage_1_{kind}_channel.png").touch()
                rendered = str(design_results("run", directory))
                self.assertIn("Combined annulus channel geometry is unavailable", rendered)
                self.assertIn("/ui-artifact/run/stage_1_stator_channel.png", rendered)
                self.assertIn("/ui-artifact/run/stage_1_rotor_channel.png", rendered)

    def test_rerun_progress_appears_in_selected_results_not_cfd(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            jobs.write_json(directory / "status.json", {"id": run_id, "kind": "design", "status": "completed"})
            target = directory / "workflow" / "design"
            target.mkdir(parents=True)
            status_path = target / "status.json"
            selection = {"run_id": run_id, "point_id": None, "rows": {}}
            app = create_app()
            client = app.server.test_client()
            results_key = next(key for key in app.callback_map if key.startswith("..results.children"))
            workflow_key = next(key for key in app.callback_map if key.startswith("..workflow-status.children"))
            results_payload = {
                "output": results_key,
                "outputs": [{"id": "results", "property": "children"},
                            {"id": "displayed-run", "property": "data"}],
                "inputs": [{"id": "run-selector", "property": "value", "value": run_id},
                           {"id": "refresh", "property": "n_intervals", "value": 1},
                           {"id": "workflow-selection", "property": "data", "value": selection}],
                "state": [{"id": "displayed-run", "property": "data", "value": None}],
                "changedPropIds": ["refresh.n_intervals"],
            }
            workflow_payload = {
                "output": workflow_key,
                "outputs": [{"id": "workflow-status", "property": "children"},
                            {"id": "workflow-cfd-results", "property": "children"},
                            {"id": "workflow-candidate-result", "property": "children"}],
                "inputs": [{"id": "refresh", "property": "n_intervals", "value": 1},
                           {"id": "workflow-selection", "property": "data", "value": selection},
                           {"id": "geometry-draft", "property": "data", "value": None}],
                "state": [],
                "changedPropIds": ["refresh.n_intervals"],
            }
            with patch("UI.app.design_results", return_value=[]), patch("UI.app.artifact_links", return_value=[]):
                jobs.write_json(status_path, {"kind": "rerun", "status": "queued"})
                response = client.post("/_dash-update-component", json=results_payload)
                self.assertIn("Running rerun", str(response.get_json()))

                jobs.write_json(status_path, {"kind": "rerun", "status": "running",
                                              "progress": {"completed": 1, "total": 2}})
                response = client.post("/_dash-update-component", json=results_payload)
                self.assertEqual(response.status_code, 200)
                data = response.get_json()["response"]
                children = data["results"]["children"]
                self.assertEqual(children[1]["props"]["className"], "job-progress")
                self.assertIn("Running rerun: 1 of 2", str(children))
                results_payload["state"][0]["value"] = data["displayed-run"]["data"]
                response = client.post("/_dash-update-component", json=workflow_payload)
                self.assertEqual(response.get_json()["response"]["workflow-status"]["children"], "")

                jobs.write_json(status_path, {"kind": "rerun", "status": "running",
                                              "progress": {"completed": 2, "total": 2}})
                response = client.post("/_dash-update-component", json=results_payload)
                self.assertIn("Running rerun: 2 of 2", str(response.get_json()))
                results_payload["state"][0]["value"] = response.get_json()["response"]["displayed-run"]["data"]

                jobs.write_json(status_path, {"kind": "rerun", "status": "completed", "message": "Finished"})
                response = client.post("/_dash-update-component", json=results_payload)
                self.assertNotIn("Running rerun", str(response.get_json()))
                response = client.post("/_dash-update-component", json=workflow_payload)
                self.assertIn("Finished", str(response.get_json()))

                jobs.write_json(status_path, {"kind": "cfd", "status": "running",
                                              "progress": {"completed": 1, "total": 4}})
                response = client.post("/_dash-update-component", json=results_payload)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("Running rerun", str(response.get_json()))
                response = client.post("/_dash-update-component", json=workflow_payload)
                self.assertIn("Running cfd: 1 of 4", str(response.get_json()))

                jobs.write_json(status_path, {"kind": "rerun", "status": "queued"})
                results_payload["inputs"][2]["value"] = {"run_id": str(uuid4()), "point_id": None}
                results_payload["state"][0]["value"] = None
                response = client.post("/_dash-update-component", json=results_payload)
                self.assertNotIn("Running rerun", str(response.get_json()))

    def test_progress_is_shown_for_selected_calculation_and_cfd(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            status = {"id": run_id, "kind": "sweep", "status": "running"}
            jobs.write_json(directory / "status.json", status)
            self.assertIn("Preparing calculation", str(render_run(run_id)))
            status["progress"] = {"phase": "Screening sweep candidates", "completed": 2, "total": 5}
            jobs.write_json(directory / "status.json", status)
            rendered = str(render_run(run_id))
            self.assertIn("Screening sweep candidates: 2 of 5", rendered)
            self.assertIn("Progress(", rendered)
            status["phase"] = "cfd"
            status["progress"] = {"phase": "Running CFD solves", "completed": 1, "total": 4}
            jobs.write_json(directory / "status.json", status)
            rendered = str(render_run(run_id))
            self.assertIn("midspan CFD is running", rendered)
            self.assertIn("Running CFD solves: 1 of 4", rendered)
            status["progress"] = {"phase": "Screening sweep candidates", "completed": 2, "total": 5}
            status.pop("phase")
            status["progress"]["completed"] = 6
            jobs.write_json(directory / "status.json", status)
            self.assertIn("Invalid run progress counts", str(render_run(run_id)))

    def test_annotated_triangles_use_report_blade_speed_and_components(self) -> None:
        stator_exit = {"blade_speed_m_s": 400, "absolute_axial_velocity_m_s": 200,
                       "absolute_tangential_velocity_m_s": 500}
        rotor_exit = {"blade_speed_m_s": 410, "absolute_axial_velocity_m_s": 180,
                      "absolute_tangential_velocity_m_s": -60}
        position = {"stator_exit": {"velocity_triangle": stator_exit},
                    "rotor_exit": {"velocity_triangle": rotor_exit}}
        stage = {"spanwise_profile": {"positions": {name: position for name in ("hub", "midspan", "tip")}}}
        first, second = span_triangles(stage, "midspan")
        self.assertEqual((first.U, first.C_m, first.C_u, first.station), (400, 200, 500, 2))
        self.assertEqual((second.W_u, second.station), (-470, 3))
        figures = velocity_triangle_figures(stage)
        self.assertEqual(len(figures), 3)
        self.assertTrue(figures[0].children[0].src.startswith("data:image/png;base64,"))

    def test_saved_run_comparison_loads_both_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            ids = [str(uuid4()), str(uuid4())]
            for run_id, power in zip(ids, (10, 20)):
                directory = jobs.run_directory(run_id)
                directory.mkdir()
                jobs.write_json(directory / "status.json", {"kind": "design"})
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
        main = find_component(layout, "className", "workspace")
        design_panel = main["props"]["children"][0]["props"]["children"]
        run_actions = next(i for i, item in enumerate(design_panel)
                           if item.get("props", {}).get("className") == "actions")
        self.assertEqual(design_panel[run_actions + 1]["props"]["children"], "Optimization")
        self.assertIsNotNone(find_component(design_panel, "id", "run-optimization"))

    def test_optimization_plot_is_a_smith_chart_with_candidate_iso_lines(self) -> None:
        def candidate(identifier: str, **changes: Any) -> dict:
            value = {"candidate_id": identifier, "point_id": identifier, "status": "feasible",
                     "verification": "verified", "converged": True, "flow_coefficient": 0.6,
                     "loading_coefficient": 1.5, "total_to_total_efficiency": 0.915}
            value.update(changes)
            return value

        data = {"kind": "optimization", "candidates": [
            candidate("efficiency-1-1"), candidate("power-1-1"),
            candidate("above-chart", flow_coefficient=0.5, total_to_total_efficiency=0.96),
            candidate("screened", verification="screened"),
            candidate("infeasible", status="infeasible"),
            candidate("not-converged", converged=False),
            candidate("nan", flow_coefficient=float("nan")),
        ], "searches": [{"mode": "efficiency", "population_size": 4},
                         {"mode": "power", "population_size": 3}]}
        result = optimization_results("run", data)
        figure = result[0].figure
        markers = figure.data[-1]
        self.assertEqual(list(markers.x), [0.6, 0.5])
        self.assertEqual(list(markers.y), [1.5, 1.5])
        self.assertEqual(list(markers.text), ["efficiency-1-1, power-1-1", "above-chart"])
        self.assertEqual(list(markers.customdata[0]), ["run", "efficiency-1-1"])
        iso_lines = [trace for trace in figure.data if trace.name == "Candidate iso-efficiency lines"]
        self.assertEqual(len(iso_lines), 1)
        self.assertIn("total-to-total", figure.layout.title.text)
        self.assertIn("Final population size: 7", str(result))
        self.assertIn("Efficiency: 4", str(result))
        self.assertNotIn("Table(", str(result))
        self.assertEqual(sum(type(item).__name__ == "Details" for item in result), 1)
        data["candidates"] = [candidate("not-verified", verification="screened")]
        self.assertIn("No feasible, verified, converged", str(optimization_results("run", data)))
        data["candidates"] = [{key: value for key, value in candidate("legacy").items() if key != "flow_coefficient"}]
        self.assertIn("Run the optimization again", str(optimization_results("run", data)))

    def test_embedded_airfoil_editor_keeps_graph_next_to_controls(self) -> None:
        from Pipeline.Airfoil.visualizer import build_app

        embedded = build_app(embedded=True).server.test_client().get("/_dash-layout").get_json()
        standalone = build_app().server.test_client().get("/_dash-layout").get_json()
        editor = find_component(embedded, "className", "airfoil-editor")
        self.assertIsNotNone(editor)
        props = editor["props"]
        controls, graph_container = props["children"]
        self.assertEqual(props["style"]["flexWrap"], "nowrap")
        self.assertEqual(props["style"]["overflowX"], "auto")
        self.assertIsNotNone(find_component(controls, "id", "inlet_metal_angle"))
        self.assertIsNotNone(find_component(controls, "id", "airfoil-readout"))
        graph = find_component(graph_container, "id", "airfoil-figure")
        self.assertIsNotNone(graph)
        self.assertTrue(graph["props"]["responsive"])
        self.assertEqual(standalone["props"]["style"]["flexWrap"], "wrap")
        self.assertIsNotNone(find_component(standalone, "id", "airfoil-figure"))
        self.assertIsNotNone(find_component(standalone, "id", "inlet_metal_angle"))

    def test_row_editors_have_independent_callbacks_and_preserve_parameters(self) -> None:
        from dash import Dash, html
        from Pipeline.Airfoil.visualizer import _ALL_SLIDERS, editor_layout, register_callbacks, update_row_airfoil

        values = {spec.slider_id: spec.value for spec in _ALL_SLIDERS}
        values["le_radius"] = 0.123456789
        interior = {"suction": [{"chord_ratio": 0.2, "offset_axial_chords": 0.05}], "pressure": []}
        app = Dash(__name__)
        app.layout = html.Div([
            editor_layout(True, "s1-stator", values, interior),
            editor_layout(True, "s1-rotor", values, interior),
        ])
        register_callbacks(app)
        client = app.server.test_client()
        layout = client.get("/_dash-layout").get_json()
        slider = find_component(layout, "id", {"type": "le_radius", "row": "s1-stator"})
        self.assertEqual(slider["props"]["value"], 0.123456789)
        self.assertIsNotNone(find_component(layout, "id", {"type": "airfoil-figure", "row": "s1-rotor"}))
        client.get("/_dash-dependencies")
        key = next(key for key in app.callback_map if '"row":["MATCH"]' in key)
        outputs = [{"id": {"type": name, "row": "s1-stator"}, "property": prop} for name, prop in (
            ("airfoil-figure", "figure"), ("curvature-figure", "figure"), ("airfoil-readout", "children"),
        )]
        inputs = [
            {"id": {"type": spec.slider_id, "row": "s1-stator"}, "property": "value", "value": values[spec.slider_id]}
            for spec in _ALL_SLIDERS
        ]
        state = [{"id": {"type": "airfoil-interior-points", "row": "s1-stator"},
                  "property": "data", "value": interior}]
        changed = json.dumps({"row": "s1-stator", "type": "le_radius"}, separators=(",", ":"))
        response = client.post("/_dash-update-component", json={
            "output": key, "outputs": outputs, "inputs": inputs, "state": state,
            "changedPropIds": [f"{changed}.value"],
        })
        self.assertEqual(response.status_code, 200)
        self.assertIn("figure", str(response.get_json()))
        slider_values = [values[spec.slider_id] for spec in _ALL_SLIDERS]
        with_point = update_row_airfoil(*slider_values, interior)[0]
        without_point = update_row_airfoil(*slider_values, {"suction": [], "pressure": []})[0]
        suction = next(trace for trace in with_point.data if trace.name == "SS control polygon")
        original = next(trace for trace in without_point.data if trace.name == "SS control polygon")
        self.assertEqual(len(suction.x), len(original.x) + 1)

    def test_sweep_persists_candidate_inputs_and_verification(self) -> None:
        from Helpers.stage_solver import Constraint

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            design = jobs.validate_design(directory, sample_design())
            stage = design.stages[0]
            swept_stage = replace(stage, inputs=replace(stage.inputs, degree_of_reaction=0.27))
            constraint = Constraint("speed", 400, 500)
            screened = SimpleNamespace(
                design=swept_stage, total_to_static=0.8, feasible=True, error="", constraints=(constraint,)
            )
            verified = SimpleNamespace(
                design=swept_stage, converged=True, feasible=True,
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
        from Helpers.turbine_solver import solve_turbine

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            design = jobs.validate_design(directory, sample_design())
            solution = solve_turbine(design)
            self.assertTrue(solution.feasible)
            candidate = OptimizerCandidate(
                candidate_id="1-1", stage_count=1, status=CandidateStatus.FEASIBLE,
                efficiency=solution.performance.total_to_static, power_w=solution.performance.power_w,
                design=design, variables=(1.0,),
                constraints=(Constraint("speed", 400, 500),), converged=True,
                total_to_total_efficiency=solution.performance.total_to_total,
            )

            updates = []

            def search(space: object, mode: str, **kwargs: Any) -> SimpleNamespace:
                kwargs["progress"](f"{mode.title()} search generations (maximum)", 1, 10)
                population = (candidate, replace(candidate, candidate_id="1-2")) if mode == "efficiency" else (candidate,)
                return SimpleNamespace(
                    mode=mode, generations=1, evaluations=2, message="test",
                    verification_errors=(), candidates=population, verified=(solution,),
                )

            request = {"design": sample_design(), "mode": "pareto", "generations": 1}
            with patch("Helpers.design_optimizer.optimize_turbine", side_effect=search), \
                    patch("Helpers.design_optimizer.pareto_frontier", return_value=(candidate,)):
                jobs.execute_optimization(directory, request, progress=lambda *update: updates.append(update))
            self.assertEqual([update[0] for update in updates], [
                "Efficiency search generations (maximum)", "Power search generations (maximum)",
                "Preparing optimization results",
            ])
            result = jobs.read_json(directory / "exploration.json")
            self.assertEqual({item["mode"] for item in result["searches"]}, {"efficiency", "power"})
            self.assertIsNone(result["candidates"][0]["coolant_main_flow_percentage"])
            self.assertEqual(result["pareto"][0]["verification"], "verified")
            self.assertTrue(result["pareto"][0]["constraints"][0]["passed"])
            self.assertEqual(result["pareto"][0]["design"]["stages"][0]["vortex_law"], "free_vortex")
            self.assertEqual([item["point_id"] for item in result["candidates"]],
                             ["efficiency-1-1", "efficiency-1-2", "power-1-1"])
            self.assertEqual([item["population_size"] for item in result["searches"]], [2, 1])
            self.assertEqual(result["candidates"][0]["report_id"], result["candidates"][1]["report_id"])
            for item in result["candidates"]:
                report_directory = directory / "candidates" / item["report_id"]
                self.assertTrue((report_directory / "turbine_report.json").is_file())
                self.assertTrue((report_directory / "stage_1_stator_geometry.png").is_file())
            click = {"points": [{"customdata": [run_id, "efficiency-1-1"]}]}
            rendered = str(selected_candidate_results(run_id, click))
            self.assertIn("Candidate efficiency-1-1", rendered)
            self.assertIn("Candidate efficiency-1-2", rendered)
            self.assertIn("Candidate power-1-1", rendered)
            self.assertIn("Spanwise flow", rendered)
            self.assertIn("Airfoil geometry", rendered)
            self.assertIn("Stator geometry values", rendered)
            self.assertIn("Stage 1 annulus channel", rendered)
            self.assertNotIn(f"/ui-candidate-geometry/{run_id}/efficiency-1-1/stage_1_stator_channel.png", rendered)
            self.assertNotIn("Full stage results and loss breakdown", rendered)
            self.assertNotIn("Run files", rendered)
            self.assertEqual(selected_candidate_results(str(uuid4()), click), [])
            report_directory = directory / "candidates" / result["candidates"][0]["report_id"]
            regular_rendered = str(design_results(run_id, report_directory))
            self.assertIn("Stage 1 annulus channel", regular_rendered)
            from Pipeline.CFD.row_geometry_3d import stage_flow_path
            from UI.app import annulus_channel_figure
            figure = annulus_channel_figure(jobs.read_json(report_directory / "turbine_report.json")["stages"][0])
            path = stage_flow_path(solution.stages[0])
            for shape, expected in zip(figure.layout.shapes, (path.vane_leading_edge, path.vane_trailing_edge,
                                                                path.rotor_leading_edge, path.rotor_trailing_edge)):
                self.assertAlmostEqual(shape.x0, expected)
            import numpy as np
            x = np.asarray(figure.data[0].x)
            np.testing.assert_allclose(figure.data[0].y, path.hub_radius(x))
            np.testing.assert_allclose(figure.data[1].y, path.tip_radius(x))
            self.assertIn("Full stage results and loss breakdown", regular_rendered)
            self.assertIn("Supply P_c/P_0", regular_rendered)
            client = create_app().server.test_client()
            response = client.get(f"/ui-candidate-geometry/{run_id}/efficiency-1-1/stage_1_stator_geometry.png")
            self.assertEqual(response.status_code, 200)
            response.close()
            self.assertEqual(client.get(
                f"/ui-candidate-geometry/{run_id}/efficiency-1-9/stage_1_stator_geometry.png"
            ).status_code, 404)
            self.assertEqual(client.get(
                f"/ui-candidate-geometry/{run_id}/efficiency-1-1/turbine_report.json"
            ).status_code, 404)
            callback = client.post("/_dash-update-component", json={
                "output": "optimization-candidate-report.children",
                "outputs": {"id": "optimization-candidate-report", "property": "children"},
                "inputs": [{"id": "optimization-plot", "property": "clickData", "value": click},
                           {"id": "run-selector", "property": "value", "value": run_id}],
                "state": [], "changedPropIds": ["optimization-plot.clickData"],
            })
            self.assertEqual(callback.status_code, 200)
            self.assertIn("Candidate efficiency-1-1", callback.get_data(as_text=True))
            request["mode"] = "efficiency_total_to_total"
            with patch("Helpers.design_optimizer.optimize_turbine", side_effect=search) as optimize:
                jobs.execute_optimization(directory, request, progress=lambda *update: None)
            self.assertEqual(optimize.call_args.args[1], "efficiency_total_to_total")
            result = jobs.read_json(directory / "exploration.json")
            point_id = "efficiency_total_to_total-1-1"
            self.assertEqual(result["mode"], "efficiency_total_to_total")
            self.assertEqual(result["candidates"][0]["point_id"], point_id)
            self.assertEqual(result["candidates"][0]["efficiency"], solution.performance.total_to_static)
            self.assertEqual(result["candidates"][0]["total_to_total_efficiency"],
                             solution.performance.total_to_total)
            click = {"points": [{"customdata": [run_id, point_id]}]}
            self.assertIn(f"Candidate {point_id}", str(selected_candidate_results(run_id, click)))
            from UI import workflow
            self.assertEqual(workflow.design_directory(run_id, point_id), directory / "candidates" / point_id)
            response = client.get(f"/ui-candidate-geometry/{run_id}/{point_id}/stage_1_stator_geometry.png")
            self.assertEqual(response.status_code, 200)
            response.close()
            with self.assertRaises(ValueError):
                workflow.target_directory(run_id, "efficiency_total_to_total-1-1/../power-1-1")


class ComputationProgressTests(unittest.TestCase):
    def test_optimizer_preserves_population_ids_for_duplicate_designs(self) -> None:
        import numpy as np
        from Helpers.design_optimizer import DesignSpace, optimize_turbine

        space = DesignSpace(stage_count=1)
        variables = np.array([(low + high) / 2 for low, high in space.scipy_bounds()])
        design = space.decode(variables)
        performance = SimpleNamespace(total_to_static=0.8, total_to_total=0.9, power_w=1000.0)
        screened = SimpleNamespace(error="", performance=performance, feasible=True, constraints=(),
                                   coolant_percentage=7.0)
        solution = SimpleNamespace(design=design, converged=True, feasible=True,
                                   performance=performance, constraints=(), stages=())
        search = SimpleNamespace(population=np.array([variables, variables]),
                                 population_energies=np.array([-0.8, -0.8]),
                                 nfev=2, nit=1, message="test")
        with patch("Helpers.design_optimizer.differential_evolution", return_value=search), \
                patch("Helpers.design_optimizer.screen_turbine", return_value=screened), \
                patch("Helpers.design_optimizer.solve_turbine", return_value=solution):
            result = optimize_turbine(space, "efficiency")
        self.assertEqual([item.candidate_id for item in result.candidates], ["1-1", "1-2"])
        self.assertTrue(all(item.converged is True for item in result.candidates))

    def test_stage_progress_reports_completed_stages(self) -> None:
        from Helpers.turbine_solver import solve_stages_in_sequence, solve_turbine

        with tempfile.TemporaryDirectory() as temporary:
            design = jobs.validate_design(Path(temporary), sample_design(2))
        meanline = SimpleNamespace(exit_state=lambda: design.inlet)
        solved = SimpleNamespace(final=SimpleNamespace(meanline=meanline),
                                 efficiency=SimpleNamespace(specific_work=100))
        updates = []
        results = solve_stages_in_sequence(
            design, lambda stage: solved, lambda solution: solution.final.meanline,
            lambda completed, total: updates.append((completed, total)),
        )
        self.assertEqual(results, [solved, solved])
        self.assertEqual(updates, [(1, 2), (2, 2)])
        updates.clear()
        with patch("Helpers.turbine_solver.solve_stage", return_value=solved), \
                patch("Helpers.turbine_solver.turbine_performance", return_value=object()):
            baseline = solve_turbine(design)
            reported = solve_turbine(design, on_stage_complete=lambda done, total: updates.append((done, total)))
        self.assertEqual(reported, baseline)
        self.assertEqual(updates, [(1, 2), (2, 2)])

    def test_sweep_reports_screening_and_verification_counts(self) -> None:
        from Helpers.design_sweep import ScreenedDesign, SweepGrid, run_sweep

        with tempfile.TemporaryDirectory() as temporary:
            stage = jobs.validate_design(Path(temporary), sample_design()).stages[0]
        grid = SweepGrid(blade_speeds=(450,), shaft_speeds=(14000,), radius_ratios=(1,),
                         reactions=(0.2, 0.3), stator_exit_angles=(70,), rotor_exit_angles=(-70,))
        updates = []
        screened = [ScreenedDesign(stage, total_to_static=0.8), ScreenedDesign(stage, error="invalid")]
        solution = object()
        with patch("Helpers.design_sweep.screen_design", side_effect=screened), \
                patch("Helpers.design_sweep.solve_stage", return_value=solution):
            result = run_sweep(grid, stage, progress=lambda *update: updates.append(update))
        self.assertEqual(result.verified, (solution,))
        self.assertEqual(updates, [
            ("Screening sweep candidates", 0, 2), ("Screening sweep candidates", 1, 2),
            ("Screening sweep candidates", 2, 2), ("Verifying sweep candidates", 0, 1),
            ("Verifying sweep candidates", 1, 1),
        ])
        updates.clear()
        with patch("Helpers.design_sweep.screen_design", return_value=ScreenedDesign(stage, error="invalid")):
            run_sweep(grid, stage, progress=lambda *update: updates.append(update))
        self.assertEqual(updates[-1], ("Verifying sweep candidates", 0, 0))
        updates.clear()
        with patch("Helpers.design_sweep.screen_design", side_effect=screened), \
                patch("Helpers.design_sweep.solve_stage", side_effect=ValueError("verification failed")):
            result = run_sweep(grid, stage, progress=lambda *update: updates.append(update))
        self.assertIn("verification failed", result.verification_errors[0][1])
        self.assertEqual(updates[-1], ("Verifying sweep candidates", 1, 1))

    def test_optimizer_reports_early_convergence_and_zero_verifications(self) -> None:
        import numpy as np
        from Helpers.design_optimizer import DesignSpace, optimize_turbine

        space = DesignSpace(stage_count=1)
        variables = np.array([(low + high) / 2 for low, high in space.scipy_bounds()])

        def search(*args: object, **kwargs: Any) -> SimpleNamespace:
            kwargs["callback"](variables, 0.1)
            return SimpleNamespace(population=np.array([variables]), population_energies=np.array([1.0]),
                                   nfev=2, nit=1, message="converged")

        updates = []
        screened = SimpleNamespace(error="invalid", constraints=())
        with patch("Helpers.design_optimizer.differential_evolution", side_effect=search), \
                patch("Helpers.design_optimizer.screen_turbine", return_value=screened):
            result = optimize_turbine(space, "efficiency", max_generations=10,
                                      progress=lambda *update: updates.append(update))
        self.assertEqual(result.generations, 1)
        self.assertEqual(updates, [
            ("Efficiency search initial population", None, None),
            ("Efficiency search generations (maximum)", 1, 10),
            ("Efficiency final population screening", 0, 1),
            ("Efficiency final population screening", 1, 1),
            ("Efficiency candidate verification", 0, 0),
        ])

    def test_scipy_optimizer_calls_progress_without_changing_convergence(self) -> None:
        from Helpers.design_optimizer import DesignSpace, optimize_turbine

        updates = []
        screened = SimpleNamespace(error="invalid", constraints=())
        with patch("Helpers.design_optimizer.penalized_objective", return_value=1.0), \
                patch("Helpers.design_optimizer.screen_turbine", return_value=screened):
            result = optimize_turbine(DesignSpace(stage_count=1), "efficiency", max_generations=3,
                                      progress=lambda *update: updates.append(update))
        self.assertEqual(result.generations, 1)
        self.assertIn(("Efficiency search generations (maximum)", 1, 3), updates)
        self.assertEqual(updates[-1], ("Efficiency candidate verification", 0, 0))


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
                             {"iterations": 8000, "workers": 2, "model": "2d"})
            self.assertEqual(jobs.cfd_request(True, 8000, 2, "quasi_3d")["model"], "quasi_3d")
            with self.assertRaisesRegex(ValueError, "model"):
                jobs.cfd_request(True, 8000, 2, "full_3d")
            with self.assertRaisesRegex(ValueError, "iterations"):
                jobs.cfd_request(True, 0, 2)
            with self.assertRaisesRegex(ValueError, "Simultaneous"):
                jobs.cfd_request(True, 8000, 1.5)
        with patch("Pipeline.CFD.leo_runner.ads_cfd_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "not found"):
                jobs.cfd_request(True, 8000, 2)

    def test_cfd_optimization_options_take_all_cores_and_validated_ranges(self) -> None:
        bounds = {"zweifel": (0.85, 1.1), "le_radius": [0.05, 0.1]}
        with patch("Pipeline.CFD.leo_runner.ads_cfd_available", return_value=True):
            options = jobs.cfd_optimization_request(8000, None, True, "2d", 4, bounds)
            self.assertEqual(options["workers"], jobs.ALL_CORES)
            self.assertEqual(options["generations"], 4)
            self.assertEqual(options["bounds"]["zweifel"], (0.85, 1.1))
            self.assertEqual(jobs.cfd_optimization_request(8000, 3, False, "2d", 4, {})["workers"], 3)
            with self.assertRaisesRegex(ValueError, "zweifel"):
                jobs.cfd_optimization_request(8000, 3, False, "2d", 4, {"zweifel": (0.7, 1.0)})
            with self.assertRaisesRegex(ValueError, "Unknown airfoil search ranges"):
                jobs.cfd_optimization_request(8000, 3, False, "2d", 4, {"chord": (1, 2)})
            with self.assertRaisesRegex(ValueError, "generations"):
                jobs.cfd_optimization_request(8000, 3, False, "2d", 0, {})
            with self.assertRaisesRegex(ValueError, "Simultaneous"):
                jobs.cfd_optimization_request(8000, 0, False, "2d", 4, {})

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
            self.assertEqual(run.call_args.kwargs["settings"].model, "2d")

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
            jobs.write_json(jobs.run_directory(run_id) / "status.json", {"id": run_id, "kind": "design"})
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


class GeometryWorkflowTests(unittest.TestCase):
    def report(self) -> dict:
        from Pipeline.Airfoil.airfoil import Airfoil, BladeSection, ProfileShape, SectionFlow
        from Pipeline.Airfoil.camberline import Camberline
        from Pipeline.Airfoil.geometry_validation import validate_section
        from Runner.turbine_reports import _blade_section_snapshot

        shape = ProfileShape()
        foil = Airfoil(Camberline(1.0, 25.0, 0.0, 60.0), shape.le_radius, shape.te_diam,
                       shape.suction, shape.pressure)
        flow = SectionFlow(0.5, 20 * 0.05 / (2 * 3.141592653589793), 0.0, 60.0, 0.5)
        section = BladeSection(flow, foil, 0.05, 0.05, 0.02, 60.0)
        snapshot = _blade_section_snapshot(section, validate_section(section, 20))
        return {
            "converged": True,
            "stages": [{
                "stage_index": 1,
                "spanwise_profile": {"positions": {"midspan": {"stator_exit": {"velocity_triangle": {
                    "blade_speed_m_s": 100.0,
                    "absolute_axial_velocity_m_s": 150.0,
                    "absolute_tangential_velocity_m_s": 150.0 * 3**0.5,
                }}}}},
                "stator_row": {"sections": {"midspan": snapshot}},
                "rotor_row": {"sections": {"midspan": snapshot}},
            }],
        }

    def test_profile_loading_and_bidirectional_velocity_link(self) -> None:
        from UI.geometry import edited_design, editor_rows, linked_alpha, linked_beta

        report = self.report()
        section = report["stages"][0]["stator_row"]["sections"]["midspan"]
        section["profile"]["parameters"]["camberline"]["exit_metal_angle_deg"] = 58.0
        rows = editor_rows(report)
        stator = rows["s1-stator"]
        rotor = rows["s1-rotor"]
        self.assertTrue(stator["zero_deviation_adjusted"])
        self.assertEqual(stator["values"]["exit_metal_angle"], 60.0)
        beta = linked_beta(61.0, stator["absolute_speed"], stator["blade_speed"])
        self.assertAlmostEqual(linked_alpha(beta, stator["absolute_speed"], stator["blade_speed"], 60.0), 61.0)
        rotor["values"]["inlet_metal_angle"] = beta
        stator["values"]["exit_metal_angle"] = 61.0
        with tempfile.TemporaryDirectory() as temporary:
            design = jobs.validate_design(Path(temporary), sample_design())
            edited = edited_design(design, rows)
        self.assertEqual(edited.stages[0].inputs.alpha_2, 61.0)
        self.assertIsNone(edited.stages[0].stator.midspan_airfoil.exit_metal_angle)
        self.assertIsNone(edited.stages[0].rotor.midspan_airfoil.inlet_metal_angle)
        rotor["values"]["inlet_metal_angle"] += 1
        with self.assertRaisesRegex(ValueError, "not linked"):
            edited_design(design, rows)

    def test_overlapping_candidates_need_individual_selection(self) -> None:
        from UI.app import selected_point_options

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            directory = jobs.run_directory(run_id)
            directory.mkdir()
            candidate = {"status": "feasible", "verification": "verified", "converged": True,
                         "flow_coefficient": 0.6, "loading_coefficient": 1.5, "total_to_total_efficiency": 0.92}
            candidates = [{**candidate, "point_id": "efficiency-1-1"}, {**candidate, "point_id": "power-1-1"},
                          {**candidate, "point_id": "power-1-2", "flow_coefficient": 0.7}]
            jobs.write_json(directory / "exploration.json", {"candidates": candidates})
            click = {"points": [{"customdata": [run_id, "efficiency-1-1"]}]}
            options, selected = selected_point_options(run_id, click)
            self.assertEqual(len(options), 2)
            self.assertIsNone(selected)

    def test_two_stage_rows_keep_independent_edited_profiles(self) -> None:
        from copy import deepcopy
        from UI.geometry import edited_design, editor_rows

        report = self.report()
        second = deepcopy(report["stages"][0])
        second["stage_index"] = 2
        report["stages"].append(second)
        rows = editor_rows(report)
        rows["s2-rotor"]["values"]["le_radius"] = 0.12
        with tempfile.TemporaryDirectory() as temporary:
            design = jobs.validate_design(Path(temporary), sample_design(2))
            edited = edited_design(design, rows)
        self.assertEqual(len(rows), 4)
        self.assertEqual(edited.stages[1].rotor.shape.le_radius, 0.12)
        self.assertNotEqual(edited.stages[0].rotor.shape.le_radius, 0.12)

    def test_failed_rerun_retains_active_results_and_candidate_isolation(self) -> None:
        from UI import workflow

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            root = jobs.run_directory(run_id)
            source = root / "candidates" / "efficiency-1-1"
            source.mkdir(parents=True)
            jobs.write_json(source / "turbine_report.json", self.report())
            candidate = {"status": "feasible", "verification": "verified", "converged": True,
                         "report_id": "efficiency-1-1"}
            jobs.write_json(root / "exploration.json", {"candidates": [
                {**candidate, "point_id": "efficiency-1-1"}, {**candidate, "point_id": "power-1-1"},
            ]})
            token = "a" * 32
            target = workflow.target_directory(run_id, "power-1-1")
            version = workflow.version_directory(target, token)
            version.mkdir(parents=True)
            request = {"kind": "rerun", "revision": workflow.report_revision(run_id, "power-1-1"), "rows": {}}
            jobs.write_json(version / "workflow_request.json", request)
            with patch("UI.workflow.rerun", side_effect=ValueError("throat mismatch")), \
                    redirect_stderr(io.StringIO()):
                workflow.worker(run_id, "power-1-1", token)
            self.assertEqual(jobs.read_json(target / "status.json")["status"], "failed")
            self.assertEqual(workflow.design_directory(run_id, "power-1-1"), source)
            self.assertEqual(workflow.design_directory(run_id, "efficiency-1-1"), source)
            jobs.write_json(target / "current.json", {"design": token, "cfd": None})
            self.assertEqual(workflow.design_directory(run_id, "power-1-1"), version)
            self.assertEqual(workflow.design_directory(run_id, "efficiency-1-1"), source)

    def test_cfd_receives_edited_midspan_profile(self) -> None:
        from Pipeline.Airfoil.airfoil import Airfoil, BladeRow, BladeSection, ProfileShape, SectionFlow
        from Pipeline.Airfoil.camberline import Camberline
        from Pipeline.CFD.blade_to_blade import profile_outline
        from UI.geometry import editor_rows, profile_shape
        from UI.workflow import cfd_solution
        import numpy as np

        @dataclass(frozen=True)
        class Final:
            stator: BladeRow
            rotor: BladeRow

        @dataclass(frozen=True)
        class Stage:
            evaluations: tuple[Final, ...]

            @property
            def final(self) -> Final:
                return self.evaluations[-1]

        @dataclass(frozen=True)
        class Solution:
            stages: tuple[Stage, ...]

        shape = ProfileShape()
        foil = Airfoil(Camberline(1.0, 25.0, 0.0, 60.0), shape.le_radius, shape.te_diam,
                       shape.suction, shape.pressure)
        flow = SectionFlow(0.5, 20 * 0.05 / (2 * 3.141592653589793), 0.0, 60.0, 0.5)
        section = BladeSection(flow, foil, 0.05, 0.05, 0.02, 60.0)
        row = BladeRow("stator", 20, 0.1, section, section, section, 2.0, 0.8, 0.05, 1.0, 0.0)
        solution = Solution((Stage((Final(row, replace(row, kind="rotor")),)),))
        rows = editor_rows(self.report())
        rows["s1-rotor"]["values"]["inlet_metal_angle"] = 0.0
        rows["s1-stator"]["values"]["le_radius"] = 0.11
        with patch("Pipeline.Airfoil.airfoil.throat_exit_angle", return_value=58.0), \
                patch("UI.workflow.validate_section", return_value=SimpleNamespace(passed=True)):
            edited = cfd_solution(solution, rows)
        edited_section = edited.stages[0].final.stator.midspan
        self.assertEqual(edited_section.throat_exit_angle, 58.0)
        self.assertEqual(edited_section.airfoil.le_radius, 0.11)
        self.assertFalse((profile_outline(edited_section) == profile_outline(section)).all())
        values = rows["s1-stator"]["values"]
        edited_shape = profile_shape(rows["s1-stator"])
        expected = Airfoil(
            Camberline(1.0, values["stagger"], values["inlet_metal_angle"], values["exit_metal_angle"]),
            edited_shape.le_radius, edited_shape.te_diam, edited_shape.suction, edited_shape.pressure,
        )
        np.testing.assert_allclose(edited_section.airfoil.coordinates(), expected.coordinates())
        with patch("UI.workflow.validate_section", return_value=SimpleNamespace(
                passed=False, checks=[SimpleNamespace(name="overlap", passed=False)])):
            with self.assertRaisesRegex(ValueError, "geometry failed validation: overlap"):
                cfd_solution(solution, rows)
        rows["s1-stator"]["values"]["exit_metal_angle"] += 1
        with self.assertRaisesRegex(ValueError, "interface angle changed"):
            cfd_solution(solution, rows)

    def test_workflow_commits_success_and_rejects_stale_or_busy_requests(self) -> None:
        from UI import workflow

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            root = jobs.run_directory(run_id)
            root.mkdir()
            jobs.write_json(root / "status.json", {"kind": "design"})
            jobs.write_json(root / "turbine_report.json", self.report())
            target = workflow.target_directory(run_id, None)
            target.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "changed"):
                workflow.start_workflow(run_id, None, "rerun", "stale", {})
            self.assertFalse((target / "active.lock").exists())
            (target / "active.lock").write_text("busy", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "already running"):
                workflow.start_workflow(run_id, None, "rerun", workflow.report_revision(run_id, None), {})
            (target / "active.lock").unlink()
            token = "b" * 32
            version = workflow.version_directory(target, token)
            version.mkdir(parents=True)
            jobs.write_json(target / "current.json", {"design": None, "cfd": "c" * 32})
            jobs.write_json(version / "workflow_request.json", {
                "kind": "rerun", "revision": workflow.report_revision(run_id, None), "rows": {},
            })
            with patch("UI.workflow.rerun") as rerun:
                workflow.worker(run_id, None, token)
            rerun.assert_called_once()
            self.assertEqual(workflow.current_state(target), {"design": token, "cfd": None})
            self.assertEqual(jobs.read_json(target / "status.json")["status"], "completed")
            self.assertTrue((root / "turbine_report.json").is_file())

    def test_cfd_optimization_runs_only_on_feasible_designs(self) -> None:
        from UI import workflow

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            root = jobs.run_directory(run_id)
            root.mkdir()
            jobs.write_json(root / "status.json", {"kind": "design"})
            jobs.write_json(root / "turbine_report.json", self.report())
            target = workflow.target_directory(run_id, None)
            with self.assertRaisesRegex(ValueError, "feasible"):
                workflow.start_workflow(run_id, None, "cfd_optimize", workflow.report_revision(run_id, None), {})
            self.assertFalse((target / "active.lock").exists())

    def test_candidate_row_round_trips_the_edited_profile(self) -> None:
        from Pipeline.Airfoil.airfoil_space import AirfoilSearchBounds
        from UI.geometry import candidate_row, editor_rows, profile_shape, rotor_candidate

        row = editor_rows(self.report())["s1-rotor"]
        start = rotor_candidate(row, 0.9)
        bounds = AirfoilSearchBounds()
        vector = bounds.vector(start, start)
        vector[bounds.names.index("suction_alpha")] = 20.0
        vector[bounds.names.index("stagger_offset")] = 2.0
        candidate = bounds.candidate(start, vector)
        edited = candidate_row(row, candidate)
        self.assertEqual(edited["values"]["suction-alpha"], 20.0)
        self.assertEqual(edited["values"]["stagger"], row["values"]["stagger"] + 2.0)
        self.assertEqual(edited["values"]["inlet_metal_angle"], row["values"]["inlet_metal_angle"])
        self.assertEqual(profile_shape(edited), candidate.shape)
        self.assertEqual(row["values"]["suction-alpha"], start.shape.suction.alpha)

    def test_cfd_optimize_worker_proposes_the_best_airfoil_and_verifies_it(self) -> None:
        from Pipeline.CFD.airfoil_optimizer import AirfoilEvaluation, AirfoilSearchResult, resolve_workers
        from UI import workflow
        from UI.geometry import candidate_row, editor_rows, rotor_candidate

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            root = jobs.run_directory(run_id)
            root.mkdir()
            jobs.write_json(root / "status.json", {"kind": "design"})
            jobs.write_json(root / "turbine_report.json", self.report())
            target = workflow.target_directory(run_id, None)
            token = "e" * 32
            version = workflow.version_directory(target, token)
            version.mkdir(parents=True)
            rows = editor_rows(self.report())
            options = {"iterations": 1000, "workers": jobs.ALL_CORES, "model": "2d", "generations": 2,
                       "bounds": {}}
            jobs.write_json(version / "workflow_request.json", {
                "kind": "cfd_optimize", "revision": workflow.report_revision(run_id, None), "rows": rows,
                "options": options,
            })
            start = rotor_candidate(rows["s1-rotor"], 0.9)
            better = replace(start, zweifel=1.0, stagger=start.stagger + 1.0)
            search = AirfoilSearchResult(
                baseline=AirfoilEvaluation(start, 0.5, "evaluated", loss_coefficient=0.1, separated_fraction=0.4),
                best=AirfoilEvaluation(better, 0.2, "evaluated", loss_coefficient=0.1, separated_fraction=0.0,
                                       blade_count=31),
                evaluations=(),
            )
            stage = SimpleNamespace(design=SimpleNamespace(rotor=SimpleNamespace(zweifel=0.9)),
                                    final=SimpleNamespace(rotor=SimpleNamespace(blade_count=35)))
            solved, verified = SimpleNamespace(stages=[stage]), object()
            study = SimpleNamespace(diverged_runs=(), converged=True)
            with patch("UI.workflow.solve_selected", return_value=solved), \
                    patch("UI.workflow.optimize_rotor_airfoil", return_value=search) as optimize, \
                    patch("UI.workflow.cfd_solution", return_value=verified) as apply_geometry, \
                    patch("UI.workflow.run_cfd_stage", return_value=study) as run_cfd:
                workflow.worker(run_id, None, token)
            self.assertEqual(optimize.call_args.kwargs["workers"], resolve_workers(jobs.ALL_CORES))
            self.assertEqual(optimize.call_args.kwargs["generations"], 2)
            best_rows = {**rows, "s1-rotor": candidate_row(rows["s1-rotor"], better)}
            apply_geometry.assert_called_once_with(solved, best_rows, 1.0)
            self.assertIs(run_cfd.call_args.args[0], verified)
            self.assertEqual(workflow.current_state(target), {
                "design": None, "cfd": token, "cfd_geometry": workflow.geometry_revision(best_rows)})
            proposal = workflow.read_proposal(run_id, None)
            self.assertEqual((proposal["rotor_zweifel"], proposal["blade_count"]), (1.0, 31))
            self.assertEqual(proposal["rows"], best_rows)
            self.assertEqual(workflow.proposal_zweifel(run_id, None, best_rows), 1.0)
            self.assertIsNone(workflow.proposal_zweifel(run_id, None, rows))
            status = jobs.read_json(target / "status.json")
            self.assertEqual(status["status"], "completed")
            self.assertIn("31 blades, the design has 35", status["message"])
            self.assertTrue((version / workflow.AIRFOIL_SEARCH_RECORD_NAME).is_file())
            jobs.write_json(root / "turbine_report.json", {**self.report(), "changed": True})
            self.assertIsNone(workflow.read_proposal(run_id, None))

    def test_cfd_optimize_worker_keeps_the_geometry_when_no_airfoil_improves(self) -> None:
        from Pipeline.CFD.airfoil_optimizer import AirfoilEvaluation, AirfoilSearchResult
        from UI import workflow
        from UI.geometry import editor_rows, rotor_candidate

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            root = jobs.run_directory(run_id)
            root.mkdir()
            jobs.write_json(root / "status.json", {"kind": "design"})
            jobs.write_json(root / "turbine_report.json", self.report())
            target = workflow.target_directory(run_id, None)
            token = "f" * 32
            version = workflow.version_directory(target, token)
            version.mkdir(parents=True)
            rows = editor_rows(self.report())
            jobs.write_json(version / "workflow_request.json", {
                "kind": "cfd_optimize", "revision": workflow.report_revision(run_id, None), "rows": rows,
                "options": {"iterations": 1000, "workers": 2, "model": "2d", "generations": 1, "bounds": {}},
            })
            baseline = AirfoilEvaluation(rotor_candidate(rows["s1-rotor"], 0.9), 0.2, "evaluated",
                                         loss_coefficient=0.1, separated_fraction=0.0)
            search = AirfoilSearchResult(baseline=baseline, best=baseline, evaluations=(baseline,))
            stage = SimpleNamespace(design=SimpleNamespace(rotor=SimpleNamespace(zweifel=0.9)))
            with patch("UI.workflow.solve_selected", return_value=SimpleNamespace(stages=[stage])), \
                    patch("UI.workflow.optimize_rotor_airfoil", return_value=search), \
                    patch("UI.workflow.run_cfd_stage") as run_cfd:
                workflow.worker(run_id, None, token)
            run_cfd.assert_not_called()
            self.assertIsNone(workflow.read_proposal(run_id, None))
            self.assertEqual(workflow.current_state(target), {"design": None, "cfd": None})
            self.assertIn("No airfoil beat", jobs.read_json(target / "status.json")["message"])

    def test_cfd_worker_uses_submitted_geometry_and_records_revision(self) -> None:
        from UI import workflow
        from UI.geometry import editor_rows

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            run_id = str(uuid4())
            root = jobs.run_directory(run_id)
            root.mkdir()
            jobs.write_json(root / "status.json", {"kind": "design"})
            jobs.write_json(root / "turbine_report.json", self.report())
            target = workflow.target_directory(run_id, None)
            token = "d" * 32
            version = workflow.version_directory(target, token)
            version.mkdir(parents=True)
            rows = editor_rows(self.report())
            jobs.write_json(version / "workflow_request.json", {
                "kind": "cfd", "revision": workflow.report_revision(run_id, None), "rows": rows,
                "options": {"iterations": 1000, "workers": 2, "model": "2d"},
            })
            solved, edited = object(), object()
            study = SimpleNamespace(diverged_runs=(), converged=True)
            with patch("UI.workflow.solve_selected", return_value=solved), \
                    patch("UI.workflow.cfd_solution", return_value=edited) as apply_geometry, \
                    patch("UI.workflow.run_cfd_stage", return_value=study) as run_cfd:
                workflow.worker(run_id, None, token)
            apply_geometry.assert_called_once_with(solved, rows, None)
            self.assertIs(run_cfd.call_args.args[0], edited)
            self.assertEqual(workflow.current_state(target)["cfd_geometry"], workflow.geometry_revision(rows))
            self.assertEqual(workflow.cfd_directory(run_id, None), version)


class InterruptedRunRecoveryTests(unittest.TestCase):
    def test_restart_fails_unfinished_runs_and_releases_workflow_locks(self) -> None:
        from UI import workflow

        with tempfile.TemporaryDirectory() as temporary, patch.object(jobs, "RUNS", Path(temporary)):
            unfinished, finished = str(uuid4()), str(uuid4())
            for run_id, status in ((unfinished, "running"), (finished, "completed")):
                jobs.run_directory(run_id).mkdir()
                jobs.write_json(jobs.run_directory(run_id) / "status.json", {"kind": "design", "status": status})
            target = workflow.target_directory(unfinished, None)
            target.mkdir(parents=True)
            jobs.write_json(target / "status.json", {"status": "running", "kind": "rerun", "token": "a" * 32})
            (target / "active.lock").write_text("a" * 32, encoding="ascii")

            jobs.recover_interrupted_runs()
            workflow.recover_interrupted_workflows()

            self.assertEqual(jobs.read_json(jobs.run_directory(unfinished) / "status.json")["status"], "failed")
            self.assertEqual(jobs.read_json(jobs.run_directory(finished) / "status.json")["status"], "completed")
            self.assertEqual(jobs.read_json(target / "status.json")["status"], "failed")
            self.assertFalse((target / "active.lock").exists())

    def test_concurrent_writers_do_not_share_a_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "status.json"
            jobs.write_json(path, {"status": "queued"})
            jobs.write_json(path, {"status": "running"})
            self.assertEqual(jobs.read_json(path), {"status": "running"})
            self.assertEqual([item.name for item in Path(temporary).iterdir()], ["status.json"])

if __name__ == "__main__":
    unittest.main()
