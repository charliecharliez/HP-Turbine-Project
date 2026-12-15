from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import traceback
from dataclasses import replace
from pathlib import Path
from collections.abc import Callable
from typing import Any
from uuid import uuid4

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from Helpers.turbine_solver import TurbineSolution, solve_turbine
from Pipeline.Airfoil.airfoil import METAL_ANGLE_TOLERANCE, MidspanAirfoilDesign, edited_midspan_section
from Pipeline.Airfoil.airfoil_space import repitched_row
from Pipeline.Airfoil.geometry_validation import validate_section
from Pipeline.CFD.airfoil_optimizer import (
    CfdAirfoilEvaluator, optimize_rotor_airfoil, resolve_workers, search_record, search_summary,
)
from Pipeline.CFD.leo_files import SolverSettings
from Runner.cfd_outputs import CFD_DIRECTORY_NAME, run_cfd_stage
from UI import jobs
from UI.geometry import ROW_KINDS, candidate_row, edited_design, profile_shape, rotor_candidate, row_id

AIRFOIL_SEARCH_DIRECTORY_NAME = "airfoil_search"
AIRFOIL_SEARCH_RECORD_NAME = "airfoil_search.json"
PROPOSAL_NAME = "proposal.json"
WORKFLOW_KINDS = ("rerun", "cfd", "cfd_optimize")


def target_directory(run_id: str, point_id: str | None) -> Path:
    root = jobs.run_directory(run_id)
    if point_id is None:
        if jobs.read_json(root / "status.json")["kind"] != "design":
            raise ValueError("Select a design run or an optimization candidate")
        target = "design"
    else:
        if not re.fullmatch(r"(efficiency|efficiency_total_to_total|power)-[12]-[1-9][0-9]*", point_id):
            raise ValueError("Invalid candidate identifier")
        data = jobs.read_json(root / "exploration.json")
        candidate = next((item for item in data["candidates"] if item.get("point_id") == point_id), None)
        if (candidate is None or candidate.get("status") != "feasible"
                or candidate.get("verification") != "verified" or candidate.get("converged") is not True):
            raise ValueError("The candidate is not a verified feasible design")
        target = point_id
    return root / "workflow" / target


def candidate_source(run_id: str, point_id: str) -> Path:
    root = jobs.run_directory(run_id)
    target_directory(run_id, point_id)
    data = jobs.read_json(root / "exploration.json")
    candidate = next(item for item in data["candidates"] if item.get("point_id") == point_id)
    report_id = candidate.get("report_id")
    if not isinstance(report_id, str) or not re.fullmatch(
        r"(efficiency|efficiency_total_to_total|power)-[12]-[1-9][0-9]*", report_id
    ):
        raise ValueError("The selected candidate has no saved report")
    candidates = (root / "candidates").resolve()
    directory = (candidates / report_id).resolve()
    if candidates.parent != root.resolve() or directory.parent != candidates:
        raise ValueError("Invalid candidate report location")
    return directory


def current_state(target: Path) -> dict[str, Any]:
    path = target / "current.json"
    return jobs.read_json(path) if path.is_file() else {"design": None, "cfd": None}


def version_directory(target: Path, version: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", version):
        raise ValueError("Invalid workflow version")
    return target / "versions" / version


def design_directory(run_id: str, point_id: str | None) -> Path:
    target = target_directory(run_id, point_id)
    version = current_state(target)["design"]
    if version is not None:
        return version_directory(target, version)
    return jobs.run_directory(run_id) if point_id is None else candidate_source(run_id, point_id)


def cfd_directory(run_id: str, point_id: str | None) -> Path | None:
    target = target_directory(run_id, point_id)
    current = current_state(target)
    if current["cfd"] is not None:
        return version_directory(target, current["cfd"])
    if current["design"] is not None or point_id is not None:
        return None
    return jobs.run_directory(run_id)


def report_revision(run_id: str, point_id: str | None) -> str:
    report = design_directory(run_id, point_id) / "turbine_report.json"
    return hashlib.sha256(report.read_bytes()).hexdigest()


def geometry_revision(rows: dict[str, Any]) -> str:
    geometry = {
        key: {"values": row["values"], "interior_points": row["interior_points"]}
        for key, row in rows.items()
    }
    data = json.dumps(geometry, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def design_values(run_id: str, point_id: str | None) -> dict[str, Any]:
    directory = design_directory(run_id, point_id)
    saved = directory / "workflow_design_values.json"
    if saved.is_file():
        return jobs.read_json(saved)
    if point_id is not None:
        return jobs.candidate_design_values(run_id, point_id)
    return jobs.read_json(jobs.run_directory(run_id) / "request.json")["design"]


def start_workflow(run_id: str, point_id: str | None, kind: str, revision: str,
                   rows: dict[str, Any], options: dict[str, Any] | None = None) -> str:
    if kind not in WORKFLOW_KINDS:
        raise ValueError("Unknown workflow operation")
    target = target_directory(run_id, point_id)
    target.mkdir(parents=True, exist_ok=True)
    lock = target / "active.lock"
    token = uuid4().hex
    try:
        with lock.open("x", encoding="ascii") as stream:
            stream.write(token)
    except FileExistsError as error:
        raise ValueError("A calculation is already running for this design") from error
    try:
        if revision != report_revision(run_id, point_id):
            raise ValueError("The design changed; reload its geometry before starting")
        if kind == "cfd_optimize":
            report = jobs.read_json(design_directory(run_id, point_id) / "turbine_report.json")
            if report.get("converged") is not True or report.get("feasible") is not True:
                raise ValueError("Airfoil optimization runs only on converged feasible designs")
        version = version_directory(target, token)
        version.mkdir(parents=True)
        request = {"run_id": run_id, "point_id": point_id, "kind": kind, "revision": revision,
                   "rows": rows, "options": options}
        jobs.write_json(version / "workflow_request.json", request)
        jobs.write_json(target / "status.json", {"status": "queued", "kind": kind, "token": token})
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        with (version / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), run_id, point_id or "-", token],
                cwd=str(jobs.ROOT), env=environment, stdout=log, stderr=subprocess.STDOUT,
            )
    except (OSError, ValueError, TypeError, KeyError) as error:
        try:
            status_path = target / "status.json"
            if status_path.is_file():
                status = jobs.read_json(status_path)
                if status.get("token") == token:
                    status.update(status="failed", message=f"Could not start workflow: {error}")
                    jobs.write_json(status_path, status)
        finally:
            lock.unlink(missing_ok=True)
        raise
    threading.Thread(target=watch_workflow, args=(process, target, token), daemon=True).start()
    return token


def watch_workflow(process: subprocess.Popen[Any], target: Path, token: str) -> None:
    exit_code = process.wait()
    try:
        status_path = target / "status.json"
        status = jobs.read_json(status_path)
        if status.get("token") == token and status.get("status") in ("queued", "running"):
            status.update(status="failed", message=f"Worker exited with code {exit_code}; see worker.log.")
            jobs.write_json(status_path, status)
        lock = target / "active.lock"
        if lock.is_file() and lock.read_text(encoding="ascii") == token:
            lock.unlink()
    except (OSError, ValueError, KeyError):
        traceback.print_exc()


def recover_interrupted_workflows() -> None:
    """Fail workflow calculations left running by a stopped application and release their locks."""
    for lock in jobs.RUNS.glob("*/workflow/*/active.lock"):
        status_path = lock.parent / "status.json"
        try:
            status = jobs.read_json(status_path) if status_path.is_file() else {}
            if status.get("status") in ("queued", "running"):
                status.update(
                    status="failed",
                    message="Interrupted: the application stopped before the calculation finished.",
                )
                jobs.write_json(status_path, status)
            lock.unlink(missing_ok=True)
        except (OSError, ValueError):
            traceback.print_exc()


def solve_selected(run_id: str, point_id: str | None, directory: Path) -> TurbineSolution:
    design = jobs.validate_design(directory, design_values(run_id, point_id))
    current = current_state(target_directory(run_id, point_id))
    if current["design"] is not None:
        committed = jobs.read_json(design_directory(run_id, point_id) / "workflow_geometry.json")
        design = edited_design(design, committed)
    solution = solve_turbine(design)
    if not solution.converged:
        raise ValueError("The selected design did not converge; CFD cannot use its flow conditions")
    return solution


def cfd_solution(solution: TurbineSolution, rows: dict[str, Any], rotor_zweifel: float | None = None) -> TurbineSolution:
    stages = []
    expected = {row_id(index, kind) for index in range(1, len(solution.stages) + 1) for kind in ROW_KINDS}
    if set(rows) != expected:
        raise ValueError("The edited geometry does not match the selected design")
    for index, stage in enumerate(solution.stages, start=1):
        updated = {}
        for kind in ROW_KINDS:
            row = getattr(stage.final, kind)
            if rotor_zweifel is not None and index == 1 and kind == "rotor":
                row = repitched_row(row, rotor_zweifel)
            data = rows[row_id(index, kind)]
            values = data["values"]
            original = row.midspan
            if kind == "stator" and abs(values["exit_metal_angle"] - original.flow.exit_angle) > METAL_ANGLE_TOLERANCE:
                raise ValueError(f"Stage {index} interface angle changed; rerun the design before CFD")
            if kind == "rotor" and abs(values["inlet_metal_angle"] - original.flow.inlet_angle) > METAL_ANGLE_TOLERANCE:
                raise ValueError(f"Stage {index} interface angle changed; rerun the design before CFD")
            settings = MidspanAirfoilDesign(values["stagger"], values["inlet_metal_angle"],
                                           values["exit_metal_angle"])
            section = edited_midspan_section(original, settings, profile_shape(data))
            validation = validate_section(section, row.blade_count)
            if not validation.passed:
                failures = ", ".join(check.name for check in validation.checks if not check.passed)
                raise ValueError(f"Stage {index} {kind} geometry failed validation: {failures}")
            updated[kind] = replace(row, midspan=section)
        final = replace(stage.final, **updated)
        stages.append(replace(stage, evaluations=(*stage.evaluations[:-1], final)))
    return replace(solution, stages=tuple(stages))


def rerun(run_id: str, point_id: str | None, directory: Path, rows: dict[str, Any],
          progress: Callable[[int, int], None] | None = None) -> None:
    from Helpers.design_models import RunStatus
    from Runner.run_records import write_run_record
    from Runner.turbine_reports import write_turbine_reports
    from Runner.turbine_run_records import geometry_exports_succeeded, turbine_report_warnings, turbine_run_record

    values = design_values(run_id, point_id)
    for index in range(1, values["stage_count"] + 1):
        values[f"stage_{index}"]["stator_exit_angle_deg"] = rows[row_id(index, "stator")]["values"]["exit_metal_angle"]
    design = edited_design(jobs.validate_design(directory, values), rows)
    solution = solve_turbine(design, on_stage_complete=progress)
    if not solution.converged:
        failures = [
            f"stage {index} {row.row_kind}: {check.residual:.6g} deg"
            for index, stage in enumerate(solution.stages, start=1)
            for row in (stage.final.geometry_loss_closure.stator, stage.final.geometry_loss_closure.rotor)
            for check in row.checks if check.name == "throat_exit_flow_angle_deg" and not check.passed
        ]
        detail = "; ".join(failures) if failures else "loss or balance convergence failed"
        raise ValueError(f"Edited design did not converge ({detail}); existing results were retained")
    _, report_path = write_turbine_reports(solution, directory)
    if not geometry_exports_succeeded(report_path):
        raise ValueError("Edited geometry failed validation; existing results were retained")
    record = turbine_run_record(
        design, directory / "design.json", directory, RunStatus.SUCCEEDED, True,
        solution=solution, geometry_exports_succeeded=True, reported_warnings=turbine_report_warnings(report_path),
    )
    write_run_record(directory / "turbine_run_record.json", record)
    jobs.write_json(directory / "workflow_design_values.json", values)
    jobs.write_json(directory / "workflow_geometry.json", rows)


def read_proposal(run_id: str, point_id: str | None) -> dict[str, Any] | None:
    """The airfoil optimization's best geometry, while the design it was found for is unchanged."""
    path = target_directory(run_id, point_id) / PROPOSAL_NAME
    if not path.is_file():
        return None
    proposal = jobs.read_json(path)
    return proposal if proposal["revision"] == report_revision(run_id, point_id) else None


def proposal_zweifel(run_id: str, point_id: str | None, rows: dict[str, Any]) -> float | None:
    """The rotor Zweifel the airfoil optimization found, when rows are exactly its geometry."""
    proposal = read_proposal(run_id, point_id)
    if proposal is None or proposal["geometry"] != geometry_revision(rows):
        return None
    return proposal["rotor_zweifel"]


def cfd_optimize(run_id: str, point_id: str | None, target: Path, token: str, directory: Path,
                 request: dict[str, Any], set_phase: Callable[[str], None],
                 report_progress: Callable[[int, int], None]) -> str:
    options = request["options"]
    if not isinstance(options, dict):
        raise ValueError("CFD optimization options are required")
    rows = request["rows"]
    rotor_id = row_id(1, "rotor")
    solution = solve_selected(run_id, point_id, directory)
    stage = solution.stages[0]
    settings = SolverSettings(iterations=options["iterations"], model=options["model"])
    workers = resolve_workers(options["workers"])

    set_phase("Searching rotor airfoils")
    search = optimize_rotor_airfoil(
        rotor_candidate(rows[rotor_id], stage.design.rotor.zweifel),
        CfdAirfoilEvaluator(stage, directory / AIRFOIL_SEARCH_DIRECTORY_NAME, settings),
        jobs.airfoil_search_bounds(options["bounds"]),
        workers=workers, generations=options["generations"], progress=report_progress,
    )
    jobs.write_json(directory / AIRFOIL_SEARCH_RECORD_NAME, search_record(search))
    if not search.improved:
        return search_summary(search)

    best = search.best.candidate
    best_rows = {**rows, rotor_id: candidate_row(rows[rotor_id], best)}
    jobs.write_json(target / PROPOSAL_NAME, {
        "token": token, "revision": request["revision"], "geometry": geometry_revision(best_rows),
        "rotor_zweifel": best.zweifel, "blade_count": search.best.blade_count, "rows": best_rows,
    })

    set_phase("Verifying on the coarse and fine meshes")
    run_cfd_stage(cfd_solution(solution, best_rows, best.zweifel), directory / CFD_DIRECTORY_NAME,
                  settings=settings, workers=workers, on_solve_complete=report_progress)
    current = current_state(target)
    current.update(cfd=token, cfd_geometry=geometry_revision(best_rows))
    jobs.write_json(target / "current.json", current)
    return (f"{search_summary(search)} The geometry is loaded in the editor with rotor Zweifel "
            f"{best.zweifel:.3f} ({search.best.blade_count} blades, the design has {stage.final.rotor.blade_count}); "
            "set that Zweifel as a design input and rerun to adopt it.")


def worker(run_id: str, point_id: str | None, token: str) -> None:
    target = target_directory(run_id, point_id)
    directory = version_directory(target, token)
    request = jobs.read_json(directory / "workflow_request.json")
    status = {"status": "running", "kind": request["kind"], "token": token}
    jobs.write_json(target / "status.json", status)

    def report_progress(completed: int, total: int) -> None:
        status["progress"] = {"completed": completed, "total": total}
        jobs.write_json(target / "status.json", status)

    def set_phase(phase: str) -> None:
        status["phase"] = phase
        status.pop("progress", None)
        jobs.write_json(target / "status.json", status)

    try:
        if request["revision"] != report_revision(run_id, point_id):
            raise ValueError("The selected design changed before the calculation started")
        if request["kind"] == "rerun":
            rerun(run_id, point_id, directory, request["rows"], report_progress)
            jobs.write_json(target / "current.json", {"design": token, "cfd": None})
            message = "Design rerun completed; earlier CFD results are no longer current."
        elif request["kind"] == "cfd":
            options = request["options"]
            if not isinstance(options, dict):
                raise ValueError("CFD options are required")
            solution = cfd_solution(solve_selected(run_id, point_id, directory), request["rows"],
                                    proposal_zweifel(run_id, point_id, request["rows"]))
            study = run_cfd_stage(
                solution, directory / CFD_DIRECTORY_NAME,
                settings=SolverSettings(iterations=options["iterations"], model=options["model"]),
                workers=options["workers"],
                on_solve_complete=report_progress,
            )
            current = current_state(target)
            current["cfd"] = token
            current["cfd_geometry"] = geometry_revision(request["rows"])
            jobs.write_json(target / "current.json", current)
            message = ("CFD diverged: " + ", ".join(study.diverged_runs) if study.diverged_runs else
                       "CFD completed." if study.converged else "CFD did not converge.")
        elif request["kind"] == "cfd_optimize":
            message = cfd_optimize(run_id, point_id, target, token, directory, request, set_phase, report_progress)
        else:
            raise ValueError("Unknown workflow operation")
        status.update(status="completed", message=message)
    except Exception as error:
        traceback.print_exc()
        status.update(status="failed", message=f"{type(error).__name__}: {error}")
    jobs.write_json(target / "status.json", status)
    lock = target / "active.lock"
    if lock.is_file() and lock.read_text(encoding="ascii") == token:
        lock.unlink()


if __name__ == "__main__":
    worker(sys.argv[1], None if sys.argv[2] == "-" else sys.argv[2], sys.argv[3])
