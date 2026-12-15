from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from Helpers.design_models import ProgressCallback
from Helpers.design_space import VariableBounds
from Pipeline.Airfoil.airfoil_space import AirfoilSearchBounds

RUNS = ROOT / "runs" / "ui"
ALL_CORES = -1  # SciPy's workers value for one process per available CPU core


def write_json(path: Path, value: object) -> None:
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def run_directory(run_id: str) -> Path:
    if str(UUID(run_id)) != run_id:
        raise ValueError("Invalid run ID")
    return RUNS / run_id


def start_job(request: dict[str, Any]) -> str:
    RUNS.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid4())
    directory = run_directory(run_id)
    directory.mkdir()
    write_json(directory / "request.json", request)
    status = {
        "id": run_id,
        "kind": request["kind"],
        "status": "queued",
        "created": datetime.now(timezone.utc).isoformat(),
    }
    write_json(directory / "status.json", status)
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    try:
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), run_id],
                cwd=str(ROOT),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    except OSError as error:
        status.update(status="failed", error=f"Could not start worker: {error}")
        write_json(directory / "status.json", status)
        raise
    threading.Thread(target=watch_worker, args=(process, directory), daemon=True).start()
    return run_id


def watch_worker(process: subprocess.Popen[Any], directory: Path) -> None:
    exit_code = process.wait()
    try:
        status_path = directory / "status.json"
        status = read_json(status_path)
        if status["status"] in ("queued", "running"):
            status.update(
                status="failed",
                error=f"Worker exited with code {exit_code} without finishing; see worker.log.",
                finished=datetime.now(timezone.utc).isoformat(),
            )
            write_json(status_path, status)
    except (OSError, ValueError, KeyError):
        logging.exception("Could not update worker status for %s", directory)


def recover_interrupted_runs() -> None:
    """Mark runs left queued or running by a stopped application as failed."""
    if not RUNS.exists():
        return
    for path in RUNS.glob("*/status.json"):
        try:
            status = read_json(path)
            if status.get("status") in ("queued", "running"):
                status.update(
                    status="failed",
                    error="Interrupted: the application stopped before this run finished.",
                    finished=datetime.now(timezone.utc).isoformat(),
                )
                write_json(path, status)
        except (OSError, ValueError):
            logging.exception("Could not recover run status %s", path)


def list_runs() -> list[dict[str, Any]]:
    if not RUNS.exists():
        return []
    records = []
    for path in RUNS.glob("*/status.json"):
        try:
            records.append(read_json(path))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            records.append({
                "id": path.parent.name,
                "kind": "unknown",
                "status": "failed",
                "error": f"Could not read run status: {error}",
                "created": "",
            })
    return sorted(records, key=lambda record: record.get("created", ""), reverse=True)


def stage_config(values: dict[str, Any], index: int, speed: float) -> dict[str, Any]:
    stage = dict(values[f"stage_{index}"])
    stage["shaft_speed_rpm"] = speed
    return stage


def design_configuration(values: dict[str, Any]) -> dict[str, Any]:
    from Helpers.turbine_solver import TurbineDesign
    from Helpers.design_config import stage_design

    count = values["stage_count"]
    if isinstance(count, bool) or count not in (1, 2):
        raise ValueError("Stage count must be 1 or 2")
    if not isinstance(values["shaft_speed_rpm"], (float, int)) or isinstance(
        values["shaft_speed_rpm"], bool
    ) or not math.isfinite(values["shaft_speed_rpm"]):
        raise ValueError("Shaft speed must be a finite number")
    stages = [
        stage_config(values, index, values["shaft_speed_rpm"])
        for index in range(1, count + 1)
    ]
    if any(not stage.get("vortex_law") for stage in stages):
        raise ValueError("Select a vortex law for every stage")
    if values["shaft_speed_rpm"] <= 0:
        raise ValueError("Shaft speed must be positive")
    if count == 2:
        share = values["first_share"]
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share):
            raise ValueError("Stage 1 expansion share must be a finite number")
        shares = [share, 1 - share]
    else:
        shares = [1.0]
    parsed_stages = []
    for index, stage in enumerate(stages, start=1):
        try:
            parsed = stage_design(stage, index)
            inputs = parsed.inputs
            if not 0 <= inputs.degree_of_reaction <= 1:
                raise ValueError("degree of reaction must be between 0 and 1")
            if inputs.radius_2 <= 0 or inputs.radius_3 <= 0:
                raise ValueError("mean radii must be positive")
            if not -90 < inputs.alpha_2 < 90 or not -90 < inputs.beta_3 < 90:
                raise ValueError("flow angles must be strictly between -90 and 90 degrees")
            if not 0 <= inputs.loss_kinetic_stator < 1 or not 0 <= inputs.loss_kinetic_rotor < 1:
                raise ValueError("initial kinetic loss estimates must be between 0 and 1")
            parsed_stages.append(parsed)
        except ValueError as error:
            raise ValueError(f"Stage {index}: {error}") from error
    TurbineDesign(stages=tuple(parsed_stages), expansion_shares=tuple(shares))
    return {"stage_count": count, "stages": stages, "expansion_shares": shares}


def candidate_design_values(run_id: str, point_id: str) -> dict[str, Any]:
    """Design-form inputs of a saved optimizer candidate, validated as a design run would be."""
    from Helpers.design_config import STAGE_INPUT_KEYS

    exploration = read_json(run_directory(run_id) / "exploration.json")
    candidate = next(
        (item for item in exploration.get("candidates", []) if item.get("point_id") == point_id), None
    )
    if candidate is None or not isinstance(candidate.get("design"), dict):
        raise ValueError(f"Candidate {point_id} has no saved design")
    snapshot = candidate["design"]
    stage_keys = STAGE_INPUT_KEYS - {"shaft_speed_rpm"}
    stages = [{key: stage[key] for key in stage_keys if key in stage} for stage in snapshot["stages"]]
    values: dict[str, Any] = {
        "stage_count": len(stages),
        "shaft_speed_rpm": snapshot["stages"][0]["shaft_speed_rpm"],
        "first_share": snapshot["expansion_shares"][0],
    }
    for index, stage in enumerate(stages, start=1):
        values[f"stage_{index}"] = stage
    design_configuration(values)
    return values


def validate_design(directory: Path, values: dict[str, Any]) -> Any:
    from Helpers.design_config import load_turbine_design

    configuration = design_configuration(values)
    path = directory / "design.json"
    write_json(path, configuration)
    return load_turbine_design(path)


CFD_MODELS = ("2d", "quasi_3d")
CFD_PROGRESS_PHASE = "Running CFD solves"


def cfd_request(enabled: bool, iterations: Any, workers: Any, model: Any = "2d") -> dict[str, Any] | None:
    """Validated CFD options of a design job, or None when CFD is not requested."""
    from Pipeline.CFD.leo_runner import ADS_BIN_ENVIRONMENT_VARIABLE, ads_cfd_available

    if not enabled:
        return None
    for name, value in (("CFD iterations", iterations), ("Simultaneous CFD solves", workers)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 1 or value != int(value):
            raise ValueError(f"{name} must be a positive whole number")
    if model not in CFD_MODELS:
        raise ValueError(f"CFD model must be one of {', '.join(CFD_MODELS)}")
    if not ads_cfd_available():
        raise ValueError(f"ADS CFD Code Leo was not found; install it or set {ADS_BIN_ENVIRONMENT_VARIABLE}")
    return {"iterations": int(iterations), "workers": int(workers), "model": model}


def cfd_optimization_request(iterations: Any, workers: Any, all_cores: bool, model: Any, generations: Any,
                             bounds: Any) -> dict[str, Any]:
    """Validated options of a CFD airfoil optimization; all_cores replaces the simultaneous-solves count."""
    options = dict(cfd_request(True, iterations, 1 if all_cores else workers, model) or {})
    if isinstance(generations, bool) or not isinstance(generations, (int, float)) or generations < 1 \
            or generations != int(generations):
        raise ValueError("Search generations must be a positive whole number")
    if all_cores:
        options["workers"] = ALL_CORES
    options["generations"] = int(generations)
    options["bounds"] = asdict(airfoil_search_bounds(bounds))
    return options


def airfoil_search_bounds(values: object) -> AirfoilSearchBounds:
    if not isinstance(values, dict):
        raise ValueError("Airfoil search ranges must be an object")
    names = {item.name for item in fields(AirfoilSearchBounds)}
    unknown = values.keys() - names
    if unknown:
        raise ValueError(f"Unknown airfoil search ranges: {', '.join(sorted(unknown))}")
    bounds: dict[str, tuple[float, float]] = {}
    for name, limits in values.items():
        if not isinstance(limits, (list, tuple)) or len(limits) != 2:
            raise ValueError(f"{name} must contain a lower and upper bound")
        bounds[name] = (limits[0], limits[1])
    return AirfoilSearchBounds(**bounds)


def mark_phase(directory: Path, phase: str) -> None:
    status_path = directory / "status.json"
    status = read_json(status_path)
    status["phase"] = phase
    write_json(status_path, status)


def execute_cfd(
    directory: Path, solution: Any, geometry_passed: bool, options: dict[str, Any],
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Midspan CFD of the solved design; its failure is recorded without discarding the design results."""
    from Pipeline.CFD.leo_files import SolverSettings
    from Runner.cfd_outputs import CFD_DIRECTORY_NAME, run_cfd_stage

    if not geometry_passed:
        return {"cfd_status": "skipped", "cfd_message": "CFD skipped: the midspan geometry failed validation."}
    mark_phase(directory, "cfd")

    def solve_complete(completed: int, total: int) -> None:
        progress(CFD_PROGRESS_PHASE, completed, total)

    try:
        study = run_cfd_stage(
            solution,
            directory / CFD_DIRECTORY_NAME,
            settings=SolverSettings(iterations=options["iterations"], model=options.get("model", "2d")),
            workers=options["workers"],
            on_solve_complete=solve_complete if progress is not None else None,
        )
    except Exception as error:
        traceback.print_exc()
        return {"cfd_status": "failed", "cfd_message": f"CFD failed: {type(error).__name__}: {error}"}
    if study.diverged_runs:
        return {"cfd_status": "diverged",
                "cfd_message": f"CFD diverged with no usable result: {', '.join(study.diverged_runs)}."}
    if not study.converged:
        return {"cfd_status": "not_converged",
                "cfd_message": "One or more CFD cases did not settle; raise the CFD iterations."}
    return {"cfd_status": "converged"}


def uncooled_comparison(solution: Any, progress: ProgressCallback | None = None) -> tuple[Any, str]:
    """Cooling penalty of a fully cooled solution, or the reason it is unavailable."""
    from Helpers.cooling_penalty import cooling_penalty

    if any(stage.design.cooling is None for stage in solution.stages):
        return None, ""
    if progress is not None:
        progress("Solving the uncooled comparison", None, None)
    try:
        return cooling_penalty(solution), ""
    except (ValueError, ArithmeticError) as error:
        return None, f"Uncooled comparison failed: {type(error).__name__}: {error}"


def execute_design(
    directory: Path, values: dict[str, Any], cfd: dict[str, Any] | None = None,
    progress: ProgressCallback | None = None, compare_uncooled: bool = False,
) -> dict[str, Any]:
    from Helpers.design_models import RunStatus
    from Helpers.turbine_solver import solve_turbine
    from Runner.run_records import write_run_record
    from Runner.turbine_reports import write_turbine_reports
    from Runner.turbine_run_records import geometry_exports_succeeded, turbine_report_warnings, turbine_run_record

    design = validate_design(directory, values)
    configuration_path = directory / "design.json"
    if progress is not None:
        progress("Solving design stages", 0, len(design.stages))

    def stage_complete(completed: int, total: int) -> None:
        if progress is not None:
            progress("Solving design stages", completed, total)

    try:
        solution = solve_turbine(design, on_stage_complete=stage_complete if progress is not None else None)
    except Exception as error:
        record = turbine_run_record(
            design, configuration_path, directory, RunStatus.FAILED, None, error=str(error)
        )
        write_run_record(directory / "turbine_run_record.json", record)
        raise
    if progress is not None:
        progress("Preparing design reports and geometry", None, None)
    _, report_path = write_turbine_reports(solution, directory)
    geometry_passed = geometry_exports_succeeded(report_path)
    penalty, penalty_message = uncooled_comparison(solution, progress) if compare_uncooled else (None, "")
    status = RunStatus.SUCCEEDED if solution.converged else RunStatus.NON_CONVERGED
    record = turbine_run_record(
        design,
        configuration_path,
        directory,
        status,
        solution.converged,
        solution=solution,
        geometry_exports_succeeded=geometry_passed,
        reported_warnings=turbine_report_warnings(report_path),
        cooling_penalty=penalty,
    )
    write_run_record(directory / "turbine_run_record.json", record)
    if not solution.converged:
        outcome = "non_converged"
    elif not solution.feasible:
        outcome = "infeasible"
    elif not geometry_passed:
        outcome = "geometry_failed"
    else:
        outcome = "completed"
    result: dict[str, Any] = {"status": outcome}
    if penalty_message:
        result["cooling_message"] = penalty_message
    if cfd is not None:
        if solution.converged:
            result.update(execute_cfd(directory, solution, geometry_passed, cfd, progress))
        else:
            result.update(
                cfd_status="skipped",
                cfd_message="CFD skipped: the design did not converge.",
            )
    return result


def finite_value(value: float) -> float | None:
    return value if math.isfinite(value) else None


def smith_chart_coordinates(solution: Any) -> dict[str, float]:
    """Stage-averaged flow and loading coefficients with the total-to-total efficiency of a verified turbine."""
    meanlines = [stage.final.meanline for stage in solution.stages]
    return {
        "flow_coefficient": sum(meanline.flow_coefficient for meanline in meanlines) / len(meanlines),
        "loading_coefficient": sum(meanline.stage_loading for meanline in meanlines) / len(meanlines),
        "total_to_total_efficiency": solution.performance.total_to_total,
    }


def candidate_summary(candidate: Any) -> dict[str, Any]:
    from Helpers.design_optimizer import CandidateStatus, optimizer_candidate_record
    from Runner.turbine_run_records import turbine_input_snapshot

    data = optimizer_candidate_record(candidate)
    data["efficiency"] = finite_value(candidate.efficiency)
    if candidate.total_to_total_efficiency is not None:
        data["total_to_total_efficiency"] = finite_value(candidate.total_to_total_efficiency)
    data["power_w"] = finite_value(candidate.power_w)
    if candidate.converged is None:
        verification = "screened"
    elif candidate.status == CandidateStatus.FAILED:
        verification = "verification_failed"
    elif not candidate.converged:
        verification = "non_converged"
    else:
        verification = "verified"
    data["verification"] = verification
    data["constraints"] = [
        {"name": constraint.name, "value": finite_value(constraint.value),
         "limit": finite_value(constraint.limit), "passed": constraint.satisfied,
         "is_upper_limit": constraint.is_upper_limit}
        for constraint in candidate.constraints
    ]
    data["design"] = (
        turbine_input_snapshot(candidate.design, None) if candidate.design is not None else None
    )
    return data


def optimization_bounds(values: object) -> VariableBounds:
    if not isinstance(values, dict):
        raise ValueError("Optimizer search bounds must be an object")
    names = {item.name for item in fields(VariableBounds)}
    unknown = values.keys() - names
    if unknown:
        raise ValueError(f"Unknown optimizer search bounds: {', '.join(sorted(unknown))}")
    bounds: dict[str, tuple[float, float]] = {}
    for name, limits in values.items():
        if not isinstance(limits, (list, tuple)) or len(limits) != 2:
            raise ValueError(f"{name} must contain a lower and upper bound")
        bounds[name] = (limits[0], limits[1])
    return VariableBounds(**bounds)


def execute_optimization(
    directory: Path, request: dict[str, Any], progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    from Helpers.design_models import RunStatus
    from Helpers.design_optimizer import DesignSpace, design_key, optimize_turbine, pareto_frontier
    from Runner.run_records import write_run_record
    from Runner.turbine_reports import write_turbine_reports
    from Runner.turbine_run_records import geometry_exports_succeeded, turbine_report_warnings, turbine_run_record

    design = validate_design(directory, request["design"])
    mode = request["mode"]
    if mode not in ("efficiency", "efficiency_total_to_total", "power", "pareto"):
        raise ValueError("Unknown optimization mode")
    generations = request["generations"]
    if isinstance(generations, bool) or not isinstance(generations, int) or generations < 1:
        raise ValueError("Generations must be a positive integer")
    workers = request.get("workers", 1)
    if workers not in (1, ALL_CORES) or isinstance(workers, bool):
        raise ValueError("Optimizer workers must be 1 or all cores")
    bounds = optimization_bounds(request["bounds"]) if "bounds" in request else VariableBounds()
    space = DesignSpace(stage_count=len(design.stages), base_stage=design.stages[0], bounds=bounds)
    modes = ("efficiency", "power") if mode == "pareto" else (mode,)
    results = [
        optimize_turbine(space, objective, seed=1, workers=workers, max_generations=generations, progress=progress)
        for objective in modes
    ]
    if progress is not None:
        progress("Preparing optimization results", None, None)
    candidates = tuple(candidate for result in results for candidate in result.candidates)
    frontier = pareto_frontier(candidates) if mode == "pareto" else ()
    candidate_records = []
    for result in results:
        solutions = {design_key(solution.design): solution for solution in result.verified}
        report_directories: dict[tuple[float, ...], str] = {}
        for candidate in result.candidates:
            data = candidate_summary(candidate)
            data["search_mode"] = result.mode
            data["point_id"] = f"{result.mode}-{candidate.candidate_id}"
            if data["status"] == "feasible" and data["verification"] == "verified" and data["converged"] is True:
                if candidate.design is None:
                    raise ValueError(f"Verified candidate {data['point_id']} has no design")
                key = design_key(candidate.design)
                solution = solutions.get(key)
                if solution is None or not solution.converged or not solution.feasible:
                    raise ValueError(f"Verified solution missing for candidate {data['point_id']}")
                data.update(smith_chart_coordinates(solution))
                if key not in report_directories:
                    report_id = data["point_id"]
                    report_directory = directory / "candidates" / report_id
                    _, report_path = write_turbine_reports(solution, report_directory)
                    geometry_passed = geometry_exports_succeeded(report_path)
                    record = turbine_run_record(
                        solution.design, None, report_directory, RunStatus.SUCCEEDED, True,
                        solution=solution, geometry_exports_succeeded=geometry_passed,
                        reported_warnings=turbine_report_warnings(report_path),
                    )
                    write_run_record(report_directory / "turbine_run_record.json", record)
                    report_directories[key] = report_id
                data["report_id"] = report_directories[key]
            candidate_records.append(data)
    payload = {
        "kind": "optimization",
        "mode": mode,
        "stage_count": space.stage_count,
        "bounds": asdict(bounds),
        "generations_limit": generations,
        "searches": [
            {"mode": item.mode, "generations": item.generations, "evaluations": item.evaluations,
             "population_size": len(item.candidates),
             "message": str(item.message), "verification_errors": [
                 error for _, error in item.verification_errors
             ]}
            for item in results
        ],
        "candidates": candidate_records,
        "pareto": [candidate_summary(item) for item in frontier],
    }
    write_json(directory / "exploration.json", payload)
    return {"status": "completed"}


def execute_sweep(
    directory: Path, request: dict[str, Any], progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    from Helpers.design_sweep import SweepGrid, design_key, run_sweep
    from Helpers.turbine_solver import TurbineDesign
    from Runner.turbine_run_records import turbine_input_snapshot

    design = validate_design(directory, request["design"])
    if len(design.stages) != 1:
        raise ValueError("The existing sweep supports one stage only")
    stage = design.stages[0]
    inputs = stage.inputs
    blade_speed = inputs.N_shaft * 2 * math.pi / 60 * max(inputs.radius_2, inputs.radius_3)
    defaults = {
        "blade_speeds": blade_speed,
        "shaft_speeds": inputs.N_shaft,
        "radius_ratios": inputs.radius_3 / inputs.radius_2,
        "reactions": inputs.degree_of_reaction,
        "stator_exit_angles": inputs.alpha_2,
        "rotor_exit_angles": inputs.beta_3,
    }
    grid_values = {}
    for name, default in defaults.items():
        text = request["sweep_values"].get(name, "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError(f"{name} must be a comma-separated list of numbers")
        if not text.strip():
            grid_values[name] = (default,)
            continue
        try:
            grid_values[name] = tuple(float(part.strip()) for part in text.split(","))
        except ValueError as error:
            raise ValueError(f"{name} must be a comma-separated list of numbers") from error
    grid = SweepGrid(
        blade_speeds=grid_values["blade_speeds"],
        shaft_speeds=grid_values["shaft_speeds"],
        radius_ratios=grid_values["radius_ratios"],
        reactions=grid_values["reactions"],
        stator_exit_angles=grid_values["stator_exit_angles"],
        rotor_exit_angles=grid_values["rotor_exit_angles"],
    )
    result = run_sweep(grid, stage, progress=progress)
    if progress is not None:
        progress("Preparing sweep results", None, None)
    verified = {design_key(item.design.inputs): item for item in result.verified}
    failures = {design_key(item.inputs): error for item, error in result.verification_errors}
    candidates = []
    for item in result.screened:
        key = design_key(item.design.inputs)
        solution = verified.get(key)
        candidates.append({
            "reaction": item.design.inputs.degree_of_reaction,
            "shaft_speed_rpm": item.design.inputs.N_shaft,
            "radius_2_m": item.design.inputs.radius_2,
            "radius_3_m": item.design.inputs.radius_3,
            "stator_exit_angle_deg": item.design.inputs.alpha_2,
            "rotor_exit_angle_deg": item.design.inputs.beta_3,
            "screened_efficiency": finite_value(item.total_to_static),
            "screened_feasible": item.feasible,
            "screening_error": item.error,
            "verification": (
                "verified" if solution is not None and solution.converged
                else "non_converged" if solution is not None
                else "verification_failed" if key in failures else "screened"
            ),
            "verified_converged": solution.converged if solution is not None else None,
            "verified_feasible": solution.feasible if solution is not None else None,
            "verified_efficiency": (
                finite_value(solution.efficiency.total_to_static) if solution is not None else None
            ),
            "verification_error": failures.get(key),
            "design": turbine_input_snapshot(TurbineDesign(stages=(item.design,)), None),
            "constraints": [
                {"name": constraint.name, "value": finite_value(constraint.value),
                 "limit": finite_value(constraint.limit), "passed": constraint.satisfied,
                 "is_upper_limit": constraint.is_upper_limit}
                for constraint in (solution.constraints if solution is not None else item.constraints)
            ],
        })
    write_json(directory / "exploration.json", {"kind": "sweep", "candidates": candidates})
    return {"status": "completed"}


def worker(run_id: str) -> None:
    directory = run_directory(run_id)
    status = read_json(directory / "status.json")
    request = read_json(directory / "request.json")
    status["status"] = "running"
    status["pid"] = os.getpid()
    write_json(directory / "status.json", status)
    last_phase = ""
    last_update = 0.0

    def report_progress(phase: str, completed: int | None, total: int | None) -> None:
        nonlocal last_phase, last_update
        now = time.monotonic()
        if phase == last_phase and completed != total and now - last_update < 1:
            return
        current = read_json(directory / "status.json")
        current["progress"] = {"phase": phase, "completed": completed, "total": total}
        write_json(directory / "status.json", current)
        last_phase = phase
        last_update = now

    try:
        kind = request["kind"]
        if kind == "design":
            result = execute_design(directory, request["design"], request.get("cfd"), progress=report_progress,
                                    compare_uncooled=request.get("compare_uncooled", False))
        elif kind == "optimization":
            result = execute_optimization(directory, request, progress=report_progress)
        elif kind == "sweep":
            result = execute_sweep(directory, request, progress=report_progress)
        else:
            raise ValueError(f"Unknown job kind: {kind}")
    except Exception as error:
        traceback.print_exc()
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    status = read_json(directory / "status.json")
    status.update(result)
    status["finished"] = datetime.now(timezone.utc).isoformat()
    write_json(directory / "status.json", status)


if __name__ == "__main__":
    worker(sys.argv[1])
