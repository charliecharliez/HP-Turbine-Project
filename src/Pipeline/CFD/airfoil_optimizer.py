"""CFD-driven search of the rotor midspan airfoil for low loss without suction-side separation."""
from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc

from Helpers.stage_solver import StageSolution
from Pipeline.Airfoil.airfoil import MidspanAirfoilDesign, edited_midspan_section
from Pipeline.Airfoil.airfoil_space import AirfoilSearchBounds, RotorAirfoilCandidate, repitched_row
from Pipeline.Airfoil.geometry_validation import validate_section
from Pipeline.CFD.blade_to_blade import BladeToBladeCase, rotor_midspan_case
from Pipeline.CFD.cfd_study import run_study
from Pipeline.CFD.leo_files import COARSE_MESH, MeshResolution, SolverSettings
from Pipeline.CFD.separation import result_suction_flow

SEPARATION_WEIGHT = 1.0  # per unit share of the suction side with Cf <= 0
OVERSPEED_WEIGHT = 0.05  # per unit of suction-side peak Mach above the isentropic exit Mach
EXIT_ANGLE_WEIGHT = 0.02  # per deg of exit-angle error beyond the tolerance
EXIT_ANGLE_TOLERANCE = 1.0  # deg
NOT_CONVERGED_PENALTY = 0.5
FAILED_OBJECTIVE = 10.0  # invalid geometry, or a solve that failed or diverged
DEFAULT_POPULATION = 24
DEFAULT_GENERATIONS = 3

EvaluationStatus = Literal["evaluated", "invalid_geometry", "diverged", "failed"]


@dataclass(frozen=True)
class AirfoilEvaluation:
    candidate: RotorAirfoilCandidate
    objective: float
    status: EvaluationStatus
    loss_coefficient: float | None = None  # mixed-out Y of the CFD solve
    separated_fraction: float | None = None
    peak_suction_mach: float | None = None
    exit_flow_angle_error: float | None = None  # deg, CFD minus meanline
    converged: bool = False
    blade_count: int | None = None
    directory: Path | None = None
    detail: str = ""


@dataclass(frozen=True)
class AirfoilSearchResult:
    baseline: AirfoilEvaluation
    best: AirfoilEvaluation
    evaluations: tuple[AirfoilEvaluation, ...]  # in the order they finished

    @property
    def improved(self) -> bool:
        return self.best.objective < self.baseline.objective


AirfoilEvaluator = Callable[[RotorAirfoilCandidate, int], AirfoilEvaluation]
ProgressReporter = Callable[[int, int], None]


def airfoil_objective(loss_coefficient: float, separated_fraction: float, peak_suction_mach: float,
                      isentropic_exit_mach: float, exit_flow_angle_error: float, converged: bool) -> float:
    overspeed = max(0.0, peak_suction_mach - isentropic_exit_mach)
    angle_excess = max(0.0, abs(exit_flow_angle_error) - EXIT_ANGLE_TOLERANCE)
    return (loss_coefficient
            + SEPARATION_WEIGHT * separated_fraction
            + OVERSPEED_WEIGHT * overspeed
            + EXIT_ANGLE_WEIGHT * angle_excess
            + (0.0 if converged else NOT_CONVERGED_PENALTY))


def rotor_candidate_case(stage: StageSolution, candidate: RotorAirfoilCandidate) -> tuple[BladeToBladeCase, int]:
    """CFD case of the stage's rotor with the candidate airfoil, pitch and blade count, at the stage's flow conditions."""
    row = repitched_row(stage.final.rotor, candidate.zweifel)
    design = MidspanAirfoilDesign(candidate.stagger, None, candidate.exit_metal_angle)
    section = edited_midspan_section(row.midspan, design, candidate.shape)
    if not validate_section(section, row.blade_count).passed:
        raise ValueError("the candidate rotor midspan geometry failed validation")
    edited = replace(stage, evaluations=(*stage.evaluations[:-1],
                                         replace(stage.final, rotor=replace(row, midspan=section))))
    return rotor_midspan_case(edited), row.blade_count


class CfdAirfoilEvaluator:
    """Solves a candidate rotor on one mesh in its own directory, so evaluations can run side by side."""

    def __init__(self, stage: StageSolution, directory: Path, settings: SolverSettings,
                 mesh: MeshResolution = COARSE_MESH) -> None:
        self.stage = stage
        self.directory = directory
        self.settings = settings
        self.mesh = mesh

    def __call__(self, candidate: RotorAirfoilCandidate, index: int) -> AirfoilEvaluation:
        try:
            case, blade_count = rotor_candidate_case(self.stage, candidate)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            return AirfoilEvaluation(candidate, FAILED_OBJECTIVE, "invalid_geometry", detail=str(error))
        directory = self.directory / f"evaluation{index:04d}"
        try:
            study = run_study([case], directory, (self.mesh,), self.settings, workers=1)
        except Exception as error:
            return AirfoilEvaluation(candidate, FAILED_OBJECTIVE, "failed", directory=directory,
                                     detail=f"{type(error).__name__}: {error}")
        result = study.rows[0].grids[0]
        if result.diverged:
            return AirfoilEvaluation(candidate, FAILED_OBJECTIVE, "diverged", directory=directory)
        suction = result_suction_flow(result, case.axial_chord_m)
        angle_error = result.exit.flow_angle_deg - case.prediction.exit_flow_angle_deg
        objective = airfoil_objective(result.loss_coefficient, suction.separated_fraction, suction.peak_mach,
                                      result.isentropic_exit_mach, angle_error, result.converged)
        return AirfoilEvaluation(
            candidate, objective, "evaluated",
            loss_coefficient=result.loss_coefficient,
            separated_fraction=suction.separated_fraction,
            peak_suction_mach=suction.peak_mach,
            exit_flow_angle_error=angle_error,
            converged=result.converged,
            blade_count=blade_count,
            directory=directory,
        )


def evaluation_budget(population: int, generations: int) -> int:
    return population * (generations + 1)


def initial_population(bounds: AirfoilSearchBounds, start: RotorAirfoilCandidate, population: int,
                       seed: int) -> np.ndarray:
    """The starting airfoil followed by a Latin hypercube sample of the ranges."""
    limits = np.array(bounds.scipy_bounds())
    sample = qmc.LatinHypercube(d=len(limits), seed=seed).random(population - 1)
    members = qmc.scale(sample, limits[:, 0], limits[:, 1])
    return np.vstack((bounds.vector(start, start), members))


def optimize_rotor_airfoil(
    start: RotorAirfoilCandidate,
    evaluate: AirfoilEvaluator,
    bounds: AirfoilSearchBounds = AirfoilSearchBounds(),
    workers: int = 1,
    population: int = DEFAULT_POPULATION,
    generations: int = DEFAULT_GENERATIONS,
    seed: int = 1,
    progress: ProgressReporter | None = None,
) -> AirfoilSearchResult:
    """Differential evolution seeded with the starting airfoil; each generation's evaluations run in parallel."""
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}")
    if population < 5:
        raise ValueError(f"population must be at least 5, got {population}")
    if generations < 0:
        raise ValueError(f"generations must not be negative, got {generations}")
    total = evaluation_budget(population, generations) + 1
    seed_vector = bounds.vector(start, start)
    start_in_range = np.array_equal(bounds.raw_vector(start, start), seed_vector)
    records: list[AirfoilEvaluation] = []
    completed = 0
    lock = threading.Lock()
    next_index = iter(range(1, total))

    def advance(evaluation: AirfoilEvaluation | None) -> None:
        nonlocal completed
        with lock:
            if evaluation is not None:
                records.append(evaluation)
            completed += 1
            if progress is not None:
                progress(completed, total)

    def solve_start() -> AirfoilEvaluation:
        evaluation = evaluate(start, 0)
        advance(evaluation)
        return evaluation

    def objective(vector: np.ndarray) -> float:
        if start_in_range and np.allclose(vector, seed_vector, rtol=1e-9, atol=1e-12):
            advance(None)
            return baseline.result().objective
        with lock:
            index = next(next_index, total)
        try:
            candidate = bounds.candidate(start, vector)
        except ValueError as error:
            evaluation = AirfoilEvaluation(start, FAILED_OBJECTIVE, "invalid_geometry", detail=str(error))
        else:
            evaluation = evaluate(candidate, index)
        advance(evaluation)
        return evaluation.objective

    if progress is not None:
        progress(0, total)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        baseline = executor.submit(solve_start)
        differential_evolution(
            objective, bounds.scipy_bounds(), seed=seed, maxiter=generations, tol=0.0, polish=False,
            init=initial_population(bounds, start, population, seed), updating="deferred",
            workers=lambda function, items: list(executor.map(function, items)),
        )
    if all(record.status != "evaluated" for record in records):
        reasons = sorted({record.detail or record.status for record in records})
        raise RuntimeError(f"no candidate airfoil could be solved: {'; '.join(reasons)}")
    best = min(records, key=lambda record: record.objective)
    return AirfoilSearchResult(baseline=baseline.result(), best=best, evaluations=tuple(records))


def resolve_workers(workers: int) -> int:
    """A positive worker count, with -1 meaning one per available CPU core."""
    return (os.cpu_count() or 1) if workers == -1 else workers


def evaluation_record(evaluation: AirfoilEvaluation) -> dict[str, object]:
    return {
        "status": evaluation.status,
        "objective": evaluation.objective,
        "loss_coefficient": evaluation.loss_coefficient,
        "suction_side_separated_fraction": evaluation.separated_fraction,
        "peak_suction_isentropic_mach": evaluation.peak_suction_mach,
        "exit_flow_angle_error_deg": evaluation.exit_flow_angle_error,
        "converged": evaluation.converged,
        "blade_count": evaluation.blade_count,
        "directory": None if evaluation.directory is None else str(evaluation.directory),
        "detail": evaluation.detail,
        "candidate": asdict(evaluation.candidate),
    }


def search_record(result: AirfoilSearchResult) -> dict[str, object]:
    return {
        "improved": result.improved,
        "baseline": evaluation_record(result.baseline),
        "best": evaluation_record(result.best),
        "evaluations": [evaluation_record(evaluation) for evaluation in result.evaluations],
    }


def search_summary(result: AirfoilSearchResult) -> str:
    def describe(evaluation: AirfoilEvaluation) -> str:
        if evaluation.status != "evaluated":
            return evaluation.status.replace("_", " ")
        return f"Y {evaluation.loss_coefficient:.4f}, {evaluation.separated_fraction:.0%} of the suction side separated"

    count = len(result.evaluations)
    if not result.improved:
        return f"No airfoil beat the starting one ({describe(result.baseline)}) in {count} evaluations."
    return f"Airfoil search over {count} evaluations: {describe(result.baseline)} -> {describe(result.best)}."
