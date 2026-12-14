"""Blade-to-blade CFD of every requested row on every mesh, compared against the meanline design."""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from Pipeline.CFD.blade_to_blade import BladeToBladeCase
from Pipeline.CFD.leo_files import COARSE_MESH, FINE_MESH, MeshResolution, SolverSettings
from Pipeline.CFD.leo_results import BladeToBladeResult, read_case_result
from Pipeline.CFD.leo_runner import run_case

DEFAULT_MESHES = (COARSE_MESH, FINE_MESH)
DEFAULT_WORKERS = os.cpu_count() or 1


@dataclass(frozen=True)
class MeshSensitivity:
    """Change of each result from the coarsest to the finest mesh."""

    loss_coefficient: float
    exit_flow_angle_deg: float
    exit_mach: float


@dataclass(frozen=True)
class MeanlineDifference:
    """Finest-mesh CFD minus the meanline prediction."""

    inlet_mach: float
    exit_flow_angle_deg: float
    exit_mach: float
    isentropic_exit_mach: float
    loss_coefficient: float  # against the Kacker-Okapuu Y without secondary loss
    kinetic_loss_coefficient: float  # against the Kacker-Okapuu xi without secondary loss


@dataclass(frozen=True)
class RowStudy:
    case: BladeToBladeCase
    grids: tuple[BladeToBladeResult, ...]  # coarsest first

    @property
    def finest(self) -> BladeToBladeResult:
        return self.grids[-1]

    @property
    def converged(self) -> bool:
        return all(grid.converged for grid in self.grids)

    @property
    def mesh_sensitivity(self) -> MeshSensitivity:
        coarsest, finest = self.grids[0], self.grids[-1]
        return MeshSensitivity(
            loss_coefficient=finest.loss_coefficient - coarsest.loss_coefficient,
            exit_flow_angle_deg=finest.exit.flow_angle_deg - coarsest.exit.flow_angle_deg,
            exit_mach=finest.exit.mach - coarsest.exit.mach,
        )

    @property
    def meanline_difference(self) -> MeanlineDifference:
        prediction = self.case.prediction
        return MeanlineDifference(
            inlet_mach=self.finest.inlet.mach - self.case.inlet_mach,
            exit_flow_angle_deg=self.finest.exit.flow_angle_deg - prediction.exit_flow_angle_deg,
            exit_mach=self.finest.exit.mach - prediction.exit_mach,
            isentropic_exit_mach=self.finest.isentropic_exit_mach - prediction.isentropic_exit_mach,
            loss_coefficient=self.finest.loss_coefficient - prediction.profile_loss_coefficient,
            kinetic_loss_coefficient=(
                self.finest.kinetic_loss_coefficient - prediction.profile_kinetic_loss_coefficient
            ),
        )


@dataclass(frozen=True)
class CfdStudy:
    rows: tuple[RowStudy, ...]
    meshes: tuple[MeshResolution, ...]
    settings: SolverSettings
    directory: Path

    @property
    def converged(self) -> bool:
        return all(row.converged for row in self.rows)

    @property
    def diverged_runs(self) -> tuple[str, ...]:
        return tuple(f"{row.case.name} {grid.run.mesh.name}" for row in self.rows for grid in row.grids
                     if grid.diverged)


def case_directory(directory: Path, case: BladeToBladeCase, mesh: MeshResolution) -> Path:
    return directory / case.name / mesh.name


def run_study(cases: Sequence[BladeToBladeCase], directory: Path,
              meshes: Sequence[MeshResolution] = DEFAULT_MESHES,
              settings: SolverSettings = SolverSettings(), workers: int = DEFAULT_WORKERS,
              on_solve_complete: Callable[[int, int], None] | None = None) -> CfdStudy:
    """Solve every case on every mesh, running up to workers solver processes at once."""
    if len(cases) < 1:
        raise ValueError("at least one case is required")
    if len(meshes) < 1:
        raise ValueError("at least one mesh is required")
    if workers < 1:
        raise ValueError(f"workers must be positive, got {workers}")

    def solve(case: BladeToBladeCase, mesh: MeshResolution) -> BladeToBladeResult:
        run = run_case(case, mesh, settings, case_directory(directory, case, mesh))
        return read_case_result(run)

    jobs = [(case, mesh) for case in cases for mesh in meshes]
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
        futures = [executor.submit(solve, case, mesh) for case, mesh in jobs]
        if on_solve_complete is not None:
            on_solve_complete(0, len(futures))
        for completed, future in enumerate(as_completed(futures), start=1):
            if future.exception() is not None:
                for pending in futures:
                    pending.cancel()
                raise future.exception()
            if on_solve_complete is not None:
                on_solve_complete(completed, len(futures))
        results = [future.result() for future in futures]

    rows = []
    for case_number, case in enumerate(cases):
        grids = results[case_number * len(meshes):(case_number + 1) * len(meshes)]
        rows.append(RowStudy(case=case, grids=tuple(grids)))
    return CfdStudy(rows=tuple(rows), meshes=tuple(meshes), settings=settings, directory=directory)
