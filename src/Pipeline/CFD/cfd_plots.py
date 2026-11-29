"""Figures of a blade-to-blade study: mesh, Mach field, isentropic Mach, y+ and convergence of each row."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from Pipeline.CFD.cfd_study import RowStudy
from Pipeline.CFD.leo_results import BladeToBladeResult, SolutionBlock, read_solution_blocks

MM_PER_M = 1e3
PERIODIC_COPIES = (-1, 0, 1)  # pitches drawn around the solved passage
SIDE_STYLES = {"suction": "-", "pressure": "--"}


def _draw_profile(axes: Axes, row: RowStudy, pitch_offset: float) -> None:
    outline = np.vstack((row.case.profile_m, row.case.profile_m[:1])) * MM_PER_M
    axes.fill(outline[:, 0], outline[:, 1] + pitch_offset, color="0.75", edgecolor="black", linewidth=0.8)


def _draw_mesh(axes: Axes, blocks: tuple[SolutionBlock, ...]) -> None:
    for block in blocks:
        x, y = block.x_m * MM_PER_M, block.y_m * MM_PER_M
        axes.plot(x, y, color="tab:blue", linewidth=0.25)
        axes.plot(x.T, y.T, color="tab:blue", linewidth=0.25)


def plot_mesh(row: RowStudy, path: Path) -> Path:
    figure = Figure(figsize=(6 * len(row.grids), 6), layout="constrained")
    for axes, grid in zip(figure.subplots(1, len(row.grids), squeeze=False)[0], row.grids):
        blocks = read_solution_blocks(grid.run.mesh_blocks)
        _draw_mesh(axes, blocks)
        _draw_profile(axes, row, 0.0)
        node_count = sum(block.x_m.size for block in blocks)
        axes.set_title(f"{row.case.name} {grid.run.mesh.name} mesh ({node_count} nodes)")
        axes.set_xlabel("x [mm]")
        axes.set_ylabel("y [mm]")
        axes.set_aspect("equal")
    figure.savefig(path, dpi=200)
    return path


def plot_mach_field(row: RowStudy, path: Path) -> Path | None:
    """Mach field of the finest mesh that did not diverge; None when every mesh diverged."""
    solved_grids = [grid for grid in row.grids if not grid.diverged]
    if not solved_grids:
        return None
    grid = solved_grids[-1]
    figure = Figure(figsize=(8, 7), layout="constrained")
    axes = figure.subplots()
    blocks = read_solution_blocks(grid.run.mesh_blocks)
    highest_mach = max(float(block.mach.max()) for block in blocks)
    levels = np.linspace(0.0, highest_mach, 41)
    contours = None
    for copy in PERIODIC_COPIES:
        pitch_offset = copy * row.case.pitch_m * MM_PER_M
        for block in blocks:
            x, y = block.x_m * MM_PER_M, block.y_m * MM_PER_M + pitch_offset
            contours = axes.contourf(x, y, block.mach, levels=levels, cmap="viridis")
            if block.mach.min() < 1.0 < block.mach.max():
                axes.contour(x, y, block.mach, levels=[1.0], colors="white", linewidths=0.8)
        _draw_profile(axes, row, pitch_offset)
    if contours is not None:
        figure.colorbar(contours, ax=axes, label="Mach number (row frame)")
    axes.set_title(f"{row.case.name} Mach number, {grid.run.mesh.name} mesh (white: M = 1)")
    axes.set_xlabel("x [mm]")
    axes.set_ylabel("y [mm]")
    axes.set_aspect("equal")
    figure.savefig(path, dpi=200)
    return path


def _surface_axes(axes: Axes, grid: BladeToBladeResult, row: RowStudy, quantity: str) -> None:
    for side in grid.surface.sides(row.case.axial_chord_m):
        values = side.isentropic_mach if quantity == "isentropic_mach" else side.y_plus
        axes.plot(side.axial_fraction, values, SIDE_STYLES[side.name],
                  label=f"{grid.run.mesh.name} {side.name} side")


def plot_isentropic_mach(row: RowStudy, path: Path) -> Path:
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()
    for grid in row.grids:
        _surface_axes(axes, grid, row, "isentropic_mach")
    axes.axhline(row.case.prediction.isentropic_exit_mach, color="black", linestyle=":",
                 label="meanline isentropic exit Mach")
    axes.axhline(row.case.inlet_mach, color="0.4", linestyle="-.", label="meanline inlet Mach")
    axes.set_title(f"{row.case.name} midspan isentropic Mach number")
    axes.set_xlabel("x / axial chord")
    axes.set_ylabel("Isentropic Mach number")
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.savefig(path, dpi=200)
    return path


def plot_y_plus(row: RowStudy, path: Path) -> Path:
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()
    for grid in row.grids:
        _surface_axes(axes, grid, row, "y_plus")
    axes.set_title(f"{row.case.name} wall y+ of the first cell")
    axes.set_xlabel("x / axial chord")
    axes.set_ylabel("y+")
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.savefig(path, dpi=200)
    return path


def plot_convergence(row: RowStudy, path: Path) -> Path:
    figure = Figure(figsize=(12, 5), layout="constrained")
    residual_axes, loss_axes = figure.subplots(1, 2)
    for grid in row.grids:
        residuals = grid.residuals
        residual_axes.semilogy(residuals.iterations, np.maximum(residuals.density, 1e-12),
                               label=f"{grid.run.mesh.name} density")
        residual_axes.semilogy(residuals.iterations, np.maximum(residuals.energy, 1e-12),
                               label=f"{grid.run.mesh.name} energy")
        loss_axes.plot(grid.performance.iterations, grid.performance.loss_coefficient,
                       label=f"{grid.run.mesh.name}")
    loss_axes.axhline(row.case.prediction.profile_loss_coefficient, color="black", linestyle=":",
                      label="Kacker-Okapuu Y without secondary")
    residual_axes.set_title(f"{row.case.name} RMS residuals")
    residual_axes.set_xlabel("Iteration")
    loss_axes.set_title(f"{row.case.name} loss coefficient Y")
    loss_axes.set_xlabel("Iteration")
    for axes in (residual_axes, loss_axes):
        axes.grid(True, alpha=0.3)
        axes.legend()
    figure.savefig(path, dpi=200)
    return path


def write_row_plots(row: RowStudy, directory: Path) -> dict[str, Path]:
    """Every plot the row's results allow; a diverged mesh has no Mach field."""
    directory.mkdir(parents=True, exist_ok=True)
    plots = {
        "mesh": plot_mesh(row, directory / f"{row.case.name}_mesh.png"),
        "mach_field": plot_mach_field(row, directory / f"{row.case.name}_mach_field.png"),
        "isentropic_mach": plot_isentropic_mach(row, directory / f"{row.case.name}_isentropic_mach.png"),
        "y_plus": plot_y_plus(row, directory / f"{row.case.name}_y_plus.png"),
        "convergence": plot_convergence(row, directory / f"{row.case.name}_convergence.png"),
    }
    return {name: path for name, path in plots.items() if path is not None}
