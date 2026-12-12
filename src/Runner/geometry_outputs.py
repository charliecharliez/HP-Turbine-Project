from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from Helpers.stage_solver import StageSolution
from Helpers.turbine_solver import TurbineSolution
from Pipeline.Airfoil.airfoil import BladeRow
from Pipeline.Airfoil.geometry_validation import SectionGeometry, validate_section
from Pipeline.CFD.row_geometry_3d import stage_flow_path


@dataclass(frozen=True)
class RowGeometry:
    sections: dict[str, SectionGeometry]
    csv_filename: str | None = None
    plot_filename: str | None = None
    channel_plot_filename: str | None = None


def evaluate_row_geometry(row: BladeRow) -> RowGeometry:
    return RowGeometry({
        name: validate_section(section, row.blade_count)
        for name, section in row.sections.items()
    })


SECTION_COLORS = {"hub": "#2a78d6", "midspan": "#1baf7a", "tip": "#eb6834"}


def plot_row_geometry(row: BladeRow, geometry: RowGeometry, stage_index: int) -> Figure:
    """Hub, midspan and tip sections overlaid in axial chords, each with its dashed periodic neighbour."""
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.set_title(f"Stage {stage_index} {row.kind} airfoil sections: hub, midspan and tip")
    axis.set_xlabel("Axial x/c")
    axis.set_ylabel("Tangential y/c")
    axis.set_aspect("equal", adjustable="datalim")
    invalid_sections = []
    for name, section in row.sections.items():
        result = geometry.sections[name]
        coordinates = result.coordinates
        if not (coordinates.ndim == 2 and coordinates.shape[1:] == (2,) and np.isfinite(coordinates).all()):
            invalid_sections.append(name)
            continue
        color = SECTION_COLORS.get(name)
        label = f"{name.capitalize()} - {'PASS' if result.passed else 'FAIL'}"
        axis.plot(coordinates[:, 0], coordinates[:, 1], color=color, label=label)
        if math.isfinite(section.pitch) and math.isfinite(section.axial_chord) and section.axial_chord > 0:
            neighbor_y = coordinates[:, 1] + section.pitch / section.axial_chord
            axis.plot(coordinates[:, 0], neighbor_y, color=color, linestyle="--", linewidth=0.9,
                      label=f"{name.capitalize()} periodic neighbor")
    if invalid_sections:
        axis.text(0.5, 0.02, f"Invalid coordinates: {', '.join(invalid_sections)}", transform=axis.transAxes,
                  ha="center", color="red")
    axis.legend(fontsize=8)
    figure.tight_layout()
    return figure


def plot_row_channel(stage: StageSolution, row_kind: str, stage_index: int) -> Figure:
    """Meridional annulus channel of one row: hub, mean and tip radius over the row's axial extent."""
    flow_path = stage_flow_path(stage)
    if row_kind == "stator":
        start, end = flow_path.vane_leading_edge, flow_path.vane_trailing_edge
    else:
        start, end = flow_path.rotor_leading_edge, flow_path.rotor_trailing_edge
    axial_positions = np.linspace(start, end, 100)  # m
    hub = np.asarray(flow_path.hub_radius(axial_positions))  # m
    tip = np.asarray(flow_path.tip_radius(axial_positions))  # m
    mean = np.asarray(flow_path.mean_radius(axial_positions))  # m
    figure, axis = plt.subplots(figsize=(8, 6))
    axis.set_title(f"Stage {stage_index} {row_kind} annulus channel")
    axis.set_xlabel("Axial position (m)")
    axis.set_ylabel("Radius (m)")
    axis.fill_between(axial_positions, hub, tip, color="#1baf7a", alpha=0.2)
    axis.plot(axial_positions, tip, color=SECTION_COLORS["tip"], label="Tip")
    axis.plot(axial_positions, mean, color=SECTION_COLORS["midspan"], linestyle="--", label="Mean")
    axis.plot(axial_positions, hub, color=SECTION_COLORS["hub"], label="Hub")
    edges = (("Leading edge", start, hub[0], tip[0]), ("Trailing edge", end, hub[-1], tip[-1]))
    for name, position, hub_radius, tip_radius in edges:
        axis.plot([position, position], [hub_radius, tip_radius], color="black", linewidth=1.2)
        axis.annotate(name, (position, tip_radius), textcoords="offset points", xytext=(0, 6),
                      ha="center", fontsize=8)
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(fontsize=8)
    figure.tight_layout()
    return figure


def write_geometry_outputs(solution: TurbineSolution, output_directory: Path) -> dict[tuple[int, str], RowGeometry]:
    records: dict[tuple[int, str], RowGeometry] = {}
    for stage_index, stage in enumerate(solution.stages, start=1):
        for row in (stage.final.stator, stage.final.rotor):
            geometry = evaluate_row_geometry(row)
            csv_filename = f"stage_{stage_index}_{row.kind}_midspan.csv"
            csv_path = output_directory / csv_filename
            midspan = geometry.sections["midspan"]
            if midspan.passed:
                with csv_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("x/c", "y/c"))
                    writer.writerows(midspan.coordinates.tolist())
            else:
                csv_path.unlink(missing_ok=True)
                csv_filename = None
            plot_filename = f"stage_{stage_index}_{row.kind}_geometry.png"
            figure = plot_row_geometry(row, geometry, stage_index)
            try:
                figure.savefig(output_directory / plot_filename, dpi=150)
            finally:
                plt.close(figure)
            channel_plot_filename = f"stage_{stage_index}_{row.kind}_channel.png"
            channel_figure = plot_row_channel(stage, row.kind, stage_index)
            try:
                channel_figure.savefig(output_directory / channel_plot_filename, dpi=150)
            finally:
                plt.close(channel_figure)
            records[(stage_index, row.kind)] = RowGeometry(
                geometry.sections, csv_filename, plot_filename, channel_plot_filename
            )
            for name, result in geometry.sections.items():
                failures = [check.name for check in result.checks if not check.passed]
                status = "PASS" if result.passed else f"FAIL ({', '.join(failures)})"
                print(f"Geometry stage {stage_index} {row.kind} {name}: {status}")
            if csv_filename is None:
                print(f"Geometry stage {stage_index} {row.kind}: midspan CFD CSV not exported")
    return records


def show_geometry_plots(solution: TurbineSolution) -> None:
    figures: list[Figure] = []
    try:
        for stage_index, stage in enumerate(solution.stages, start=1):
            for row in (stage.final.stator, stage.final.rotor):
                figure = plot_row_geometry(row, evaluate_row_geometry(row), stage_index)
                figures.append(figure)
                figures.append(plot_row_channel(stage, row.kind, stage_index))
        plt.show()
    finally:
        for figure in figures:
            plt.close(figure)
