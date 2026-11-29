from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from Helpers.turbine_solver import TurbineSolution
from Pipeline.Airfoil.airfoil import BladeRow
from Pipeline.Airfoil.geometry_validation import SectionGeometry, validate_section


@dataclass(frozen=True)
class RowGeometry:
    sections: dict[str, SectionGeometry]
    csv_filename: str | None = None
    plot_filename: str | None = None


def evaluate_row_geometry(row: BladeRow) -> RowGeometry:
    return RowGeometry({
        name: validate_section(section, row.blade_count)
        for name, section in row.sections.items()
    })


def plot_row_geometry(row: BladeRow, geometry: RowGeometry, stage_index: int) -> Figure:
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), squeeze=False)
    figure.suptitle(f"Stage {stage_index} {row.kind} airfoil sections")
    for axis, (name, section) in zip(axes[0], row.sections.items()):
        result = geometry.sections[name]
        coordinates = result.coordinates
        axis.set_title(f"{name.capitalize()} - {'PASS' if result.passed else 'FAIL'}")
        axis.set_xlabel("Axial x/c")
        axis.set_ylabel("Tangential y/c")
        axis.set_aspect("equal", adjustable="datalim")
        if coordinates.ndim == 2 and coordinates.shape[1:] == (2,) and np.isfinite(coordinates).all():
            axis.plot(coordinates[:, 0], coordinates[:, 1], label="Airfoil")
            if math.isfinite(section.pitch) and math.isfinite(section.axial_chord) and section.axial_chord > 0:
                neighbor_y = coordinates[:, 1] + section.pitch / section.axial_chord
                axis.plot(coordinates[:, 0], neighbor_y, linestyle="--", label="Periodic neighbor")
            axis.legend()
        else:
            axis.text(0.5, 0.5, "Invalid coordinates", transform=axis.transAxes, ha="center")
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
            records[(stage_index, row.kind)] = RowGeometry(geometry.sections, csv_filename, plot_filename)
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
        plt.show()
    finally:
        for figure in figures:
            plt.close(figure)
