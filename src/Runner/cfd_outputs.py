"""Final pipeline step: midspan blade-to-blade CFD of a solved turbine, with its JSON record, plots and summary."""
from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

from Helpers.design_models import JsonObject, JsonValue
from Helpers.turbine_solver import TurbineSolution
from Pipeline.CFD.blade_to_blade import BladeToBladeCase, midspan_cases
from Pipeline.CFD.cfd_plots import write_row_plots
from Pipeline.CFD.cfd_study import DEFAULT_MESHES, DEFAULT_WORKERS, CfdStudy, RowStudy, run_study
from Pipeline.CFD.leo_files import STREAM_TUBE_SPAN_BAND, MeshResolution, SolverSettings, span_planes
from Pipeline.CFD.leo_results import BladeToBladeResult
from Pipeline.CFD.separation import result_suction_flow
CFD_REPORT_SCHEMA_VERSION = 1
CFD_REPORT_NAME = "cfd_report.json"
CFD_DIRECTORY_NAME = "cfd"
INLET_MACH_WARNING = 0.05  # CFD minus meanline inlet Mach beyond which the case is off design
COMMON_ASSUMPTIONS = (
    "Rotor solved as a stationary cascade with midspan relative inlet total conditions and flow angle.",
    "Constant radius: no centrifugal or Coriolis effects and no change of blade speed across the rotor.",
    "Adiabatic, uncooled walls; no coolant ejection or tip clearance.",
    "Loss compared against the Kacker-Okapuu coefficient without its secondary-loss part.",
)
STREAM_TUBE_ASSUMPTION = (
    f"Midspan section in a stream tube between {STREAM_TUBE_SPAN_BAND[0]:.0%} and {STREAM_TUBE_SPAN_BAND[1]:.0%} of "
    "the local meanline blade height, with inviscid walls; the height blends smoothly from its row-inlet to its "
    "row-exit value across the blade and is constant upstream and downstream, so continuity follows the meanline."
)
MODEL_ASSUMPTIONS: dict[str, tuple[str, ...]] = {
    "2d": (
        STREAM_TUBE_ASSUMPTION,
        "2D blade-to-blade mesh: two span planes, the stream tube walls. Its loss coefficients read 0.01 to 0.03 "
        "above the five-plane quasi-3D model's on the designs tested; inlet Mach, exit angle and exit Mach agree, "
        "so use the quasi-3D model for loss values.",
        "Each row is solved on its own; vane-rotor interaction is not modelled.",
    ),
    "quasi_3d": (
        STREAM_TUBE_ASSUMPTION,
        "Quasi-3D mesh: five span planes, with results from the middle plane on the midspan stream surface.",
        "Each row is solved on its own; vane-rotor interaction is not modelled.",
    ),
}


def _case_record(case: BladeToBladeCase) -> JsonObject:
    prediction = case.prediction
    return {
        "stage_index": case.stage_index,
        "row_kind": case.row_kind,
        "frame": "absolute" if case.row_kind == "stator" else "rotor_relative",
        "pitch_m": case.pitch_m,
        "axial_chord_m": case.axial_chord_m,
        "inlet_total_pressure_pa": case.inlet_total_pressure_pa,
        "inlet_total_temperature_k": case.inlet_total_temperature_k,
        "inlet_mach": case.inlet_mach,
        "inlet_flow_angle_deg": case.inlet_flow_angle_deg,
        "exit_static_pressure_pa": case.exit_static_pressure_pa,
        "gamma": case.gamma,
        "molecular_weight_kg_kmol": case.molecular_weight_kg_kmol,
        "meanline_height_ratio": case.meanline_height_ratio,
        "meanline_prediction": {
            "exit_flow_angle_deg": prediction.exit_flow_angle_deg,
            "exit_mach": prediction.exit_mach,
            "isentropic_exit_mach": prediction.isentropic_exit_mach,
            "kacker_okapuu_loss_coefficient": prediction.loss_coefficient,
            "kacker_okapuu_loss_coefficient_without_secondary": prediction.profile_loss_coefficient,
            "kinetic_loss_coefficient": prediction.kinetic_loss_coefficient,
            "kinetic_loss_coefficient_without_secondary": prediction.profile_kinetic_loss_coefficient,
        },
    }


def _mesh_record(mesh: MeshResolution) -> JsonObject:
    return {
        "name": mesh.name,
        "blade_points": mesh.blade_points,
        "upstream_points": mesh.upstream_points,
        "downstream_points": mesh.downstream_points,
        "pitchwise_points": mesh.pitchwise_points,
    }


def _grid_record(grid: BladeToBladeResult, axial_chord_m: float) -> JsonObject:
    suction = result_suction_flow(grid, axial_chord_m)
    return {
        "mesh": _mesh_record(grid.run.mesh),
        "case_directory": str(grid.run.directory),
        "diverged": grid.diverged,
        "converged": grid.converged,
        "iterations": int(grid.performance.iterations[-1]),
        "loss_change_last_quarter": grid.loss_change,
        "mass_flow_imbalance": grid.mass_flow_imbalance,
        "node_count": grid.node_count,
        "inlet_mach": grid.inlet.mach,
        "inlet_flow_angle_deg": grid.inlet.flow_angle_deg,
        "loss_coefficient": grid.loss_coefficient,
        "kinetic_loss_coefficient": grid.kinetic_loss_coefficient,
        "exit_flow_angle_deg": grid.exit.flow_angle_deg,
        "exit_mach": grid.exit.mach,
        "isentropic_exit_mach": grid.isentropic_exit_mach,
        "inlet_total_pressure_pa": grid.stations["upstream"].total_pressure_pa,
        "exit_total_pressure_pa": grid.exit.total_pressure_pa,
        "exit_static_pressure_pa": grid.exit.static_pressure_pa,
        "maximum_y_plus": grid.maximum_y_plus,
        "mean_y_plus": grid.mean_y_plus,
        "suction_side_separated_fraction": suction.separated_fraction,
        "suction_side_separation_start_x_over_axial_chord": suction.separation_start,
        "suction_side_peak_isentropic_mach": suction.peak_mach,
        "suction_side_peak_mach_x_over_axial_chord": suction.peak_mach_position,
        "final_density_residual": float(grid.residuals.density[-1]),
        "final_energy_residual": float(grid.residuals.energy[-1]),
    }


def row_warnings(row: RowStudy) -> list[str]:
    warnings = []
    inlet_mach_difference = row.meanline_difference.inlet_mach
    if math.isfinite(inlet_mach_difference) and abs(inlet_mach_difference) > INLET_MACH_WARNING:
        warnings.append(
            f"CFD inlet Mach differs from the meanline by {inlet_mach_difference:+.3f}, so this row is not at its "
            f"design inlet condition (meanline blade-height ratio across the row {row.case.meanline_height_ratio:.2f})."
        )
    return warnings


def _row_record(row: RowStudy, plots: dict[str, Path]) -> JsonObject:
    sensitivity = row.mesh_sensitivity
    difference = row.meanline_difference
    return {
        "case": row.case.name,
        "inputs": _case_record(row.case),
        "grids": [_grid_record(grid, row.case.axial_chord_m) for grid in row.grids],
        "converged": row.converged,
        "warnings": row_warnings(row),
        "mesh_sensitivity_coarsest_to_finest": {
            "loss_coefficient": sensitivity.loss_coefficient,
            "exit_flow_angle_deg": sensitivity.exit_flow_angle_deg,
            "exit_mach": sensitivity.exit_mach,
        },
        "finest_cfd_minus_meanline": {
            "inlet_mach": difference.inlet_mach,
            "exit_flow_angle_deg": difference.exit_flow_angle_deg,
            "exit_mach": difference.exit_mach,
            "isentropic_exit_mach": difference.isentropic_exit_mach,
            "loss_coefficient_against_kacker_okapuu_without_secondary": difference.loss_coefficient,
            "kinetic_loss_coefficient_against_kacker_okapuu_without_secondary": difference.kinetic_loss_coefficient,
        },
        "plots": {name: str(path) for name, path in plots.items()},
        "surface_data": [str(surface_csv_path(row, grid)) for grid in row.grids],
    }


SURFACE_CSV_FIELDS = ("side", "x_over_axial_chord", "isentropic_mach", "static_pressure_pa", "y_plus", "skin_friction")


def surface_csv_path(row: RowStudy, grid: BladeToBladeResult) -> Path:
    return grid.run.directory.parent.parent / "data" / f"{row.case.name}_{grid.run.mesh.name}_surface.csv"


def write_surface_csv(row: RowStudy, grid: BladeToBladeResult) -> Path:
    """Suction- and pressure-side wall values from leading to trailing edge, for re-plotting in the report."""
    path = surface_csv_path(row, grid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(SURFACE_CSV_FIELDS)
        for side in grid.surface.sides(row.case.axial_chord_m):
            for values in zip(side.axial_fraction, side.isentropic_mach, side.static_pressure_pa, side.y_plus,
                              side.skin_friction):
                writer.writerow((side.name, *(f"{value:.6g}" for value in values)))
    return path


def cfd_report(study: CfdStudy, plots: dict[str, dict[str, Path]]) -> JsonObject:
    settings = study.settings
    return {
        "schema_version": CFD_REPORT_SCHEMA_VERSION,
        "solver": "ADS CFD Code Leo, blade-to-blade at midspan, Wilcox k-omega 98",
        "converged": study.converged,
        "settings": {
            "model": settings.model,
            "span_planes": span_planes(settings),
            "iterations": settings.iterations,
            "variable_gas_properties": settings.variable_gas_properties,
            "turbulence_intensity": settings.turbulence_intensity,
            "turbulence_length_scale_m": settings.turbulence_length_scale_m,
            "upstream_boundary_axial_chords": settings.upstream_boundary,
            "downstream_boundary_axial_chords": settings.downstream_boundary,
        },
        "meshes": [_mesh_record(mesh) for mesh in study.meshes],
        "diverged_runs": list(study.diverged_runs),
        "assumptions": [*MODEL_ASSUMPTIONS[settings.model], *COMMON_ASSUMPTIONS],
        "rows": [_row_record(row, plots[row.case.name]) for row in study.rows],
    }


def _finite_or_null(value: JsonValue) -> JsonValue:
    """The value with every non-finite number, as a diverged solve leaves, replaced by null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_or_null(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_null(item) for item in value]
    return value


def write_cfd_report(path: Path, study: CfdStudy, plots: dict[str, dict[str, Path]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = _finite_or_null(cfd_report(study, plots))
    serialized = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    path.write_text(f"{serialized}\n", encoding="utf-8")
    return path


def print_cfd_summary(study: CfdStudy) -> None:
    print(f"{'=' * 30} Midspan blade-to-blade CFD {'=' * 30}")
    header = (f"{'Row':<10}{'Mesh':<8}{'Conv.':>6}{'Nodes':>7}{'Inlet M':>9}{'Y':>9}{'xi':>9}"
              f"{'Exit angle':>12}{'Exit M':>9}{'M_is exit':>11}{'max y+':>9}")
    for row in study.rows:
        prediction = row.case.prediction
        print(header)
        for grid in row.grids:
            print(f"{row.case.name:<10}{grid.run.mesh.name:<8}{'yes' if grid.converged else 'no':>6}"
                  f"{grid.node_count:>7d}{grid.inlet.mach:>9.3f}{grid.loss_coefficient:>9.4f}"
                  f"{grid.kinetic_loss_coefficient:>9.4f}{grid.exit.flow_angle_deg:>12.2f}{grid.exit.mach:>9.3f}"
                  f"{grid.isentropic_exit_mach:>11.3f}{grid.maximum_y_plus:>9.2f}")
        print(f"{row.case.name:<10}{'meanln':<8}{'':>6}{'':>7}{row.case.inlet_mach:>9.3f}"
              f"{prediction.profile_loss_coefficient:>9.4f}{prediction.profile_kinetic_loss_coefficient:>9.4f}"
              f"{prediction.exit_flow_angle_deg:>12.2f}{prediction.exit_mach:>9.3f}"
              f"{prediction.isentropic_exit_mach:>11.3f}{'':>9}")
        print(f"  Meanline Y and xi exclude the secondary loss; with it: Y {prediction.loss_coefficient:.4f}, "
              f"xi {prediction.kinetic_loss_coefficient:.4f}")
        for warning in row_warnings(row):
            print(f"  Warning: {warning}")
        print()


def run_cfd_stage(solution: TurbineSolution, directory: Path, settings: SolverSettings = SolverSettings(),
                  meshes: Sequence[MeshResolution] = DEFAULT_MESHES, stage_count: int | None = None,
                  workers: int = DEFAULT_WORKERS, on_solve_complete: Callable[[int, int], None] | None = None) -> CfdStudy:
    """Solve the vane and rotor of the first stage_count stages (all when None) at midspan on every mesh and record the results."""
    cases = midspan_cases(solution, stage_count)
    study = run_study(cases, directory, meshes, settings, workers, on_solve_complete)
    plots = {row.case.name: write_row_plots(row, directory / "plots") for row in study.rows}
    for row in study.rows:
        for grid in row.grids:
            write_surface_csv(row, grid)
    report_path = write_cfd_report(directory / CFD_REPORT_NAME, study, plots)
    print_cfd_summary(study)
    print(f"CFD outputs: {report_path}")
    if study.diverged_runs:
        print(f"Diverged CFD runs (no usable result): {', '.join(study.diverged_runs)}")
    if not study.converged:
        print("One or more CFD cases did not settle; raise the iteration count before using the results")
    return study
