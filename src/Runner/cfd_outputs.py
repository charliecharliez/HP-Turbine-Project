"""Final pipeline step: midspan blade-to-blade CFD of a solved turbine, with its JSON record, plots and summary."""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

from Helpers.design_models import JsonObject, JsonValue
from Helpers.turbine_solver import TurbineSolution
from Pipeline.CFD.blade_to_blade import BladeToBladeCase, midspan_cases
from Pipeline.CFD.cfd_plots import write_row_plots
from Pipeline.CFD.cfd_study import DEFAULT_MESHES, DEFAULT_WORKERS, CfdStudy, RowStudy, run_study
from Pipeline.CFD.leo_files import MeshResolution, SolverSettings
from Pipeline.CFD.leo_results import BladeToBladeResult

CFD_REPORT_SCHEMA_VERSION = 1
CFD_REPORT_NAME = "cfd_report.json"
CFD_DIRECTORY_NAME = "cfd"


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


def _grid_record(grid: BladeToBladeResult) -> JsonObject:
    return {
        "mesh": _mesh_record(grid.run.mesh),
        "case_directory": str(grid.run.directory),
        "diverged": grid.diverged,
        "converged": grid.converged,
        "iterations": int(grid.performance.iterations[-1]),
        "loss_change_last_quarter": grid.loss_change,
        "mass_flow_imbalance": grid.mass_flow_imbalance,
        "loss_coefficient": grid.loss_coefficient,
        "exit_flow_angle_deg": grid.exit.flow_angle_deg,
        "exit_mach": grid.exit.mach,
        "isentropic_exit_mach": grid.isentropic_exit_mach,
        "inlet_total_pressure_pa": grid.stations["upstream"].total_pressure_pa,
        "exit_total_pressure_pa": grid.exit.total_pressure_pa,
        "exit_static_pressure_pa": grid.exit.static_pressure_pa,
        "maximum_y_plus": grid.maximum_y_plus,
        "mean_y_plus": grid.mean_y_plus,
        "final_density_residual": float(grid.residuals.density[-1]),
        "final_energy_residual": float(grid.residuals.energy[-1]),
    }


def _row_record(row: RowStudy, plots: dict[str, Path]) -> JsonObject:
    sensitivity = row.mesh_sensitivity
    difference = row.meanline_difference
    return {
        "case": row.case.name,
        "inputs": _case_record(row.case),
        "grids": [_grid_record(grid) for grid in row.grids],
        "converged": row.converged,
        "mesh_sensitivity_coarsest_to_finest": {
            "loss_coefficient": sensitivity.loss_coefficient,
            "exit_flow_angle_deg": sensitivity.exit_flow_angle_deg,
            "exit_mach": sensitivity.exit_mach,
        },
        "finest_cfd_minus_meanline": {
            "exit_flow_angle_deg": difference.exit_flow_angle_deg,
            "exit_mach": difference.exit_mach,
            "isentropic_exit_mach": difference.isentropic_exit_mach,
            "loss_coefficient_against_kacker_okapuu_without_secondary": difference.loss_coefficient,
        },
        "plots": {name: str(path) for name, path in plots.items()},
    }


def cfd_report(study: CfdStudy, plots: dict[str, dict[str, Path]]) -> JsonObject:
    settings = study.settings
    return {
        "schema_version": CFD_REPORT_SCHEMA_VERSION,
        "solver": "ADS CFD Code Leo, 2D blade-to-blade at midspan, Wilcox k-omega 98",
        "converged": study.converged,
        "settings": {
            "iterations": settings.iterations,
            "variable_gas_properties": settings.variable_gas_properties,
            "turbulence_intensity": settings.turbulence_intensity,
            "turbulence_length_scale_m": settings.turbulence_length_scale_m,
            "upstream_boundary_axial_chords": settings.upstream_boundary,
            "downstream_boundary_axial_chords": settings.downstream_boundary,
        },
        "meshes": [_mesh_record(mesh) for mesh in study.meshes],
        "diverged_runs": list(study.diverged_runs),
        "assumptions": [
            "Rotor solved as a stationary cascade with midspan relative inlet total conditions and flow angle.",
            "Constant radius: no centrifugal or Coriolis effects and no change of blade speed across the rotor.",
            "Constant stream-tube height in both rows; the meanline blade-height change across each row "
            "(meanline_height_ratio) is not modelled, so the CFD inlet Mach can differ from the meanline.",
            "Adiabatic, uncooled walls; no coolant ejection or tip clearance.",
            "Loss compared against the Kacker-Okapuu coefficient without its secondary-loss part.",
        ],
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
    header = (f"{'Row':<10}{'Mesh':<8}{'Conv.':>6}{'Y':>9}{'Exit angle':>12}{'Exit M':>9}"
              f"{'M_is exit':>11}{'max y+':>9}")
    for row in study.rows:
        prediction = row.case.prediction
        print(header)
        for grid in row.grids:
            print(f"{row.case.name:<10}{grid.run.mesh.name:<8}{'yes' if grid.converged else 'no':>6}"
                  f"{grid.loss_coefficient:>9.4f}{grid.exit.flow_angle_deg:>12.2f}{grid.exit.mach:>9.3f}"
                  f"{grid.isentropic_exit_mach:>11.3f}{grid.maximum_y_plus:>9.2f}")
        print(f"{row.case.name:<10}{'meanln':<8}{'':>6}{prediction.profile_loss_coefficient:>9.4f}"
              f"{prediction.exit_flow_angle_deg:>12.2f}{prediction.exit_mach:>9.3f}"
              f"{prediction.isentropic_exit_mach:>11.3f}{'':>9}")
        print(f"  Kacker-Okapuu Y with secondary loss: {prediction.loss_coefficient:.4f}")
        print()


def run_cfd_stage(solution: TurbineSolution, directory: Path, settings: SolverSettings = SolverSettings(),
                  meshes: Sequence[MeshResolution] = DEFAULT_MESHES, stage_count: int = 1,
                  workers: int = DEFAULT_WORKERS) -> CfdStudy:
    """Solve the vane and rotor of the first stage_count stages at midspan on every mesh and record the results."""
    cases = midspan_cases(solution, stage_count)
    study = run_study(cases, directory, meshes, settings, workers)
    plots = {row.case.name: write_row_plots(row, directory / "plots") for row in study.rows}
    report_path = write_cfd_report(directory / CFD_REPORT_NAME, study, plots)
    print_cfd_summary(study)
    print(f"CFD outputs: {report_path}")
    if study.diverged_runs:
        print(f"Diverged CFD runs (no usable result): {', '.join(study.diverged_runs)}")
    if not study.converged:
        print("One or more CFD cases did not settle; raise the iteration count before using the results")
    return study
