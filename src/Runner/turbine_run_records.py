from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from Constraints.boundary_conditions import boundary_conditions
from Helpers.design_models import JsonObject, JsonValue, RunRecord, RunStatus
from Helpers.stage_solver import Constraint, StageDesign, vortex_law_name
from Helpers.turbine_solver import TurbineDesign, TurbineSolution
from Helpers.cooling_penalty import CoolingPenalty, cooling_penalty_snapshot


def _warning_messages(values: object, context: str) -> list[str]:
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError(f"{context} must be an array of strings")
    return [f"{context}: {value}" for value in values]


def geometry_exports_succeeded(report_path: Path) -> bool:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    stages = report["stages"]
    if not isinstance(stages, list) or not stages:
        raise ValueError("Geometry report must contain at least one stage")
    return all(
        stage[row]["geometry_output"]["midspan_export_status"] == "written"
        for stage in stages
        for row in ("stator_row", "rotor_row")
    )


def turbine_report_warnings(report_path: Path) -> tuple[str, ...]:
    report: object = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("stages"), list):
        raise ValueError("Turbine report must contain a stages array")

    warnings: list[str] = []
    for stage_index, stage in enumerate(report["stages"], start=1):
        if not isinstance(stage, dict):
            raise ValueError(f"Turbine report stage {stage_index} must be an object")
        for row_name in ("stator", "rotor"):
            loss = stage.get(f"{row_name}_loss")
            row = stage.get(f"{row_name}_row")
            if not isinstance(loss, dict) or not isinstance(row, dict):
                raise ValueError(f"Turbine report stage {stage_index} is missing {row_name} data")
            warnings.extend(
                _warning_messages(
                    loss.get("chart_warnings"),
                    f"stage {stage_index} {row_name} loss chart",
                )
            )
            sections = row.get("sections")
            if not isinstance(sections, dict):
                raise ValueError(f"Turbine report stage {stage_index} {row_name} has no sections")
            for section_name, section in sections.items():
                if not isinstance(section, dict):
                    raise ValueError(
                        f"Turbine report stage {stage_index} {row_name} section {section_name} "
                        "must be an object"
                    )
                warnings.extend(
                    _warning_messages(
                        section.get("geometry_warnings"),
                        f"stage {stage_index} {row_name} {section_name} geometry",
                    )
                )
    return tuple(warnings)


def _stage_input_snapshot(stage: StageDesign) -> JsonObject:
    inputs = stage.inputs
    return {
        "degree_of_reaction": inputs.degree_of_reaction,
        "shaft_speed_rpm": inputs.N_shaft,
        "radius_2_m": inputs.radius_2,
        "radius_3_m": inputs.radius_3,
        "stator_exit_angle_deg": inputs.alpha_2,
        "rotor_exit_metal_angle_deg": inputs.beta_3,
        "stator_kinetic_loss_fraction": inputs.loss_kinetic_stator,
        "rotor_kinetic_loss_fraction": inputs.loss_kinetic_rotor,
        "vortex_law": vortex_law_name(stage.vortex_exponent),
        "stator_midspan_aspect_ratio": stage.stator.aspect_ratio,
        "stator_zweifel": stage.stator.zweifel,
        "rotor_midspan_aspect_ratio": stage.rotor.aspect_ratio,
        "rotor_zweifel": stage.rotor.zweifel,
        "cooled": stage.cooling is not None,
        "exit_flow_limits": {
            "max_absolute_exit_mach": stage.exit_flow_limits.max_absolute_exit_mach,
            "max_absolute_exit_swirl_m_s": stage.exit_flow_limits.max_absolute_exit_swirl_m_s,
        },
    }


def turbine_input_snapshot(
    design: TurbineDesign,
    configuration_path: Path | None,
) -> JsonObject:
    boundary = boundary_conditions.as_si()
    inlet = design.inlet
    return {
        "configuration_path": str(configuration_path) if configuration_path is not None else None,
        "boundary_conditions": {
            "inlet_total_pressure_pa": boundary.inlet_total_pressure_pa,
            "inlet_total_temperature_k": boundary.inlet_total_temperature_k,
            "main_mass_flow_kg_s": boundary.main_mass_flow_kg_s,
            "total_to_static_pressure_ratio": boundary.total_to_static_pressure_ratio,
            "coolant_total_pressure_pa": boundary.coolant_total_pressure_pa,
            "coolant_total_temperature_k": boundary.coolant_total_temperature_k,
            "rotor_tip_clearance_ratio": boundary.rotor_tip_clearance_ratio,
            "max_metal_temperature_k": boundary.max_metal_temperature_k,
            "max_mean_blade_speed_m_s": boundary.max_mean_blade_speed_m_s,
            "max_rotor_exit_an2_m2_rpm2": boundary.max_rotor_exit_an2_m2_rpm2,
        },
        "turbine_inlet": {
            "total_pressure_bar": inlet.P_0,
            "total_temperature_k": inlet.T_0,
            "mass_flow_kg_s": inlet.m_dot,
            "absolute_flow_angle_deg": inlet.alpha,
            "absolute_mach": inlet.mach,
        },
        "turbine_pressure_ratio": design.pressure_ratio,
        "expansion_shares": list(design.expansion_shares),
        "stages": [
            {
                "stage_index": index,
                **_stage_input_snapshot(stage),
            }
            for index, stage in enumerate(design.stages, start=1)
        ],
    }


def _constraint_snapshot(constraint: Constraint, scope: str) -> JsonObject:
    return {
        "scope": scope,
        "name": constraint.name,
        "value": constraint.value,
        "limit": constraint.limit,
        "direction": "upper" if constraint.is_upper_limit else "lower",
        "passed": constraint.satisfied,
    }


def _solution_snapshot(
    solution: TurbineSolution,
    output_directory: Path,
    geometry_exports_succeeded: bool | None,
    cooling_penalty: CoolingPenalty | None,
) -> JsonObject:
    constraints: list[JsonValue] = [
        _constraint_snapshot(constraint, f"stage_{stage_index}")
        for stage_index, stage in enumerate(solution.stages, start=1)
        for constraint in stage.constraints
    ]
    constraints.extend(
        _constraint_snapshot(constraint, "rig")
        for constraint in solution.rig_constraints
    )
    performance = solution.performance
    return {
        "stage_count": len(solution.stages),
        "converged": solution.converged,
        "feasible": solution.feasible,
        "geometry_exports_succeeded": geometry_exports_succeeded,
        "performance": {
            "specific_work_j_kg": performance.specific_work,
            "power_w": performance.power_w,
            "total_to_total_efficiency": performance.total_to_total,
            "total_to_static_efficiency": performance.total_to_static,
            "exit_kinetic_energy_j_kg": performance.exit_kinetic_energy_j_kg,
            "exit_swirl_kinetic_energy_j_kg": performance.exit_swirl_kinetic_energy_j_kg,
            "work_shares": list(performance.work_shares),
        },
        "constraints": constraints,
        "cooling_penalty": cooling_penalty_snapshot(cooling_penalty) if cooling_penalty is not None else None,
        "outputs": {
            "turbine_report_json": str(output_directory / "turbine_report.json"),
            "turbine_report_csv": str(output_directory / "turbine_report.csv"),
        },
    }


def turbine_run_record(
    design: TurbineDesign,
    configuration_path: Path | None,
    output_directory: Path,
    status: RunStatus,
    converged: bool | None,
    solution: TurbineSolution | None = None,
    geometry_exports_succeeded: bool | None = None,
    reported_warnings: tuple[str, ...] = (),
    error: str | None = None,
    cooling_penalty: CoolingPenalty | None = None,
) -> RunRecord:
    result = (
        _solution_snapshot(solution, output_directory, geometry_exports_succeeded, cooling_penalty)
        if solution is not None
        else None
    )
    cooled = all(stage.cooling is not None for stage in design.stages)
    cooling_assumption = (
        "Turbine performance and feasibility include coolant sized by the m* method with film cooling, its heat "
        "pickup, Hartsel mixing loss and rotor pumping work."
        if cooled else "Turbine performance and feasibility use the uncooled design model."
    )
    cooling_warning = (
        "Coolant demand uses a flat-plate gas-side heat-transfer coefficient and airfoil wetted area only; "
        "endwalls, leakage and disc purge flows are excluded."
        if cooled else "Cooling and metal-temperature feasibility are not assessed."
    )
    return RunRecord(
        run_id=str(uuid4()),
        schema_version=1,
        input_snapshot=turbine_input_snapshot(design, configuration_path),
        assumptions=(
            "Air properties use the current CoolProp-backed model.",
            cooling_assumption,
            "Feasibility includes only the implemented stage, coolant supply and first-rotor hub-to-tip checks.",
        ),
        warnings=(
            cooling_warning,
            "Required two-dimensional CFD validation is not included.",
            "The AMBRA proposal is deferred; first-rotor hub-to-tip checks are limited rig checks.",
        ) + reported_warnings,
        status=status,
        converged=converged,
        result=result,
        error=error,
    )
