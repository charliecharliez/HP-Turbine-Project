from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path

from Helpers.design_models import JsonObject, JsonValue
from Helpers.turbine_reporting import (
    AnnulusReport,
    StageReport,
    StationReport,
    VelocityReport,
    build_stage_reports,
    build_spanwise_triangle_reports,
    spanwise_triangle_snapshot,
)
from Helpers.stage_solver import (
    Constraint,
    GeometryLossClosure,
    RowGeometryLossClosure,
    StageSolution,
    VortexLawCandidate,
    VortexLawComparison,
    compare_vortex_laws,
    cooling_note,
    vortex_law_name,
)
from Helpers.turbine_solver import TurbineSolution
from Helpers.cooling_penalty import RowCoolantLedger, row_coolant_snapshot
from Pipeline.Airfoil.airfoil import AirfoilSide, BladeRow, BladeSection
from Pipeline.Airfoil.geometry_validation import PROFILE_POINTS_PER_SIDE, TRAILING_EDGE_ARC_POINTS, SectionGeometry
from Runner.geometry_outputs import RowGeometry, evaluate_row_geometry, write_geometry_outputs
from Pipeline.Losses.losses_solver import (
    MachAssessment,
    RowLoss,
    StageLossBreakdown,
    SpanLossProxy,
    SpanTransonicAssessment,
    TransonicAssessment,
    classify_mach,
    stage_loss_breakdown,
)

RUNS_DIRECTORY = Path(__file__).resolve().parents[2] / "runs"
CSV_FIELDS = (
    "stage_index",
    "station_index",
    "station_id",
    "location",
    "static_pressure_pa",
    "static_temperature_k",
    "hub_radius_m",
    "tip_radius_m",
    "hub_diameter_m",
    "tip_diameter_m",
    "blade_height_m",
    "annulus_area_m2",
    "blade_speed_m_s",
    "absolute_axial_velocity_m_s",
    "absolute_tangential_velocity_m_s",
    "absolute_speed_m_s",
    "absolute_flow_angle_deg",
    "absolute_mach",
    "relative_axial_velocity_m_s",
    "relative_tangential_velocity_m_s",
    "relative_speed_m_s",
    "relative_flow_angle_deg",
    "relative_mach",
    "vortex_law_suggested",
    "vortex_law_selected",
    "span_hub_absolute_mach",
    "span_midspan_absolute_mach",
    "span_tip_absolute_mach",
    "span_hub_relative_mach",
    "span_midspan_relative_mach",
    "span_tip_relative_mach",
    "span_hub_static_temperature_k",
    "span_midspan_static_temperature_k",
    "span_tip_static_temperature_k",
    "span_hub_radius_m",
    "span_midspan_radius_m",
    "span_tip_radius_m",
    "span_hub_blade_speed_m_s",
    "span_midspan_blade_speed_m_s",
    "span_tip_blade_speed_m_s",
    "span_hub_absolute_axial_velocity_m_s",
    "span_midspan_absolute_axial_velocity_m_s",
    "span_tip_absolute_axial_velocity_m_s",
    "span_hub_absolute_tangential_velocity_m_s",
    "span_midspan_absolute_tangential_velocity_m_s",
    "span_tip_absolute_tangential_velocity_m_s",
    "span_hub_absolute_speed_m_s",
    "span_midspan_absolute_speed_m_s",
    "span_tip_absolute_speed_m_s",
    "span_hub_absolute_flow_angle_deg",
    "span_midspan_absolute_flow_angle_deg",
    "span_tip_absolute_flow_angle_deg",
    "span_hub_relative_axial_velocity_m_s",
    "span_midspan_relative_axial_velocity_m_s",
    "span_tip_relative_axial_velocity_m_s",
    "span_hub_relative_tangential_velocity_m_s",
    "span_midspan_relative_tangential_velocity_m_s",
    "span_tip_relative_tangential_velocity_m_s",
    "span_hub_relative_speed_m_s",
    "span_midspan_relative_speed_m_s",
    "span_tip_relative_speed_m_s",
    "span_hub_relative_flow_angle_deg",
    "span_midspan_relative_flow_angle_deg",
    "span_tip_relative_flow_angle_deg",
    "span_hub_work_j_kg",
    "span_midspan_work_j_kg",
    "span_tip_work_j_kg",
    "span_hub_degree_of_reaction",
    "span_midspan_degree_of_reaction",
    "span_tip_degree_of_reaction",
    "span_hub_reaction_satisfied",
    "span_consistency_converged",
    "span_finite_state_values",
    "span_station_2_mass_flow_residual_kg_s",
    "span_station_3_mass_flow_residual_kg_s",
    "span_rotor_work_residual_j_kg",
)


def _annulus_snapshot(annulus: AnnulusReport) -> JsonObject:
    return {
        "hub_radius_m": annulus.hub_radius_m,
        "tip_radius_m": annulus.tip_radius_m,
        "hub_diameter_m": annulus.hub_diameter_m,
        "tip_diameter_m": annulus.tip_diameter_m,
        "blade_height_m": annulus.blade_height_m,
        "area_m2": annulus.area_m2,
    }


def _velocity_snapshot(velocity: VelocityReport) -> JsonObject:
    return {
        "axial_velocity_m_s": velocity.axial_velocity_m_s,
        "tangential_velocity_m_s": velocity.tangential_velocity_m_s,
        "speed_m_s": velocity.speed_m_s,
        "flow_angle_deg": velocity.flow_angle_deg,
        "mach": velocity.mach,
    }


def _station_snapshot(station: StationReport) -> JsonObject:
    return {
        "station_index": station.station_index,
        "station_id": station.station_id,
        "location": station.location,
        "static_pressure_pa": station.static_pressure_pa,
        "static_temperature_k": station.static_temperature_k,
        "annulus": _annulus_snapshot(station.annulus),
        "blade_speed_m_s": station.blade_speed_m_s,
        "absolute_velocity": _velocity_snapshot(station.absolute_velocity),
        "relative_velocity": _velocity_snapshot(station.relative_velocity),
    }


def _constraint_snapshot(constraint: Constraint, scope: str) -> JsonObject:
    return {
        "scope": scope,
        "name": constraint.name,
        "value": constraint.value,
        "limit": constraint.limit,
        "is_upper_limit": constraint.is_upper_limit,
        "satisfied": constraint.satisfied,
    }


def _hub_reaction_constraint(stage: StageSolution) -> Constraint:
    matches = tuple(
        constraint for constraint in stage.constraints if constraint.name == "Hub degree of reaction"
    )
    if len(matches) != 1:
        raise ValueError("Expected exactly one hub degree of reaction constraint")
    return matches[0]


def _row_snapshot(row: BladeRow, geometry: RowGeometry) -> JsonObject:
    return {
        "blade_count": row.blade_count,
        "height_m": row.height,
        "midspan_chord_m": row.midspan.chord,
        "midspan_axial_chord_m": row.midspan.axial_chord,
        "target_midspan_aspect_ratio": row.target_aspect_ratio,
        "target_zweifel": row.target_zweifel,
        "target_midspan_pitch_m": row.target_midspan_pitch,
        "target_midspan_pitch_chord": row.target_midspan_pitch_chord,
        "actual_midspan_pitch_m": row.midspan.pitch,
        "actual_midspan_pitch_chord": row.midspan.pitch_chord,
        "midspan_pitch_rounding_error": row.midpoint_pitch_rounding_error,
        "angle_assumptions": {
            "inlet_incidence_deg": 0.0,
            "exit_metal_angle_basis": "matched to exit flow through throat geometry",
            "stagger_basis": "Kacker-Okapuu chart",
        },
        "geometry_output": {
            "midspan_csv": geometry.csv_filename,
            "plot_png": geometry.plot_filename,
            "channel_plot_png": geometry.channel_plot_filename,
            "midspan_export_status": (
                "written" if geometry.csv_filename is not None
                else "blocked" if not geometry.sections["midspan"].passed
                else "not_written"
            ),
            "limitations": [
                "Checks apply to sampled 2D sections and do not establish continuous-curve or spanwise validity.",
                "Geometry checks do not establish aerodynamic or manufacturing feasibility.",
            ],
        },
        "sections": {
            name: _blade_section_snapshot(section, geometry.sections[name])
            for name, section in row.sections.items()
        },
    }


def _blade_section_snapshot(section: BladeSection, geometry: SectionGeometry) -> JsonObject:
    camberline = section.airfoil.camberline
    return {
        "span_fraction": section.flow.span_fraction,
        "radius_m": section.flow.radius,
        "axial_chord_m": section.axial_chord,
        "pitch_m": section.pitch,
        "inlet_flow_angle_deg": section.flow.inlet_angle,
        "inlet_metal_angle_deg": camberline.inlet_metal_angle,
        "incidence_metal_minus_flow_deg": section.incidence,
        "exit_flow_angle_deg": section.flow.exit_angle,
        "exit_metal_angle_deg": camberline.exit_metal_angle,
        "deviation_metal_minus_flow_deg": section.deviation,
        "stagger_deg": section.stagger,
        "throat_m": section.throat,
        "throat_pitch": section.throat_pitch,
        "trailing_edge_thickness_m": section.trailing_edge_thickness,
        "trailing_edge_throat": section.trailing_edge_throat,
        "geometry_warnings": list(section.geometry_warnings),
        "geometry_validation": {
            "passed": geometry.passed,
            "checks": [
                {
                    "name": check.name,
                    "passed": check.passed,
                    "value": check.value,
                    "tolerance": check.tolerance,
                    "detail": check.detail,
                }
                for check in geometry.checks
            ],
        },
        "profile": {
            "coordinate_frame": {
                "origin": "leading_edge",
                "x_axis": "axial",
                "y_axis": "tangential_positive_with_shaft_rotation",
                "length_unit": "axial_chords",
            },
            "parameters": {
                "camberline": {
                    "axial_chord": camberline.axial_chord,
                    "stagger_deg": camberline.stagger,
                    "inlet_metal_angle_deg": camberline.inlet_metal_angle,
                    "exit_metal_angle_deg": camberline.exit_metal_angle,
                },
                "leading_edge_radius_axial_chords": section.airfoil.le_radius,
                "trailing_edge_diameter_axial_chords": section.airfoil.te_diam,
                "suction_side": _airfoil_side_snapshot(section.airfoil.suction),
                "pressure_side": _airfoil_side_snapshot(section.airfoil.pressure),
            },
            "sampling": {
                "points_per_side": PROFILE_POINTS_PER_SIDE,
                "trailing_edge_arc_samples": TRAILING_EDGE_ARC_POINTS,
            },
            "coordinates_axial_chords": [
                [_finite_or_none(float(value)) for value in point]
                for point in geometry.coordinates
            ],
        },
    }


def _airfoil_side_snapshot(side: AirfoilSide) -> JsonObject:
    return {
        "alpha_deg": side.alpha,
        "epsilon_deg": side.epsilon,
        "alpha_chord_ratio": side.alpha_chord_ratio,
        "epsilon_chord_ratio": side.epsilon_chord_ratio,
        "line_start_chord_ratio": side.line_start_chord_ratio,
        "interior_points": [
            {
                "chord_ratio": point.chord_ratio,
                "offset_axial_chords": point.offset,
            }
            for point in side.interior_points
        ],
    }


def _row_loss_snapshot(loss: RowLoss) -> JsonObject:
    components: dict[str, JsonValue] = {
        name: value
        for name, value in loss.incremental_pressure_components
    }
    components["coolant_mixing"] = loss.coolant_mixing
    return {
        "row_kind": loss.kind,
        "pressure_loss_components": components,
        "profile_final": loss.profile,
        "pressure_loss_total": loss.total,
        "incremental_pressure_total": loss.incremental_pressure_total,
        "accounting_residual": loss.accounting_residual,
        "kinetic_loss": loss.kinetic_loss,
        "tip_efficiency_debit": loss.tip_efficiency_debit,
        "mach_correction": loss.mach_correction,
        "reynolds_correction": loss.reynolds_correction,
        "supersonic_correction": loss.supersonic_correction,
        "chart_warnings": list(loss.chart_warnings),
        "coolant_mixing_status": "uncooled" if loss.coolant_mixing is None else "hartsel",
    }


def _row_geometry_closure_snapshot(row_closure: RowGeometryLossClosure) -> JsonObject:
    return {
        "row_kind": row_closure.row_kind,
        "blade_count": row_closure.blade_count,
        "target_midspan_pitch_m": row_closure.target_midspan_pitch_m,
        "actual_midspan_pitch_m": row_closure.actual_midspan_pitch_m,
        "midpoint_pitch_rounding_error": row_closure.midpoint_pitch_rounding_error,
        "passed": row_closure.passed,
        "checks": [
            {
                "name": check.name,
                "loss_value": check.loss_value,
                "generated_value": check.generated_value,
                "residual": check.residual,
                "tolerance": check.tolerance,
                "passed": check.passed,
            }
            for check in row_closure.checks
        ],
    }


def _geometry_loss_closure_snapshot(closure: GeometryLossClosure) -> JsonObject:
    return {
        "converged": closure.converged,
        "stator": _row_geometry_closure_snapshot(closure.stator),
        "rotor": _row_geometry_closure_snapshot(closure.rotor),
        "limitations": [
            "Midspan-only loss geometry closure.",
            "Continuous curves, hub and tip loss packages, manufacturing and CFD remain outside G06.",
        ],
    }


def _stage_loss_breakdown_snapshot(breakdown: StageLossBreakdown) -> JsonObject:
    return {
        "stator_pressure_loss_total": breakdown.stator_pressure_loss_total,
        "rotor_pressure_loss_total": breakdown.rotor_pressure_loss_total,
        "pressure_loss_total": breakdown.pressure_loss_total,
        "component_totals": {
            name: value
            for name, value in breakdown.component_totals
        },
        "accounting_residual": breakdown.accounting_residual,
        "kinetic_loss_sum": breakdown.kinetic_loss_sum,
        "tip_efficiency_debit": breakdown.tip_efficiency_debit,
    }


def _mach_assessment_snapshot(mach: MachAssessment) -> JsonObject:
    return {
        "station_id": mach.station_id,
        "frame": mach.frame,
        "mach": mach.mach,
        "regime": mach.regime,
        "source": mach.source,
    }


def _span_loss_proxy_snapshot(proxy: SpanLossProxy) -> JsonObject:
    return {
        "row_kind": proxy.row_kind,
        "span_location": proxy.span_location,
        "source": "preliminary_spanwise_proxy",
        "loss": _row_loss_snapshot(proxy.loss),
    }


def _span_assessment_snapshot(span: SpanTransonicAssessment) -> JsonObject:
    return {
        "span_location": span.span_location,
        "span_fraction": span.span_fraction,
        "mach_values": [
            _mach_assessment_snapshot(mach)
            for mach in span.mach_values
        ],
        "stator_proxy": _span_loss_proxy_snapshot(span.stator_proxy),
        "rotor_proxy": _span_loss_proxy_snapshot(span.rotor_proxy),
    }


def _transonic_assessment_snapshot(assessment: TransonicAssessment) -> JsonObject:
    return {
        "stage_index": assessment.stage_index,
        "spans": [
            _span_assessment_snapshot(span)
            for span in assessment.spans
        ],
        "limitations": (
            "Kacker-Okapuu is empirical and does not resolve trailing-edge shock geometry.",
            "Span proxies use midspan geometry until validated span geometry is available.",
            "Proxy losses are not fed back into the meanline.",
        ),
    }


def _finite_or_none(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _vortex_candidate_snapshot(candidate: VortexLawCandidate) -> JsonObject:
    return {
        "name": candidate.option.name,
        "exponent": candidate.option.exponent,
        "status": candidate.status,
        "hub_degree_of_reaction": _finite_or_none(candidate.hub_degree_of_reaction),
        "minimum_degree_of_reaction": _finite_or_none(candidate.minimum_degree_of_reaction),
        "maximum_degree_of_reaction": _finite_or_none(candidate.maximum_degree_of_reaction),
        "maximum_absolute_mach": _finite_or_none(candidate.maximum_absolute_mach),
        "maximum_relative_mach": _finite_or_none(candidate.maximum_relative_mach),
        "minimum_specific_work_j_kg": _finite_or_none(candidate.minimum_specific_work_j_kg),
        "maximum_specific_work_j_kg": _finite_or_none(candidate.maximum_specific_work_j_kg),
        "work_spread_j_kg": _finite_or_none(candidate.work_spread_j_kg),
        "chart_covered": candidate.chart_covered,
        "constraints": [
            _constraint_snapshot(constraint, "vortex_law")
            for constraint in candidate.constraints
        ],
        "error": candidate.error,
    }


def _vortex_law_comparison_snapshot(
    comparison: VortexLawComparison,
    selected_exponent: float | None,
) -> JsonObject:
    return {
        "candidates": [
            _vortex_candidate_snapshot(candidate)
            for candidate in comparison.candidates
        ],
        "suggested_law": (
            comparison.selected.option.name
            if comparison.selected is not None
            else None
        ),
        "selected_law": vortex_law_name(selected_exponent),
        "selection_policy": comparison.selection_policy,
        "limitations": list(comparison.limitations),
    }


def _span_profile_snapshot(stage: StageSolution) -> JsonObject:
    profiles: dict[str, JsonValue] = {}
    triangle_reports = build_spanwise_triangle_reports(stage)
    for name, position in (
        ("hub", stage.final.spanwise_flow.hub),
        ("midspan", stage.final.spanwise_flow.midspan),
        ("tip", stage.final.spanwise_flow.tip),
    ):
        stator_triangle = next(
            report
            for report in triangle_reports
            if report.span_name == name and report.station_index == 2
        )
        rotor_triangle = next(
            report
            for report in triangle_reports
            if report.span_name == name and report.station_index == 3
        )
        profiles[name] = {
            "span_fraction": position.span_fraction,
            "specific_work_j_kg": position.specific_work,
            "degree_of_reaction": position.degree_of_reaction,
            "stator_exit": {
                "radius_m": position.stator_exit.radius,
                "absolute_mach": position.stator_exit.mach,
                "absolute_mach_regime": classify_mach(position.stator_exit.mach),
                "relative_mach": position.stator_exit.relative_mach,
                "relative_mach_regime": classify_mach(position.stator_exit.relative_mach),
                "static_temperature_k": position.stator_exit.static_temperature,
                "velocity_triangle": spanwise_triangle_snapshot(stator_triangle),
            },
            "rotor_exit": {
                "radius_m": position.rotor_exit.radius,
                "absolute_mach": position.rotor_exit.mach,
                "absolute_mach_regime": classify_mach(position.rotor_exit.mach),
                "relative_mach": position.rotor_exit.relative_mach,
                "relative_mach_regime": classify_mach(position.rotor_exit.relative_mach),
                "static_temperature_k": position.rotor_exit.static_temperature,
                "velocity_triangle": spanwise_triangle_snapshot(rotor_triangle),
            },
        }
    hub_constraint = _hub_reaction_constraint(stage)
    return {
        "selected_law": vortex_law_name(stage.design.vortex_exponent),
        "positions": profiles,
        "hub_reaction_check": _constraint_snapshot(hub_constraint, f"stage_{stage.design.stage_index}"),
        "consistency": {
            "converged": stage.final.spanwise_consistency.converged,
            "affects_feasibility": False,
            "finite_state_values": stage.final.spanwise_consistency.finite_state_values,
            "mass_flow_residual_kg_s": stage.final.spanwise_consistency.mass_flow_residual_kg_s,
            "mean_pressure_anchor_residual_bar": stage.final.spanwise_consistency.mean_pressure_anchor_residual_bar,
            "mean_swirl_anchor_residual_m_s": stage.final.spanwise_consistency.mean_swirl_anchor_residual_m_s,
            "rotor_work_residual_j_kg": stage.final.spanwise_consistency.rotor_work_residual_j_kg,
        },
    }


def _stage_comparison_snapshot(
    stage: StageSolution,
    stage_index: int,
    solution: TurbineSolution,
    geometry_records: dict[tuple[int, str], RowGeometry] | None = None,
) -> JsonObject:
    final = stage.final
    meanline = final.meanline
    constraints: list[JsonValue] = [
        _constraint_snapshot(constraint, f"stage_{stage_index}")
        for constraint in stage.constraints
    ]
    return {
        "stage_index": stage_index,
        "shaft_speed_rpm": final.inputs.N_shaft,
        "pressure_ratio": final.inputs.pressure_ratio,
        "degree_of_reaction": final.inputs.degree_of_reaction,
        "radius_2_m": final.inputs.radius_2,
        "radius_3_m": final.inputs.radius_3,
        "stator_exit_angle_deg": final.inputs.alpha_2,
        "rotor_exit_metal_angle_deg": final.inputs.beta_3,
        "stator_kinetic_loss_fraction": final.inputs.loss_kinetic_stator,
        "rotor_kinetic_loss_fraction": final.inputs.loss_kinetic_rotor,
        "flow_coefficient": meanline.flow_coefficient,
        "loading_coefficient": meanline.stage_loading,
        "specific_work_j_kg": stage.efficiency.specific_work,
        "work_share": solution.performance.work_shares[stage_index - 1],
        "expansion_share": solution.design.expansion_shares[stage_index - 1],
        "total_to_total_efficiency": stage.efficiency.total_to_total,
        "total_to_static_efficiency": stage.efficiency.total_to_static,
        "iteration_count": len(stage.evaluations),
        "converged": stage.converged,
        "feasible": stage.feasible,
        "geometry_loss_closure": _geometry_loss_closure_snapshot(final.geometry_loss_closure),
        "stator_row": _row_snapshot(
            final.stator, geometry_records[(stage_index, "stator")]
            if geometry_records is not None else evaluate_row_geometry(final.stator)
        ),
        "rotor_row": _row_snapshot(
            final.rotor, geometry_records[(stage_index, "rotor")]
            if geometry_records is not None else evaluate_row_geometry(final.rotor)
        ),
        "stator_loss": _row_loss_snapshot(final.stator_loss),
        "rotor_loss": _row_loss_snapshot(final.rotor_loss),
        "stage_loss_breakdown": _stage_loss_breakdown_snapshot(
            stage_loss_breakdown(final.stator_loss, final.rotor_loss)
        ),
        "transonic_assessment": _transonic_assessment_snapshot(final.transonic_assessment),
        "vortex_law_comparison": _vortex_law_comparison_snapshot(
            compare_vortex_laws(stage),
            stage.design.vortex_exponent,
        ),
        "spanwise_profile": _span_profile_snapshot(stage),
        "cooling": _stage_cooling_snapshot(stage, stage_index),
        "constraints": constraints,
    }


def _stage_cooling_snapshot(stage: StageSolution, stage_index: int) -> JsonObject | None:
    final = stage.final
    if final.stator_cooling is None or final.rotor_cooling is None:
        return None
    if final.stator_mixing is None or final.rotor_mixing is None:
        return None
    coolant = final.meanline.coolant
    return {
        "vane_heat_pickup_j_kg": coolant.vane_heat_pickup,
        "rotor_heat_pickup_j_kg": coolant.rotor_heat_pickup,
        "rotor_ejection_relative_swirl_m_s": coolant.rotor_ejection_relative_swirl,
        "rotor_coolant_pumping_work_j_kg": final.meanline.rotor_coolant_pumping_work,
        "rows": [
            row_coolant_snapshot(RowCoolantLedger(stage_index, final.stator_cooling, final.stator_mixing)),
            row_coolant_snapshot(RowCoolantLedger(stage_index, final.rotor_cooling, final.rotor_mixing)),
        ],
    }


def _comparison_snapshot(
    solution: TurbineSolution,
    geometry_records: dict[tuple[int, str], RowGeometry] | None = None,
) -> JsonObject:
    stages: list[JsonValue] = [
        _stage_comparison_snapshot(stage, index, solution, geometry_records)
        for index, stage in enumerate(solution.stages, start=1)
    ]
    constraints: list[JsonValue] = [
        _constraint_snapshot(constraint, f"stage_{index}")
        for index, stage in enumerate(solution.stages, start=1)
        for constraint in stage.constraints
    ]
    constraints.extend(
        _constraint_snapshot(constraint, "rig")
        for constraint in solution.rig_constraints
    )
    inlet = solution.design.inlet
    return {
        "stage_count": len(solution.stages),
        "converged": solution.converged,
        "feasible": solution.feasible,
        "operating_conditions": {
            "inlet_total_pressure_bar": inlet.P_0,
            "inlet_total_temperature_k": inlet.T_0,
            "mass_flow_kg_s": inlet.m_dot,
            "total_to_static_pressure_ratio": solution.design.pressure_ratio,
        },
        "performance": {
            "specific_work_j_kg": solution.performance.specific_work,
            "power_w": solution.performance.power_w,
            "total_to_total_efficiency": solution.performance.total_to_total,
            "total_to_static_efficiency": solution.performance.total_to_static,
            "exit_kinetic_energy_j_kg": solution.performance.exit_kinetic_energy_j_kg,
            "exit_swirl_kinetic_energy_j_kg": solution.performance.exit_swirl_kinetic_energy_j_kg,
        },
        "expansion_shares": list(solution.design.expansion_shares),
        "work_shares": list(solution.performance.work_shares),
        "stages": stages,
        "constraints": constraints,
        "comparison_notes": {
            "weight_and_length": (
                "Additional stages add stator and rotor rows and may affect mass and flow-path length. "
                "No validated total mass or axial-length model is applied."
            ),
            "cooling_and_metal_temperature": cooling_note(solution.design.stages),
            "automatic_stage_count_selection": "Not performed; compare separate run outputs.",
        },
    }


def _snapshot_for_solution(
    solution: TurbineSolution,
    stage_reports: Sequence[StageReport],
    geometry_records: dict[tuple[int, str], RowGeometry] | None = None,
) -> JsonObject:
    comparison = _comparison_snapshot(solution, geometry_records)
    comparison_stages = comparison.pop("stages")
    if not isinstance(comparison_stages, list):
        raise ValueError("stage comparison records must be a JSON array")
    if len(comparison_stages) != len(stage_reports):
        raise ValueError("stage comparison and station report counts do not match")
    stages: list[JsonValue] = []
    for comparison_stage, report in zip(comparison_stages, stage_reports):
        if not isinstance(comparison_stage, dict):
            raise ValueError("stage comparison record must be a JSON object")
        stages.append({
            **comparison_stage,
            "stations": [_station_snapshot(station) for station in report.stations],
        })
    return {
        "schema_version": 3,
        "velocity_sign_convention": {
            "axial_positive": "downstream",
            "tangential_positive": "shaft_rotation",
            "absolute_frame": "C",
            "relative_frame": "W",
        },
        **comparison,
        "stages": stages,
    }


def turbine_report_snapshot(solution: TurbineSolution) -> JsonObject:
    return _snapshot_for_solution(solution, build_stage_reports(solution.stages))


def _station_csv_row(
    station: StationReport,
    stage_solution: StageSolution,
) -> dict[str, str | int | float]:
    annulus = station.annulus
    absolute = station.absolute_velocity
    relative = station.relative_velocity
    comparison = compare_vortex_laws(stage_solution)
    suggested_law = comparison.selected.option.name if comparison.selected is not None else ""
    selected_law = vortex_law_name(stage_solution.design.vortex_exponent) or ""
    flow = stage_solution.final.spanwise_flow
    hub, midspan, tip = flow.hub, flow.midspan, flow.tip
    if station.station_index == 2:
        hub_state, mid_state, tip_state = hub.stator_exit, midspan.stator_exit, tip.stator_exit
    elif station.station_index == 3:
        hub_state, mid_state, tip_state = hub.rotor_exit, midspan.rotor_exit, tip.rotor_exit
    else:
        raise ValueError(f"Unsupported spanwise station: {station.station_index}")
    triangle_reports = {
        report.span_name: report
        for report in build_spanwise_triangle_reports(stage_solution)
        if report.station_index == station.station_index
    }
    hub_reaction_satisfied = _hub_reaction_constraint(stage_solution).satisfied
    consistency = stage_solution.final.spanwise_consistency
    return {
        "stage_index": station.stage_index,
        "station_index": station.station_index,
        "station_id": station.station_id,
        "location": station.location,
        "static_pressure_pa": station.static_pressure_pa,
        "static_temperature_k": station.static_temperature_k,
        "hub_radius_m": annulus.hub_radius_m,
        "tip_radius_m": annulus.tip_radius_m,
        "hub_diameter_m": annulus.hub_diameter_m,
        "tip_diameter_m": annulus.tip_diameter_m,
        "blade_height_m": annulus.blade_height_m,
        "annulus_area_m2": annulus.area_m2,
        "blade_speed_m_s": station.blade_speed_m_s,
        "absolute_axial_velocity_m_s": absolute.axial_velocity_m_s,
        "absolute_tangential_velocity_m_s": absolute.tangential_velocity_m_s,
        "absolute_speed_m_s": absolute.speed_m_s,
        "absolute_flow_angle_deg": absolute.flow_angle_deg,
        "absolute_mach": absolute.mach,
        "relative_axial_velocity_m_s": relative.axial_velocity_m_s,
        "relative_tangential_velocity_m_s": relative.tangential_velocity_m_s,
        "relative_speed_m_s": relative.speed_m_s,
        "relative_flow_angle_deg": relative.flow_angle_deg,
        "relative_mach": relative.mach,
        "vortex_law_suggested": suggested_law,
        "vortex_law_selected": selected_law,
        "span_hub_absolute_mach": hub_state.mach,
        "span_midspan_absolute_mach": mid_state.mach,
        "span_tip_absolute_mach": tip_state.mach,
        "span_hub_relative_mach": hub_state.relative_mach,
        "span_midspan_relative_mach": mid_state.relative_mach,
        "span_tip_relative_mach": tip_state.relative_mach,
        "span_hub_static_temperature_k": hub_state.static_temperature,
        "span_midspan_static_temperature_k": mid_state.static_temperature,
        "span_tip_static_temperature_k": tip_state.static_temperature,
        "span_hub_radius_m": triangle_reports["hub"].radius_m,
        "span_midspan_radius_m": triangle_reports["midspan"].radius_m,
        "span_tip_radius_m": triangle_reports["tip"].radius_m,
        "span_hub_blade_speed_m_s": triangle_reports["hub"].blade_speed_m_s,
        "span_midspan_blade_speed_m_s": triangle_reports["midspan"].blade_speed_m_s,
        "span_tip_blade_speed_m_s": triangle_reports["tip"].blade_speed_m_s,
        "span_hub_absolute_axial_velocity_m_s": triangle_reports["hub"].absolute_axial_velocity_m_s,
        "span_midspan_absolute_axial_velocity_m_s": triangle_reports["midspan"].absolute_axial_velocity_m_s,
        "span_tip_absolute_axial_velocity_m_s": triangle_reports["tip"].absolute_axial_velocity_m_s,
        "span_hub_absolute_tangential_velocity_m_s": triangle_reports["hub"].absolute_tangential_velocity_m_s,
        "span_midspan_absolute_tangential_velocity_m_s": triangle_reports["midspan"].absolute_tangential_velocity_m_s,
        "span_tip_absolute_tangential_velocity_m_s": triangle_reports["tip"].absolute_tangential_velocity_m_s,
        "span_hub_absolute_speed_m_s": triangle_reports["hub"].absolute_speed_m_s,
        "span_midspan_absolute_speed_m_s": triangle_reports["midspan"].absolute_speed_m_s,
        "span_tip_absolute_speed_m_s": triangle_reports["tip"].absolute_speed_m_s,
        "span_hub_absolute_flow_angle_deg": triangle_reports["hub"].absolute_flow_angle_deg,
        "span_midspan_absolute_flow_angle_deg": triangle_reports["midspan"].absolute_flow_angle_deg,
        "span_tip_absolute_flow_angle_deg": triangle_reports["tip"].absolute_flow_angle_deg,
        "span_hub_relative_axial_velocity_m_s": triangle_reports["hub"].relative_axial_velocity_m_s,
        "span_midspan_relative_axial_velocity_m_s": triangle_reports["midspan"].relative_axial_velocity_m_s,
        "span_tip_relative_axial_velocity_m_s": triangle_reports["tip"].relative_axial_velocity_m_s,
        "span_hub_relative_tangential_velocity_m_s": triangle_reports["hub"].relative_tangential_velocity_m_s,
        "span_midspan_relative_tangential_velocity_m_s": triangle_reports["midspan"].relative_tangential_velocity_m_s,
        "span_tip_relative_tangential_velocity_m_s": triangle_reports["tip"].relative_tangential_velocity_m_s,
        "span_hub_relative_speed_m_s": triangle_reports["hub"].relative_speed_m_s,
        "span_midspan_relative_speed_m_s": triangle_reports["midspan"].relative_speed_m_s,
        "span_tip_relative_speed_m_s": triangle_reports["tip"].relative_speed_m_s,
        "span_hub_relative_flow_angle_deg": triangle_reports["hub"].relative_flow_angle_deg,
        "span_midspan_relative_flow_angle_deg": triangle_reports["midspan"].relative_flow_angle_deg,
        "span_tip_relative_flow_angle_deg": triangle_reports["tip"].relative_flow_angle_deg,
        "span_hub_work_j_kg": hub.specific_work,
        "span_midspan_work_j_kg": midspan.specific_work,
        "span_tip_work_j_kg": tip.specific_work,
        "span_hub_degree_of_reaction": hub.degree_of_reaction,
        "span_midspan_degree_of_reaction": midspan.degree_of_reaction,
        "span_tip_degree_of_reaction": tip.degree_of_reaction,
        "span_hub_reaction_satisfied": hub_reaction_satisfied,
        "span_consistency_converged": consistency.converged,
        "span_finite_state_values": consistency.finite_state_values,
        "span_station_2_mass_flow_residual_kg_s": consistency.mass_flow_residual_kg_s[2],
        "span_station_3_mass_flow_residual_kg_s": consistency.mass_flow_residual_kg_s[3],
        "span_rotor_work_residual_j_kg": consistency.rotor_work_residual_j_kg,
    }


def write_turbine_reports(
    solution: TurbineSolution,
    output_directory: Path = RUNS_DIRECTORY,
) -> tuple[Path, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "turbine_report.csv"
    json_path = output_directory / "turbine_report.json"
    stage_reports = build_stage_reports(solution.stages)
    geometry_records = write_geometry_outputs(solution, output_directory)
    snapshot = _snapshot_for_solution(solution, stage_reports, geometry_records)
    serialized_json = json.dumps(snapshot, allow_nan=False, indent=2, sort_keys=True)
    json_path.write_text(f"{serialized_json}\n", encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(
            _station_csv_row(station, stage_solution)
            for stage_solution, stage in zip(solution.stages, stage_reports)
            for station in stage.stations
        )
    return csv_path, json_path
