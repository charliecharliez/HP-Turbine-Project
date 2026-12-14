from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from Helpers.turbine_solver import TurbineDesign
from Helpers.velocity_triangle import VelocityTriangle
from Pipeline.Airfoil.airfoil import AirfoilSide, MidspanAirfoilDesign, OffsetPoint, ProfileShape
from Pipeline.Airfoil.airfoil_space import RotorAirfoilCandidate

ROW_KINDS = ("stator", "rotor")
SIDE_KEYS = ("alpha", "epsilon", "alpha_chord_ratio", "epsilon_chord_ratio", "line_start_chord_ratio")


def row_id(stage_index: int, kind: str) -> str:
    if stage_index not in (1, 2) or kind not in ROW_KINDS:
        raise ValueError("Invalid stage or blade row")
    return f"s{stage_index}-{kind}"


def editor_rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for stage in report["stages"]:
        index = stage["stage_index"]
        triangle = stage["spanwise_profile"]["positions"]["midspan"]["stator_exit"]["velocity_triangle"]
        velocity = VelocityTriangle(
            U=triangle["blade_speed_m_s"],
            C_m=triangle["absolute_axial_velocity_m_s"],
            C_u=triangle["absolute_tangential_velocity_m_s"],
        )
        for kind in ROW_KINDS:
            section = stage[f"{kind}_row"]["sections"]["midspan"]
            parameters = section["profile"]["parameters"]
            camber = parameters["camberline"]
            values = {
                "inlet_metal_angle": camber["inlet_metal_angle_deg"],
                "exit_metal_angle": camber["exit_metal_angle_deg"],
                "stagger": camber["stagger_deg"],
                "le_radius": parameters["leading_edge_radius_axial_chords"],
                "te_diam": parameters["trailing_edge_diameter_axial_chords"],
            }
            interior = {}
            for side in ("suction", "pressure"):
                data = parameters[f"{side}_side"]
                for key in SIDE_KEYS:
                    values[f"{side}-{key}"] = data[f"{key}_deg" if key in ("alpha", "epsilon") else key]
                interior[side] = data["interior_points"]
            if kind == "stator":
                values["exit_metal_angle"] = section["exit_flow_angle_deg"]
            else:
                values["inlet_metal_angle"] = velocity.beta
            rows[row_id(index, kind)] = {
                "values": values,
                "interior_points": interior,
                "absolute_speed": velocity.C,
                "blade_speed": velocity.U,
                "interface_flow_angle": (section["exit_flow_angle_deg"] if kind == "stator"
                                         else section["inlet_flow_angle_deg"]),
                "zero_deviation_adjusted": (
                    kind == "stator"
                    and not math.isclose(camber["exit_metal_angle_deg"], section["exit_flow_angle_deg"],
                                         rel_tol=0.0, abs_tol=1e-10)
                ),
            }
    return rows


def require_current_interface(rows: dict[str, dict[str, Any]]) -> None:
    for name, row in rows.items():
        key = "exit_metal_angle" if name.endswith("-stator") else "inlet_metal_angle"
        if not math.isclose(row["values"][key], row["interface_flow_angle"], rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"{name} interface angle changed; rerun the design before CFD")


def linked_beta(alpha: float, absolute_speed: float, blade_speed: float) -> float:
    if not math.isfinite(absolute_speed) or absolute_speed <= 0 or not math.isfinite(blade_speed):
        raise ValueError("The interface velocity triangle is invalid")
    return VelocityTriangle.from_U_C_alpha(blade_speed, absolute_speed, alpha).beta


def linked_alpha(beta: float, absolute_speed: float, blade_speed: float, previous_alpha: float) -> float:
    if not -90 < beta < 90 or not math.isfinite(absolute_speed) or absolute_speed <= 0:
        raise ValueError("The rotor inlet angle or absolute speed is invalid")
    if not math.isfinite(blade_speed) or not -90 < previous_alpha < 90:
        raise ValueError("The interface velocity triangle is invalid")
    angle = math.radians(beta)
    discriminant = absolute_speed**2 - (blade_speed * math.cos(angle))**2
    if discriminant < 0:
        raise ValueError("The rotor angle cannot form a velocity triangle at the current speed")
    root = math.sqrt(discriminant)
    speeds = (-blade_speed * math.sin(angle) + root, -blade_speed * math.sin(angle) - root)
    angles = [
        VelocityTriangle.from_U_W_beta(blade_speed, speed, beta).alpha
        for speed in speeds if speed > 0
    ]
    if not angles:
        raise ValueError("The rotor angle cannot form a velocity triangle with positive axial velocity")
    return min(angles, key=lambda alpha: abs(alpha - previous_alpha))


def profile_shape(row: dict[str, Any]) -> ProfileShape:
    values = row["values"]
    interior = row["interior_points"]

    def side(name: str) -> AirfoilSide:
        return AirfoilSide(
            **{key: values[f"{name}-{key}"] for key in SIDE_KEYS},
            interior_points=tuple(
                OffsetPoint(point["chord_ratio"], point["offset_axial_chords"])
                for point in interior[name]
            ),
        )

    return ProfileShape(
        le_radius=values["le_radius"], te_diam=values["te_diam"],
        suction=side("suction"), pressure=side("pressure"),
    )


def rotor_candidate(row: dict[str, Any], zweifel: float) -> RotorAirfoilCandidate:
    values = row["values"]
    return RotorAirfoilCandidate(profile_shape(row), values["stagger"], values["exit_metal_angle"], zweifel)


def candidate_row(row: dict[str, Any], candidate: RotorAirfoilCandidate) -> dict[str, Any]:
    """The editor row with the candidate's stagger, exit metal angle and profile shape."""
    values = dict(row["values"])
    values.update(
        stagger=candidate.stagger, exit_metal_angle=candidate.exit_metal_angle,
        le_radius=candidate.shape.le_radius, te_diam=candidate.shape.te_diam,
    )
    for name in ("suction", "pressure"):
        side = getattr(candidate.shape, name)
        for key in SIDE_KEYS:
            values[f"{name}-{key}"] = getattr(side, key)
    return {**row, "values": values}


def edited_design(design: TurbineDesign, rows: dict[str, dict[str, Any]]) -> TurbineDesign:
    expected = {row_id(index, kind) for index in range(1, len(design.stages) + 1) for kind in ROW_KINDS}
    if set(rows) != expected:
        raise ValueError("The geometry does not contain exactly the rows of the selected design")
    stages = []
    for index, stage in enumerate(design.stages, start=1):
        stator = rows[row_id(index, "stator")]
        rotor = rows[row_id(index, "rotor")]
        stator_values = stator["values"]
        rotor_values = rotor["values"]
        alpha = stator_values["exit_metal_angle"]
        expected_beta = linked_beta(alpha, stator["absolute_speed"], stator["blade_speed"])
        if not math.isclose(rotor_values["inlet_metal_angle"], expected_beta, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Stage {index} stator and rotor interface angles are not linked")
        stator_design = replace(
            stage.stator, shape=profile_shape(stator),
            midspan_airfoil=MidspanAirfoilDesign(stator_values["stagger"], stator_values["inlet_metal_angle"], None),
        )
        rotor_design = replace(
            stage.rotor, shape=profile_shape(rotor),
            midspan_airfoil=MidspanAirfoilDesign(rotor_values["stagger"], None, rotor_values["exit_metal_angle"]),
        )
        stages.append(replace(stage, inputs=replace(stage.inputs, alpha_2=alpha),
                              stator=stator_design, rotor=rotor_design))
    return replace(design, stages=tuple(stages))
