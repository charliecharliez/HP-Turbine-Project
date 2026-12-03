"""Midspan blade-to-blade cases of each blade row, in its own frame, built from a solved stage."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from Helpers.stage_solver import StageSolution
from Helpers.turbine_solver import TurbineSolution
from Pipeline.Airfoil.airfoil import BladeSection
from Pipeline.Losses.losses_solver import RowLoss, RowLossInputs, kinetic_loss_from_pressure_loss
from Pipeline.Meanline.gas_props import AirState

RowKind = Literal["stator", "rotor"]

BAR = 1e5  # Pa
UNIVERSAL_GAS_CONSTANT = 8314.462618  # J/(kmol K)


@dataclass(frozen=True)
class MeanlinePrediction:
    """Midspan row-exit values the meanline design predicts; angles in deg signed positive along rotation."""

    exit_flow_angle_deg: float
    exit_mach: float
    isentropic_exit_mach: float
    loss_coefficient: float  # Kacker-Okapuu Y = (P01 - P02) / (P02 - P2)
    profile_loss_coefficient: float  # Y without the secondary loss a 2D calculation cannot capture
    kinetic_loss_coefficient: float  # xi = 1 - V^2 / V_is^2 the meanline used
    profile_kinetic_loss_coefficient: float  # xi without the secondary loss


@dataclass(frozen=True)
class BladeToBladeCase:
    """One row at midspan in its own frame: a stationary cascade fed with row-frame inlet conditions."""

    name: str
    stage_index: int
    row_kind: RowKind
    profile_m: np.ndarray  # closed outline, x axial from the leading edge, y tangential along rotation
    pitch_m: float
    axial_chord_m: float
    inlet_total_pressure_pa: float
    inlet_total_temperature_k: float
    inlet_mach: float
    inlet_flow_angle_deg: float
    exit_static_pressure_pa: float
    gamma: float
    molecular_weight_kg_kmol: float
    prediction: MeanlinePrediction
    blade_count: int
    mean_radius_m: float
    inlet_blade_height_m: float  # meanline blade height at the row inlet
    exit_blade_height_m: float  # meanline blade height at the row exit

    def __post_init__(self) -> None:
        if not self.name.isalnum():
            raise ValueError(f"case name must be alphanumeric for the ADS input files, got {self.name!r}")
        for name in ("pitch_m", "axial_chord_m", "inlet_total_pressure_pa", "inlet_total_temperature_k",
                     "exit_static_pressure_pa", "mean_radius_m", "inlet_blade_height_m", "exit_blade_height_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if self.exit_static_pressure_pa >= self.inlet_total_pressure_pa:
            raise ValueError("exit static pressure must lie below the inlet total pressure")
        if self.blade_count < 1:
            raise ValueError(f"blade_count must be positive, got {self.blade_count}")

    @property
    def meanline_height_ratio(self) -> float:
        return self.exit_blade_height_m / self.inlet_blade_height_m


def isentropic_mach(total_to_static_pressure_ratio: float, gamma: float) -> float:
    exponent = (gamma - 1) / gamma
    return math.sqrt(2 / (gamma - 1) * (total_to_static_pressure_ratio**exponent - 1))


def profile_outline(section: BladeSection) -> np.ndarray:  # m
    """Closed outline without its repeated end point, shifted so the most upstream point sits at x = 0."""
    outline = section.airfoil.coordinates() * section.axial_chord
    if np.allclose(outline[0], outline[-1]):
        outline = outline[:-1]
    return outline - np.array([outline[:, 0].min(), 0.0])


def molecular_weight(air_state: AirState) -> float:  # kg/kmol
    return UNIVERSAL_GAS_CONSTANT / air_state.gas_constant_j_kg_k


def meanline_prediction(exit_flow_angle_deg: float, exit_mach: float, isentropic_exit_mach: float,
                        loss: RowLoss, loss_inputs: RowLossInputs) -> MeanlinePrediction:
    profile_loss = loss.total - loss.secondary
    return MeanlinePrediction(
        exit_flow_angle_deg=exit_flow_angle_deg,
        exit_mach=exit_mach,
        isentropic_exit_mach=isentropic_exit_mach,
        loss_coefficient=loss.total,
        profile_loss_coefficient=profile_loss,
        kinetic_loss_coefficient=loss.kinetic_loss,
        profile_kinetic_loss_coefficient=kinetic_loss_from_pressure_loss(
            profile_loss, loss_inputs.flow.exit_mach, loss_inputs.flow.gamma
        ),
    )


# ---------------------------------------------------------------------------
# Stator: absolute frame
# ---------------------------------------------------------------------------
def stator_midspan_case(stage: StageSolution) -> BladeToBladeCase:
    final = stage.final
    meanline = final.meanline
    stator_exit = final.spanwise_flow.midspan.stator_exit
    section = final.stator.midspan
    inlet_state = meanline.inlet_air_state or AirState.from_temperature_pressure(meanline.T_01, meanline.P_01 * BAR)
    exit_pressure_pa = stator_exit.static_pressure * BAR
    inlet_total_pressure_pa = meanline.P_01 * BAR
    profile = profile_outline(section)
    return BladeToBladeCase(
        name=f"S{stage.design.stage_index}Stator",
        stage_index=stage.design.stage_index,
        row_kind="stator",
        profile_m=profile,
        pitch_m=section.pitch,
        axial_chord_m=float(np.ptp(profile[:, 0])),
        inlet_total_pressure_pa=inlet_total_pressure_pa,
        inlet_total_temperature_k=meanline.T_01,
        inlet_mach=meanline.M_1,
        inlet_flow_angle_deg=meanline.alpha_1,
        exit_static_pressure_pa=exit_pressure_pa,
        gamma=(inlet_state.gamma + stator_exit.gamma) / 2,
        molecular_weight_kg_kmol=molecular_weight(inlet_state),
        prediction=meanline_prediction(
            exit_flow_angle_deg=stator_exit.absolute_angle,
            exit_mach=stator_exit.mach,
            isentropic_exit_mach=isentropic_mach(inlet_total_pressure_pa / exit_pressure_pa, stator_exit.gamma),
            loss=final.stator_loss,
            loss_inputs=final.stator_loss_inputs,
        ),
        blade_count=final.stator.blade_count,
        mean_radius_m=section.flow.radius,
        inlet_blade_height_m=meanline.blade_height_2,
        exit_blade_height_m=meanline.blade_height_2,
    )


# ---------------------------------------------------------------------------
# Rotor: relative frame
# ---------------------------------------------------------------------------
def rotor_midspan_case(stage: StageSolution) -> BladeToBladeCase:
    final = stage.final
    meanline = final.meanline
    midspan = final.spanwise_flow.midspan
    rotor_inlet = midspan.stator_exit
    rotor_exit = midspan.rotor_exit
    section = final.rotor.midspan

    inlet_static = AirState.from_temperature_pressure(rotor_inlet.static_temperature,
                                                      rotor_inlet.static_pressure * BAR)
    relative_stagnation_enthalpy = inlet_static.enthalpy_j_kg + rotor_inlet.relative_speed**2 / 2
    relative_stagnation = AirState.stagnation_state(inlet_static, relative_stagnation_enthalpy)
    exit_pressure_pa = rotor_exit.static_pressure * BAR
    profile = profile_outline(section)
    return BladeToBladeCase(
        name=f"S{stage.design.stage_index}Rotor",
        stage_index=stage.design.stage_index,
        row_kind="rotor",
        profile_m=profile,
        pitch_m=section.pitch,
        axial_chord_m=float(np.ptp(profile[:, 0])),
        inlet_total_pressure_pa=relative_stagnation.pressure_pa,
        inlet_total_temperature_k=relative_stagnation.temperature_k,
        inlet_mach=rotor_inlet.relative_mach,
        inlet_flow_angle_deg=rotor_inlet.relative_angle,
        exit_static_pressure_pa=exit_pressure_pa,
        gamma=(rotor_inlet.gamma + rotor_exit.gamma) / 2,
        molecular_weight_kg_kmol=molecular_weight(inlet_static),
        prediction=meanline_prediction(
            exit_flow_angle_deg=rotor_exit.relative_angle,
            exit_mach=rotor_exit.relative_mach,
            isentropic_exit_mach=isentropic_mach(relative_stagnation.pressure_pa / exit_pressure_pa,
                                                 rotor_exit.gamma),
            loss=final.rotor_loss,
            loss_inputs=final.rotor_loss_inputs,
        ),
        blade_count=final.rotor.blade_count,
        mean_radius_m=section.flow.radius,
        inlet_blade_height_m=meanline.blade_height_2,
        exit_blade_height_m=meanline.blade_height_3,
    )


def midspan_cases(solution: TurbineSolution, stage_count: int | None = None) -> tuple[BladeToBladeCase, ...]:
    """Vane and rotor cases of the first stage_count stages, or of every stage when stage_count is None."""
    if stage_count is None:
        stage_count = len(solution.stages)
    if not 1 <= stage_count <= len(solution.stages):
        raise ValueError(f"stage_count must be between 1 and {len(solution.stages)}, got {stage_count}")
    cases: list[BladeToBladeCase] = []
    for stage in solution.stages[:stage_count]:
        cases.append(stator_midspan_case(stage))
        cases.append(rotor_midspan_case(stage))
    return tuple(cases)
