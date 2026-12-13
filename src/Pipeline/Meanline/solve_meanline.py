"""Meanline design of one stage at the stator exit (station 2) and rotor exit (station 3)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
from scipy.optimize import brentq, root_scalar

from Constraints.boundary_conditions import boundary_conditions
from Helpers.velocity_triangle import VelocityTriangle

from .gas_props import AirState, GAS

BAR = 1e5  # Pa


@dataclass(frozen=True)
class StageCoolant:
    """Coolant supplied to the stage: the vane's mixes in at the vane exit, the rotor's at the rotor exit."""

    vane_mass_flow: float = 0.0  # kg/s
    rotor_mass_flow: float = 0.0  # kg/s
    total_temperature: float = boundary_conditions.T_0_coolant  # K, at the supply
    total_pressure: float = boundary_conditions.P_0_coolant  # bar, at the supply
    pre_swirl_ratio: float = 1.0  # rotor coolant swirl / local disc speed at the pre-swirl nozzle exit
    pre_swirl_radius_ratio: float = 1.0  # pre-swirl nozzle radius / rotor blade root radius
    rotor_ejection_relative_swirl: float = 0.0  # m/s, mass-averaged rotor-frame tangential velocity of the ejected coolant
    vane_heat_pickup: float = 0.0  # J/kg of vane coolant, drawn from the mainstream before the vane expansion
    rotor_heat_pickup: float = 0.0  # J/kg of rotor coolant, drawn from the rotor through-flow at the rotor inlet

    def __post_init__(self) -> None:
        for name in ("vane_mass_flow", "rotor_mass_flow", "pre_swirl_ratio", "pre_swirl_radius_ratio",
                     "vane_heat_pickup", "rotor_heat_pickup"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative, got {value}")
        if not math.isfinite(self.rotor_ejection_relative_swirl):
            raise ValueError(f"rotor_ejection_relative_swirl must be finite, got {self.rotor_ejection_relative_swirl}")
        for name in ("total_temperature", "total_pressure"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")

    @property
    def total_mass_flow(self) -> float:  # kg/s
        return self.vane_mass_flow + self.rotor_mass_flow

    def supply_state(self) -> AirState:
        return AirState.from_temperature_pressure(self.total_temperature, self.total_pressure * BAR)

    def isentropic_drop(self, exit_pressure: float) -> float:  # J/kg, expanding the supply to exit_pressure [bar]
        supply = self.supply_state()
        return supply.enthalpy_j_kg - AirState.isentropic_from_state(supply, exit_pressure * BAR).enthalpy_j_kg


# Angles in deg from axial, signed positive along rotation. Pressures in bar.
@dataclass(frozen=True)
class Inputs:
    degree_of_reaction: float = 0.3
    N_shaft: float = 13000  # rpm
    radius_2: float = 0.5  # m, stator exit mean radius
    radius_3: float = 0.6  # m, rotor exit mean radius
    alpha_2: float = 71  # deg, stator exit absolute flow angle
    beta_3: float | None = -61  # deg, rotor exit relative flow angle; None when flow_coefficient sets it
    loss_kinetic_stator: float = 0.027  # xi = 1 - V^2 / V_is^2
    loss_kinetic_rotor: float = 0.054  # xi = 1 - W^2 / W_is^2
    pressure_ratio: float = boundary_conditions.pressure_ratio_TS  # P_01 / P_s3 of this stage
    flow_coefficient: float | None = None  # mean axial velocity across the rotor / u_mean; sets beta_3 when given
    coolant: StageCoolant = StageCoolant()

    def __post_init__(self) -> None:
        if (self.beta_3 is None) == (self.flow_coefficient is None):
            raise ValueError("Give exactly one of beta_3 and flow_coefficient")


@dataclass(frozen=True)
class StageInlet:
    T_0: float = boundary_conditions.T_01  # K
    P_0: float = boundary_conditions.P_01  # bar
    m_dot: float = boundary_conditions.m_dot  # kg/s
    alpha: float = 0.0  # deg, absolute flow angle
    mach: float | None = None  # absolute; None estimates it from continuity through the stator exit annulus


@dataclass(frozen=True)
class MeanlineResult:
    residual: float  # kg/s, m_dot_3 minus the mass flow the rotor exit annulus passes
    m_dot: float  # kg/s, main flow entering the stage
    m_dot_2: float  # kg/s, through the rotor, after the vane coolant mixes in
    m_dot_3: float  # kg/s, leaving the stage, after the rotor coolant mixes in
    omega: float  # rad/s

    # Stage inlet
    alpha_1: float  # deg
    M_1: float

    # Thermodynamic states (K, bar)
    T_01: float
    P_01: float
    P_s2: float
    T_2: float
    P_s3: float
    T_3: float
    T_03: float
    P_03: float

    # Velocity triangles (m/s, deg)
    v_2: float
    w_2: float
    u_2: float
    alpha_2: float
    beta_2: float
    v_3: float
    w_3: float
    u_3: float
    alpha_3: float
    beta_3: float
    M_2: float
    M_2rel: float
    M_3: float
    M_3rel: float

    # Annulus (m, m^2)
    blade_height_2: float
    blade_height_3: float
    D_hub_2: float
    D_tip_2: float
    D_hub_3: float
    D_tip_3: float
    area_3: float

    # Coolant
    coolant: StageCoolant
    rotor_inlet_total_enthalpy: float  # J/kg, after the vane coolant mixes in
    rotor_coolant_total_enthalpy: float  # J/kg, absolute frame, as the rotor ejects its coolant
    rotor_coolant_pumping_work: float  # J/kg of rotor coolant, done by the rotor from the pre-swirl nozzle to ejection
    rotor_heat_removed: float  # J/kg of rotor through-flow, the rotor coolant's heat pickup

    # Performance
    work_euler: float  # J/kg of rotor through-flow, u_2 v_theta_2 - u_3 v_theta_3
    work_thermo: float  # J/kg of rotor through-flow, rotor inlet less heat pickup less through-flow exit total enthalpy
    shaft_power: float  # W, before the rotor tip-clearance debit
    eta_ts: float  # shaft power / every stream's isentropic power to P_s3, before the tip-clearance debit
    eta_tt: float  # shaft power / every stream's isentropic power to P_03, before the tip-clearance debit
    stage_loading: float  # work_euler / u_mean^2
    flow_coefficient: float  # mean axial velocity across the rotor / u_mean

    inlet_air_state: AirState | None = None
    stator_isentropic_air_state: AirState | None = None
    stator_exit_air_state: AirState | None = None
    rotor_isentropic_air_state: AirState | None = None
    rotor_exit_air_state: AirState | None = None
    rotor_exit_stagnation_air_state: AirState | None = None

    def exit_state(self) -> StageInlet:
        """Rotor exit flow as the inlet of a following stage."""
        return StageInlet(T_0=self.T_03, P_0=self.P_03, m_dot=self.m_dot_3, alpha=self.alpha_3, mach=self.M_3)


def subsonic_mach_number(mass_flow: float, area: float, total_temperature: float, total_pressure: float) -> float:
    """Subsonic axial Mach number passing the mass flow [kg/s] through the area [m^2]; total pressure in bar."""
    inlet_state = AirState.from_temperature_pressure(total_temperature, total_pressure * BAR)
    gamma = inlet_state.gamma
    R = inlet_state.gas_constant_j_kg_k
    choking_exponent = -(gamma + 1) / (2 * (gamma - 1))

    def mass_flow_at(mach: float) -> float:
        flow_function = mach * (1 + (gamma - 1) / 2 * mach**2) ** choking_exponent
        return total_pressure * BAR * area * math.sqrt(gamma / (R * total_temperature)) * flow_function

    solution = root_scalar(lambda mach: mass_flow_at(mach) - mass_flow, bracket=(1e-6, 1.0), method="brentq")
    return solution.root


def rotor_exit_angle(inputs: Inputs, axial_velocity_2: float, relative_speed_3: float,
                     mean_blade_speed: float) -> float:  # rad
    """Rotor exit relative angle, given directly or by the flow coefficient; velocities in m/s."""
    if inputs.beta_3 is not None:
        return math.radians(inputs.beta_3)
    if inputs.flow_coefficient is None:
        raise ValueError("Give exactly one of beta_3 and flow_coefficient")
    axial_velocity_3 = 2 * inputs.flow_coefficient * mean_blade_speed - axial_velocity_2
    if not 0 < axial_velocity_3 < relative_speed_3:
        raise ValueError(f"Flow coefficient {inputs.flow_coefficient:g} needs a rotor exit axial velocity of "
                         f"{axial_velocity_3:.1f} m/s, outside (0, W_3 = {relative_speed_3:.1f} m/s)")
    return -math.acos(axial_velocity_3 / relative_speed_3)


def _solve_states(blade_height_3: float, inputs: Inputs, inlet: StageInlet) -> MeanlineResult:
    T_01, P_01, m_dot = inlet.T_0, inlet.P_0, inlet.m_dot
    inlet_state = AirState.from_temperature_pressure(T_01, P_01 * BAR)
    P_s3 = P_01 / inputs.pressure_ratio
    rotor_overall_isentropic = AirState.isentropic_from_temperature_pressure(
        T_01,
        P_01 * BAR,
        P_s3 * BAR,
    )
    overall_isentropic_drop = inlet_state.enthalpy_j_kg - rotor_overall_isentropic.enthalpy_j_kg

    def reaction_error(stator_pressure_bar: float) -> float:
        stator_isentropic = AirState.isentropic_from_temperature_pressure(
            T_01,
            P_01 * BAR,
            stator_pressure_bar * BAR,
        )
        stator_isentropic_drop = inlet_state.enthalpy_j_kg - stator_isentropic.enthalpy_j_kg
        rotor_isentropic_drop = stator_isentropic.enthalpy_j_kg - rotor_overall_isentropic.enthalpy_j_kg
        overall_drop = stator_isentropic_drop + rotor_isentropic_drop
        stator_share = stator_isentropic_drop / overall_drop
        rotor_share = rotor_isentropic_drop / overall_drop
        return stator_share - (1 - inputs.degree_of_reaction)

    P_s2 = brentq(reaction_error, P_s3, P_01)
    stator_isentropic = AirState.isentropic_from_temperature_pressure(
        T_01,
        P_01 * BAR,
        P_s2 * BAR,
    )

    omega = inputs.N_shaft * 2 * math.pi / 60
    u_2 = omega * inputs.radius_2
    u_3 = omega * inputs.radius_3
    u_mean = (u_2 + u_3) / 2

    coolant = inputs.coolant
    coolant_supply = coolant.supply_state()
    m_dot_2 = m_dot + coolant.vane_mass_flow
    m_dot_3 = m_dot_2 + coolant.rotor_mass_flow

    # Stator exit: the mainstream gives the vane coolant its heat pickup before expanding,
    # then the heated vane coolant mixes in at the main-flow velocity
    vane_heat_removed = coolant.vane_mass_flow * coolant.vane_heat_pickup / m_dot  # J/kg of mainstream
    cooled_inlet = AirState.from_enthalpy_pressure(inlet_state.enthalpy_j_kg - vane_heat_removed, P_01 * BAR)
    cooled_stator_isentropic = AirState.isentropic_from_state(cooled_inlet, P_s2 * BAR)
    v_2 = math.sqrt(
        (1 - inputs.loss_kinetic_stator)
        * 2
        * (cooled_inlet.enthalpy_j_kg - cooled_stator_isentropic.enthalpy_j_kg)
    )
    ejected_vane_coolant_enthalpy = coolant_supply.enthalpy_j_kg + coolant.vane_heat_pickup
    rotor_inlet_total_enthalpy = (
        m_dot * cooled_inlet.enthalpy_j_kg + coolant.vane_mass_flow * ejected_vane_coolant_enthalpy
    ) / m_dot_2
    stator_exit = AirState.from_enthalpy_pressure(rotor_inlet_total_enthalpy - v_2**2 / 2, P_s2 * BAR)
    T_2 = stator_exit.temperature_k
    alpha_2 = math.radians(inputs.alpha_2)
    v_x2 = v_2 * math.cos(alpha_2)
    v_theta_2 = v_2 * math.sin(alpha_2)
    w_2 = math.hypot(v_x2, v_theta_2 - u_2)
    density_2 = stator_exit.density_kg_m3
    blade_height_2 = m_dot_2 / (density_2 * v_x2) / (2 * math.pi * inputs.radius_2)
    speed_of_sound_2 = math.sqrt(stator_exit.gamma * stator_exit.gas_constant_j_kg_k * T_2)

    # Rotor exit: the through-flow gives the rotor coolant its heat pickup at the rotor inlet, then conserves rothalpy
    rotor_heat_removed = coolant.rotor_mass_flow * coolant.rotor_heat_pickup / m_dot_2  # J/kg of through-flow
    cooled_rotor_inlet = AirState.from_enthalpy_pressure(stator_exit.enthalpy_j_kg - rotor_heat_removed, P_s2 * BAR)
    rotor_isentropic = AirState.isentropic_from_state(cooled_rotor_inlet, P_s3 * BAR)
    rotor_relative_enthalpy = (
        cooled_rotor_inlet.enthalpy_j_kg
        + (w_2**2 + u_3**2 - u_2**2) / 2
    )
    w_3 = math.sqrt(
        (1 - inputs.loss_kinetic_rotor)
        * 2
        * (rotor_relative_enthalpy - rotor_isentropic.enthalpy_j_kg)
    )
    through_flow_exit_enthalpy = rotor_relative_enthalpy - w_3**2 / 2
    beta_3 = math.radians(inputs.beta_3)
    v_x3 = w_3 * math.cos(beta_3)
    v_theta_3 = u_3 + w_3 * math.sin(beta_3)
    v_3 = math.hypot(v_x3, v_theta_3)
    through_flow_exit_total_enthalpy = through_flow_exit_enthalpy + v_3**2 / 2

    # Rotor exit, with the rotor coolant ejected at the rotor exit mean radius and mixed in at the main-flow velocity
    blade_root_speed = omega * (inputs.radius_2 - blade_height_2 / 2)
    nozzle_disc_speed = coolant.pre_swirl_radius_ratio * blade_root_speed
    nozzle_swirl = coolant.pre_swirl_ratio * nozzle_disc_speed
    ejected_coolant_swirl = u_3 + coolant.rotor_ejection_relative_swirl
    rotor_coolant_pumping_work = u_3 * ejected_coolant_swirl - nozzle_disc_speed * nozzle_swirl
    rotor_coolant_total_enthalpy = (
        coolant_supply.enthalpy_j_kg + coolant.rotor_heat_pickup + rotor_coolant_pumping_work
    )
    rotor_exit_stagnation_enthalpy = (
        m_dot_2 * through_flow_exit_total_enthalpy + coolant.rotor_mass_flow * rotor_coolant_total_enthalpy
    ) / m_dot_3
    rotor_exit = AirState.from_enthalpy_pressure(rotor_exit_stagnation_enthalpy - v_3**2 / 2, P_s3 * BAR)
    T_3 = rotor_exit.temperature_k
    rotor_exit_stagnation = AirState.stagnation_state(
        rotor_exit,
        rotor_exit_stagnation_enthalpy,
    )
    T_03 = rotor_exit_stagnation.temperature_k
    P_03 = rotor_exit_stagnation.pressure_pa / BAR
    density_3 = rotor_exit.density_kg_m3
    area_3 = 2 * math.pi * inputs.radius_3 * blade_height_3
    speed_of_sound_3 = math.sqrt(rotor_exit.gamma * rotor_exit.gas_constant_j_kg_k * T_3)

    # Performance
    work_euler = u_2 * v_theta_2 - u_3 * v_theta_3
    work_thermo = rotor_inlet_total_enthalpy - rotor_heat_removed - through_flow_exit_total_enthalpy
    shaft_power = (
        m_dot * inlet_state.enthalpy_j_kg
        + coolant.total_mass_flow * coolant_supply.enthalpy_j_kg
        - m_dot_3 * rotor_exit_stagnation.enthalpy_j_kg
    )
    ideal_isentropic_total = AirState.isentropic_from_temperature_pressure(
        T_01,
        P_01 * BAR,
        P_03 * BAR,
    )
    ideal_power_static = (
        m_dot * (inlet_state.enthalpy_j_kg - rotor_overall_isentropic.enthalpy_j_kg)
        + coolant.total_mass_flow * coolant.isentropic_drop(P_s3)
    )
    ideal_power_total = (
        m_dot * (inlet_state.enthalpy_j_kg - ideal_isentropic_total.enthalpy_j_kg)
        + coolant.total_mass_flow * coolant.isentropic_drop(P_03)
    )

    return MeanlineResult(
        residual=m_dot_3 - density_3 * v_x3 * area_3,
        m_dot=m_dot,
        m_dot_2=m_dot_2,
        m_dot_3=m_dot_3,
        omega=omega,
        alpha_1=inlet.alpha,
        M_1=math.nan if inlet.mach is None else inlet.mach,
        T_01=T_01, P_01=P_01, P_s2=P_s2, T_2=T_2, P_s3=P_s3, T_3=T_3, T_03=T_03, P_03=P_03,
        v_2=v_2, w_2=w_2, u_2=u_2,
        alpha_2=inputs.alpha_2,
        beta_2=math.degrees(math.atan2(v_theta_2 - u_2, v_x2)),
        v_3=v_3, w_3=w_3, u_3=u_3,
        alpha_3=math.degrees(math.atan2(v_theta_3, v_x3)),
        beta_3=math.degrees(beta_3),
        M_2=v_2 / speed_of_sound_2,
        M_2rel=w_2 / speed_of_sound_2,
        M_3=v_3 / speed_of_sound_3,
        M_3rel=w_3 / speed_of_sound_3,
        blade_height_2=blade_height_2,
        blade_height_3=blade_height_3,
        D_hub_2=2 * inputs.radius_2 - blade_height_2,
        D_tip_2=2 * inputs.radius_2 + blade_height_2,
        D_hub_3=2 * inputs.radius_3 - blade_height_3,
        D_tip_3=2 * inputs.radius_3 + blade_height_3,
        area_3=area_3,
        coolant=coolant,
        rotor_inlet_total_enthalpy=rotor_inlet_total_enthalpy,
        rotor_coolant_total_enthalpy=rotor_coolant_total_enthalpy,
        rotor_coolant_pumping_work=rotor_coolant_pumping_work,
        rotor_heat_removed=rotor_heat_removed,
        work_euler=work_euler,
        work_thermo=work_thermo,
        shaft_power=shaft_power,
        eta_ts=shaft_power / ideal_power_static,
        eta_tt=shaft_power / ideal_power_total,
        stage_loading=work_euler / u_mean**2,
        flow_coefficient=(v_x2 + v_x3) / 2 / u_mean,
        inlet_air_state=inlet_state,
        stator_isentropic_air_state=stator_isentropic,
        stator_exit_air_state=stator_exit,
        rotor_isentropic_air_state=rotor_isentropic,
        rotor_exit_air_state=rotor_exit,
        rotor_exit_stagnation_air_state=rotor_exit_stagnation,
    )


def solve_meanline(inputs: Inputs = Inputs(), inlet: StageInlet = StageInlet()) -> MeanlineResult:
    """Size the rotor exit blade height so the rotor exit passes the stage mass flow."""
    def residual(blade_height_3: float) -> float:
        return _solve_states(blade_height_3, inputs, inlet).residual

    largest_blade_height = 2 * inputs.radius_3
    if residual(largest_blade_height) > 0:
        raise ValueError("Cannot pass m_dot through the rotor exit even with hub radius 0; "
                         "check radius_3 / angles / reaction.")
    blade_height_3 = brentq(residual, 1e-6, largest_blade_height, xtol=1e-12)
    states = _solve_states(blade_height_3, inputs, inlet)
    if inlet.mach is not None:
        return states
    stator_exit_area = 2 * math.pi * inputs.radius_2 * states.blade_height_2
    return replace(states, M_1=subsonic_mach_number(inlet.m_dot, stator_exit_area, inlet.T_0, inlet.P_0))


def plot_velocity_triangles(result: MeanlineResult, stage_label: str | None = None) -> None:
    """Velocity triangles at stations 2 (solid) and 3 (dashed) from a common apex."""
    station_2 = VelocityTriangle.from_U_C_W(result.u_2, result.v_2, result.w_2, station=2)
    station_3 = VelocityTriangle.from_U_C_W(result.u_3, result.v_3, result.w_3, station=3)
    title = "Meanline velocity triangles: station 2 (rotor inlet) and station 3 (rotor exit)"
    if stage_label is not None:
        title = f"{stage_label}: {title}"
    VelocityTriangle.plot_combined(
        station_2, station_3,
        title=title)
    plt.show()
