"""Radial equilibrium at the stator and rotor exits for the vortex-law family V_theta = a r^n +/- b / r."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.integrate import quad
from scipy.optimize import root_scalar

from Pipeline.Meanline.gas_props import AirState, GAS
from Pipeline.Meanline.solve_meanline import MeanlineResult

Station = Literal[2, 3]  # 2: stator exit, 3: rotor exit
Radius = float | np.ndarray  # m

BAR = 1e5  # Pa
SWIRL_SIGN: dict[int, float] = {2: 1.0, 3: -1.0}  # sign of the b / r term at each station
CONTINUITY_GRID_POINTS = 401

FREE_VORTEX = -1.0  # r V_theta constant, uniform axial velocity
EXPONENTIAL = 0.0  # V_theta = a +/- b / r
FIRST_POWER = 1.0  # V_theta = a r +/- b / r


# ---------------------------------------------------------------------------
# Annulus and vortex law
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Annulus:
    hub_radius: float  # m
    tip_radius: float  # m

    @classmethod
    def from_diameters(cls, hub_diameter: float, tip_diameter: float) -> Annulus:
        return cls(hub_diameter / 2, tip_diameter / 2)

    @property
    def mean_radius(self) -> float:
        return (self.hub_radius + self.tip_radius) / 2

    def radius_at(self, span_fraction: Radius) -> Radius:
        return self.hub_radius + span_fraction * (self.tip_radius - self.hub_radius)

    def span_fraction(self, radius: Radius) -> Radius:
        return (radius - self.hub_radius) / (self.tip_radius - self.hub_radius)

    def radial_grid(self) -> np.ndarray:
        return np.linspace(self.hub_radius, self.tip_radius, CONTINUITY_GRID_POINTS)


def antiderivative_of_power(radius: Radius, power: float) -> Radius:
    """Antiderivative of r^power."""
    if power == -1:
        return np.log(radius)
    return radius ** (power + 1) / (power + 1)


@dataclass(frozen=True)
class VortexLaw:
    """Swirl V_theta = a r^n + b / r at the stator exit and a r^n - b / r at the rotor exit [m/s]."""

    exponent: float  # n
    a: float
    b: float

    @classmethod
    def through_mean_swirl(cls, exponent: float, mean_radius_2: float, mean_swirl_2: float,
                           mean_radius_3: float, mean_swirl_3: float) -> VortexLaw:
        """Law whose swirl matches the meanline at both mean radii."""
        coefficients = np.array([[mean_radius_2**exponent, 1 / mean_radius_2],
                                 [mean_radius_3**exponent, -1 / mean_radius_3]])
        a, b = np.linalg.solve(coefficients, [mean_swirl_2, mean_swirl_3])
        return cls(exponent, float(a), float(b))

    def tangential_velocity(self, radius: Radius, station: Station) -> Radius:
        return self.a * radius**self.exponent + SWIRL_SIGN[station] * self.b / radius

    def axial_velocity_squared_shape(self, radius: Radius, station: Station) -> Radius:
        """Base Cx^2 shape up to an additive constant for uniform total enthalpy and entropy."""
        n = self.exponent
        power_term = self.a * antiderivative_of_power(radius, 2 * n - 1)
        inverse_radius_term = SWIRL_SIGN[station] * self.b * antiderivative_of_power(radius, n - 2)
        return -2 * self.a * (n + 1) * (power_term + inverse_radius_term)


def _specific_work(law: VortexLaw, annulus_2: Annulus, annulus_3: Annulus, omega: float,
                   rotor_exit_radius: Radius) -> Radius:
    stator_exit_radius = annulus_2.radius_at(annulus_3.span_fraction(rotor_exit_radius))
    angular_momentum_2 = stator_exit_radius * law.tangential_velocity(stator_exit_radius, 2)
    angular_momentum_3 = rotor_exit_radius * law.tangential_velocity(rotor_exit_radius, 3)
    return omega * (angular_momentum_2 - angular_momentum_3)


def axial_velocity_constant(law: VortexLaw, station: Station, annulus: Annulus, mass_flow: float,
                            density: float, shape_adjustment: Callable[[Radius], Radius] | None = None) -> float:
    """Constant C in Cx^2 = shape(r) + C that passes the mass flow [kg/s], with density held at its meanline value."""
    radii = annulus.radial_grid()
    shape = law.axial_velocity_squared_shape(radii, station)
    if shape_adjustment is not None:
        shape = shape + shape_adjustment(radii)

    def mass_flow_error(constant: float) -> float:
        axial_velocity = np.sqrt(shape + constant)
        return 2 * math.pi * density * np.trapezoid(axial_velocity * radii, radii) - mass_flow

    smallest_constant = 1e-6 - shape.min()
    return root_scalar(mass_flow_error, bracket=(smallest_constant, 1e8), method="brentq").root


# ---------------------------------------------------------------------------
# Spanwise states
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StationState:
    """Flow at one radius of one station; velocities in m/s with tangential components positive along rotation."""

    radius: float  # m
    axial_velocity: float
    tangential_velocity: float
    blade_speed: float
    static_temperature: float  # K
    static_pressure: float  # bar
    density: float  # kg/m^3
    mach: float
    relative_mach: float
    cp_j_kg_k: float = 0.0
    gamma: float = 0.0
    viscosity_pa_s: float = 0.0

    @property
    def relative_tangential_velocity(self) -> float:
        return self.tangential_velocity - self.blade_speed

    @property
    def absolute_speed(self) -> float:
        return math.hypot(self.axial_velocity, self.tangential_velocity)

    @property
    def relative_speed(self) -> float:
        return math.hypot(self.axial_velocity, self.relative_tangential_velocity)

    @property
    def absolute_angle(self) -> float:  # deg
        return math.degrees(math.atan2(self.tangential_velocity, self.axial_velocity))

    @property
    def relative_angle(self) -> float:  # deg
        return math.degrees(math.atan2(self.relative_tangential_velocity, self.axial_velocity))


@dataclass(frozen=True)
class SpanPosition:
    span_fraction: float  # 0 at hub, 1 at tip
    stator_exit: StationState
    rotor_exit: StationState
    specific_work: float  # J/kg
    degree_of_reaction: float  # meanline definition: rotor share of the isentropic static enthalpy drop


@dataclass(frozen=True)
class SpanwiseFlow:
    """Radial-equilibrium flow at the stator exit (2) and rotor exit (3)."""

    law: VortexLaw
    annulus: dict[int, Annulus]
    axial_velocity_constant: dict[int, float]  # m^2/s^2
    mean_static_pressure: dict[int, float]  # bar
    omega: float  # rad/s
    inlet_total_temperature: float  # K
    inlet_total_pressure: float  # bar
    stator_inlet_angle: float  # deg, absolute, uniform across the span
    inlet_air_state: AirState | None = None
    stator_exit_air_state: AirState | None = None
    rotor_exit_air_state: AirState | None = None
    rotor_inlet_total_enthalpy: float | None = None  # J/kg, after the vane coolant; the stage inlet's when None
    rotor_through_flow_fraction: float = 1.0  # rotor through-flow / mass flow after the rotor coolant mixes in
    rotor_coolant_total_enthalpy: float = 0.0  # J/kg, absolute frame, mixed uniformly over the rotor exit span
    rotor_heat_removed: float = 0.0  # J/kg of rotor through-flow, the rotor coolant's heat pickup

    def degree_of_reaction(self, stator_exit_pressure: float, rotor_exit_pressure: float) -> float:
        """Degree of reaction from CoolProp isentropic enthalpy drops."""
        inlet = AirState.from_temperature_pressure(
            self.inlet_total_temperature,
            self.inlet_total_pressure * BAR,
        )
        stator_isentropic = AirState.isentropic_from_temperature_pressure(
            self.inlet_total_temperature,
            self.inlet_total_pressure * BAR,
            stator_exit_pressure * BAR,
        )
        rotor_isentropic = AirState.isentropic_from_temperature_pressure(
            self.inlet_total_temperature,
            self.inlet_total_pressure * BAR,
            rotor_exit_pressure * BAR,
        )
        stator_drop = inlet.enthalpy_j_kg - stator_isentropic.enthalpy_j_kg
        rotor_drop = inlet.enthalpy_j_kg - rotor_isentropic.enthalpy_j_kg
        if rotor_drop == 0:
            return 0.0
        local_overall_drop = rotor_drop
        return 1 - stator_drop / local_overall_drop

    def axial_velocity(self, radius: Radius, station: Station) -> Radius:
        shape = self.law.axial_velocity_squared_shape(radius, station)
        if station == 3:
            shape = shape - 2 * self.rotor_through_flow_fraction * self.specific_work(radius)
        return np.sqrt(shape + self.axial_velocity_constant[station])

    def stator_exit_radius(self, rotor_exit_radius: Radius) -> Radius:
        """Stator-exit radius on the same streamline, mapping hub to hub and tip to tip."""
        return self.annulus[2].radius_at(self.annulus[3].span_fraction(rotor_exit_radius))

    def specific_work(self, rotor_exit_radius: Radius) -> Radius:  # J/kg
        return _specific_work(self.law, self.annulus[2], self.annulus[3], self.omega, rotor_exit_radius)

    def mass_averaged_specific_work(self) -> float:  # J/kg
        """Rotor work averaged over the rotor-exit mass flow, with density held at its meanline value as in continuity."""
        radii = self.annulus[3].radial_grid()
        mass_flux_weights = self.axial_velocity(radii, 3) * radii
        weighted_work = np.trapezoid(self.specific_work(radii) * mass_flux_weights, radii)
        return float(weighted_work / np.trapezoid(mass_flux_weights, radii))

    def total_enthalpy(self, radius: Radius, station: Station) -> Radius:  # J/kg
        rotor_inlet = self.rotor_inlet_total_enthalpy
        if rotor_inlet is None:
            rotor_inlet = AirState.from_temperature_pressure(
                self.inlet_total_temperature,
                self.inlet_total_pressure * BAR,
            ).enthalpy_j_kg
        if station == 2:
            return rotor_inlet
        through_flow = rotor_inlet - self.rotor_heat_removed - self.specific_work(radius)
        coolant_fraction = 1 - self.rotor_through_flow_fraction
        return self.rotor_through_flow_fraction * through_flow + coolant_fraction * self.rotor_coolant_total_enthalpy

    def total_temperature(self, radius: Radius, station: Station) -> Radius:  # K
        if station == 2 and self.rotor_inlet_total_enthalpy is None:
            return self.inlet_total_temperature
        if station == 2:
            return AirState.from_enthalpy_pressure(
                self.rotor_inlet_total_enthalpy,
                self.inlet_total_pressure * BAR,
            ).temperature_k
        exit_enthalpy = self.total_enthalpy(radius, 3)
        exit_pressure = self.mean_static_pressure[3] * BAR

        def temperature_at(enthalpy: float) -> float:
            return AirState.from_enthalpy_pressure(float(enthalpy), exit_pressure).temperature_k

        if np.isscalar(exit_enthalpy):
            return temperature_at(float(exit_enthalpy))
        return np.array([temperature_at(float(enthalpy)) for enthalpy in exit_enthalpy])

    def static_temperature(self, radius: Radius, station: Station) -> Radius:  # K
        axial_velocity = self.axial_velocity(radius, station)
        tangential_velocity = self.law.tangential_velocity(radius, station)
        kinetic_energy = (axial_velocity**2 + tangential_velocity**2) / 2
        static_enthalpy = self.total_enthalpy(radius, station) - kinetic_energy
        static_pressure = self.mean_static_pressure[station] * BAR

        def temperature_at(enthalpy: float) -> float:
            return AirState.from_enthalpy_pressure(float(enthalpy), static_pressure).temperature_k

        if np.isscalar(static_enthalpy):
            return temperature_at(float(static_enthalpy))
        return np.array([
            temperature_at(float(enthalpy))
            for enthalpy in static_enthalpy
        ])

    def _cp_at_station(self, station: Station) -> float:
        if station == 2 and self.stator_exit_air_state is not None:
            return self.stator_exit_air_state.cp_j_kg_k
        if station == 3 and self.rotor_exit_air_state is not None:
            return self.rotor_exit_air_state.cp_j_kg_k
        return GAS.C_p

    def _air_state_at_station(self, station: Station) -> AirState:
        if station == 2 and self.stator_exit_air_state is not None:
            return self.stator_exit_air_state
        if station == 3 and self.rotor_exit_air_state is not None:
            return self.rotor_exit_air_state
        return AirState.from_temperature_pressure(
            self.inlet_total_temperature,
            self.inlet_total_pressure * BAR,
        )

    def static_pressure(self, radius: float, station: Station) -> float:  # bar
        """Integrates dP/dr = rho V_theta^2 / r from the meanline pressure at the mean radius."""
        def log_pressure_gradient(r: float) -> float:
            tangential_velocity = self.law.tangential_velocity(r, station)
            air_state = self._air_state_at_station(station)
            return tangential_velocity**2 / (
                air_state.gas_constant_j_kg_k
                * self.static_temperature(r, station)
                * r
            )

        integral, _ = quad(log_pressure_gradient, self.annulus[station].mean_radius, radius)
        return self.mean_static_pressure[station] * math.exp(integral)

    def station_state(self, radius: float, station: Station) -> StationState:
        axial_velocity = float(self.axial_velocity(radius, station))
        tangential_velocity = float(self.law.tangential_velocity(radius, station))
        blade_speed = self.omega * radius
        static_temperature = float(self.static_temperature(radius, station))
        static_pressure = self.static_pressure(radius, station)
        local_state = AirState.from_temperature_pressure(
            static_temperature,
            static_pressure * BAR,
        )
        speed_of_sound = math.sqrt(
            local_state.gamma
            * local_state.gas_constant_j_kg_k
            * static_temperature
        )
        return StationState(
            radius=radius,
            axial_velocity=axial_velocity,
            tangential_velocity=tangential_velocity,
            blade_speed=blade_speed,
            static_temperature=static_temperature,
            static_pressure=static_pressure,
            density=local_state.density_kg_m3,
            mach=math.hypot(axial_velocity, tangential_velocity) / speed_of_sound,
            relative_mach=math.hypot(axial_velocity, tangential_velocity - blade_speed) / speed_of_sound,
            cp_j_kg_k=local_state.cp_j_kg_k,
            gamma=local_state.gamma,
            viscosity_pa_s=local_state.viscosity_pa_s,
        )

    def at_span(self, span_fraction: float) -> SpanPosition:
        stator_exit = self.station_state(self.annulus[2].radius_at(span_fraction), 2)
        rotor_exit = self.station_state(self.annulus[3].radius_at(span_fraction), 3)
        return SpanPosition(
            span_fraction=span_fraction,
            stator_exit=stator_exit,
            rotor_exit=rotor_exit,
            specific_work=float(self.specific_work(rotor_exit.radius)),
            degree_of_reaction=self.degree_of_reaction(stator_exit.static_pressure, rotor_exit.static_pressure),
        )

    @property
    def hub(self) -> SpanPosition:
        return self.at_span(0.0)

    @property
    def midspan(self) -> SpanPosition:
        return self.at_span(0.5)

    @property
    def tip(self) -> SpanPosition:
        return self.at_span(1.0)


@dataclass(frozen=True)
class SpanwiseConsistency:
    mass_flow_residual_kg_s: dict[int, float]
    mean_pressure_anchor_residual_bar: dict[int, float]
    mean_swirl_anchor_residual_m_s: dict[int, float]
    finite_state_values: bool
    rotor_work_residual_j_kg: float

    @property
    def converged(self) -> bool:
        return (
            self.finite_state_values
            and all(abs(residual) < 3e-2 for residual in self.mass_flow_residual_kg_s.values())
            and all(abs(residual) < 1e-8 for residual in self.mean_pressure_anchor_residual_bar.values())
            and all(abs(residual) < 1e-8 for residual in self.mean_swirl_anchor_residual_m_s.values())
            and abs(self.rotor_work_residual_j_kg) < 2.0
        )


# ---------------------------------------------------------------------------
# Meanline solution -> spanwise flow
# ---------------------------------------------------------------------------
def solve_radial_equilibrium(meanline: MeanlineResult, vortex_exponent: float = FREE_VORTEX) -> SpanwiseFlow:
    """Spanwise flow anchored to meanline swirl and pressure, with continuity calibrated at meanline density."""
    annulus_2 = Annulus.from_diameters(meanline.D_hub_2, meanline.D_tip_2)
    annulus_3 = Annulus.from_diameters(meanline.D_hub_3, meanline.D_tip_3)
    mean_swirl_2 = meanline.v_2 * math.sin(math.radians(meanline.alpha_2))
    mean_swirl_3 = meanline.v_3 * math.sin(math.radians(meanline.alpha_3))
    law = VortexLaw.through_mean_swirl(vortex_exponent, annulus_2.mean_radius, mean_swirl_2,
                                       annulus_3.mean_radius, mean_swirl_3)

    density_2 = (
        meanline.stator_exit_air_state.density_kg_m3
        if meanline.stator_exit_air_state is not None
        else meanline.P_s2 * BAR / (GAS.R * meanline.T_2)
    )
    density_3 = (
        meanline.rotor_exit_air_state.density_kg_m3
        if meanline.rotor_exit_air_state is not None
        else meanline.P_s3 * BAR / (GAS.R * meanline.T_3)
    )

    rotor_through_flow_fraction = meanline.m_dot_2 / meanline.m_dot_3

    def rotor_shape_adjustment(radius: Radius) -> Radius:
        return -2 * rotor_through_flow_fraction * _specific_work(law, annulus_2, annulus_3, meanline.omega, radius)

    return SpanwiseFlow(
        law=law,
        annulus={2: annulus_2, 3: annulus_3},
        axial_velocity_constant={
            2: axial_velocity_constant(law, 2, annulus_2, meanline.m_dot_2, density_2),
            3: axial_velocity_constant(
                law, 3, annulus_3, meanline.m_dot_3, density_3, rotor_shape_adjustment
            ),
        },
        mean_static_pressure={2: meanline.P_s2, 3: meanline.P_s3},
        omega=meanline.omega,
        inlet_total_temperature=meanline.T_01,
        inlet_total_pressure=meanline.P_01,
        stator_inlet_angle=meanline.alpha_1,
        inlet_air_state=meanline.inlet_air_state,
        stator_exit_air_state=meanline.stator_exit_air_state,
        rotor_exit_air_state=meanline.rotor_exit_air_state,
        rotor_inlet_total_enthalpy=meanline.rotor_inlet_total_enthalpy,
        rotor_through_flow_fraction=rotor_through_flow_fraction,
        rotor_coolant_total_enthalpy=meanline.rotor_coolant_total_enthalpy,
        rotor_heat_removed=meanline.rotor_heat_removed,
    )


def assess_spanwise_consistency(flow: SpanwiseFlow, meanline: MeanlineResult) -> SpanwiseConsistency:
    mass_flow_residuals: dict[int, float] = {}
    pressure_residuals: dict[int, float] = {}
    swirl_residuals: dict[int, float] = {}
    finite_state_values = True

    for station in (2, 3):
        annulus = flow.annulus[station]
        radii = annulus.radial_grid()
        states = tuple(flow.station_state(float(radius), station) for radius in radii)
        integrated_flow = 2 * math.pi * np.trapezoid(
            tuple(state.radius * state.density * state.axial_velocity for state in states),
            radii,
        )
        station_mass_flow = meanline.m_dot_2 if station == 2 else meanline.m_dot_3
        mass_flow_residuals[station] = float(integrated_flow - station_mass_flow)

        mean_state = flow.station_state(annulus.mean_radius, station)
        if station == 2:
            pressure_residuals[station] = mean_state.static_pressure - meanline.P_s2
            expected_swirl = meanline.v_2 * math.sin(math.radians(meanline.alpha_2))
        else:
            pressure_residuals[station] = mean_state.static_pressure - meanline.P_s3
            expected_swirl = meanline.v_3 * math.sin(math.radians(meanline.alpha_3))
        swirl_residuals[station] = mean_state.tangential_velocity - expected_swirl

        for state in states:
            if not all(math.isfinite(value) for value in (
                state.axial_velocity,
                state.tangential_velocity,
                state.static_temperature,
                state.static_pressure,
                state.density,
                state.mach,
                state.relative_mach,
            )) or state.density <= 0:
                finite_state_values = False

    rotor_work_residual = (
        flow.mass_averaged_specific_work()
        - meanline.work_euler
    )
    return SpanwiseConsistency(
        mass_flow_residual_kg_s=mass_flow_residuals,
        mean_pressure_anchor_residual_bar=pressure_residuals,
        mean_swirl_anchor_residual_m_s=swirl_residuals,
        finite_state_values=finite_state_values,
        rotor_work_residual_j_kg=float(rotor_work_residual),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
SPANWISE_TABLE_ROWS: tuple[tuple[str, Callable[[SpanPosition], float], str], ...] = (
    ("alpha_2 [deg]", lambda span: span.stator_exit.absolute_angle, ".2f"),
    ("beta_2 [deg]", lambda span: span.stator_exit.relative_angle, ".2f"),
    ("alpha_3 [deg]", lambda span: span.rotor_exit.absolute_angle, ".2f"),
    ("beta_3 [deg]", lambda span: span.rotor_exit.relative_angle, ".2f"),
    ("M_2", lambda span: span.stator_exit.mach, ".3f"),
    ("M_2rel", lambda span: span.stator_exit.relative_mach, ".3f"),
    ("M_3", lambda span: span.rotor_exit.mach, ".3f"),
    ("M_3rel", lambda span: span.rotor_exit.relative_mach, ".3f"),
    ("P_2 [bar]", lambda span: span.stator_exit.static_pressure, ".3f"),
    ("P_3 [bar]", lambda span: span.rotor_exit.static_pressure, ".3f"),
    ("T_2 [K]", lambda span: span.stator_exit.static_temperature, ".1f"),
    ("T_3 [K]", lambda span: span.rotor_exit.static_temperature, ".1f"),
    ("rho_2 [kg/m^3]", lambda span: span.stator_exit.density, ".3f"),
    ("rho_3 [kg/m^3]", lambda span: span.rotor_exit.density, ".3f"),
    ("C_x2 [m/s]", lambda span: span.stator_exit.axial_velocity, ".1f"),
    ("V_theta2 [m/s]", lambda span: span.stator_exit.tangential_velocity, ".1f"),
    ("U_2 [m/s]", lambda span: span.stator_exit.blade_speed, ".1f"),
    ("C_x3 [m/s]", lambda span: span.rotor_exit.axial_velocity, ".1f"),
    ("V_theta3 [m/s]", lambda span: span.rotor_exit.tangential_velocity, ".1f"),
    ("U_3 [m/s]", lambda span: span.rotor_exit.blade_speed, ".1f"),
    ("Work [kJ/kg]", lambda span: span.specific_work / 1e3, ".1f"),
    ("Degree of reaction", lambda span: span.degree_of_reaction, ".3f"),
)


SPAN_TRIANGLE_FIGURE_SIZE = (12.2, 15.0)  # in


def plot_spanwise_velocity_triangles(flow: SpanwiseFlow, title: str) -> Figure:
    """Stator exit (station 2, solid) and rotor exit (station 3, dashed) triangles at hub, midspan and tip."""
    figure, axes = plt.subplots(3, 1, figsize=SPAN_TRIANGLE_FIGURE_SIZE, layout="constrained")
    for ax, (name, span) in zip(axes, (("Hub", flow.hub), ("Midspan", flow.midspan), ("Tip", flow.tip))):
        triangles = [VelocityTriangle(state.blade_speed, state.axial_velocity, state.tangential_velocity,
                                      station=station)
                     for station, state in ((2, span.stator_exit), (3, span.rotor_exit))]
        radii = f"r_2 = {span.stator_exit.radius * 1e3:.1f} mm, r_3 = {span.rotor_exit.radius * 1e3:.1f} mm"
        VelocityTriangle.plot_combined(*triangles, ax=ax, title=f"{name}   ({radii})")
    figure.suptitle(title, x=0.01, ha="left", fontsize=13)
    return figure


def print_spanwise_table(flow: SpanwiseFlow) -> None:
    positions = {"hub": flow.hub, "midspan": flow.midspan, "tip": flow.tip}
    print(f"Vortex exponent n = {flow.law.exponent:g}")
    print(f"{'Quantity':<20}" + "".join(f"{name:>12}" for name in positions))
    print("-" * (20 + 12 * len(positions)))
    for label, value_of, number_format in SPANWISE_TABLE_ROWS:
        print(f"{label:<20}" + "".join(f"{value_of(span):12{number_format}}" for span in positions.values()))
