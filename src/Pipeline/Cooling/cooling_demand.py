"""Coolant each blade row needs to hold its bulk metal at the limit: the m* method with film cooling (ME533 highlights §3, §6)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from CoolProp import CoolProp

from Constraints.boundary_conditions import boundary_conditions
from Pipeline.Airfoil.airfoil import BladeRow, BladeSection
from Pipeline.Meanline.gas_props import AirState
from Pipeline.Meanline.solve_meanline import BAR, MeanlineResult, StageCoolant

RowKind = Literal["stator", "rotor"]

MAIN_FLOW_PERCENT_HEADER = f"% of {boundary_conditions.m_dot:g}"

HISTORICAL_MAX_MASS_RATIO = 2.8  # highest m* reached by the 1990s designs of Dailey Fig. 25
HISTORICAL_COOLANT_PERCENTAGE = {"stator": (9.0, 12.0), "rotor": (3.0, 4.0)}  # % of core flow, ME533 highlights; context only
FLAT_PLATE_NUSSELT_COEFFICIENT = 0.037  # chord-averaged, fully turbulent: Nu = 0.037 Re^0.8 Pr^(1/3)
ESTIMATED_PERIMETER_CHORD_RATIO = {"stator": 2.23, "rotor": 2.91}  # Bezier sections of the reference design


# ---------------------------------------------------------------------------
# Assumptions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EjectionSite:
    name: str
    flow_fraction: float  # share of the row's coolant leaving here
    angle_deg: float  # between the coolant jet and the mainstream; 90 deg carries no streamwise momentum

    def __post_init__(self) -> None:
        if not 0 < self.flow_fraction <= 1:
            raise ValueError(f"flow_fraction must be in (0, 1], got {self.flow_fraction}")
        if not 0 <= self.angle_deg <= 180:
            raise ValueError(f"angle_deg must be in [0, 180], got {self.angle_deg}")


VANE_EJECTION_SITES = (EjectionSite("films and trailing edge", 1.0, 30.0),)  # Dailey Fig. 17 example angle
ROTOR_EJECTION_SITES = (
    EjectionSite("trailing edge", 0.30, 0.0),  # streamwise slots, Dailey Fig. 15 region 7
    EjectionSite("films", 0.45, 90.0),  # angled radially, Dailey p. 18
    EjectionSite("tip", 0.25, 90.0),  # tip and dust holes, Dailey p. 19
)


@dataclass(frozen=True)
class CoolingAssumptions:
    """Every stated cooling input; defaults are the agreed baseline."""

    overall_temperature_distribution_factor: float = 0.4  # OTDF
    radial_temperature_distribution_factor: float = 0.2  # RTDF
    peak_span_fraction: float = 2 / 3  # share of the first vane's span designed for the OTDF peak
    cooling_efficiency: float = 0.6  # eta_c = (T_c,out - T_c,in) / (T_m - T_c,in)
    film_effectiveness: float = 0.4  # area-averaged eta_f
    coating_thermal_resistance_m2_k_w: float = 0.0  # thermal barrier coating thickness / conductivity
    pre_swirl_ratio: float = 1.0  # rotor coolant swirl / local disc speed at the pre-swirl nozzle exit
    pre_swirl_radius_ratio: float = 1.0  # pre-swirl nozzle radius / rotor blade root radius
    vane_ejection_sites: tuple[EjectionSite, ...] = VANE_EJECTION_SITES
    rotor_ejection_sites: tuple[EjectionSite, ...] = ROTOR_EJECTION_SITES
    ejection_total_pressure_ratio: float = 1.0  # ejected coolant / mainstream row-inlet total pressure, row frame
    metal_temperature_k: float = boundary_conditions.max_metal_temperature
    coolant_total_temperature_k: float = boundary_conditions.T_0_coolant
    coolant_total_pressure_pa: float = boundary_conditions.P_0_coolant * BAR
    compressor_delivery_temperature_k: float = boundary_conditions.T_0_coolant
    combustor_mean_temperature_k: float = boundary_conditions.T_01

    def __post_init__(self) -> None:
        for name in ("overall_temperature_distribution_factor", "radial_temperature_distribution_factor",
                     "coating_thermal_resistance_m2_k_w", "pre_swirl_ratio", "pre_swirl_radius_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative, got {value}")
        for name in ("peak_span_fraction", "film_effectiveness"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not 0 < self.cooling_efficiency <= 1:
            raise ValueError(f"cooling_efficiency must be in (0, 1], got {self.cooling_efficiency}")
        for name in ("vane_ejection_sites", "rotor_ejection_sites"):
            total_fraction = math.fsum(site.flow_fraction for site in getattr(self, name))
            if not math.isclose(total_fraction, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"{name} flow fractions must sum to 1, got {total_fraction}")
        if not math.isfinite(self.ejection_total_pressure_ratio) or self.ejection_total_pressure_ratio <= 0:
            raise ValueError(f"ejection_total_pressure_ratio must be positive, got {self.ejection_total_pressure_ratio}")
        if self.metal_temperature_k <= self.coolant_total_temperature_k:
            raise ValueError("metal temperature must exceed the coolant temperature")
        if self.combustor_mean_temperature_k <= self.compressor_delivery_temperature_k:
            raise ValueError("combustor mean temperature must exceed the compressor delivery temperature")

    @property
    def combustor_temperature_rise_k(self) -> float:
        return self.combustor_mean_temperature_k - self.compressor_delivery_temperature_k

    @property
    def hot_streak_rise_k(self) -> float:
        return self.overall_temperature_distribution_factor * self.combustor_temperature_rise_k

    @property
    def radial_profile_rise_k(self) -> float:
        return self.radial_temperature_distribution_factor * self.combustor_temperature_rise_k


# ---------------------------------------------------------------------------
# m* method
# ---------------------------------------------------------------------------
def cooling_effectiveness(gas_temperature_k: float, metal_temperature_k: float,
                          coolant_temperature_k: float) -> float:
    """epsilon = (T_g - T_m) / (T_g - T_c); zero or negative when the gas is no hotter than the metal limit."""
    return (gas_temperature_k - metal_temperature_k) / (gas_temperature_k - coolant_temperature_k)


def required_mass_ratio(effectiveness: float, cooling_efficiency: float, film_effectiveness: float) -> float:
    """m* = mdot_c cp_c / (h_g A_g) for a film-cooled wall; reduces to epsilon / [eta_c (1 - epsilon)] without film."""
    if effectiveness <= 0:
        return 0.0
    if effectiveness >= 1:
        raise ValueError(f"cooling effectiveness must be below 1, got {effectiveness}")
    film_relief = film_effectiveness * (1 - cooling_efficiency * (1 - effectiveness))
    return max(effectiveness - film_relief, 0.0) / (cooling_efficiency * (1 - effectiveness))


def effectiveness_for_mass_ratio(mass_ratio: float, cooling_efficiency: float, film_effectiveness: float) -> float:
    """Inverse of required_mass_ratio for a positive m*."""
    numerator = mass_ratio * cooling_efficiency + film_effectiveness * (1 - cooling_efficiency)
    denominator = 1 + cooling_efficiency * (mass_ratio - film_effectiveness)
    return numerator / denominator


def metal_temperature_for_effectiveness(gas_temperature_k: float, coolant_temperature_k: float,
                                        effectiveness: float) -> float:
    return gas_temperature_k - effectiveness * (gas_temperature_k - coolant_temperature_k)


# ---------------------------------------------------------------------------
# Gas-side heat transfer and wetted area
# ---------------------------------------------------------------------------
def prandtl_number(state: AirState) -> float:
    return float(CoolProp.PropsSI("PRANDTL", "T", state.temperature_k, "P", state.pressure_pa, "Air"))


def flat_plate_heat_transfer_coefficient(state: AirState, speed_m_s: float, chord_m: float) -> float:  # W/(m^2 K)
    """Chord-averaged turbulent flat-plate coefficient at the row-exit static state and row-frame speed."""
    reynolds = state.density_kg_m3 * speed_m_s * chord_m / state.viscosity_pa_s
    prandtl = prandtl_number(state)
    nusselt = FLAT_PLATE_NUSSELT_COEFFICIENT * reynolds**0.8 * prandtl ** (1 / 3)
    conductivity = state.cp_j_kg_k * state.viscosity_pa_s / prandtl  # W/(m K)
    return nusselt * conductivity / chord_m


def coated_heat_transfer_coefficient(heat_transfer_coefficient: float, coating_resistance_m2_k_w: float) -> float:
    return 1 / (1 / heat_transfer_coefficient + coating_resistance_m2_k_w)


def stanton_number(heat_transfer_coefficient: float, state: AirState, speed_m_s: float) -> float:
    return heat_transfer_coefficient / (state.density_kg_m3 * speed_m_s * state.cp_j_kg_k)


def section_perimeter_m(section: BladeSection) -> float:
    outline = section.airfoil.coordinates()
    closed_outline = np.vstack((outline, outline[:1]))
    perimeter_in_axial_chords = np.sum(np.linalg.norm(np.diff(closed_outline, axis=0), axis=1))
    return float(perimeter_in_axial_chords) * section.axial_chord


def wetted_area_m2(row: BladeRow) -> float:
    """Airfoil surface of every blade in the row, endwalls excluded."""
    mean_perimeter = float(np.mean([section_perimeter_m(section) for section in row.sections.values()]))
    return mean_perimeter * row.height * row.blade_count


def estimated_wetted_area_m2(row_kind: RowKind, pitch_chord: float, height_m: float, mean_radius_m: float) -> float:
    """Airfoil surface before the profiles exist: perimeter / pitch summed around the annulus, times the height."""
    blade_count_times_chord_m = 2 * math.pi * mean_radius_m / pitch_chord
    return ESTIMATED_PERIMETER_CHORD_RATIO[row_kind] * blade_count_times_chord_m * height_m


# ---------------------------------------------------------------------------
# Row gas and coolant temperatures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GasZone:
    area_fraction: float  # share of the row's wetted area
    gas_temperature_k: float  # total, in the row frame


def stator_gas_zones(inlet_total_temperature_k: float, assumptions: CoolingAssumptions) -> tuple[GasZone, ...]:
    """OTDF peak over the vane's middle span and the mean elsewhere."""
    peak = GasZone(assumptions.peak_span_fraction, inlet_total_temperature_k + assumptions.hot_streak_rise_k)
    ends = GasZone(1 - assumptions.peak_span_fraction, inlet_total_temperature_k)
    return tuple(zone for zone in (peak, ends) if zone.area_fraction > 0)


def rotor_inlet_relative_total_state(meanline: MeanlineResult) -> AirState:
    stator_exit = meanline.stator_exit_air_state
    if stator_exit is None:
        raise ValueError("the meanline result carries no stator exit air state")
    relative_total_enthalpy = stator_exit.enthalpy_j_kg + meanline.w_2**2 / 2
    return AirState.stagnation_state(stator_exit, relative_total_enthalpy)


def rotor_gas_zones(meanline: MeanlineResult, assumptions: CoolingAssumptions) -> tuple[GasZone, ...]:
    """Rotor-relative inlet total temperature raised by the radial profile peak."""
    relative_total = rotor_inlet_relative_total_state(meanline)
    return (GasZone(1.0, relative_total.temperature_k + assumptions.radial_profile_rise_k),)


def rotor_coolant_relative_temperature(coolant_total_temperature_k: float, blade_root_speed_m_s: float,
                                       coolant_cp_j_kg_k: float, pre_swirl_ratio: float,
                                       pre_swirl_radius_ratio: float) -> float:
    """Coolant total temperature in the rotor frame at the blade root, from rothalpy after the pre-swirl nozzle."""
    nozzle_disc_speed = pre_swirl_radius_ratio * blade_root_speed_m_s  # m/s
    nozzle_swirl = pre_swirl_ratio * nozzle_disc_speed  # m/s
    rothalpy_change = blade_root_speed_m_s**2 / 2 - nozzle_disc_speed * nozzle_swirl  # J/kg
    return coolant_total_temperature_k + rothalpy_change / coolant_cp_j_kg_k


# ---------------------------------------------------------------------------
# Row demand
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ZoneDemand:
    zone: GasZone
    effectiveness: float
    mass_ratio: float  # m*
    coolant_mass_flow_kg_s: float


@dataclass(frozen=True)
class RowCoolingDemand:
    row_kind: RowKind
    coolant_temperature_k: float  # in the row frame
    supply_pressure_ratio: float  # coolant supply total pressure / row inlet total pressure in the row frame
    heat_transfer_coefficient_w_m2_k: float  # bare-wall gas side
    effective_heat_transfer_coefficient_w_m2_k: float  # with the coating resistance
    stanton_number: float
    wetted_area_m2: float
    zones: tuple[ZoneDemand, ...]

    @property
    def coolant_mass_flow_kg_s(self) -> float:
        return math.fsum(zone.coolant_mass_flow_kg_s for zone in self.zones)

    @property
    def main_flow_percentage(self) -> float:
        return 100 * self.coolant_mass_flow_kg_s / boundary_conditions.m_dot

    @property
    def limiting_gas_temperature_k(self) -> float:
        return max(zone.zone.gas_temperature_k for zone in self.zones)

    @property
    def peak_mass_ratio(self) -> float:
        return max(zone.mass_ratio for zone in self.zones)

    @property
    def exceeds_historical_mass_ratio(self) -> bool:
        return self.peak_mass_ratio > HISTORICAL_MAX_MASS_RATIO


def row_cooling_demand(row_kind: RowKind, zones: tuple[GasZone, ...],
                       gas_exit_state: AirState, row_frame_exit_speed_m_s: float, chord_m: float,
                       wetted_area: float, coolant_temperature_k: float, row_inlet_total_pressure_pa: float,
                       assumptions: CoolingAssumptions) -> RowCoolingDemand:
    coolant_state = AirState.from_temperature_pressure(coolant_temperature_k, assumptions.coolant_total_pressure_pa)
    bare_coefficient = flat_plate_heat_transfer_coefficient(gas_exit_state, row_frame_exit_speed_m_s, chord_m)
    effective_coefficient = coated_heat_transfer_coefficient(bare_coefficient,
                                                             assumptions.coating_thermal_resistance_m2_k_w)
    zone_demands = []
    for zone in zones:
        effectiveness = cooling_effectiveness(zone.gas_temperature_k, assumptions.metal_temperature_k,
                                              coolant_temperature_k)
        mass_ratio = required_mass_ratio(effectiveness, assumptions.cooling_efficiency,
                                         assumptions.film_effectiveness)
        zone_area = zone.area_fraction * wetted_area
        coolant_mass_flow = mass_ratio * effective_coefficient * zone_area / coolant_state.cp_j_kg_k
        zone_demands.append(ZoneDemand(zone, effectiveness, mass_ratio, coolant_mass_flow))
    return RowCoolingDemand(
        row_kind=row_kind,
        coolant_temperature_k=coolant_temperature_k,
        supply_pressure_ratio=assumptions.coolant_total_pressure_pa / row_inlet_total_pressure_pa,
        heat_transfer_coefficient_w_m2_k=bare_coefficient,
        effective_heat_transfer_coefficient_w_m2_k=effective_coefficient,
        stanton_number=stanton_number(bare_coefficient, gas_exit_state, row_frame_exit_speed_m_s),
        wetted_area_m2=wetted_area,
        zones=tuple(zone_demands),
    )


def stator_cooling_demand(meanline: MeanlineResult, stator: BladeRow,
                          assumptions: CoolingAssumptions = CoolingAssumptions()) -> RowCoolingDemand:
    return sized_stator_cooling_demand(meanline, stator.midspan.chord, wetted_area_m2(stator), assumptions)


def sized_stator_cooling_demand(meanline: MeanlineResult, chord_m: float, wetted_area: float,
                                assumptions: CoolingAssumptions = CoolingAssumptions()) -> RowCoolingDemand:
    if meanline.stator_exit_air_state is None:
        raise ValueError("the meanline result carries no stator exit air state")
    return row_cooling_demand(
        row_kind="stator",
        zones=stator_gas_zones(meanline.T_01, assumptions),
        gas_exit_state=meanline.stator_exit_air_state,
        row_frame_exit_speed_m_s=meanline.v_2,
        chord_m=chord_m,
        wetted_area=wetted_area,
        coolant_temperature_k=assumptions.coolant_total_temperature_k,
        row_inlet_total_pressure_pa=meanline.P_01 * BAR,
        assumptions=assumptions,
    )


def rotor_coolant_supply_temperature(meanline: MeanlineResult, assumptions: CoolingAssumptions) -> float:  # K
    """Rotor coolant total temperature in the rotor frame where it enters the blade root."""
    supply_cp = AirState.from_temperature_pressure(
        assumptions.coolant_total_temperature_k,
        assumptions.coolant_total_pressure_pa,
    ).cp_j_kg_k
    blade_root_speed = meanline.omega * meanline.D_hub_2 / 2  # m/s
    return rotor_coolant_relative_temperature(
        assumptions.coolant_total_temperature_k,
        blade_root_speed,
        supply_cp,
        assumptions.pre_swirl_ratio,
        assumptions.pre_swirl_radius_ratio,
    )


def rotor_cooling_demand(meanline: MeanlineResult, rotor: BladeRow,
                         assumptions: CoolingAssumptions = CoolingAssumptions()) -> RowCoolingDemand:
    return sized_rotor_cooling_demand(meanline, rotor.midspan.chord, wetted_area_m2(rotor), assumptions)


def sized_rotor_cooling_demand(meanline: MeanlineResult, chord_m: float, wetted_area: float,
                               assumptions: CoolingAssumptions = CoolingAssumptions()) -> RowCoolingDemand:
    if meanline.rotor_exit_air_state is None:
        raise ValueError("the meanline result carries no rotor exit air state")
    return row_cooling_demand(
        row_kind="rotor",
        zones=rotor_gas_zones(meanline, assumptions),
        gas_exit_state=meanline.rotor_exit_air_state,
        row_frame_exit_speed_m_s=meanline.w_3,
        chord_m=chord_m,
        wetted_area=wetted_area,
        coolant_temperature_k=rotor_coolant_supply_temperature(meanline, assumptions),
        row_inlet_total_pressure_pa=rotor_inlet_relative_total_state(meanline).pressure_pa,
        assumptions=assumptions,
    )


def coolant_ejection_temperature(coolant_inlet_temperature_k: float, assumptions: CoolingAssumptions) -> float:
    """Coolant leaving the row, heated as the cooling efficiency defines: T_c,out = T_c,in + eta_c (T_m - T_c,in)."""
    temperature_rise = assumptions.cooling_efficiency * (assumptions.metal_temperature_k - coolant_inlet_temperature_k)
    return coolant_inlet_temperature_k + temperature_rise


def heat_pickup(coolant_inlet_temperature_k: float, assumptions: CoolingAssumptions) -> float:  # J/kg of coolant
    """Enthalpy the coolant gains inside the row, drawn from the mainstream through the blade wall."""
    pressure = assumptions.coolant_total_pressure_pa
    ejection_temperature = coolant_ejection_temperature(coolant_inlet_temperature_k, assumptions)
    inlet = AirState.from_temperature_pressure(coolant_inlet_temperature_k, pressure)
    ejected = AirState.from_temperature_pressure(ejection_temperature, pressure)
    return ejected.enthalpy_j_kg - inlet.enthalpy_j_kg


def rotor_heat_pickup(meanline: MeanlineResult, assumptions: CoolingAssumptions) -> float:  # J/kg of rotor coolant
    return heat_pickup(rotor_coolant_supply_temperature(meanline, assumptions), assumptions)


def stage_coolant(assumptions: CoolingAssumptions, vane_mass_flow_kg_s: float = 0.0,
                  rotor_mass_flow_kg_s: float = 0.0, rotor_ejection_relative_swirl_m_s: float = 0.0,
                  rotor_heat_pickup_j_kg: float = 0.0) -> StageCoolant:
    """Coolant the meanline mixes in, supplied as the assumptions state; the vane's heat pickup follows from them."""
    return StageCoolant(
        vane_mass_flow=vane_mass_flow_kg_s,
        rotor_mass_flow=rotor_mass_flow_kg_s,
        total_temperature=assumptions.coolant_total_temperature_k,
        total_pressure=assumptions.coolant_total_pressure_pa / BAR,
        pre_swirl_ratio=assumptions.pre_swirl_ratio,
        pre_swirl_radius_ratio=assumptions.pre_swirl_radius_ratio,
        rotor_ejection_relative_swirl=rotor_ejection_relative_swirl_m_s,
        vane_heat_pickup=heat_pickup(assumptions.coolant_total_temperature_k, assumptions),
        rotor_heat_pickup=rotor_heat_pickup_j_kg,
    )


# ---------------------------------------------------------------------------
# Mixing loss (Hartsel, Dailey Fig. 16), each ejection site injecting at the row exit Mach number
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoolantMixing:
    row_kind: RowKind
    mass_fraction: float  # coolant / mainstream through the row
    injection_mach: float  # row exit, row frame
    temperature_ratio: float  # ejected coolant / mainstream row-inlet total temperature, row frame
    ejection_speed_m_s: float  # row frame
    velocity_ratio: float  # ejected coolant / mainstream row-exit speed, row frame
    sites: tuple[EjectionSite, ...]
    hartsel_total_pressure_loss_ratio: float  # full Hartsel Delta P / P_0, thermal and momentum terms
    total_pressure_loss_ratio: float  # Delta P / P_0 beyond the aligned, mainstream-speed jet the meanline mixes in
    pressure_loss_coefficient: float  # Y = Delta P / (P_02 - p_2) of total_pressure_loss_ratio

    @property
    def streamwise_fraction(self) -> float:
        """Flow-weighted cosine of the jet angles: the share of the jet speed aligned with the mainstream."""
        return math.fsum(site.flow_fraction * math.cos(math.radians(site.angle_deg)) for site in self.sites)


def ejection_speed(ejection_total_temperature_k: float, ejection_total_pressure_pa: float,
                   exit_static_pressure_pa: float) -> float:  # m/s
    """Isentropic jet speed of coolant expanding from its ejection total state to the row exit static pressure."""
    if ejection_total_pressure_pa <= exit_static_pressure_pa:
        return 0.0
    total_state = AirState.from_temperature_pressure(ejection_total_temperature_k, ejection_total_pressure_pa)
    jet_state = AirState.isentropic_from_state(total_state, exit_static_pressure_pa)
    return math.sqrt(2 * (total_state.enthalpy_j_kg - jet_state.enthalpy_j_kg))


def hartsel_total_pressure_loss(gamma: float, injection_mach: float, mass_fraction: float,
                                temperature_ratio: float, velocity_ratio: float, ejection_angle_deg: float) -> float:
    """Delta P / P_0 = (gamma / 2) M_inj^2 m_c [1 + T_c / T_0 - 2 (V_c / V_0) cos(alpha)]."""
    momentum_term = 2 * velocity_ratio * math.cos(math.radians(ejection_angle_deg))
    return gamma / 2 * injection_mach**2 * mass_fraction * (1 + temperature_ratio - momentum_term)


def pressure_loss_coefficient(total_pressure_loss_ratio: float, exit_mach: float, gamma: float) -> float:
    """Y = Delta P / (P_02 - p_2) for a loss stated as a fraction of the mainstream total pressure."""
    exit_total_to_static = (1 + (gamma - 1) / 2 * exit_mach**2) ** (gamma / (gamma - 1))
    return total_pressure_loss_ratio * exit_total_to_static / (exit_total_to_static - 1)


def coolant_mixing(row_kind: RowKind, coolant_mass_flow_kg_s: float, mainstream_mass_flow_kg_s: float,
                   exit_state: AirState, exit_speed_m_s: float, exit_mach: float,
                   mainstream_total_temperature_k: float, mainstream_total_pressure_pa: float,
                   coolant_inlet_temperature_k: float, sites: tuple[EjectionSite, ...],
                   assumptions: CoolingAssumptions) -> CoolantMixing:
    ejected_temperature = coolant_ejection_temperature(coolant_inlet_temperature_k, assumptions)
    ejected_total_pressure = assumptions.ejection_total_pressure_ratio * mainstream_total_pressure_pa
    jet_speed = ejection_speed(ejected_temperature, ejected_total_pressure, exit_state.pressure_pa)
    mass_fraction = coolant_mass_flow_kg_s / mainstream_mass_flow_kg_s
    temperature_ratio = ejected_temperature / mainstream_total_temperature_k
    velocity_ratio = jet_speed / exit_speed_m_s
    hartsel_loss_ratio = math.fsum(
        hartsel_total_pressure_loss(exit_state.gamma, exit_mach, site.flow_fraction * mass_fraction,
                                    temperature_ratio, velocity_ratio, site.angle_deg)
        for site in sites
    )
    meanline_jet_loss_ratio = hartsel_total_pressure_loss(exit_state.gamma, exit_mach, mass_fraction,
                                                          temperature_ratio, 1.0, 0.0)
    loss_ratio = hartsel_loss_ratio - meanline_jet_loss_ratio
    return CoolantMixing(
        row_kind=row_kind,
        mass_fraction=mass_fraction,
        injection_mach=exit_mach,
        temperature_ratio=temperature_ratio,
        ejection_speed_m_s=jet_speed,
        velocity_ratio=velocity_ratio,
        sites=sites,
        hartsel_total_pressure_loss_ratio=hartsel_loss_ratio,
        total_pressure_loss_ratio=loss_ratio,
        pressure_loss_coefficient=pressure_loss_coefficient(loss_ratio, exit_mach, exit_state.gamma),
    )


def stator_coolant_mixing(meanline: MeanlineResult,
                          assumptions: CoolingAssumptions = CoolingAssumptions()) -> CoolantMixing:
    if meanline.stator_exit_air_state is None:
        raise ValueError("the meanline result carries no stator exit air state")
    return coolant_mixing(
        row_kind="stator",
        coolant_mass_flow_kg_s=meanline.coolant.vane_mass_flow,
        mainstream_mass_flow_kg_s=meanline.m_dot,
        exit_state=meanline.stator_exit_air_state,
        exit_speed_m_s=meanline.v_2,
        exit_mach=meanline.M_2,
        mainstream_total_temperature_k=meanline.T_01,
        mainstream_total_pressure_pa=meanline.P_01 * BAR,
        coolant_inlet_temperature_k=assumptions.coolant_total_temperature_k,
        sites=assumptions.vane_ejection_sites,
        assumptions=assumptions,
    )


def rotor_coolant_mixing(meanline: MeanlineResult,
                         assumptions: CoolingAssumptions = CoolingAssumptions()) -> CoolantMixing:
    if meanline.rotor_exit_air_state is None:
        raise ValueError("the meanline result carries no rotor exit air state")
    relative_total = rotor_inlet_relative_total_state(meanline)
    return coolant_mixing(
        row_kind="rotor",
        coolant_mass_flow_kg_s=meanline.coolant.rotor_mass_flow,
        mainstream_mass_flow_kg_s=meanline.m_dot_2,
        exit_state=meanline.rotor_exit_air_state,
        exit_speed_m_s=meanline.w_3,
        exit_mach=meanline.M_3rel,
        mainstream_total_temperature_k=relative_total.temperature_k,
        mainstream_total_pressure_pa=relative_total.pressure_pa,
        coolant_inlet_temperature_k=rotor_coolant_supply_temperature(meanline, assumptions),
        sites=assumptions.rotor_ejection_sites,
        assumptions=assumptions,
    )


def rotor_ejection_relative_swirl(mixing: CoolantMixing, meanline: MeanlineResult) -> float:  # m/s
    """Mass-averaged rotor-frame tangential velocity of the jets, their streamwise parts aligned with the exit flow."""
    streamwise_speed = mixing.ejection_speed_m_s * mixing.streamwise_fraction
    return streamwise_speed * math.sin(math.radians(meanline.beta_3))


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_cooling_demand(demands: tuple[RowCoolingDemand, ...]) -> None:
    print(f"{'Row':<12}{'T_g [K]':>9}{'T_c [K]':>9}{'eps':>7}{'m*':>7}{'h_g [W/m2K]':>13}{'St':>9}"
          f"{'A_g [m2]':>10}{'P_c/P_0':>9}{'mdot_c [kg/s]':>15}{MAIN_FLOW_PERCENT_HEADER:>9}")
    for demand in demands:
        label = demand.row_kind
        for zone in demand.zones:
            print(f"{label:<12}{zone.zone.gas_temperature_k:>9.1f}{demand.coolant_temperature_k:>9.1f}"
                  f"{zone.effectiveness:>7.3f}{zone.mass_ratio:>7.3f}"
                  f"{demand.effective_heat_transfer_coefficient_w_m2_k:>13.0f}{demand.stanton_number:>9.5f}"
                  f"{zone.zone.area_fraction * demand.wetted_area_m2:>10.4f}{demand.supply_pressure_ratio:>9.3f}"
                  f"{zone.coolant_mass_flow_kg_s:>15.4f}{100 * zone.coolant_mass_flow_kg_s / boundary_conditions.m_dot:>9.2f}")
            label = ""
        flag = "  m* above historical range" if demand.exceeds_historical_mass_ratio else ""
        print(f"{'':<12}{'row total':>63}{demand.coolant_mass_flow_kg_s:>30.4f}"
              f"{demand.main_flow_percentage:>9.2f}{flag}")


def print_coolant_mixing(mixings: tuple[CoolantMixing, ...]) -> None:
    print(f"{'Row':<12}{'m_c/m':>9}{'M_inj':>8}{'T_c/T_0':>9}{'V_c [m/s]':>11}{'V_c/V_0':>9}{'stream':>8}"
          f"{'Hartsel':>10}{'applied':>10}{'Y':>10}")
    for mixing in mixings:
        print(f"{mixing.row_kind:<12}{mixing.mass_fraction:>9.4f}{mixing.injection_mach:>8.3f}"
              f"{mixing.temperature_ratio:>9.3f}{mixing.ejection_speed_m_s:>11.1f}{mixing.velocity_ratio:>9.3f}"
              f"{mixing.streamwise_fraction:>8.3f}{mixing.hartsel_total_pressure_loss_ratio:>10.5f}"
              f"{mixing.total_pressure_loss_ratio:>10.5f}{mixing.pressure_loss_coefficient:>10.5f}")
        for site in mixing.sites:
            print(f"{'':<14}{site.name}: {site.flow_fraction:.0%} of the row's coolant at {site.angle_deg:g} deg")
    print("  Hartsel and applied are Delta P / P_0; applied excludes the thermal mixing the meanline already resolves.")
    print("  stream is the flow-weighted cosine of the jet angles, the share of jet speed aligned with the mainstream.")


if __name__ == "__main__":
    from Helpers.turbine_solver import solve_turbine
    from Helpers.design_config import SELECTED_DESIGN

    final = solve_turbine(SELECTED_DESIGN).stages[0].final
    print_cooling_demand((
        stator_cooling_demand(final.meanline, final.stator),
        rotor_cooling_demand(final.meanline, final.rotor),
    ))
