import csv
import json
import math
import sys
from pathlib import Path

SRC_DIRECTORY = Path(__file__).resolve().parents[1]
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from Constraints.boundary_conditions import boundary_conditions
from Pipeline.Meanline.gas_props import AirState

REPOSITORY_DIRECTORY = SRC_DIRECTORY.parent
DESIGN_DIRECTORY = REPOSITORY_DIRECTORY / "runs" / "ui" / "264398d3-d30a-42a3-a0da-aa1c7879e26d"
DESIGN_REPORT = DESIGN_DIRECTORY / "turbine_report.csv"
DESIGN_REPORT_DETAILS = DESIGN_DIRECTORY / "turbine_report.json"


def corrected_mass_flow(
    mass_flow: float,  # kg/s
    gas_constant: float,  # J/(kg*K)
    total_temperature: float,  # K
    total_pressure: float,  # Pa
    diameter: float,  # m
) -> float:
    """Nondimensional corrected mass flow, m_dot * sqrt(R * T_0) / (P_0 * D^2)."""
    return mass_flow * math.sqrt(gas_constant * total_temperature) / (total_pressure * diameter**2)


def report_station(report_path: Path, location: str) -> dict[str, str]:
    """Row of the design report for the first station matching the given location."""
    with report_path.open(newline="") as report_file:
        rows = list(csv.DictReader(report_file))
    return next(row for row in rows if row["location"] == location)


def relative_mach_across_span(station: dict[str, str]) -> dict[str, float]:
    """Relative-frame Mach number at hub, midspan and tip of a report station."""
    span_positions = ("hub", "midspan", "tip")
    return {position: float(station[f"span_{position}_relative_mach"]) for position in span_positions}


def rotor_midspan_chord(report_details_path: Path) -> float:
    """True chord [m] of the first stage rotor at midspan."""
    report_details = json.loads(report_details_path.read_text())
    return float(report_details["stages"][0]["rotor_row"]["midspan_chord_m"])


def reynolds_number(
    density: float,  # kg/m^3
    velocity: float,  # m/s
    length: float,  # m
    viscosity: float,  # Pa*s
) -> float:
    """Reynolds number, rho * V * L / mu."""
    return density * velocity * length / viscosity


ROTOR_INLET = report_station(DESIGN_REPORT, "stator_exit_rotor_inlet")
ROTOR_EXIT = report_station(DESIGN_REPORT, "rotor_exit")

# ------------------------Engine Rotor Inlet State (relative frame)---------------

ROTOR_INLET_RELATIVE_SPEED = float(ROTOR_INLET["relative_speed_m_s"])  # m/s

ROTOR_INLET_STATIC_STATE = AirState.from_temperature_pressure(
    temperature_k=float(ROTOR_INLET["static_temperature_k"]),
    pressure_pa=float(ROTOR_INLET["static_pressure_pa"]),
)

ROTOR_INLET_RELATIVE_TOTAL_STATE = AirState.stagnation_state(
    entropy_state=ROTOR_INLET_STATIC_STATE,
    enthalpy_j_kg=ROTOR_INLET_STATIC_STATE.enthalpy_j_kg + 0.5 * ROTOR_INLET_RELATIVE_SPEED**2,
)

# ------------------------Non-dimensional Turbine Rotor Parameters---------------
# Determine non-dimensional parameters of the engine turbine

#   Corrected mass flow diagnostic, using rotor tip diameter and rotor inlet relative total conditions

CORRECTED_MASS_FLOW = corrected_mass_flow(
    mass_flow=boundary_conditions.m_dot,
    gas_constant=ROTOR_INLET_RELATIVE_TOTAL_STATE.gas_constant_j_kg_k,
    total_temperature=ROTOR_INLET_RELATIVE_TOTAL_STATE.temperature_k,
    total_pressure=ROTOR_INLET_RELATIVE_TOTAL_STATE.pressure_pa,
    diameter=float(ROTOR_INLET["tip_diameter_m"]),
)

#   Mach number in relative frame of rotor, at inlet and exit, across span (hub, midspan, and tip)

ROTOR_INLET_RELATIVE_MACH = relative_mach_across_span(ROTOR_INLET)
ROTOR_EXIT_RELATIVE_MACH = relative_mach_across_span(ROTOR_EXIT)

#   Exit Reynolds number, using rotor-relative exit speed and true midspan chord

ROTOR_EXIT_RELATIVE_SPEED = float(ROTOR_EXIT["relative_speed_m_s"])  # m/s

ROTOR_EXIT_STATIC_STATE = AirState.from_temperature_pressure(
    temperature_k=float(ROTOR_EXIT["static_temperature_k"]),
    pressure_pa=float(ROTOR_EXIT["static_pressure_pa"]),
)

ROTOR_EXIT_REYNOLDS = reynolds_number(
    density=ROTOR_EXIT_STATIC_STATE.density_kg_m3,
    velocity=ROTOR_EXIT_RELATIVE_SPEED,
    length=rotor_midspan_chord(DESIGN_REPORT_DETAILS),
    viscosity=ROTOR_EXIT_STATIC_STATE.viscosity_pa_s,
)

# ---------------------- Test Setup Parameters -------------------------------
# Determine test rig parameters such as tank pressure and inflow temperature
# to enforce engine-representative dimensionless parameters in testing