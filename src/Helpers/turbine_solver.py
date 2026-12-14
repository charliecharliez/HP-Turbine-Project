"""One- or multi-stage turbine: stages solved in sequence, each starting from the previous stage's exit."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TypeVar
from scipy.optimize import brentq

from Constraints.boundary_conditions import boundary_conditions
from Pipeline.Meanline.gas_props import AirState, GAS
from Pipeline.Meanline.solve_meanline import MeanlineResult, StageInlet
from Helpers.stage_solver import (Constraint, StageDesign, StageSolution, cooling_note, print_constraints,
                                  print_stage_report, solve_stage)
from Helpers.turbine_reporting import (
    build_stage_reports,
    print_spanwise_triangle_table,
    print_stage_station_report,
)

StageResult = TypeVar("StageResult")
SHARE_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------
# Design choices and records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TurbineDesign:
    """Every stage's design choices; each stage's inlet and pressure ratio are set here, overriding its own."""

    stages: tuple[StageDesign, ...] = (StageDesign(),)
    expansion_shares: tuple[float, ...] = (1.0,)  # each stage's share of the overall isentropic enthalpy drop
    inlet: StageInlet = field(default_factory=StageInlet)
    pressure_ratio: float = boundary_conditions.pressure_ratio_TS  # P_01 / P_s3 of the whole turbine

    def __post_init__(self) -> None:
        if len(self.stages) not in (1, 2):
            raise ValueError(f"Turbine design must contain one or two stages, got {len(self.stages)}")
        if len(self.expansion_shares) != len(self.stages):
            raise ValueError(f"{len(self.stages)} stages need as many expansion shares, "
                             f"got {len(self.expansion_shares)}")
        if any(
            isinstance(share, bool)
            or not isinstance(share, (int, float))
            or not math.isfinite(share)
            or share <= 0
            for share in self.expansion_shares
        ):
            raise ValueError(f"Expansion shares must be finite and positive, got {self.expansion_shares}")
        if not math.isclose(
            math.fsum(self.expansion_shares),
            1.0,
            rel_tol=0.0,
            abs_tol=SHARE_TOLERANCE,
        ):
            raise ValueError(f"Expansion shares must be positive and sum to 1, got {self.expansion_shares}")
        shaft_speeds = {stage.inputs.N_shaft for stage in self.stages}
        if len(shaft_speeds) > 1:
            raise ValueError(f"Every stage turns on the same shaft, got speeds {sorted(shaft_speeds)} rpm")

    def stage_exit_pressures(self) -> list[float]:  # bar
        """Static pressure after each stage once the stages up to it have taken their shares of the expansion."""
        inlet_state = AirState.from_temperature_pressure(
            self.inlet.T_0,
            self.inlet.P_0 * 1e5,
        )
        exit_state = AirState.isentropic_from_temperature_pressure(
            self.inlet.T_0,
            self.inlet.P_0 * 1e5,
            self.inlet.P_0 * 1e5 / self.pressure_ratio,
        )
        overall_drop = inlet_state.enthalpy_j_kg - exit_state.enthalpy_j_kg
        exit_pressures = []
        cumulative_share = 0.0
        for share in self.expansion_shares:
            cumulative_share += share
            target_drop = cumulative_share * overall_drop
            target_enthalpy = inlet_state.enthalpy_j_kg - target_drop
            lowest_pressure = exit_state.pressure_pa
            highest_pressure = inlet_state.pressure_pa

            def pressure_error(exit_pressure_pa: float) -> float:
                isentropic_exit = AirState.isentropic_from_state(inlet_state, exit_pressure_pa)
                return isentropic_exit.enthalpy_j_kg - target_enthalpy

            exit_pressure = brentq(pressure_error, lowest_pressure, highest_pressure)
            exit_pressures.append(exit_pressure / 1e5)
        return exit_pressures


@dataclass(frozen=True)
class TurbinePerformance:
    specific_work: float  # J/kg, every stage's work after its tip-clearance debit
    power_w: float
    exit_kinetic_energy_j_kg: float
    exit_swirl_kinetic_energy_j_kg: float
    total_to_total: float
    total_to_static: float
    work_shares: tuple[float, ...]  # each stage's fraction of the specific work


@dataclass(frozen=True)
class TurbineSolution:
    design: TurbineDesign
    stages: tuple[StageSolution, ...]
    performance: TurbinePerformance

    @property
    def converged(self) -> bool:
        return all(stage.converged for stage in self.stages)

    @property
    def rig_constraints(self) -> tuple[Constraint, ...]:
        return rig_constraints(self.stages[0].final.meanline)

    @property
    def constraints(self) -> tuple[Constraint, ...]:
        stage_constraints = tuple(constraint for stage in self.stages for constraint in stage.constraints)
        return stage_constraints + self.rig_constraints

    @property
    def feasible(self) -> bool:
        return self.converged and all(constraint.satisfied for constraint in self.constraints)


def rig_constraints(tested_rotor: MeanlineResult) -> tuple[Constraint, ...]:
    """AMBRA hub-to-tip range at the inlet and exit of the rotor it tests, the first one."""
    hub_tip_ratios = {
        "inlet": tested_rotor.D_hub_2 / tested_rotor.D_tip_2,
        "exit": tested_rotor.D_hub_3 / tested_rotor.D_tip_3,
    }
    constraints = []
    for location, ratio in hub_tip_ratios.items():
        constraints.append(Constraint(f"AMBRA rotor {location} hub/tip", ratio,
                                      boundary_conditions.rig_min_hub_tip_ratio, is_upper_limit=False))
        constraints.append(Constraint(f"AMBRA rotor {location} hub/tip", ratio,
                                      boundary_conditions.rig_max_hub_tip_ratio))
    return tuple(constraints)


# ---------------------------------------------------------------------------
# Solution
# ---------------------------------------------------------------------------
def stage_in_turbine(stage: StageDesign, inlet: StageInlet, exit_pressure: float,
                     stage_index: int) -> StageDesign:
    inputs = replace(stage.inputs, pressure_ratio=inlet.P_0 / exit_pressure)
    return replace(stage, stage_index=stage_index, inlet=inlet, inputs=inputs)


def solve_stages_in_sequence(design: TurbineDesign, solve: Callable[[StageDesign], StageResult],
                             meanline_of: Callable[[StageResult], MeanlineResult],
                             on_stage_complete: Callable[[int, int], None] | None = None) -> list[StageResult]:
    """Solve each stage from the previous stage's exit state down to its own exit pressure."""
    inlet = design.inlet
    results = []
    for stage_index, (stage, exit_pressure) in enumerate(
        zip(design.stages, design.stage_exit_pressures()),
        start=1,
    ):
        result = solve(stage_in_turbine(stage, inlet, exit_pressure, stage_index))
        results.append(result)
        inlet = meanline_of(result).exit_state()
        if on_stage_complete is not None:
            on_stage_complete(stage_index, len(design.stages))
    return results


def turbine_performance(inlet: StageInlet, meanlines: Sequence[MeanlineResult],
                        stage_work: Sequence[float]) -> TurbinePerformance:
    """Overall performance from the turbine inlet to the last stage's exit; work is per kg of main flow."""
    exit_state = meanlines[-1]
    specific_work = math.fsum(stage_work)
    coolant_ideal_power_static = math.fsum(
        meanline.coolant.total_mass_flow * meanline.coolant.isentropic_drop(exit_state.P_s3)
        for meanline in meanlines
    )
    coolant_ideal_power_total = math.fsum(
        meanline.coolant.total_mass_flow * meanline.coolant.isentropic_drop(exit_state.P_03)
        for meanline in meanlines
    )
    exit_swirl_velocity = exit_state.v_3 * math.sin(math.radians(exit_state.alpha_3))
    inlet_state = AirState.from_temperature_pressure(inlet.T_0, inlet.P_0 * 1e5)
    ideal_static = AirState.isentropic_from_temperature_pressure(
        inlet.T_0,
        inlet.P_0 * 1e5,
        exit_state.P_s3 * 1e5,
    )
    ideal_total = AirState.isentropic_from_temperature_pressure(
        inlet.T_0,
        inlet.P_0 * 1e5,
        exit_state.P_03 * 1e5,
    )
    ideal_work_static = (
        inlet_state.enthalpy_j_kg - ideal_static.enthalpy_j_kg + coolant_ideal_power_static / inlet.m_dot
    )
    ideal_work_total = (
        inlet_state.enthalpy_j_kg - ideal_total.enthalpy_j_kg + coolant_ideal_power_total / inlet.m_dot
    )
    return TurbinePerformance(
        specific_work=specific_work,
        power_w=specific_work * inlet.m_dot,
        exit_kinetic_energy_j_kg=0.5 * exit_state.v_3**2,
        exit_swirl_kinetic_energy_j_kg=0.5 * exit_swirl_velocity**2,
        total_to_total=specific_work / ideal_work_total,
        total_to_static=specific_work / ideal_work_static,
        work_shares=tuple(work / specific_work for work in stage_work),
    )


def solve_turbine(
    design: TurbineDesign = TurbineDesign(),
    on_stage_complete: Callable[[int, int], None] | None = None,
) -> TurbineSolution:
    stages = solve_stages_in_sequence(design, solve_stage, lambda solution: solution.final.meanline,
                                      on_stage_complete)
    performance = turbine_performance(design.inlet, [stage.final.meanline for stage in stages],
                                      [stage.efficiency.specific_work for stage in stages])
    return TurbineSolution(design, tuple(stages), performance)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_turbine_report(solution: TurbineSolution) -> None:
    stage_count = len(solution.stages)
    stage_reports = build_stage_reports(solution.stages)
    for number, stage in enumerate(solution.stages, start=1):
        print(f"{'=' * 30} Stage {number} of {stage_count} {'=' * 30}")
        print_stage_report(stage)
        print_spanwise_triangle_table(stage, stage_count)
        print_stage_station_report(stage_reports[number - 1])
        print()

    performance = solution.performance
    shares = ", ".join(f"{share:.3f}" for share in performance.work_shares)
    expansion = ", ".join(f"{share:.3f}" for share in solution.design.expansion_shares)
    print(f"{'=' * 30} Turbine {'=' * 30}")
    print(f"  {'Stages':<36}{stage_count:>12}")
    print(f"  {'Expansion shares (design)':<36}{expansion:>12}")
    print(f"  {'Work shares (result)':<36}{shares:>12}")
    print(f"  {'Specific work [kJ/kg]':<36}{performance.specific_work / 1e3:>12.1f}")
    print(f"  {'Power [MW]':<36}{performance.power_w / 1e6:>12.2f}")
    print(f"  {'Exit kinetic energy [kJ/kg]':<36}{performance.exit_kinetic_energy_j_kg / 1e3:>12.1f}")
    print(f"  {'Exit swirl kinetic energy [kJ/kg]':<36}"
          f"{performance.exit_swirl_kinetic_energy_j_kg / 1e3:>12.1f}")
    print(f"  {'eta_tt':<36}{performance.total_to_total:>12.4f}")
    print(f"  {'eta_ts':<36}{performance.total_to_static:>12.4f}")
    print()
    print_constraints(solution.rig_constraints)
    status = "feasible" if solution.feasible else "NOT feasible"
    print(f"Turbine is {status} ({cooling_note(solution.design.stages)})")
