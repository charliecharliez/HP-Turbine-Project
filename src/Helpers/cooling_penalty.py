"""Cooling penalty: a cooled turbine against the same design solved without coolant (roadmap C06)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from Constraints.boundary_conditions import boundary_conditions
from Helpers.design_models import JsonObject
from Helpers.turbine_solver import TurbineDesign, TurbineSolution, solve_turbine
from Pipeline.Cooling.cooling_demand import (HISTORICAL_COOLANT_PERCENTAGE, HISTORICAL_MAX_MASS_RATIO,
                                             MAIN_FLOW_PERCENT_HEADER, CoolantMixing, RowCoolingDemand)


@dataclass(frozen=True)
class RowCoolantLedger:
    stage_index: int
    demand: RowCoolingDemand
    mixing: CoolantMixing

    @property
    def historical_percentage_range(self) -> tuple[float, float]:
        return HISTORICAL_COOLANT_PERCENTAGE[self.demand.row_kind]


@dataclass(frozen=True)
class CoolingPenalty:
    cooled: TurbineSolution
    uncooled: TurbineSolution

    @property
    def rows(self) -> tuple[RowCoolantLedger, ...]:
        return coolant_ledger(self.cooled)

    @property
    def coolant_mass_flow_kg_s(self) -> float:
        return math.fsum(stage.final.meanline.coolant.total_mass_flow for stage in self.cooled.stages)

    @property
    def coolant_percentage(self) -> float:  # % of the 30 kg/s main flow
        return 100 * self.coolant_mass_flow_kg_s / boundary_conditions.m_dot

    @property
    def compressor_delivery_mass_flow_kg_s(self) -> float:
        """Main flow through the combustor plus the coolant that bypasses it."""
        return self.cooled.design.inlet.m_dot + self.coolant_mass_flow_kg_s

    @property
    def specific_work_change_j_kg(self) -> float:  # per kg of main flow
        return self.cooled.performance.specific_work - self.uncooled.performance.specific_work

    @property
    def power_change_w(self) -> float:
        return self.cooled.performance.power_w - self.uncooled.performance.power_w

    @property
    def total_to_total_change(self) -> float:
        return self.cooled.performance.total_to_total - self.uncooled.performance.total_to_total

    @property
    def total_to_static_change(self) -> float:
        return self.cooled.performance.total_to_static - self.uncooled.performance.total_to_static


def uncooled_design(design: TurbineDesign) -> TurbineDesign:
    if all(stage.cooling is None for stage in design.stages):
        raise ValueError("the design has no cooled stage to compare against")
    return replace(design, stages=tuple(replace(stage, cooling=None) for stage in design.stages))


def coolant_ledger(solution: TurbineSolution) -> tuple[RowCoolantLedger, ...]:
    rows = []
    for stage_index, stage in enumerate(solution.stages, start=1):
        final = stage.final
        row_records = ((final.stator_cooling, final.stator_mixing), (final.rotor_cooling, final.rotor_mixing))
        for demand, mixing in row_records:
            if demand is not None and mixing is not None:
                rows.append(RowCoolantLedger(stage_index, demand, mixing))
    return tuple(rows)


def cooling_penalty(cooled: TurbineSolution, uncooled: TurbineSolution | None = None) -> CoolingPenalty:
    """Penalty of a solved cooled turbine; the uncooled comparison is solved here unless given."""
    if uncooled is None:
        uncooled = solve_turbine(uncooled_design(cooled.design))
    return CoolingPenalty(cooled, uncooled)


# ---------------------------------------------------------------------------
# Records and reporting
# ---------------------------------------------------------------------------
def _performance_snapshot(solution: TurbineSolution) -> JsonObject:
    performance = solution.performance
    return {
        "specific_work_j_kg": performance.specific_work,
        "power_w": performance.power_w,
        "total_to_total_efficiency": performance.total_to_total,
        "total_to_static_efficiency": performance.total_to_static,
        "converged": solution.converged,
        "feasible": solution.feasible,
    }


def row_coolant_snapshot(row: RowCoolantLedger) -> JsonObject:
    demand = row.demand
    lowest_percentage, highest_percentage = row.historical_percentage_range
    return {
        "stage_index": row.stage_index,
        "row_kind": demand.row_kind,
        "coolant_mass_flow_kg_s": demand.coolant_mass_flow_kg_s,
        "main_flow_percentage": demand.main_flow_percentage,
        "historical_percentage_range": [lowest_percentage, highest_percentage],
        "limiting_gas_temperature_k": demand.limiting_gas_temperature_k,
        "coolant_temperature_k": demand.coolant_temperature_k,
        "peak_mass_ratio": demand.peak_mass_ratio,
        "exceeds_historical_mass_ratio": demand.exceeds_historical_mass_ratio,
        "heat_transfer_coefficient_w_m2_k": demand.effective_heat_transfer_coefficient_w_m2_k,
        "stanton_number": demand.stanton_number,
        "wetted_area_m2": demand.wetted_area_m2,
        "supply_pressure_ratio": demand.supply_pressure_ratio,
        "mixing_pressure_loss_coefficient": row.mixing.pressure_loss_coefficient,
        "ejection_speed_m_s": row.mixing.ejection_speed_m_s,
    }


def cooling_penalty_snapshot(penalty: CoolingPenalty) -> JsonObject:
    return {
        "basis": f"Work per kg of the {boundary_conditions.m_dot:g} kg/s main flow; efficiencies charge each coolant "
                 "stream its own ideal expansion from the compressor-delivery supply state.",
        "uncooled": _performance_snapshot(penalty.uncooled),
        "cooled": _performance_snapshot(penalty.cooled),
        "specific_work_change_j_kg": penalty.specific_work_change_j_kg,
        "power_change_w": penalty.power_change_w,
        "total_to_total_change": penalty.total_to_total_change,
        "total_to_static_change": penalty.total_to_static_change,
        "coolant_mass_flow_kg_s": penalty.coolant_mass_flow_kg_s,
        "coolant_main_flow_percentage": penalty.coolant_percentage,
        "compressor_delivery_mass_flow_kg_s": penalty.compressor_delivery_mass_flow_kg_s,
        "rows": [row_coolant_snapshot(row) for row in penalty.rows],
    }


def print_cooling_penalty(penalty: CoolingPenalty) -> None:
    uncooled = penalty.uncooled.performance
    cooled = penalty.cooled.performance
    print(f"{'=' * 30} Cooling penalty {'=' * 30}")
    print(f"  {'':<34}{'uncooled':>12}{'cooled':>12}{'change':>12}")
    performance_rows = (
        ("Specific work [kJ/kg main flow]", uncooled.specific_work / 1e3, cooled.specific_work / 1e3, ".1f"),
        ("Power [MW]", uncooled.power_w / 1e6, cooled.power_w / 1e6, ".3f"),
        ("eta_tt", uncooled.total_to_total, cooled.total_to_total, ".4f"),
        ("eta_ts", uncooled.total_to_static, cooled.total_to_static, ".4f"),
    )
    for label, uncooled_value, cooled_value, number_format in performance_rows:
        change = cooled_value - uncooled_value
        print(f"  {label:<34}{uncooled_value:>12{number_format}}{cooled_value:>12{number_format}}"
              f"{change:>+12{number_format}}")
    print()
    print(f"  {'Stage':<7}{'Row':<8}{'mdot_c [kg/s]':>14}{MAIN_FLOW_PERCENT_HEADER:>9}{'historical %':>14}{'peak m*':>9}"
          f"{'P_c/P_0':>9}{'Y_mix':>9}")
    for row in penalty.rows:
        demand = row.demand
        lowest_percentage, highest_percentage = row.historical_percentage_range
        flag = "  m* above historical range" if demand.exceeds_historical_mass_ratio else ""
        print(f"  {row.stage_index:<7}{demand.row_kind:<8}{demand.coolant_mass_flow_kg_s:>14.4f}"
              f"{demand.main_flow_percentage:>9.2f}{f'{lowest_percentage:g}-{highest_percentage:g}':>14}"
              f"{demand.peak_mass_ratio:>9.3f}{demand.supply_pressure_ratio:>9.3f}"
              f"{row.mixing.pressure_loss_coefficient:>9.4f}{flag}")
    print(f"  {'Total':<15}{penalty.coolant_mass_flow_kg_s:>14.4f}{penalty.coolant_percentage:>9.2f}")
    print(f"  Compressor delivery [kg/s] {penalty.compressor_delivery_mass_flow_kg_s:.3f} "
          f"(main flow through the combustor plus coolant that bypasses it)")
    print("  Work is per kg of main flow; efficiencies charge each coolant stream its own ideal expansion "
          "from the supply state.")
    print(f"  Historical ranges (ME533 highlights) are context, not targets; m* is flagged above "
          f"{HISTORICAL_MAX_MASS_RATIO:g}.")
