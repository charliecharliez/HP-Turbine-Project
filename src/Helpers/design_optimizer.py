"""Differential-evolution optimization of one- and two-stage turbines: screened fast, then verified with the full loop."""
from __future__ import annotations

import math
import json
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Literal, TypeVar
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from Constraints.boundary_conditions import boundary_conditions
from Pipeline.Airfoil.airfoil import estimated_airfoil_params, stagger_chart_covers
from Pipeline.Cooling.cooling_demand import (CoolantMixing, CoolingAssumptions, RowCoolingDemand,
                                             estimated_wetted_area_m2, rotor_coolant_mixing,
                                             rotor_ejection_relative_swirl, rotor_heat_pickup, sized_rotor_cooling_demand,
                                             sized_stator_cooling_demand, stage_coolant, stator_coolant_mixing)
from Pipeline.Losses.losses_solver import (RowLossInputs, StageEfficiency, rotor_row_inputs, row_loss, stage_efficiency,
                                           stator_row_inputs, with_coolant_mixing)
from Pipeline.Meanline.solve_meanline import Inputs, MeanlineResult, StageCoolant, solve_meanline
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import solve_radial_equilibrium
from Helpers.design_models import ProgressCallback
from Helpers.design_space import ExitFlowLimits, VariableBounds
from Helpers.stage_solver import (COOLANT_TOLERANCE, EJECTION_SWIRL_TOLERANCE, HEAT_PICKUP_TOLERANCE, LOSS_TOLERANCE,
                                  MAX_PASSES, Constraint, StageDesign, cooling_constraints, inputs_with_losses,
                                  loss_change, stage_constraints)
from Helpers.turbine_solver import (TurbineDesign, TurbinePerformance, TurbineSolution, rig_constraints,
                            solve_stages_in_sequence, solve_turbine, turbine_performance)

MODEL_ERRORS = (ValueError, ArithmeticError)
RADIUS_DECIMALS = 4  # m, radii rounded down so blade speeds never exceed their targets
SHAFT_SPEED_DECIMALS = -1  # rpm
REACTION_DECIMALS = 2
ANGLE_DECIMALS = 1  # deg
SHARE_DECIMALS = 2
VARIABLES_PER_STAGE = 4  # radius ratio, reaction, stator exit angle, rotor exit angle
MODEL_FAILURE_PENALTY = 10.0
INFEASIBLE_OFFSET = 1.0  # ranks every infeasible design below every feasible one
POPULATION_SIZE = 15  # multiplier of the number of variables
MAX_GENERATIONS = 300
CONVERGENCE_TOLERANCE = 1e-4
CANDIDATES_TO_VERIFY = 6
FIRST_GUESS = Inputs(loss_kinetic_stator=0.08, loss_kinetic_rotor=0.10)
OptimizationMode = Literal["efficiency", "efficiency_total_to_total", "power", "pareto"]
T = TypeVar("T")
R = TypeVar("R")


class CandidateStatus(str, Enum):
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    FAILED = "failed"
    NON_CONVERGED = "non_converged"


@dataclass(frozen=True)
class OptimizerCandidate:
    candidate_id: str
    stage_count: int
    status: CandidateStatus
    efficiency: float
    power_w: float
    design: TurbineDesign | None
    variables: tuple[float, ...]
    constraints: tuple[Constraint, ...] = ()
    converged: bool | None = None
    error: str = ""
    cfd_status: str = "not_requested"
    coolant_percentage: float = math.nan  # % of the main flow
    total_to_total_efficiency: float | None = None


@dataclass(frozen=True)
class DesignSpace:
    """Maps a vector of design variables to a turbine whose mean line runs on from stage to stage."""

    stage_count: int
    bounds: VariableBounds = field(default_factory=VariableBounds)
    base_stage: StageDesign = field(
        default_factory=lambda: StageDesign(inputs=FIRST_GUESS, cooling=CoolingAssumptions())
    )
    exit_flow_limits: ExitFlowLimits | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bounds, VariableBounds):
            raise ValueError("bounds must be a VariableBounds instance")
        if self.exit_flow_limits is not None and not isinstance(self.exit_flow_limits, ExitFlowLimits):
            raise ValueError("exit_flow_limits must be None or an ExitFlowLimits instance")
        if (
            isinstance(self.stage_count, bool)
            or not isinstance(self.stage_count, int)
            or self.stage_count not in (1, 2)
        ):
            raise ValueError(f"stage_count must be 1 or 2, got {self.stage_count!r}")
        if self.stage_count == 2:
            lower, upper = self.bounds.expansion_share
            feasible_lower = max(lower, 1.0 - upper)
            feasible_upper = min(upper, 1.0 - lower)
            if feasible_lower >= feasible_upper:
                raise ValueError("expansion_share bounds cannot produce a valid two-stage split")

    def scipy_bounds(self) -> list[tuple[float, float]]:
        bounds = self.bounds
        per_stage = [bounds.radius_ratio, bounds.reaction, bounds.stator_exit_angle, bounds.rotor_exit_angle]
        share_bounds = bounds.expansion_share
        if self.stage_count == 2:
            lower, upper = share_bounds
            share_bounds = (max(lower, 1.0 - upper), min(upper, 1.0 - lower))
        shares = [share_bounds] * (self.stage_count - 1)
        geometry = (
            [bounds.stator_aspect_ratio, bounds.rotor_aspect_ratio, bounds.stator_zweifel, bounds.rotor_zweifel]
            if self.stage_count == 1 else []
        )
        return [bounds.shaft_speed, bounds.blade_speed, *per_stage * self.stage_count, *shares, *geometry]

    def decode(self, variables: Sequence[float]) -> TurbineDesign:
        """Build a turbine from an in-range variable vector at practical resolution."""
        expected_length = len(self.scipy_bounds())
        if len(variables) != expected_length:
            raise ValueError(f"expected {expected_length} design variables, got {len(variables)}")
        candidate_bounds = self.scipy_bounds()
        values = []
        for index, value in enumerate(variables):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise ValueError(f"design variable {index} must be a finite number")
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"design variable {index} must be a finite number")
            lower, upper = candidate_bounds[index]
            if not lower <= numeric_value <= upper:
                raise ValueError(
                    f"design variable {index} must be within [{lower}, {upper}], got {numeric_value}"
                )
            values.append(numeric_value)

        shaft_speed = round_within_bounds(values[0], SHAFT_SPEED_DECIMALS, self.bounds.shaft_speed)
        blade_speed = values[1]
        stage_variables = np.reshape(
            values[2 : 2 + VARIABLES_PER_STAGE * self.stage_count],
            (self.stage_count, VARIABLES_PER_STAGE),
        )
        share_index = 2 + VARIABLES_PER_STAGE * self.stage_count
        leading_shares = (
            [round_within_bounds(values[share_index], SHARE_DECIMALS, candidate_bounds[share_index])]
            if self.stage_count == 2 else []
        )
        omega = shaft_speed * 2 * math.pi / 60

        stages = []
        rotor_exit_radius = round_down(blade_speed / omega, RADIUS_DECIMALS)
        for index, (radius_ratio, reaction, alpha_2, beta_3) in enumerate(stage_variables):
            if index == 0:
                stator_exit_radius = round_down(rotor_exit_radius / radius_ratio, RADIUS_DECIMALS)
            else:
                stator_exit_radius = rotor_exit_radius
                rotor_exit_radius = round_down(stator_exit_radius * radius_ratio, RADIUS_DECIMALS)
            inputs = replace(self.base_stage.inputs, N_shaft=shaft_speed, radius_2=stator_exit_radius,
                             radius_3=rotor_exit_radius,
                             degree_of_reaction=round_within_bounds(float(reaction), REACTION_DECIMALS,
                                                                  self.bounds.reaction),
                             alpha_2=round_within_bounds(float(alpha_2), ANGLE_DECIMALS,
                                                         self.bounds.stator_exit_angle),
                             beta_3=round_within_bounds(float(beta_3), ANGLE_DECIMALS,
                                                        self.bounds.rotor_exit_angle))
            stage = replace(self.base_stage, inputs=inputs)
            if self.stage_count == 1:
                stator_aspect, rotor_aspect, stator_zweifel, rotor_zweifel = values[share_index:]
                stage = replace(
                    stage,
                    stator=replace(stage.stator, aspect_ratio=stator_aspect, zweifel=stator_zweifel),
                    rotor=replace(stage.rotor, aspect_ratio=rotor_aspect, zweifel=rotor_zweifel),
                )
            if self.exit_flow_limits is not None:
                stage = replace(stage, exit_flow_limits=self.exit_flow_limits)
            stages.append(stage)

        final_share = 1.0 - math.fsum(leading_shares)
        if leading_shares and leading_shares[0] == round(leading_shares[0], SHARE_DECIMALS):
            final_share = round(final_share, SHARE_DECIMALS)
        if leading_shares:
            lower, upper = self.bounds.expansion_share
            if math.isclose(final_share, lower, rel_tol=0.0, abs_tol=1e-14):
                final_share = lower
            elif math.isclose(final_share, upper, rel_tol=0.0, abs_tol=1e-14):
                final_share = upper
        shares = (*leading_shares, final_share)
        if self.stage_count == 2 and any(
            not self.bounds.expansion_share[0] <= share <= self.bounds.expansion_share[1]
            for share in shares
        ):
            raise ValueError(f"decoded expansion shares are outside their bounds: {shares}")
        return TurbineDesign(stages=tuple(stages), expansion_shares=shares)


def round_down(value: float, decimals: int) -> float:
    factor = 10**decimals
    return math.floor(value * factor + 1e-9) / factor


def round_within_bounds(value: float, decimals: int, bounds: tuple[float, float]) -> float:
    rounded = round(value, decimals)
    return rounded if bounds[0] <= rounded <= bounds[1] else value


def design_key(design: TurbineDesign) -> tuple[float, ...]:
    stage_values = [(stage.inputs.N_shaft, stage.inputs.radius_2, stage.inputs.radius_3,
                     stage.inputs.degree_of_reaction, stage.inputs.alpha_2, stage.inputs.beta_3)
                    for stage in design.stages]
    geometry = tuple(
        value
        for stage in design.stages
        for value in (stage.stator.aspect_ratio, stage.rotor.aspect_ratio, stage.stator.zweifel, stage.rotor.zweifel)
    )
    return tuple(value for values in stage_values for value in values) + design.expansion_shares + geometry


# ---------------------------------------------------------------------------
# Screening with estimated blade geometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScreenedStage:
    inputs: Inputs  # with the loss coefficients converged against estimated blade geometry
    meanline: MeanlineResult
    efficiency: StageEfficiency
    constraints: tuple[Constraint, ...]


@dataclass(frozen=True)
class ScreenedTurbine:
    design: TurbineDesign
    stages: tuple[ScreenedStage, ...] = ()
    performance: TurbinePerformance | None = None
    error: str = ""

    @property
    def constraints(self) -> tuple[Constraint, ...]:
        if not self.stages:
            return ()
        stage_constraints = tuple(constraint for stage in self.stages for constraint in stage.constraints)
        return stage_constraints + rig_constraints(self.stages[0].meanline)

    @property
    def feasible(self) -> bool:
        return not self.error and all(constraint.satisfied for constraint in self.constraints)

    @property
    def coolant_percentage(self) -> float:  # % of the main flow
        return coolant_percentage(stage.meanline for stage in self.stages)


def coolant_percentage(meanlines: Iterable[MeanlineResult]) -> float:  # % of the main flow
    coolant_mass_flow = math.fsum(meanline.coolant.total_mass_flow for meanline in meanlines)  # kg/s
    return 100 * coolant_mass_flow / boundary_conditions.m_dot


def screened_row_coolant(meanline: MeanlineResult, row_inputs: RowLossInputs,
                         assumptions: CoolingAssumptions) -> tuple[RowCoolingDemand, CoolantMixing]:
    """Coolant demand and mixing of one row, its wetted area estimated from the screened pitch-to-chord ratio."""
    geometry = row_inputs.geometry
    mean_radius = (geometry.hub_radius_exit + geometry.tip_radius_exit) / 2  # m
    wetted_area = estimated_wetted_area_m2(row_inputs.row_kind, geometry.pitch_chord, geometry.height, mean_radius)
    if row_inputs.row_kind == "stator":
        demand = sized_stator_cooling_demand(meanline, geometry.chord, wetted_area, assumptions)
        return demand, stator_coolant_mixing(meanline, assumptions)
    demand = sized_rotor_cooling_demand(meanline, geometry.chord, wetted_area, assumptions)
    return demand, rotor_coolant_mixing(meanline, assumptions)


def coolant_settled(used: StageCoolant, predicted: StageCoolant) -> bool:
    return (
        abs(predicted.vane_mass_flow - used.vane_mass_flow) < COOLANT_TOLERANCE
        and abs(predicted.rotor_mass_flow - used.rotor_mass_flow) < COOLANT_TOLERANCE
        and abs(predicted.rotor_ejection_relative_swirl - used.rotor_ejection_relative_swirl)
        < EJECTION_SWIRL_TOLERANCE
        and abs(predicted.rotor_heat_pickup - used.rotor_heat_pickup) < HEAT_PICKUP_TOLERANCE
    )


def screen_stage(design: StageDesign) -> ScreenedStage:
    """Meanline-loss loop with estimated blade geometry; raises ValueError on model failures and stagger-chart gaps."""
    inputs = design.inputs
    if design.cooling is not None:
        initial_coolant = stage_coolant(design.cooling, inputs.coolant.vane_mass_flow, inputs.coolant.rotor_mass_flow)
        inputs = replace(inputs, coolant=initial_coolant)
    demands: tuple[RowCoolingDemand, ...] = ()
    for _ in range(MAX_PASSES):
        meanline = solve_meanline(inputs, design.inlet)
        stator_params = estimated_airfoil_params(design.stator, meanline.alpha_1, meanline.alpha_2)
        rotor_params = estimated_airfoil_params(design.rotor, meanline.beta_2, meanline.beta_3)
        stator_inputs = stator_row_inputs(meanline, stator_params, design.stage_index)
        rotor_inputs = rotor_row_inputs(meanline, rotor_params, design.stage_index)
        stator_loss = row_loss(stator_inputs.geometry, stator_inputs.flow)
        rotor_loss = row_loss(rotor_inputs.geometry, rotor_inputs.flow)
        predicted_coolant = inputs.coolant
        if design.cooling is not None:
            stator_demand, stator_mixing = screened_row_coolant(meanline, stator_inputs, design.cooling)
            rotor_demand, rotor_mixing = screened_row_coolant(meanline, rotor_inputs, design.cooling)
            demands = (stator_demand, rotor_demand)
            stator_loss = with_coolant_mixing(stator_loss, stator_mixing.pressure_loss_coefficient,
                                              stator_inputs.flow.exit_mach, stator_inputs.flow.gamma)
            rotor_loss = with_coolant_mixing(rotor_loss, rotor_mixing.pressure_loss_coefficient,
                                             rotor_inputs.flow.exit_mach, rotor_inputs.flow.gamma)
            predicted_coolant = replace(
                inputs.coolant,
                vane_mass_flow=stator_demand.coolant_mass_flow_kg_s,
                rotor_mass_flow=rotor_demand.coolant_mass_flow_kg_s,
                rotor_ejection_relative_swirl=rotor_ejection_relative_swirl(rotor_mixing, meanline),
                rotor_heat_pickup=rotor_heat_pickup(meanline, design.cooling),
            )
        losses_settled = loss_change(inputs, stator_loss, rotor_loss) < LOSS_TOLERANCE
        if losses_settled and coolant_settled(inputs.coolant, predicted_coolant):
            break
        inputs = replace(inputs_with_losses(inputs, stator_loss, rotor_loss), coolant=predicted_coolant)
    else:
        raise ValueError("Screening loss loop did not converge")

    spanwise_flow = solve_radial_equilibrium(meanline, design.vortex_exponent)
    for span in (spanwise_flow.hub, spanwise_flow.tip):
        stator_covered = stagger_chart_covers(meanline.alpha_1, span.stator_exit.absolute_angle)
        rotor_covered = stagger_chart_covers(span.stator_exit.relative_angle, span.rotor_exit.relative_angle)
        if not (stator_covered and rotor_covered):
            raise ValueError(f"Stagger chart: span fraction {span.span_fraction:g} outside KO Fig. 5")

    chart_warning_count = len(stator_loss.chart_warnings + rotor_loss.chart_warnings)
    constraints = stage_constraints(meanline, inputs.N_shaft, spanwise_flow.hub.degree_of_reaction,
                                    chart_warning_count, design.exit_flow_limits)
    if design.cooling is not None:
        constraints += cooling_constraints(demands, design.cooling)
    return ScreenedStage(
        inputs=inputs,
        meanline=meanline,
        efficiency=stage_efficiency(meanline, rotor_loss),
        constraints=constraints,
    )


def screen_turbine(design: TurbineDesign) -> ScreenedTurbine:
    """Fast estimate of a turbine; model failures are recorded instead of raised."""
    try:
        stages = solve_stages_in_sequence(design, screen_stage, lambda stage: stage.meanline)
    except MODEL_ERRORS as error:
        return ScreenedTurbine(design, error=f"{type(error).__name__}: {error}")
    performance = turbine_performance(design.inlet, [stage.meanline for stage in stages],
                                      [stage.efficiency.specific_work for stage in stages])
    return ScreenedTurbine(design, tuple(stages), performance)


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------
def constraint_violation(constraint: Constraint) -> float:
    """Amount by which a constraint is exceeded, relative to its limit."""
    excess = constraint.value - constraint.limit if constraint.is_upper_limit else constraint.limit - constraint.value
    return max(0.0, excess) / max(abs(constraint.limit), 1.0)


def screened_objective(screened: ScreenedTurbine, mode: OptimizationMode) -> float:
    if screened.performance is None:
        raise ValueError("screened performance is unavailable")
    if mode == "efficiency":
        return screened.performance.total_to_static
    if mode == "efficiency_total_to_total":
        return screened.performance.total_to_total
    if mode == "power":
        return screened.performance.power_w
    raise ValueError(f"unsupported differential-evolution mode: {mode}")


def penalized_objective(
    variables: np.ndarray,
    space: DesignSpace,
    mode: OptimizationMode = "efficiency",
) -> float:
    """Negative screened objective for feasible designs; penalties above zero otherwise."""
    try:
        design = space.decode(variables)
    except ValueError:
        return MODEL_FAILURE_PENALTY
    screened = screen_turbine(design)
    if screened.error or screened.performance is None:
        return MODEL_FAILURE_PENALTY
    violation = math.fsum(constraint_violation(constraint) for constraint in screened.constraints)
    if violation > 0:
        return INFEASIBLE_OFFSET + violation
    return -screened_objective(screened, mode)


@dataclass(frozen=True)
class OptimizationResult:
    space: DesignSpace
    evaluations: int
    generations: int
    message: str
    verified: tuple[TurbineSolution, ...]  # full-loop solutions of the best distinct screened-feasible designs
    verification_errors: tuple[tuple[TurbineDesign, str], ...]
    screened_efficiency: dict[tuple[float, ...], float]  # screened objective of each verified design, by design key
    mode: OptimizationMode = "efficiency"
    candidates: tuple[OptimizerCandidate, ...] = ()

    @property
    def selected(self) -> TurbineSolution | None:
        """Most efficient verified feasible design, using the selected efficiency definition."""
        feasible = [solution for solution in self.verified if solution.feasible]
        if self.mode == "efficiency_total_to_total":
            return max(feasible, key=lambda solution: solution.performance.total_to_total, default=None)
        return max(feasible, key=lambda solution: solution.performance.total_to_static, default=None)


def best_distinct_designs(space: DesignSpace, population: np.ndarray, energies: np.ndarray,
                          count: int) -> list[tuple[TurbineDesign, float]]:
    """Screened-feasible designs of the final population, best first, without repeats."""
    designs: list[tuple[TurbineDesign, float]] = []
    seen: set[tuple[float, ...]] = set()
    for index in np.argsort(energies):
        if energies[index] >= 0 or len(designs) == count:
            break
        design = space.decode(population[index])
        key = design_key(design)
        if key not in seen:
            seen.add(key)
            designs.append((design, -float(energies[index])))
    return designs


def map_in_processes(function: Callable[[T], R], items: Sequence[T], workers: int) -> Iterator[R]:
    """Results of function over items in order, in parallel processes unless workers is 1 (-1 uses every core)."""
    if workers == 1 or len(items) <= 1:
        yield from map(function, items)
        return
    process_count = (os.cpu_count() or 1) if workers == -1 else workers
    with ProcessPoolExecutor(max_workers=min(process_count, len(items))) as executor:
        yield from executor.map(function, items)


def screen_population_member(member: tuple[DesignSpace, int, tuple[float, ...]]) -> OptimizerCandidate:
    space, index, variables = member
    candidate_id = f"{space.stage_count}-{index + 1}"
    try:
        design = space.decode(variables)
        screened = screen_turbine(design)
    except MODEL_ERRORS as error:
        return OptimizerCandidate(
            candidate_id=candidate_id, stage_count=space.stage_count, status=CandidateStatus.FAILED,
            efficiency=math.nan, power_w=math.nan, design=None, variables=variables,
            error=f"{type(error).__name__}: {error}",
        )
    coolant = math.nan
    total_to_total_efficiency = None
    if screened.error or screened.performance is None:
        status = CandidateStatus.FAILED
        efficiency = math.nan
        power_w = math.nan
    else:
        status = CandidateStatus.FEASIBLE if screened.feasible else CandidateStatus.INFEASIBLE
        efficiency = screened.performance.total_to_static
        total_to_total_efficiency = screened.performance.total_to_total
        power_w = screened.performance.power_w
        coolant = screened.coolant_percentage
    return OptimizerCandidate(
        candidate_id=candidate_id, stage_count=space.stage_count, status=status, efficiency=efficiency,
        power_w=power_w, design=design, variables=variables, constraints=screened.constraints,
        error=screened.error, coolant_percentage=coolant, total_to_total_efficiency=total_to_total_efficiency,
    )


def verify_design(design: TurbineDesign) -> tuple[TurbineSolution | None, str]:
    """Full-loop solution of a design, or the model error that stopped it."""
    try:
        return solve_turbine(design), ""
    except MODEL_ERRORS as error:
        return None, f"{type(error).__name__}: {error}"


def optimize_turbine(
    space: DesignSpace,
    mode: OptimizationMode,
    seed: int = 1,
    workers: int = 1,
    max_generations: int = MAX_GENERATIONS,
    progress: ProgressCallback | None = None,
) -> OptimizationResult:
    """Optimize one objective by differential evolution, then verify the best distinct designs."""
    if mode not in ("efficiency", "efficiency_total_to_total", "power"):
        raise ValueError("unsupported differential-evolution mode")
    generation = 0

    def report_generation(variables: np.ndarray, convergence: float) -> bool:
        nonlocal generation
        generation += 1
        if progress is not None:
            progress(f"{mode.title()} search generations (maximum)", generation, max_generations)
        return False

    if progress is not None:
        progress(f"{mode.title()} search initial population", None, None)
    search = differential_evolution(
        penalized_objective, space.scipy_bounds(), args=(space, mode), seed=seed, workers=workers,
        updating="deferred", popsize=POPULATION_SIZE, maxiter=max_generations, tol=CONVERGENCE_TOLERANCE,
        polish=False, callback=report_generation if progress is not None else None,
    )

    verified: list[TurbineSolution] = []
    verification_errors: list[tuple[TurbineDesign, str]] = []
    screened_efficiency: dict[tuple[float, ...], float] = {}
    candidates: list[OptimizerCandidate] = []
    if progress is not None:
        progress(f"{mode.title()} final population screening", 0, len(search.population))
    population = [(space, index, tuple(float(value) for value in variables))
                  for index, variables in enumerate(search.population)]
    for count, candidate in enumerate(map_in_processes(screen_population_member, population, workers), start=1):
        candidates.append(candidate)
        if progress is not None:
            progress(f"{mode.title()} final population screening", count, len(population))
    selected = best_distinct_designs(space, search.population, search.population_energies, CANDIDATES_TO_VERIFY)
    if progress is not None:
        progress(f"{mode.title()} candidate verification", 0, len(selected))
    for design, efficiency in selected:
        screened_efficiency[design_key(design)] = efficiency
    selected_designs = [design for design, _ in selected]
    verifications = map_in_processes(verify_design, selected_designs, workers)
    for count, (design, (solution, error)) in enumerate(zip(selected_designs, verifications), start=1):
        if solution is not None:
            verified.append(solution)
        else:
            verification_errors.append((design, error))
        if progress is not None:
            progress(f"{mode.title()} candidate verification", count, len(selected))
    candidates_by_key = {
        design_key(candidate.design): candidate
        for candidate in candidates
        if candidate.design is not None
    }
    for solution in verified:
        key = design_key(solution.design)
        candidate = candidates_by_key.get(key)
        if candidate is not None:
            status = CandidateStatus.NON_CONVERGED if not solution.converged else (
                CandidateStatus.FEASIBLE if solution.feasible else CandidateStatus.INFEASIBLE
            )
            updated = replace(
                candidate,
                status=status,
                efficiency=solution.performance.total_to_static,
                total_to_total_efficiency=solution.performance.total_to_total,
                power_w=solution.performance.power_w,
                constraints=solution.constraints,
                converged=solution.converged,
                coolant_percentage=coolant_percentage(stage.final.meanline for stage in solution.stages),
            )
            candidates_by_key[key] = updated
    for design, error in verification_errors:
        key = design_key(design)
        candidate = candidates_by_key.get(key)
        if candidate is not None:
            candidates_by_key[key] = replace(
                candidate,
                status=CandidateStatus.FAILED,
                converged=None,
                error=error,
            )
    candidates = [
        replace(
            candidates_by_key[design_key(candidate.design)],
            candidate_id=candidate.candidate_id,
            variables=candidate.variables,
        )
        if candidate.design is not None else candidate
        for candidate in candidates
    ]
    return OptimizationResult(
        space,
        search.nfev,
        search.nit,
        search.message,
        tuple(verified),
        tuple(verification_errors),
        screened_efficiency,
        mode,
        tuple(candidates),
    )


def pareto_frontier(candidates: Sequence[OptimizerCandidate]) -> tuple[OptimizerCandidate, ...]:
    """Return feasible nondominated candidates that maximize efficiency and power."""
    feasible = [
        candidate
        for candidate in candidates
        if candidate.status == CandidateStatus.FEASIBLE
        and math.isfinite(candidate.efficiency)
        and math.isfinite(candidate.power_w)
    ]
    frontier = []
    for candidate in feasible:
        dominated = any(
            other.efficiency >= candidate.efficiency
            and other.power_w >= candidate.power_w
            and (
                other.efficiency > candidate.efficiency
                or other.power_w > candidate.power_w
            )
            for other in feasible
        )
        if not dominated:
            frontier.append(candidate)
    return tuple(sorted(
        frontier,
        key=lambda candidate: (-candidate.efficiency, -candidate.power_w),
    ))


@dataclass(frozen=True)
class MultiModeOptimizationResult:
    efficiency: tuple[OptimizationResult, ...]
    power: tuple[OptimizationResult, ...]
    pareto: tuple[OptimizerCandidate, ...]
    candidates: tuple[OptimizerCandidate, ...]


@dataclass(frozen=True)
class FinalSelection:
    objective_mode: OptimizationMode
    stage_count: int | None
    candidate: OptimizerCandidate
    alternatives: tuple[OptimizerCandidate, ...]
    cfd_status: str = "not_requested"
    validation_status: str = "provisional_meanline"


def _selectable_candidates(
    candidates: Sequence[OptimizerCandidate],
    stage_count: int | None = None,
) -> tuple[OptimizerCandidate, ...]:
    if stage_count is not None and stage_count not in (1, 2):
        raise ValueError(f"unsupported stage count: {stage_count}")
    selectable = [
        candidate
        for candidate in candidates
        if candidate.status == CandidateStatus.FEASIBLE
        and candidate.converged is not False
        and math.isfinite(candidate.efficiency)
        and math.isfinite(candidate.power_w)
        and (stage_count is None or candidate.stage_count == stage_count)
    ]
    return tuple(selectable)


def _candidate_key(candidate: OptimizerCandidate) -> tuple[object, ...]:
    return (
        candidate.stage_count,
        candidate.candidate_id,
        candidate.variables,
    )


def select_final_candidate(
    candidates: Sequence[OptimizerCandidate],
    objective_mode: OptimizationMode,
    stage_count: int | None = None,
) -> FinalSelection:
    if objective_mode not in ("efficiency", "efficiency_total_to_total", "power", "pareto"):
        raise ValueError(
            f"unsupported objective_mode: {objective_mode}"
        )
    selectable = _selectable_candidates(candidates, stage_count)
    if not selectable:
        raise ValueError("no feasible converged candidate is available for final selection")

    if objective_mode == "efficiency":
        selected = max(selectable, key=lambda candidate: candidate.efficiency)
    elif objective_mode == "efficiency_total_to_total":
        def total_efficiency(candidate: OptimizerCandidate) -> float:
            value = candidate.total_to_total_efficiency
            if value is None or not math.isfinite(value):
                raise ValueError("total-to-total efficiency is unavailable for a selectable candidate")
            return value

        selected = max(selectable, key=total_efficiency)
    elif objective_mode == "power":
        selected = max(selectable, key=lambda candidate: candidate.power_w)
    else:
        frontier = pareto_frontier(selectable)
        if not frontier:
            raise ValueError("no Pareto candidate is available for final selection")
        efficiency_values = [candidate.efficiency for candidate in frontier]
        power_values = [candidate.power_w for candidate in frontier]
        efficiency_range = max(efficiency_values) - min(efficiency_values)
        power_range = max(power_values) - min(power_values)
        selected = min(
            frontier,
            key=lambda candidate: (
                (
                    (candidate.efficiency - min(efficiency_values)) / efficiency_range
                    - 0.5
                ) ** 2
                if efficiency_range
                else 0.0
            )
            + (
                (
                    (candidate.power_w - min(power_values)) / power_range
                    - 0.5
                ) ** 2
                if power_range
                else 0.0
            ),
        )

    alternatives = tuple(
        candidate
        for candidate in selectable
        if _candidate_key(candidate) != _candidate_key(selected)
    )
    return FinalSelection(
        objective_mode=objective_mode,
        stage_count=stage_count,
        candidate=selected,
        alternatives=alternatives,
        cfd_status="not_requested",
        validation_status="provisional_meanline",
    )


def optimize_turbine_modes(
    stage_counts: tuple[int, ...] = (1, 2),
    seed: int = 1,
    workers: int = 1,
    max_generations: int = MAX_GENERATIONS,
    bounds: VariableBounds = VariableBounds(),
) -> MultiModeOptimizationResult:
    """Run efficiency and power searches across requested stage counts and combine their Pareto frontier."""
    efficiency_results = []
    power_results = []
    candidates = []
    for stage_count in stage_counts:
        if stage_count not in (1, 2):
            raise ValueError(f"unsupported stage count: {stage_count}")
        space = DesignSpace(stage_count=stage_count, bounds=bounds)
        efficiency_result = optimize_turbine(
            space,
            seed=seed,
            workers=workers,
            max_generations=max_generations,
            mode="efficiency",
        )
        power_result = optimize_turbine(
            space,
            seed=seed,
            workers=workers,
            max_generations=max_generations,
            mode="power",
        )
        efficiency_results.append(efficiency_result)
        power_results.append(power_result)
        candidates.extend(efficiency_result.candidates)
        candidates.extend(power_result.candidates)
    unique_candidates = tuple({
        (candidate.stage_count, candidate.variables): candidate
        for candidate in candidates
    }.values())
    return MultiModeOptimizationResult(
        efficiency=tuple(efficiency_results),
        power=tuple(power_results),
        pareto=pareto_frontier(unique_candidates),
        candidates=unique_candidates,
    )


def optimizer_candidate_record(candidate: OptimizerCandidate) -> dict[str, object]:
    return {
        "candidate_id": candidate.candidate_id,
        "stage_count": candidate.stage_count,
        "status": candidate.status.value,
        "efficiency": candidate.efficiency,
        "total_to_total_efficiency": candidate.total_to_total_efficiency,
        "power_w": candidate.power_w,
        "coolant_main_flow_percentage": (
            candidate.coolant_percentage if math.isfinite(candidate.coolant_percentage) else None
        ),
        "variables": list(candidate.variables),
        "converged": candidate.converged,
        "error": candidate.error,
        "cfd_status": candidate.cfd_status,
        "constraint_names": [constraint.name for constraint in candidate.constraints],
    }


def optimizer_run_record(result: MultiModeOptimizationResult) -> dict[str, object]:
    return {
        "schema_version": 1,
        "modes": ("efficiency", "power", "pareto"),
        "stage_counts": tuple(sorted({candidate.stage_count for candidate in result.candidates})),
        "cfd_status": "preparation_only",
        "candidates": [
            optimizer_candidate_record(candidate)
            for candidate in result.candidates
        ],
        "pareto": [
            optimizer_candidate_record(candidate)
            for candidate in result.pareto
        ],
    }


def export_optimizer_run_record(result: MultiModeOptimizationResult, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(optimizer_run_record(result), indent=2),
        encoding="utf-8",
    )
    return output_path


def final_selection_record(selection: FinalSelection) -> dict[str, object]:
    return {
        "schema_version": 1,
        "objective_mode": selection.objective_mode,
        "stage_count": selection.stage_count,
        "validation_status": selection.validation_status,
        "cfd_status": selection.cfd_status,
        "selected_candidate": optimizer_candidate_record(selection.candidate),
        "alternative_candidates": [
            optimizer_candidate_record(candidate)
            for candidate in selection.alternatives
        ],
        "limitations": [
            "Meanline/loss/geometry result is provisional until CFD validation.",
            "Coolant is sized for the metal limit by the m* method; screening estimates wetted area from the "
            "pitch-to-chord ratio and the reference design's perimeter-to-chord ratio.",
            "AMBRA testing is not assessed.",
        ],
    }


def export_final_selection_record(selection: FinalSelection, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(final_selection_record(selection), indent=2),
        encoding="utf-8",
    )
    return output_path


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
StageColumn = tuple[str, Callable[[TurbineSolution, int], float], str]
STAGE_COLUMNS: tuple[StageColumn, ...] = (
    ("u [m/s]", lambda solution, index: max(solution.stages[index].final.meanline.u_2,
                                            solution.stages[index].final.meanline.u_3), ".1f"),
    ("phi", lambda solution, index: solution.stages[index].final.meanline.flow_coefficient, ".3f"),
    ("psi", lambda solution, index: solution.stages[index].final.meanline.stage_loading, ".3f"),
    ("R", lambda solution, index: solution.stages[index].final.inputs.degree_of_reaction, ".3f"),
    ("alpha_2", lambda solution, index: solution.stages[index].final.meanline.alpha_2, ".2f"),
    ("beta_3", lambda solution, index: solution.stages[index].final.meanline.beta_3, ".2f"),
    ("alpha_3", lambda solution, index: solution.stages[index].final.meanline.alpha_3, ".2f"),
    ("M_2", lambda solution, index: solution.stages[index].final.meanline.M_2, ".3f"),
    ("M_3rel", lambda solution, index: solution.stages[index].final.meanline.M_3rel, ".3f"),
    ("work", lambda solution, index: solution.performance.work_shares[index], ".3f"),
    ("h_3 [mm]", lambda solution, index: solution.stages[index].final.meanline.blade_height_3 * 1e3, ".1f"),
    ("vanes", lambda solution, index: solution.stages[index].final.stator.blade_count, ".0f"),
    ("blades", lambda solution, index: solution.stages[index].final.rotor.blade_count, ".0f"),
)


def print_optimization_summary(result: OptimizationResult) -> None:
    stage_count = result.space.stage_count
    print(f"{stage_count}-stage optimization: {result.evaluations} screened designs over {result.generations} "
          f"generations ({result.message})")
    screened_label = {"efficiency": "screen ts", "efficiency_total_to_total": "screen tt",
                      "power": "screen W"}[result.mode]
    print(f"{'N [rpm]':>9}{screened_label:>12}{'eta_ts':>9}{'eta_tt':>9}{'coolant %':>11}  status")
    for solution in result.verified:
        problems = [constraint.name for constraint in solution.constraints if not constraint.satisfied]
        if not solution.converged:
            problems.insert(0, "not converged")
        status = "feasible" if solution.feasible else "; ".join(problems)
        screened = result.screened_efficiency[design_key(solution.design)]
        coolant = coolant_percentage(stage.final.meanline for stage in solution.stages)
        print(f"{solution.design.stages[0].inputs.N_shaft:>9.0f}{screened:>12.4f}"
              f"{solution.performance.total_to_static:>9.4f}{solution.performance.total_to_total:>9.4f}"
              f"{coolant:>11.2f}  {status}")
    for design, message in result.verification_errors:
        print(f"{design.stages[0].inputs.N_shaft:>9.0f}{'':>39}  {message}")

    selected = result.selected
    if selected is None:
        print("No verified design satisfies every constraint")
        return
    print(f"Selected: expansion shares {tuple(round(share, 4) for share in selected.design.expansion_shares)}")
    for number, stage in enumerate(selected.design.stages, start=1):
        print(f"  stage {number}: {stage.inputs}")


def print_stage_count_comparison(results: Sequence[OptimizationResult]) -> None:
    print(f"{'Stages':>6}{'eta_ts':>9}{'eta_tt':>9}{'work [kJ/kg]':>14}{'N [rpm]':>9}")
    for result in results:
        selected = result.selected
        if selected is None:
            print(f"{result.space.stage_count:>6}  no feasible design")
            continue
        performance = selected.performance
        print(f"{result.space.stage_count:>6}{performance.total_to_static:>9.4f}{performance.total_to_total:>9.4f}"
              f"{performance.specific_work / 1e3:>14.1f}{selected.design.stages[0].inputs.N_shaft:>9.0f}")

    print(f"\n{'Stage':>7}" + "".join(f"{label:>10}" for label, _, _ in STAGE_COLUMNS))
    for result in results:
        selected = result.selected
        if selected is None:
            continue
        for index in range(len(selected.stages)):
            cells = "".join(f"{value_of(selected, index):>10{number_format}}"
                            for _, value_of, number_format in STAGE_COLUMNS)
            print(f"{f'{len(selected.stages)}.{index + 1}':>7}{cells}")


if __name__ == "__main__":
    results = []
    for stage_count in (1, 2):
        result = optimize_turbine(DesignSpace(stage_count), mode="efficiency", workers=-1)
        print_optimization_summary(result)
        print()
        results.append(result)
    print_stage_count_comparison(results)
