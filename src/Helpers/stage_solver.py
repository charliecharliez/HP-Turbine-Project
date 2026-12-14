"""Single-stage design loop: meanline, radial equilibrium, blade rows and losses iterated to consistent loss coefficients."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from Pipeline.Airfoil.airfoil import (METAL_ANGLE_TOLERANCE, ROTOR_DESIGN, STATOR_DESIGN, BladeRow, BladeRowDesign, print_blade_row, rotor_row,
                             stagger_chart_covers, stator_row)
from Constraints.boundary_conditions import boundary_conditions
from Pipeline.Losses.losses_solver import (RowGeometry, RowLoss, RowLossInputs, StageEfficiency,
                                  print_breakdown, print_stage_loss_breakdown, rotor_row_inputs,
                                  stator_row_inputs, row_loss, stage_efficiency, stage_loss_breakdown,
                                  TransonicAssessment, assess_transonic, print_transonic_assessment)
from Pipeline.Meanline.solve_meanline import Inputs, MeanlineResult, StageInlet, solve_meanline
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import (EXPONENTIAL, FIRST_POWER, FREE_VORTEX, SpanwiseFlow,
                                                         SpanwiseConsistency, assess_spanwise_consistency,
                                                         print_spanwise_table, solve_radial_equilibrium)
from Pipeline.Cooling.cooling_demand import (CoolantMixing, CoolingAssumptions, RowCoolingDemand,
                                             print_coolant_mixing, print_cooling_demand, rotor_coolant_mixing,
                                             rotor_cooling_demand, rotor_ejection_relative_swirl, stage_coolant,
                                             stator_coolant_mixing, stator_cooling_demand, rotor_heat_pickup)
from Pipeline.Losses.losses_solver import with_coolant_mixing
from Helpers.design_space import ExitFlowLimits

LOSS_TOLERANCE = 1e-6  # largest change of either kinetic loss coefficient between passes
COOLANT_TOLERANCE = 1e-6  # kg/s, largest change of either row's coolant flow between passes
EJECTION_SWIRL_TOLERANCE = 1e-4  # m/s, largest change of the rotor coolant jet's relative swirl between passes
HEAT_PICKUP_TOLERANCE = 1e-3  # J/kg, largest change of the rotor coolant's heat pickup between passes
MASS_FLOW_TOLERANCE = 1e-8  # kg/s
ENERGY_RELATIVE_TOLERANCE = 1e-9
ENERGY_ABSOLUTE_TOLERANCE = 1e-6  # J/kg
MAX_PASSES = 50


# ---------------------------------------------------------------------------
# Design choices and records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageDesign:
    """Every design choice of one stage; the loss coefficients in inputs are only the first guess."""

    stage_index: int = 1
    inputs: Inputs = field(default_factory=Inputs)
    inlet: StageInlet = field(default_factory=StageInlet)
    vortex_exponent: float | None = None
    stator: BladeRowDesign = STATOR_DESIGN
    rotor: BladeRowDesign = ROTOR_DESIGN
    exit_flow_limits: ExitFlowLimits = field(default_factory=ExitFlowLimits)
    cooling: CoolingAssumptions | None = None  # None leaves the stage uncooled

    def __post_init__(self) -> None:
        if isinstance(self.stage_index, bool) or not isinstance(self.stage_index, int) or self.stage_index < 1:
            raise ValueError(f"stage_index must be a positive integer, got {self.stage_index}")
        if not isinstance(self.exit_flow_limits, ExitFlowLimits):
            raise ValueError("exit_flow_limits must be an ExitFlowLimits instance")


GEOMETRY_LOSS_CLOSURE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class GeometryLossCheck:
    name: str
    loss_value: float
    generated_value: float
    residual: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return math.isfinite(self.residual) and self.residual <= self.tolerance


@dataclass(frozen=True)
class RowGeometryLossClosure:
    row_kind: Literal["stator", "rotor"]
    blade_count: int
    target_midspan_pitch_m: float
    actual_midspan_pitch_m: float
    midpoint_pitch_rounding_error: float
    checks: tuple[GeometryLossCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass(frozen=True)
class GeometryLossClosure:
    stator: RowGeometryLossClosure
    rotor: RowGeometryLossClosure

    @property
    def converged(self) -> bool:
        return self.stator.passed and self.rotor.passed


@dataclass(frozen=True)
class StageEvaluation:
    """One pass through every module at fixed loss coefficients."""

    inputs: Inputs
    meanline: MeanlineResult
    spanwise_flow: SpanwiseFlow
    stator: BladeRow
    rotor: BladeRow
    stator_loss_inputs: RowLossInputs
    rotor_loss_inputs: RowLossInputs
    stator_loss: RowLoss
    rotor_loss: RowLoss
    transonic_assessment: TransonicAssessment
    spanwise_consistency: SpanwiseConsistency
    geometry_loss_closure: GeometryLossClosure
    stator_cooling: RowCoolingDemand | None = None
    rotor_cooling: RowCoolingDemand | None = None
    stator_mixing: CoolantMixing | None = None
    rotor_mixing: CoolantMixing | None = None
    predicted_rotor_heat_pickup: float | None = None  # J/kg of rotor coolant

    @property
    def rotor_heat_pickup_change(self) -> float:  # J/kg
        if self.predicted_rotor_heat_pickup is None:
            return 0.0
        return abs(self.predicted_rotor_heat_pickup - self.inputs.coolant.rotor_heat_pickup)

    @property
    def loss_change(self) -> float:
        return loss_change(self.inputs, self.stator_loss, self.rotor_loss)

    @property
    def predicted_ejection_swirl(self) -> float:  # m/s
        if self.rotor_mixing is None:
            return self.inputs.coolant.rotor_ejection_relative_swirl
        return rotor_ejection_relative_swirl(self.rotor_mixing, self.meanline)

    @property
    def ejection_swirl_change(self) -> float:  # m/s
        return abs(self.predicted_ejection_swirl - self.inputs.coolant.rotor_ejection_relative_swirl)

    @property
    def coolant_change(self) -> float:  # kg/s
        """Largest difference between the coolant flows the meanline mixed in and those the rows need."""
        if self.stator_cooling is None or self.rotor_cooling is None:
            return 0.0
        coolant = self.inputs.coolant
        stator_change = abs(self.stator_cooling.coolant_mass_flow_kg_s - coolant.vane_mass_flow)
        rotor_change = abs(self.rotor_cooling.coolant_mass_flow_kg_s - coolant.rotor_mass_flow)
        return max(stator_change, rotor_change)

    @property
    def needs_another_pass(self) -> bool:
        return (
            self.loss_change >= LOSS_TOLERANCE
            or self.coolant_change >= COOLANT_TOLERANCE
            or self.ejection_swirl_change >= EJECTION_SWIRL_TOLERANCE
            or self.rotor_heat_pickup_change >= HEAT_PICKUP_TOLERANCE
        )

    @property
    def mass_flow_residual(self) -> float:
        return self.meanline.residual

    @property
    def energy_residual(self) -> float:
        return self.meanline.work_euler - self.meanline.work_thermo

    @property
    def balances_converged(self) -> bool:
        return (
            abs(self.mass_flow_residual) < MASS_FLOW_TOLERANCE
            and math.isclose(
                self.meanline.work_euler,
                self.meanline.work_thermo,
                rel_tol=ENERGY_RELATIVE_TOLERANCE,
                abs_tol=ENERGY_ABSOLUTE_TOLERANCE,
            )
        )

    def next_inputs(self) -> Inputs:
        """Inputs carrying the predicted loss coefficients and the coolant flows the rows need."""
        inputs = inputs_with_losses(self.inputs, self.stator_loss, self.rotor_loss)
        if self.stator_cooling is None or self.rotor_cooling is None:
            return inputs
        coolant = replace(
            inputs.coolant,
            vane_mass_flow=self.stator_cooling.coolant_mass_flow_kg_s,
            rotor_mass_flow=self.rotor_cooling.coolant_mass_flow_kg_s,
            rotor_ejection_relative_swirl=self.predicted_ejection_swirl,
            rotor_heat_pickup=self.predicted_rotor_heat_pickup,
        )
        return replace(inputs, coolant=coolant)


def loss_change(inputs: Inputs, stator_loss: RowLoss, rotor_loss: RowLoss) -> float:
    """Largest difference between the loss coefficients used and those predicted."""
    stator_change = abs(stator_loss.kinetic_loss - inputs.loss_kinetic_stator)
    rotor_change = abs(rotor_loss.kinetic_loss - inputs.loss_kinetic_rotor)
    return max(stator_change, rotor_change)


def inputs_with_losses(inputs: Inputs, stator_loss: RowLoss, rotor_loss: RowLoss) -> Inputs:
    return replace(inputs, loss_kinetic_stator=stator_loss.kinetic_loss, loss_kinetic_rotor=rotor_loss.kinetic_loss)


@dataclass(frozen=True)
class Constraint:
    name: str
    value: float
    limit: float
    is_upper_limit: bool = True

    @property
    def satisfied(self) -> bool:
        return self.value <= self.limit if self.is_upper_limit else self.value >= self.limit


@dataclass(frozen=True)
class StageSolution:
    design: StageDesign
    evaluations: tuple[StageEvaluation, ...]  # every pass in order; the last one is the solution
    efficiency: StageEfficiency
    constraints: tuple[Constraint, ...]

    @property
    def final(self) -> StageEvaluation:
        return self.evaluations[-1]

    @property
    def converged(self) -> bool:
        return (
            not self.final.needs_another_pass
            and self.final.balances_converged
            and self.final.geometry_loss_closure.converged
        )

    @property
    def feasible(self) -> bool:
        return self.converged and all(constraint.satisfied for constraint in self.constraints)


@dataclass(frozen=True)
class VortexLawOption:
    name: str
    exponent: float


@dataclass(frozen=True)
class VortexLawCandidate:
    option: VortexLawOption
    status: Literal["feasible", "infeasible", "failed"]
    hub_degree_of_reaction: float | None = None
    minimum_degree_of_reaction: float | None = None
    maximum_degree_of_reaction: float | None = None
    maximum_absolute_mach: float | None = None
    maximum_relative_mach: float | None = None
    minimum_specific_work_j_kg: float | None = None
    maximum_specific_work_j_kg: float | None = None
    constraints: tuple[Constraint, ...] = ()
    chart_covered: bool = False
    error: str = ""

    @property
    def work_spread_j_kg(self) -> float:
        if self.minimum_specific_work_j_kg is None or self.maximum_specific_work_j_kg is None:
            return math.inf
        return self.maximum_specific_work_j_kg - self.minimum_specific_work_j_kg

    @property
    def maximum_mach(self) -> float:
        if self.maximum_absolute_mach is None or self.maximum_relative_mach is None:
            return math.inf
        return max(self.maximum_absolute_mach, self.maximum_relative_mach)


@dataclass(frozen=True)
class VortexLawComparison:
    candidates: tuple[VortexLawCandidate, ...]
    selected: VortexLawCandidate | None
    selection_policy: str
    limitations: tuple[str, ...]


VORTEX_LAW_OPTIONS: tuple[VortexLawOption, ...] = (
    VortexLawOption("free_vortex", FREE_VORTEX),
    VortexLawOption("exponential", EXPONENTIAL),
    VortexLawOption("first_power", FIRST_POWER),
)


def vortex_law_name(exponent: float | None) -> str | None:
    if exponent is None:
        return None
    for option in VORTEX_LAW_OPTIONS:
        if math.isclose(exponent, option.exponent, rel_tol=0.0, abs_tol=1e-12):
            return option.name
    raise ValueError(f"unsupported vortex exponent: {exponent}")


def _candidate_rank(candidate: VortexLawCandidate) -> tuple[float, float, float, float]:
    if candidate.status != "feasible":
        return (math.inf, math.inf, math.inf, math.inf)
    if candidate.minimum_degree_of_reaction is None:
        return (math.inf, math.inf, math.inf, math.inf)
    exponent_preference = {FREE_VORTEX: 0.0, EXPONENTIAL: 1.0, FIRST_POWER: 2.0}
    return (
        candidate.maximum_mach,
        candidate.work_spread_j_kg,
        candidate.maximum_degree_of_reaction - candidate.minimum_degree_of_reaction
        if candidate.maximum_degree_of_reaction is not None else math.inf,
        exponent_preference[candidate.option.exponent],
    )


def compare_vortex_laws(stage: StageSolution) -> VortexLawComparison:
    candidates: list[VortexLawCandidate] = []
    final = stage.final
    meanline = final.meanline
    chart_warning_count = len(final.stator_loss.chart_warnings + final.rotor_loss.chart_warnings)

    for option in VORTEX_LAW_OPTIONS:
        try:
            flow = solve_radial_equilibrium(meanline, option.exponent)
            spans = (flow.hub, flow.midspan, flow.tip)
            reactions = tuple(span.degree_of_reaction for span in spans)
            hub_reaction = reactions[0]
            work_values = tuple(span.specific_work for span in spans)
            absolute_machs = tuple(
                max(span.stator_exit.mach, span.rotor_exit.mach)
                for span in spans
            )
            relative_machs = tuple(
                max(span.stator_exit.relative_mach, span.rotor_exit.relative_mach)
                for span in spans
            )
            constraints = stage_constraints(
                meanline,
                final.inputs.N_shaft,
                hub_reaction,
                chart_warning_count,
                stage.design.exit_flow_limits,
            )
            chart_covered = all(
                stagger_chart_covers(meanline.alpha_1, span.stator_exit.absolute_angle)
                and stagger_chart_covers(span.stator_exit.relative_angle, span.rotor_exit.relative_angle)
                for span in spans
            )
            constraints_satisfied = all(constraint.satisfied for constraint in constraints)
            status: Literal["feasible", "infeasible", "failed"] = (
                "feasible" if constraints_satisfied and chart_covered else "infeasible"
            )
            candidates.append(
                VortexLawCandidate(
                    option=option,
                    status=status,
                    hub_degree_of_reaction=hub_reaction,
                    minimum_degree_of_reaction=min(reactions),
                    maximum_degree_of_reaction=max(reactions),
                    maximum_absolute_mach=max(absolute_machs),
                    maximum_relative_mach=max(relative_machs),
                    minimum_specific_work_j_kg=min(work_values),
                    maximum_specific_work_j_kg=max(work_values),
                    constraints=constraints,
                    chart_covered=chart_covered,
                )
            )
        except (ValueError, ArithmeticError):
            candidates.append(
                VortexLawCandidate(
                    option=option,
                    status="failed",
                    error="Spanwise solution could not produce a valid real axial-flow profile",
                )
            )

    feasible_candidates = tuple(candidate for candidate in candidates if candidate.status == "feasible")
    selected = min(feasible_candidates, key=_candidate_rank) if feasible_candidates else None
    return VortexLawComparison(
        candidates=tuple(candidates),
        selected=selected,
        selection_policy=(
            "Prefer a feasible law with the lowest maximum absolute/relative hub-to-tip Mach, "
            "then the smallest spanwise work spread, reaction spread, and free-vortex tie preference."
        ),
        limitations=(
            "Radial-equilibrium comparison only; no CFD or experimental validation.",
            "Continuity is calibrated with meanline density.",
            "Coolant demand is sized only for the solved law, not re-sized for the alternatives.",
        ),
    )


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------
def loss_row_geometry(meanline: MeanlineResult, row: BladeRow) -> RowGeometry:
    section = row.midspan
    if row.kind == "stator":
        hub_diameter_exit = meanline.D_hub_2
        tip_diameter_exit = meanline.D_tip_2
        hub_tip_ratio_inlet = meanline.D_hub_2 / meanline.D_tip_2
    else:
        hub_diameter_exit = meanline.D_hub_3
        tip_diameter_exit = meanline.D_tip_3
        hub_tip_ratio_inlet = meanline.D_hub_3 / meanline.D_tip_3
    tip_clearance = (
        boundary_conditions.rotor_tip_clearance_ratio * meanline.blade_height_3
        if row.kind == "rotor" else 0.0
    )
    return RowGeometry(
        pitch_chord=section.pitch_chord,
        chord=section.chord,
        axial_chord=section.axial_chord,
        height=row.height,
        max_thickness_chord=section.max_thickness_chord,
        trailing_edge_throat=section.trailing_edge_throat,
        inlet_metal_angle=section.airfoil.camberline.inlet_metal_angle,
        hub_tip_ratio_inlet=hub_tip_ratio_inlet,
        hub_radius_exit=hub_diameter_exit / 2,
        tip_radius_exit=tip_diameter_exit / 2,
        tip_clearance=tip_clearance,
        throat_m=section.throat,
        trailing_edge_thickness_m=section.trailing_edge_thickness,
    )


def reconcile_row_geometry(row: BladeRow, loss_inputs: RowLossInputs) -> RowGeometryLossClosure:
    section = row.midspan
    loss_geometry = loss_inputs.geometry
    checks: list[GeometryLossCheck] = []
    geometry_values = (
        ("pitch_chord", loss_geometry.pitch_chord, section.pitch_chord),
        ("chord_m", loss_geometry.chord, section.chord),
        ("axial_chord_m", loss_geometry.axial_chord, section.axial_chord),
        ("height_m", loss_geometry.height, row.height),
        ("max_thickness_chord", loss_geometry.max_thickness_chord, section.max_thickness_chord),
        ("trailing_edge_throat", loss_geometry.trailing_edge_throat, section.trailing_edge_throat),
        ("throat_m", loss_geometry.throat_m, section.throat),
        ("trailing_edge_thickness_m", loss_geometry.trailing_edge_thickness_m,
         section.trailing_edge_thickness),
        ("inlet_metal_angle_deg", loss_geometry.inlet_metal_angle,
         section.airfoil.camberline.inlet_metal_angle),
    )
    for name, loss_value, generated_value in geometry_values:
        residual = abs(loss_value - generated_value)
        checks.append(GeometryLossCheck(
            name=name,
            loss_value=loss_value,
            generated_value=generated_value,
            residual=residual,
            tolerance=GEOMETRY_LOSS_CLOSURE_TOLERANCE,
        ))
    if section.allow_unmatched_throat:
        checks.append(GeometryLossCheck(
            name="throat_exit_flow_angle_deg",
            loss_value=abs(section.flow.exit_angle),
            generated_value=section.throat_exit_angle,
            residual=abs(section.throat_exit_angle - abs(section.flow.exit_angle)),
            tolerance=METAL_ANGLE_TOLERANCE,
        ))
    expected_pitch = 2 * math.pi * section.flow.radius / row.blade_count
    pitch_residual = abs(section.pitch - expected_pitch) / expected_pitch
    checks.append(GeometryLossCheck(
        name="periodic_pitch_consistency",
        loss_value=section.pitch,
        generated_value=expected_pitch,
        residual=pitch_residual,
        tolerance=1e-9,
    ))
    return RowGeometryLossClosure(
        row_kind=row.kind,
        blade_count=row.blade_count,
        target_midspan_pitch_m=row.target_midspan_pitch,
        actual_midspan_pitch_m=section.pitch,
        midpoint_pitch_rounding_error=row.midpoint_pitch_rounding_error,
        checks=tuple(checks),
    )


def reconcile_geometry_loss(stator: BladeRow, stator_inputs: RowLossInputs,
                            rotor: BladeRow, rotor_inputs: RowLossInputs) -> GeometryLossClosure:
    return GeometryLossClosure(
        stator=reconcile_row_geometry(stator, stator_inputs),
        rotor=reconcile_row_geometry(rotor, rotor_inputs),
    )


def evaluate_stage(inputs: Inputs, design: StageDesign) -> StageEvaluation:
    meanline = solve_meanline(inputs, design.inlet)
    vortex_exponent = FREE_VORTEX if design.vortex_exponent is None else design.vortex_exponent
    spanwise_flow = solve_radial_equilibrium(meanline, vortex_exponent)
    stator = stator_row(spanwise_flow, design.stator)
    rotor = rotor_row(spanwise_flow, design.rotor)
    stator_loss_inputs = stator_row_inputs(
        meanline,
        stator.airfoil_params(),
        design.stage_index,
        geometry_override=loss_row_geometry(meanline, stator),
    )
    rotor_loss_inputs = rotor_row_inputs(
        meanline,
        rotor.airfoil_params(),
        design.stage_index,
        geometry_override=loss_row_geometry(meanline, rotor),
    )
    stator_loss = row_loss(stator_loss_inputs.geometry, stator_loss_inputs.flow)
    rotor_loss = row_loss(rotor_loss_inputs.geometry, rotor_loss_inputs.flow)
    stator_cooling = None
    rotor_cooling = None
    stator_mixing = None
    rotor_mixing = None
    predicted_rotor_heat_pickup = None
    if design.cooling is not None:
        stator_cooling = stator_cooling_demand(meanline, stator, design.cooling)
        rotor_cooling = rotor_cooling_demand(meanline, rotor, design.cooling)
        stator_mixing = stator_coolant_mixing(meanline, design.cooling)
        rotor_mixing = rotor_coolant_mixing(meanline, design.cooling)
        predicted_rotor_heat_pickup = rotor_heat_pickup(meanline, design.cooling)
        stator_loss = with_coolant_mixing(stator_loss, stator_mixing.pressure_loss_coefficient,
                                          stator_loss_inputs.flow.exit_mach, stator_loss_inputs.flow.gamma)
        rotor_loss = with_coolant_mixing(rotor_loss, rotor_mixing.pressure_loss_coefficient,
                                         rotor_loss_inputs.flow.exit_mach, rotor_loss_inputs.flow.gamma)
    return StageEvaluation(
        inputs=inputs,
        meanline=meanline,
        spanwise_flow=spanwise_flow,
        stator=stator,
        rotor=rotor,
        stator_loss_inputs=stator_loss_inputs,
        rotor_loss_inputs=rotor_loss_inputs,
        stator_loss=stator_loss,
        rotor_loss=rotor_loss,
        transonic_assessment=assess_transonic(
            meanline,
            spanwise_flow,
            stator.airfoil_params(),
            rotor.airfoil_params(),
            design.stage_index,
        ),
        spanwise_consistency=assess_spanwise_consistency(spanwise_flow, meanline),
        geometry_loss_closure=reconcile_geometry_loss(
            stator,
            stator_loss_inputs,
            rotor,
            rotor_loss_inputs,
        ),
        stator_cooling=stator_cooling,
        rotor_cooling=rotor_cooling,
        stator_mixing=stator_mixing,
        rotor_mixing=rotor_mixing,
        predicted_rotor_heat_pickup=predicted_rotor_heat_pickup,
    )


def stage_constraints(meanline: MeanlineResult, shaft_speed: float, hub_reaction: float,
                      chart_warning_count: int,
                      exit_flow_limits: ExitFlowLimits = ExitFlowLimits()) -> tuple[Constraint, ...]:
    """Uncooled limits from the boundary conditions; blade speed is the larger rotor mean-radius value; shaft speed in rpm."""
    constraints = [
        Constraint("Rotor mean blade speed [m/s]", max(meanline.u_2, meanline.u_3),
                   boundary_conditions.max_mean_blade_speed),
        Constraint("Rotor exit AN^2 [m^2 rpm^2]", meanline.area_3 * shaft_speed**2, boundary_conditions.max_AN2),
        Constraint("Hub degree of reaction", hub_reaction, 0.0, is_upper_limit=False),
        Constraint("KO chart extrapolations", chart_warning_count, 0),
    ]
    if exit_flow_limits.max_absolute_exit_mach is not None:
        constraints.append(
            Constraint(
                "Rotor exit absolute Mach",
                meanline.M_3,
                exit_flow_limits.max_absolute_exit_mach,
            )
        )
    if exit_flow_limits.max_absolute_exit_swirl_m_s is not None:
        exit_swirl_m_s = abs(meanline.v_3 * math.sin(math.radians(meanline.alpha_3)))
        constraints.append(
            Constraint(
                "Rotor exit absolute swirl [m/s]",
                exit_swirl_m_s,
                exit_flow_limits.max_absolute_exit_swirl_m_s,
            )
        )
    return tuple(constraints)


def cooling_constraints(demands: Sequence[RowCoolingDemand | None],
                        assumptions: CoolingAssumptions) -> tuple[Constraint, ...]:
    """Each row's coolant supply must reach the total pressure its jets are assumed to leave at."""
    return tuple(
        Constraint(f"{demand.row_kind.title()} coolant supply P_c/P_0", demand.supply_pressure_ratio,
                   assumptions.ejection_total_pressure_ratio, is_upper_limit=False)
        for demand in demands
        if demand is not None
    )


def cooling_note(designs: Sequence[StageDesign]) -> str:
    assumptions = [design.cooling for design in designs if design.cooling is not None]
    if len(assumptions) < len(designs):
        return "uncooled: cooling and metal temperature not checked"
    metal_temperatures = sorted({cooling.metal_temperature_k for cooling in assumptions})
    metal_text = ", ".join(f"{temperature:g}" for temperature in metal_temperatures)
    return f"coolant sized to hold the metal at {metal_text} K; coolant supply pressure checked"


def solve_stage(design: StageDesign = StageDesign()) -> StageSolution:
    """Repeat every module until the meanline's loss coefficients and coolant flows match what the rows predict."""
    inputs = design.inputs
    if design.cooling is not None:
        initial_coolant = stage_coolant(design.cooling, inputs.coolant.vane_mass_flow, inputs.coolant.rotor_mass_flow)
        inputs = replace(inputs, coolant=initial_coolant)
    evaluations = [evaluate_stage(inputs, design)]
    while evaluations[-1].needs_another_pass and len(evaluations) < MAX_PASSES:
        evaluations.append(evaluate_stage(evaluations[-1].next_inputs(), design))

    final = evaluations[-1]
    chart_warnings = final.stator_loss.chart_warnings + final.rotor_loss.chart_warnings
    constraints = stage_constraints(final.meanline, final.inputs.N_shaft,
                                    final.spanwise_flow.hub.degree_of_reaction, len(chart_warnings),
                                    design.exit_flow_limits)
    if design.cooling is not None:
        constraints += cooling_constraints((final.stator_cooling, final.rotor_cooling), design.cooling)
    return StageSolution(
        design=design,
        evaluations=tuple(evaluations),
        efficiency=stage_efficiency(final.meanline, final.rotor_loss),
        constraints=constraints,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
STAGE_SUMMARY_ROWS: tuple[tuple[str, Callable[[StageSolution], float], str], ...] = (
    ("Shaft speed [rpm]", lambda solution: solution.final.inputs.N_shaft, ".0f"),
    ("u_2 [m/s]", lambda solution: solution.final.meanline.u_2, ".1f"),
    ("u_3 [m/s]", lambda solution: solution.final.meanline.u_3, ".1f"),
    ("Flow coefficient", lambda solution: solution.final.meanline.flow_coefficient, ".3f"),
    ("Stage loading", lambda solution: solution.final.meanline.stage_loading, ".3f"),
    ("Degree of reaction", lambda solution: solution.final.inputs.degree_of_reaction, ".3f"),
    ("Pressure ratio P_01/P_s3", lambda solution: solution.final.inputs.pressure_ratio, ".3f"),
    ("alpha_1 absolute [deg]", lambda solution: solution.final.meanline.alpha_1, ".2f"),
    ("M_1 absolute", lambda solution: solution.final.meanline.M_1, ".3f"),
    ("alpha_2 absolute [deg]", lambda solution: solution.final.meanline.alpha_2, ".2f"),
    ("beta_2 rotor-relative [deg]", lambda solution: solution.final.meanline.beta_2, ".2f"),
    ("alpha_3 absolute [deg]", lambda solution: solution.final.meanline.alpha_3, ".2f"),
    ("beta_3 rotor-relative [deg]", lambda solution: solution.final.meanline.beta_3, ".2f"),
    ("M_2 absolute", lambda solution: solution.final.meanline.M_2, ".3f"),
    ("M_2rel rotor-relative", lambda solution: solution.final.meanline.M_2rel, ".3f"),
    ("M_3 absolute", lambda solution: solution.final.meanline.M_3, ".3f"),
    ("M_3rel rotor-relative", lambda solution: solution.final.meanline.M_3rel, ".3f"),
    ("Blade height 2 [mm]", lambda solution: solution.final.meanline.blade_height_2 * 1e3, ".2f"),
    ("Blade height 3 [mm]", lambda solution: solution.final.meanline.blade_height_3 * 1e3, ".2f"),
    ("Specific work [kJ/kg]", lambda solution: solution.efficiency.specific_work / 1e3, ".1f"),
    ("eta_tt", lambda solution: solution.efficiency.total_to_total, ".4f"),
    ("eta_ts", lambda solution: solution.efficiency.total_to_static, ".4f"),
    ("Tip clearance debit", lambda solution: solution.efficiency.tip_clearance_debit, ".4f"),
)


def print_stage_report(solution: StageSolution) -> None:
    status = "converged" if solution.converged else "NOT converged"
    print(f"Single-stage loop {status} after {len(solution.evaluations)} passes "
          f"(maximum {MAX_PASSES}; loss tolerance {LOSS_TOLERANCE:g}; "
          f"mass-flow and energy balances checked)")
    print(f"{'Pass':>4}{'xi_stator used':>16}{'predicted':>12}{'xi_rotor used':>16}{'predicted':>12}{'change':>11}")
    for number, evaluation in enumerate(solution.evaluations, start=1):
        print(f"{number:>4}{evaluation.inputs.loss_kinetic_stator:>16.6f}{evaluation.stator_loss.kinetic_loss:>12.6f}"
              f"{evaluation.inputs.loss_kinetic_rotor:>16.6f}{evaluation.rotor_loss.kinetic_loss:>12.6f}"
              f"{evaluation.loss_change:>11.1e}")

    final = solution.final
    print("\nFinal coupled residuals")
    print(f"  Mass-flow residual [kg/s] {final.mass_flow_residual:.3e} "
          f"(limit {MASS_FLOW_TOLERANCE:.1e})")
    print(f"  Euler-energy residual [J/kg] {final.energy_residual:.3e} "
          f"(absolute limit {ENERGY_ABSOLUTE_TOLERANCE:.1e}; "
          f"relative limit {ENERGY_RELATIVE_TOLERANCE:.1e})")
    stator_loss_residual = abs(final.inputs.loss_kinetic_stator - final.stator_loss.kinetic_loss)
    rotor_loss_residual = abs(final.inputs.loss_kinetic_rotor - final.rotor_loss.kinetic_loss)
    print(f"  Stator loss-coefficient residual {stator_loss_residual:.3e}")
    print(f"  Rotor loss-coefficient residual {rotor_loss_residual:.3e}")
    print("\nGeometry-to-loss closure")
    closure = final.geometry_loss_closure
    print(f"  Converged: {'yes' if closure.converged else 'no'}")
    for row_closure in (closure.stator, closure.rotor):
        print(
            f"  {row_closure.row_kind}: {row_closure.blade_count} blades, "
            f"target pitch {row_closure.target_midspan_pitch_m:.6g} m, "
            f"actual pitch {row_closure.actual_midspan_pitch_m:.6g} m, "
            f"rounding error {row_closure.midpoint_pitch_rounding_error:.3%}"
        )
        for check in row_closure.checks:
            print(
                f"    {check.name:<34} loss {check.loss_value:.9g}, "
                f"generated {check.generated_value:.9g}, "
                f"residual {check.residual:.3e}"
            )

    print("\nStage")
    for label, value_of, number_format in STAGE_SUMMARY_ROWS:
        print(f"  {label:<24}{value_of(solution):>14{number_format}}")

    print()
    print_breakdown([solution.final.stator_loss, solution.final.rotor_loss])
    print_stage_loss_breakdown(stage_loss_breakdown(
        solution.final.stator_loss,
        solution.final.rotor_loss,
    ))
    print()
    print_spanwise_table(solution.final.spanwise_flow)
    print("\nSpanwise consistency")
    consistency = solution.final.spanwise_consistency
    print(f"  Converged: {consistency.converged}")
    print("  Radial consistency does not determine stage feasibility.")
    print(f"  Finite states: {consistency.finite_state_values}")
    print(
        "  Mass-flow residual [kg/s]: "
        f"station 2 {consistency.mass_flow_residual_kg_s[2]:.3e}, "
        f"station 3 {consistency.mass_flow_residual_kg_s[3]:.3e}"
    )
    print(
        "  Mean pressure anchor residual [bar]: "
        f"station 2 {consistency.mean_pressure_anchor_residual_bar[2]:.3e}, "
        f"station 3 {consistency.mean_pressure_anchor_residual_bar[3]:.3e}"
    )
    print(
        "  Mean swirl anchor residual [m/s]: "
        f"station 2 {consistency.mean_swirl_anchor_residual_m_s[2]:.3e}, "
        f"station 3 {consistency.mean_swirl_anchor_residual_m_s[3]:.3e}"
    )
    print(f"  Rotor work residual [J/kg]: {consistency.rotor_work_residual_j_kg:.3e}")
    print()
    print_transonic_assessment(solution.final.transonic_assessment)
    print()
    print_blade_row(solution.final.stator)
    print()
    print_blade_row(solution.final.rotor)

    if final.stator_cooling is not None and final.rotor_cooling is not None:
        print("\nCoolant demand (m* method with film cooling)")
        print_cooling_demand((final.stator_cooling, final.rotor_cooling))
        print(f"  Coolant-flow residual [kg/s] {final.coolant_change:.3e} (limit {COOLANT_TOLERANCE:.1e})")
    if final.stator_mixing is not None and final.rotor_mixing is not None:
        print("\nCoolant mixing loss (Hartsel, each row's ejection sites at the row exit Mach number)")
        print_coolant_mixing((final.stator_mixing, final.rotor_mixing))
        print(f"  Rotor coolant jet relative swirl [m/s] {final.predicted_ejection_swirl:.2f}")

    print()
    print_vortex_law_comparison(compare_vortex_laws(solution))
    print()
    print_constraints(solution.constraints)
    print(f"Stage is {'feasible' if solution.feasible else 'NOT feasible'} ({cooling_note((solution.design,))})")


def print_constraints(constraints: Sequence[Constraint]) -> None:
    print(f"{'Constraint':<36}{'value':>12}{'limit':>14}  status")
    for constraint in constraints:
        comparison = "<=" if constraint.is_upper_limit else ">="
        status = "ok" if constraint.satisfied else "VIOLATED"
        print(f"{constraint.name:<36}{constraint.value:>12.4g}{comparison:>4}{constraint.limit:>10.4g}  {status}")


def print_vortex_law_comparison(comparison: VortexLawComparison) -> None:
    print("\nVortex-law comparison")
    suggested = comparison.selected.option.name if comparison.selected is not None else "none"
    print(f"  Suggested law: {suggested}")
    print(
        f"{'Law':<16}{'Exponent':>10}{'Status':>12}{'Hub reaction':>14}"
        f"{'Max M abs':>12}{'Max M rel':>12}{'Work spread [J/kg]':>22}{'KO chart':>10}"
    )
    for candidate in comparison.candidates:
        hub_reaction = "-" if candidate.hub_degree_of_reaction is None else f"{candidate.hub_degree_of_reaction:.3f}"
        maximum_absolute_mach = "-" if candidate.maximum_absolute_mach is None else f"{candidate.maximum_absolute_mach:.3f}"
        maximum_relative_mach = "-" if candidate.maximum_relative_mach is None else f"{candidate.maximum_relative_mach:.3f}"
        work_spread = "-" if not math.isfinite(candidate.work_spread_j_kg) else f"{candidate.work_spread_j_kg:.1f}"
        chart_covered = "yes" if candidate.chart_covered else "no"
        print(
            f"{candidate.option.name:<16}{candidate.option.exponent:>10.1f}{candidate.status:>12}"
            f"{hub_reaction:>14}{maximum_absolute_mach:>12}{maximum_relative_mach:>12}"
            f"{work_spread:>22}{chart_covered:>10}"
        )
    if comparison.selected is None:
        print("Selected law: none; no candidate satisfies the implemented constraints.")
    else:
        print(f"Selected law: {comparison.selected.option.name}")
    print(comparison.selection_policy)
