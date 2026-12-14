from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

SRC_DIRECTORY = Path(__file__).resolve().parents[1]
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from Pipeline.Meanline.solve_meanline import Inputs, plot_velocity_triangles
from Helpers.stage_solver import StageDesign, compare_vortex_laws, vortex_law_name
from Helpers.turbine_solver import TurbineDesign, TurbineSolution, print_turbine_report, solve_turbine
from Helpers.turbine_reporting import plot_spanwise_velocity_triangles
from Runner.turbine_reports import RUNS_DIRECTORY, write_turbine_reports
from Runner.geometry_outputs import show_geometry_plots
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import EXPONENTIAL, FIRST_POWER, FREE_VORTEX
from Pipeline.Airfoil.airfoil import BladeRowDesign
from Helpers.design_models import RunStatus
from Runner.run_records import write_run_record
from Runner.turbine_run_records import turbine_report_warnings, turbine_run_record
from Runner.cfd_outputs import CFD_DIRECTORY_NAME, run_cfd_stage
from Pipeline.CFD.leo_runner import ADS_BIN_ENVIRONMENT_VARIABLE, ads_cfd_available
from Pipeline.Cooling.cooling_demand import CoolingAssumptions
from Helpers.cooling_penalty import CoolingPenalty, cooling_penalty, print_cooling_penalty

SELECTED_DESIGN = TurbineDesign(stages=(
    StageDesign(inputs=Inputs(
        degree_of_reaction=0.27,
        N_shaft=12790,  # rpm
        radius_2=0.3732,  # m
        radius_3=0.3733,  # m
        alpha_2=70.0,  # deg
        beta_3=-70.0,  # deg
        loss_kinetic_stator=0.08,
        loss_kinetic_rotor=0.10,
    ), cooling=CoolingAssumptions()),
))

CONFIG_KEYS = frozenset(("stage_count", "stages", "expansion_shares"))
STAGE_INPUT_KEYS = frozenset((
    "degree_of_reaction",
    "shaft_speed_rpm",
    "radius_2_m",
    "radius_3_m",
    "stator_exit_angle_deg",
    "rotor_exit_metal_angle_deg",
    "stator_kinetic_loss_fraction",
    "rotor_kinetic_loss_fraction",
    "vortex_law",
    "stator_midspan_aspect_ratio",
    "stator_zweifel",
    "rotor_midspan_aspect_ratio",
    "rotor_zweifel",
    "cooled",
))

VORTEX_LAWS = {
    "free_vortex": FREE_VORTEX,
    "exponential": EXPONENTIAL,
    "first_power": FIRST_POWER,
}


def _read_number(configuration: dict[str, object], key: str, default: float) -> float:
    value = configuration.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    try:
        numeric_value = float(value)
    except OverflowError as error:
        raise ValueError(f"{key} must be a finite number, got {value!r}") from error
    if not math.isfinite(numeric_value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return numeric_value


def _stage_design(configuration: dict[str, object], stage_number: int) -> StageDesign:
    unknown_keys = set(configuration) - STAGE_INPUT_KEYS
    if unknown_keys:
        raise ValueError(f"unknown stage {stage_number} configuration keys: {sorted(unknown_keys)}")

    defaults = SELECTED_DESIGN.stages[0].inputs
    inputs = Inputs(
        degree_of_reaction=_read_number(configuration, "degree_of_reaction", defaults.degree_of_reaction),
        N_shaft=_read_number(configuration, "shaft_speed_rpm", defaults.N_shaft),
        radius_2=_read_number(configuration, "radius_2_m", defaults.radius_2),
        radius_3=_read_number(configuration, "radius_3_m", defaults.radius_3),
        alpha_2=_read_number(configuration, "stator_exit_angle_deg", defaults.alpha_2),
        beta_3=_read_number(configuration, "rotor_exit_metal_angle_deg", defaults.beta_3),
        loss_kinetic_stator=_read_number(
            configuration, "stator_kinetic_loss_fraction", defaults.loss_kinetic_stator
        ),
        loss_kinetic_rotor=_read_number(
            configuration, "rotor_kinetic_loss_fraction", defaults.loss_kinetic_rotor
        ),
    )
    vortex_law_value = configuration.get("vortex_law")
    vortex_exponent: float | None = None
    if vortex_law_value is not None:
        if not isinstance(vortex_law_value, str) or vortex_law_value not in VORTEX_LAWS:
            raise ValueError(
                f"vortex_law must be one of {sorted(VORTEX_LAWS)}, got {vortex_law_value!r}"
            )
        vortex_exponent = VORTEX_LAWS[vortex_law_value]
    stator_design = BladeRowDesign(
        aspect_ratio=_read_number(
            configuration,
            "stator_midspan_aspect_ratio",
            SELECTED_DESIGN.stages[0].stator.aspect_ratio,
        ),
        zweifel=_read_number(
            configuration,
            "stator_zweifel",
            SELECTED_DESIGN.stages[0].stator.zweifel,
        ),
    )
    rotor_design = BladeRowDesign(
        aspect_ratio=_read_number(
            configuration,
            "rotor_midspan_aspect_ratio",
            SELECTED_DESIGN.stages[0].rotor.aspect_ratio,
        ),
        zweifel=_read_number(
            configuration,
            "rotor_zweifel",
            SELECTED_DESIGN.stages[0].rotor.zweifel,
        ),
    )
    cooled = configuration.get("cooled", True)
    if not isinstance(cooled, bool):
        raise ValueError(f"cooled must be true or false, got {cooled!r}")
    return StageDesign(
        inputs=inputs,
        vortex_exponent=vortex_exponent,
        stator=stator_design,
        rotor=rotor_design,
        cooling=CoolingAssumptions() if cooled else None,
    )


def load_turbine_design(config_path: Path | None) -> TurbineDesign:
    if config_path is None:
        return SELECTED_DESIGN

    configuration_value: object = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(configuration_value, dict):
        raise ValueError("turbine configuration must be a JSON object")
    configuration: dict[str, object] = configuration_value
    unknown_keys = set(configuration) - CONFIG_KEYS
    if unknown_keys:
        raise ValueError(f"unknown turbine configuration keys: {sorted(unknown_keys)}")

    stage_count = configuration.get("stage_count")
    if isinstance(stage_count, bool) or not isinstance(stage_count, int) or stage_count not in (1, 2):
        raise ValueError(f"stage_count must be 1 or 2, got {stage_count!r}")

    stage_values = configuration.get("stages")
    if not isinstance(stage_values, list) or len(stage_values) != stage_count:
        raise ValueError(f"stage_count {stage_count} requires exactly {stage_count} stage configurations")

    stages = []
    for stage_number, stage_value in enumerate(stage_values, start=1):
        if not isinstance(stage_value, dict):
            raise ValueError(f"stage {stage_number} configuration must be a JSON object")
        stages.append(_stage_design(stage_value, stage_number))

    share_values = configuration.get("expansion_shares", [1.0 / stage_count] * stage_count)
    if not isinstance(share_values, list) or len(share_values) != stage_count:
        raise ValueError(f"stage_count {stage_count} requires exactly {stage_count} expansion shares")
    shares = tuple(
        _read_number({"share": value}, "share", 0.0)
        for value in share_values
    )
    return TurbineDesign(stages=tuple(stages), expansion_shares=shares)


def default_output_directory(stage_count: int) -> Path:
    if isinstance(stage_count, bool) or not isinstance(stage_count, int) or stage_count not in (1, 2):
        raise ValueError(f"stage_count must be 1 or 2, got {stage_count!r}")
    folder_name = "one-stage" if stage_count == 1 else "two-stage"
    return RUNS_DIRECTORY / folder_name


def geometry_exports_succeeded(report_path: Path) -> bool:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    stages = report["stages"]
    if not isinstance(stages, list) or not stages:
        raise ValueError("Geometry report must contain at least one stage")
    return all(
        stage[row]["geometry_output"]["midspan_export_status"] == "written"
        for stage in stages
        for row in ("stator_row", "rotor_row")
    )


def prompt_for_vortex_laws(solution: TurbineSolution) -> TurbineDesign:
    selected_stages = []
    for stage_index, stage in enumerate(solution.stages, start=1):
        comparison = compare_vortex_laws(stage)
        suggested = comparison.selected.option.name if comparison.selected is not None else None
        if stage.design.vortex_exponent is not None:
            selected_stages.append(stage.design)
            continue
        print(f"\nStage {stage_index} vortex-law comparison")
        for candidate in comparison.candidates:
            print(f"  {candidate.option.name}: {candidate.status}")
        default_text = suggested if suggested is not None else "free_vortex"
        while True:
            choice = input(
                f"Select vortex law for stage {stage_index} "
                f"[free_vortex/exponential/first_power] (suggested: {default_text}): "
            ).strip().lower()
            if choice == "":
                choice = default_text
            if choice in VORTEX_LAWS:
                selected_stages.append(replace(stage.design, vortex_exponent=VORTEX_LAWS[choice]))
                break
            print("Invalid choice; enter free_vortex, exponential, or first_power.")
    return replace(solution.design, stages=tuple(selected_stages))


def _solve_and_record_failure(
    design: TurbineDesign,
    configuration_path: Path | None,
    output_directory: Path,
) -> TurbineSolution:
    try:
        return solve_turbine(design)
    except ValueError as error:
        record = turbine_run_record(
            design=design,
            configuration_path=configuration_path,
            output_directory=output_directory,
            status=RunStatus.FAILED,
            converged=None,
            error=str(error),
        )
        write_run_record(output_directory / "turbine_run_record.json", record)
        raise


def _cooling_penalty_or_none(solution: TurbineSolution) -> CoolingPenalty | None:
    """Cooled-against-uncooled comparison when every stage is cooled and the uncooled design solves."""
    if any(stage.design.cooling is None for stage in solution.stages):
        return None
    try:
        return cooling_penalty(solution)
    except ValueError as error:
        print(f"Cooling penalty unavailable: the uncooled comparison failed ({error})")
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a full one- or two-stage turbine design.")
    parser.add_argument("--config", type=Path, help="JSON file selecting stage count and stage inputs.")
    parser.add_argument(
        "--output-directory",
        type=Path,
        help="Directory for this run's reports; defaults to a separate folder for each stage count.",
    )
    parser.add_argument(
        "--cfd",
        action="store_true",
        help="Finish with a midspan blade-to-blade ADS CFD run of every stage's vane and rotor.",
    )
    arguments = parser.parse_args(argv)
    if arguments.cfd and not ads_cfd_available():
        print(f"ADS CFD Code Leo was not found; install it or set {ADS_BIN_ENVIRONMENT_VARIABLE}")
        return 2

    design = load_turbine_design(arguments.config)
    output_directory = arguments.output_directory or default_output_directory(len(design.stages))
    solution = _solve_and_record_failure(design, arguments.config, output_directory)
    unresolved_selection = any(
        hasattr(stage, "design") and stage.design.vortex_exponent is None
        for stage in solution.stages
    )
    if unresolved_selection and sys.stdin.isatty():
        design = prompt_for_vortex_laws(solution)
        solution = _solve_and_record_failure(design, arguments.config, output_directory)
    elif unresolved_selection:
        error = (
            "A vortex law must be selected explicitly for each stage "
            "through an interactive terminal or each stage's 'vortex_law' configuration."
        )
        run_record_path = output_directory / "turbine_run_record.json"
        record = turbine_run_record(
            design=design,
            configuration_path=arguments.config,
            output_directory=output_directory,
            status=RunStatus.FAILED,
            converged=None,
            error=error,
        )
        write_run_record(run_record_path, record)
        print(f"{error} Run record: {run_record_path}")
        return 2

    penalty = _cooling_penalty_or_none(solution)
    csv_path, json_path = write_turbine_reports(solution, output_directory)
    geometry_passed = geometry_exports_succeeded(json_path)
    report_warnings = turbine_report_warnings(json_path)
    status = RunStatus.SUCCEEDED if solution.converged else RunStatus.NON_CONVERGED
    run_record_path = output_directory / "turbine_run_record.json"
    run_record = turbine_run_record(
        design=design,
        configuration_path=arguments.config,
        output_directory=output_directory,
        status=status,
        converged=solution.converged,
        solution=solution,
        geometry_exports_succeeded=geometry_passed,
        reported_warnings=report_warnings,
        cooling_penalty=penalty,
    )
    write_run_record(run_record_path, run_record)

    print_turbine_report(solution)
    if penalty is not None:
        print()
        print_cooling_penalty(penalty)
    print(f"Run outputs: {csv_path}, {json_path}, and {run_record_path}")
    if arguments.cfd and geometry_passed:
        run_cfd_stage(solution, output_directory / CFD_DIRECTORY_NAME)
    elif arguments.cfd:
        print("Skipping CFD: the midspan geometry failed validation")
    show_geometry_plots(solution)
    if not geometry_passed:
        print("One or more midspan geometry exports failed validation; see the geometry report")
        return 2
    if not solution.feasible:
        print("The selected design violates one or more checked design constraints")
        return 2

    stage_count = len(solution.stages)
    for stage_index, stage in enumerate(solution.stages, start=1):
        plot_velocity_triangles(
            stage.final.meanline,
            stage_label=f"Stage {stage_index} of {stage_count}",
        )
        plot_spanwise_velocity_triangles(stage, stage_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
