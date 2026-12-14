"""Selected reference design and the validated reading of turbine configuration files."""
from __future__ import annotations

import json
import math
from pathlib import Path

from Helpers.stage_solver import StageDesign
from Helpers.turbine_solver import TurbineDesign
from Pipeline.Airfoil.airfoil import BladeRowDesign
from Pipeline.Cooling.cooling_demand import CoolingAssumptions
from Pipeline.Meanline.solve_meanline import Inputs
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import EXPONENTIAL, FIRST_POWER, FREE_VORTEX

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


def read_number(configuration: dict[str, object], key: str, default: float) -> float:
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


def stage_design(configuration: dict[str, object], stage_number: int) -> StageDesign:
    unknown_keys = set(configuration) - STAGE_INPUT_KEYS
    if unknown_keys:
        raise ValueError(f"unknown stage {stage_number} configuration keys: {sorted(unknown_keys)}")

    defaults = SELECTED_DESIGN.stages[0].inputs
    inputs = Inputs(
        degree_of_reaction=read_number(configuration, "degree_of_reaction", defaults.degree_of_reaction),
        N_shaft=read_number(configuration, "shaft_speed_rpm", defaults.N_shaft),
        radius_2=read_number(configuration, "radius_2_m", defaults.radius_2),
        radius_3=read_number(configuration, "radius_3_m", defaults.radius_3),
        alpha_2=read_number(configuration, "stator_exit_angle_deg", defaults.alpha_2),
        beta_3=read_number(configuration, "rotor_exit_metal_angle_deg", defaults.beta_3),
        loss_kinetic_stator=read_number(
            configuration, "stator_kinetic_loss_fraction", defaults.loss_kinetic_stator
        ),
        loss_kinetic_rotor=read_number(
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
        aspect_ratio=read_number(
            configuration,
            "stator_midspan_aspect_ratio",
            SELECTED_DESIGN.stages[0].stator.aspect_ratio,
        ),
        zweifel=read_number(
            configuration,
            "stator_zweifel",
            SELECTED_DESIGN.stages[0].stator.zweifel,
        ),
    )
    rotor_design = BladeRowDesign(
        aspect_ratio=read_number(
            configuration,
            "rotor_midspan_aspect_ratio",
            SELECTED_DESIGN.stages[0].rotor.aspect_ratio,
        ),
        zweifel=read_number(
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
        stages.append(stage_design(stage_value, stage_number))

    share_values = configuration.get("expansion_shares", [1.0 / stage_count] * stage_count)
    if not isinstance(share_values, list) or len(share_values) != stage_count:
        raise ValueError(f"stage_count {stage_count} requires exactly {stage_count} expansion shares")
    shares = tuple(
        read_number({"share": value}, "share", 0.0)
        for value in share_values
    )
    return TurbineDesign(stages=tuple(stages), expansion_shares=shares)
