"""Full-span 3D rows of the first stage in the stage flow path, each solved on its own with Code Leo."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from Helpers.stage_solver import StageSolution
from Pipeline.CFD.blade_to_blade import BAR, molecular_weight
from Pipeline.CFD.leo_files import MeshResolution, SolverSettings, leo_text
from Pipeline.CFD.leo_runner import execute_case_files
from Pipeline.CFD.row_geometry_3d import (Row3DCase, RowInlet, agf_3d_text, endwall_samples, stacked_sections,
                                          stage_flow_path, tip_clearance, wand_3d_text)
from Pipeline.Meanline.gas_props import AirState

FULL_SPAN_PLANES = 41
ISOLATED_EXIT_AXIAL_CHORDS = 1.0  # exit boundary past the trailing edge of a row solved on its own
ENDWALL_MARGIN_AXIAL_CHORDS = 0.5


@dataclass(frozen=True)
class IsolatedRows:
    vane: Row3DCase
    rotor: Row3DCase


def isolated_rows(stage: StageSolution, settings: SolverSettings) -> IsolatedRows:
    """Vane from the uniform stage inlet; rotor turning at shaft speed with the vane-exit midspan state, uniform."""
    final = stage.final
    meanline = final.meanline
    midspan = final.spanwise_flow.midspan
    flow_path = stage_flow_path(stage)
    vane_axial_chord = final.stator.midspan.axial_chord
    rotor_axial_chord = final.rotor.midspan.axial_chord
    vane_inlet_x = flow_path.vane_leading_edge + settings.upstream_boundary * vane_axial_chord
    rotor_exit_x = flow_path.rotor_trailing_edge + ISOLATED_EXIT_AXIAL_CHORDS * rotor_axial_chord
    endwall_x, hub_radius, tip_radius = endwall_samples(
        flow_path.hub_radius,
        flow_path.tip_radius,
        vane_inlet_x - ENDWALL_MARGIN_AXIAL_CHORDS * vane_axial_chord,
        rotor_exit_x + ENDWALL_MARGIN_AXIAL_CHORDS * rotor_axial_chord,
    )

    inlet_state = meanline.inlet_air_state or AirState.from_temperature_pressure(meanline.T_01, meanline.P_01 * BAR)
    vane_exit = midspan.stator_exit
    vane_exit_static = AirState.from_temperature_pressure(vane_exit.static_temperature,
                                                          vane_exit.static_pressure * BAR)
    vane_exit_total = AirState.stagnation_state(vane_exit_static,
                                                vane_exit_static.enthalpy_j_kg + vane_exit.absolute_speed**2 / 2)
    rotor_exit = midspan.rotor_exit

    vane = Row3DCase(
        name=f"S{stage.design.stage_index}Stator3D",
        blade_count=final.stator.blade_count,
        sections=stacked_sections(final.stator, flow_path.vane_leading_edge),
        endwall_x=endwall_x,
        hub_radius=hub_radius,
        tip_radius=tip_radius,
        inlet_x=vane_inlet_x,
        exit_x=flow_path.vane_trailing_edge + ISOLATED_EXIT_AXIAL_CHORDS * vane_axial_chord,
        shaft_speed_rpm=0.0,
        inlet=RowInlet(meanline.P_01 * BAR, meanline.T_01, meanline.M_1, meanline.alpha_1),
        exit_static_pressure_pa=vane_exit.static_pressure * BAR,
        gamma=(inlet_state.gamma + vane_exit.gamma) / 2,
        molecular_weight_kg_kmol=molecular_weight(inlet_state),
        tip_clearance_m=0.0,
        viscous_endwalls=True,
    )
    rotor = Row3DCase(
        name=f"S{stage.design.stage_index}Rotor3D",
        blade_count=final.rotor.blade_count,
        sections=stacked_sections(final.rotor, flow_path.rotor_leading_edge),
        endwall_x=endwall_x,
        hub_radius=hub_radius,
        tip_radius=tip_radius,
        inlet_x=flow_path.interface,
        exit_x=rotor_exit_x,
        shaft_speed_rpm=final.inputs.N_shaft,
        inlet=RowInlet(vane_exit_total.pressure_pa, meanline.T_01, vane_exit.mach, vane_exit.absolute_angle),
        exit_static_pressure_pa=rotor_exit.static_pressure * BAR,
        gamma=(vane_exit.gamma + rotor_exit.gamma) / 2,
        molecular_weight_kg_kmol=molecular_weight(inlet_state),
        tip_clearance_m=tip_clearance(stage),
        viscous_endwalls=True,
    )
    return IsolatedRows(vane=vane, rotor=rotor)


def write_row_files(case: Row3DCase, mesh: MeshResolution, span_planes: int, settings: SolverSettings,
                    directory: Path) -> str:
    """Write the row's .AGF, .WAND and .LEO files and return their stem."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = case.name
    geometry = agf_3d_text(case, settings.turbulence_intensity, settings.turbulence_length_scale_m)
    mesh_setup = wand_3d_text(f"{stem}.AGF", mesh.blade_points, span_planes, mesh.upstream_points,
                              mesh.downstream_points, mesh.pitchwise_points, case.viscous_endwalls,
                              case.tip_clearance_m)
    (directory / f"{stem}.AGF").write_text(geometry, encoding="ascii")
    (directory / f"{stem}.WAND").write_text(mesh_setup, encoding="ascii")
    (directory / f"{stem}.LEO").write_text(leo_text(f"{stem}.REST", settings), encoding="ascii")
    return stem


def run_isolated_row(case: Row3DCase, mesh: MeshResolution, settings: SolverSettings, directory: Path,
                     span_planes: int = FULL_SPAN_PLANES) -> str:
    """Mesh and solve one full-span row on its own; returns the stem of its output files in directory."""
    stem = write_row_files(case, mesh, span_planes, settings, directory)
    execute_case_files(directory, stem, cylindrical=True)
    return stem
