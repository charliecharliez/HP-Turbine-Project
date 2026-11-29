"""ADS CFD input files of a midspan blade-to-blade case, as a 2D cascade or a quasi-3D stream tube, in metric units."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from Pipeline.CFD.blade_to_blade import BladeToBladeCase
from Pipeline.CFD.row_geometry_3d import (Row3DCase, RowInlet, agf_3d_text, endwall_samples, repeated_section,
                                          smoothstep, wand_3d_text)

MM_PER_M = 1e3
STREAM_TUBE_HEIGHT_RATIO = 1.0
BladeToBladeModel = Literal["stream_tube", "cascade"]
STREAM_TUBE_SPAN_BAND = (0.45, 0.55)  # fractions of the local blade height between the stream tube walls
STREAM_TUBE_SPAN_PLANES = 5  # odd, so the middle plane printed in .LOAD is the midspan stream surface
CASCADE_SPAN_PLANES = 2
STREAM_TUBE_SECTION_MARGIN = 0.2  # sections reach this fraction of the largest tube height past each tube wall
ENDWALL_MARGIN_AXIAL_CHORDS = 0.5  # endwalls reach this far past each domain boundary


@dataclass(frozen=True)
class MeshResolution:
    """Code Wand point counts of a 2D OH mesh."""

    name: str
    blade_points: int = 65  # leading to trailing edge
    upstream_points: int = 17  # inlet boundary to leading edge
    downstream_points: int = 17  # trailing edge to exit boundary
    pitchwise_points: int = 49

    def __post_init__(self) -> None:
        if not self.name.isalnum():
            raise ValueError(f"mesh name must be alphanumeric, got {self.name!r}")
        for name in ("blade_points", "upstream_points", "downstream_points", "pitchwise_points"):
            if getattr(self, name) < 5:
                raise ValueError(f"{name} must be at least 5, got {getattr(self, name)}")


COARSE_MESH = MeshResolution("coarse", 65, 17, 17, 49)
FINE_MESH = MeshResolution("fine", 97, 25, 25, 73)


@dataclass(frozen=True)
class SolverSettings:
    iterations: int = 12000
    print_interval: int = 50
    restart_interval: int = 1000
    variable_gas_properties: bool = True  # Leo's Cp(T) tables for air instead of a constant gamma
    turbulence_intensity: float = 0.05
    turbulence_length_scale_m: float = 1e-4
    upstream_boundary: float = -0.75  # axial chords from the leading edge
    downstream_boundary: float = 2.0  # axial chords from the leading edge
    model: BladeToBladeModel = "stream_tube"

    def __post_init__(self) -> None:
        if self.iterations < 1 or self.print_interval < 1 or self.restart_interval < 1:
            raise ValueError("iterations, print_interval and restart_interval must be positive")
        if self.model not in ("stream_tube", "cascade"):
            raise ValueError(f"model must be 'stream_tube' or 'cascade', got {self.model!r}")
        if not self.upstream_boundary < 0 < 1 < self.downstream_boundary:
            raise ValueError("boundaries must lie upstream of the leading edge and downstream of the trailing edge")


def case_file_stem(case: BladeToBladeCase, mesh: MeshResolution) -> str:
    return f"{case.name}{mesh.name.capitalize()}"


def _division(names: tuple[str, ...], values: tuple[object, ...]) -> list[str]:
    return [" *" + " ".join(f"{name:<9}" for name in names), " " + " ".join(f"{value!s:<9}" for value in values)]


def agf_text(case: BladeToBladeCase, settings: SolverSettings, title: str) -> str:
    """Code Wand airfoil geometry and aerodynamic file with the outline as closed (x, y) points."""
    lines = ["*TITLE", title]
    lines += _division(("UNITS", "NPROF", "IFANG", "FUTURE", "FUTURE", "TFREE", "LFREE"),
                       (1, 1, 0, 0, 0, f"{settings.turbulence_intensity:.4f}",
                        f"{settings.turbulence_length_scale_m * MM_PER_M:.4f}"))
    lines += _division(("SPEED", "GA", "PSOT", "TWAL", "MOLWT"),
                       (0, f"{case.gamma:.5f}", f"{case.exit_static_pressure_pa:.3f}", 0.0,
                        f"{case.molecular_weight_kg_kmol:.4f}"))
    lines += _division(("PSPAN", "MACHIN", "PTIN", "TTIN", "ALPIN", "PHIIN"),
                       (50, f"{case.inlet_mach:.5f}", f"{case.inlet_total_pressure_pa:.3f}",
                        f"{case.inlet_total_temperature_k:.4f}", f"{case.inlet_flow_angle_deg:.5f}", 0))
    lines += _division(("BLDGAP", "XUPBX", "XDWBX"),
                       (f"{case.pitch_m * MM_PER_M:.6f}", settings.upstream_boundary, settings.downstream_boundary))
    lines += _division(("NBNOD", "ITY", "ROTA", "SPTEBX", "HRATIO", "IYM", "ITP", "LETE"),
                       (len(case.profile_m), 1, 0, 1.0, STREAM_TUBE_HEIGHT_RATIO, 0, 0, 0))
    lines += [f"{x * MM_PER_M:.7f}  {y * MM_PER_M:.7f}" for x, y in case.profile_m]
    return "\n".join(lines) + "\n"


def wand_text(geometry_file_name: str, mesh: MeshResolution) -> str:
    """Code Wand setup for a 2D cartesian cascade with a viscous OH mesh solved to the wall."""
    point_counts = (mesh.upstream_points, mesh.downstream_points, mesh.pitchwise_points)
    lines = _division(("ITYPE", "OUTYPE", "IGRID", "IPOSS", "ICLS", "IWAL", "IFAN"), (2, 3, 0, 1, 0, 0, 3))
    lines += _division(("MBLD", "KSPAN", "FUTURE"), (mesh.blade_points, 2, 1))
    lines += _division(("IUP", "IDW", "JPITCH"), point_counts)
    lines += _division(("NFILES", "IPLOT"), (1, 0))
    lines += ["FILENAME", geometry_file_name]
    lines += _division(("IUP", "IDW", "JPITCH"), point_counts)
    return "\n".join(lines) + "\n"


def leo_text(restart_file_name: str, settings: SolverSettings) -> str:
    """Code Leo setup: steady RANS with Wilcox k-omega 98 and convergence acceleration."""
    gas_model = 1 if settings.variable_gas_properties else 0
    lines = ["*RESTART-FILE-NAME", restart_file_name]
    lines += _division(("NITER", "MPID", "PRUN", "IPRT", "NIRST", "IPLOT"),
                       (settings.iterations, 101, 0, settings.print_interval, settings.restart_interval, 0))
    lines += _division(("ITURB", "ITIME", "EMODEL", "IFAST", "IGAMMA", "IRUN"), (1, 0, 0, 1, gas_model, 0))
    return "\n".join(lines) + "\n"


def span_planes(settings: SolverSettings) -> int:
    return STREAM_TUBE_SPAN_PLANES if settings.model == "stream_tube" else CASCADE_SPAN_PLANES


def stream_tube_case(case: BladeToBladeCase, settings: SolverSettings, title: str) -> Row3DCase:
    """The midspan profile between inviscid walls spanning a fixed share of the row's local meanline blade height.

    The height blends smoothly from its row-inlet to its row-exit value across the blade; the rotor is a stationary cascade."""
    lower_fraction, upper_fraction = STREAM_TUBE_SPAN_BAND
    height_change = case.exit_blade_height_m - case.inlet_blade_height_m

    def wall_radius(fraction: float) -> Callable[[np.ndarray], np.ndarray]:
        def radius(axial_position: np.ndarray) -> np.ndarray:
            blade_height = case.inlet_blade_height_m + height_change * smoothstep(axial_position / case.axial_chord_m)
            return case.mean_radius_m + (fraction - 0.5) * blade_height
        return radius

    inlet_x = settings.upstream_boundary * case.axial_chord_m
    exit_x = settings.downstream_boundary * case.axial_chord_m
    margin = ENDWALL_MARGIN_AXIAL_CHORDS * case.axial_chord_m
    endwall_x, hub_radius, tip_radius = endwall_samples(
        wall_radius(lower_fraction), wall_radius(upper_fraction), inlet_x - margin, exit_x + margin
    )
    tube_height = float(np.max(tip_radius - hub_radius))
    radii = (
        float(hub_radius.min()) - STREAM_TUBE_SECTION_MARGIN * tube_height,
        case.mean_radius_m,
        float(tip_radius.max()) + STREAM_TUBE_SECTION_MARGIN * tube_height,
    )
    return Row3DCase(
        name=title,
        blade_count=case.blade_count,
        sections=repeated_section(case.profile_m, radii, 0.0),
        endwall_x=endwall_x,
        hub_radius=hub_radius,
        tip_radius=tip_radius,
        inlet_x=inlet_x,
        exit_x=exit_x,
        shaft_speed_rpm=0.0,
        inlet=RowInlet(case.inlet_total_pressure_pa, case.inlet_total_temperature_k, case.inlet_mach,
                       case.inlet_flow_angle_deg),
        exit_static_pressure_pa=case.exit_static_pressure_pa,
        gamma=case.gamma,
        molecular_weight_kg_kmol=case.molecular_weight_kg_kmol,
        tip_clearance_m=0.0,
        viscous_endwalls=False,
    )


def write_case_files(case: BladeToBladeCase, mesh: MeshResolution, settings: SolverSettings,
                     directory: Path) -> str:
    """Write the .AGF, .WAND and .LEO files of the settings' model into directory and return their shared stem."""
    stem = case_file_stem(case, mesh)
    directory.mkdir(parents=True, exist_ok=True)
    if settings.model == "stream_tube":
        row = stream_tube_case(case, settings, stem)
        geometry = agf_3d_text(row, settings.turbulence_intensity, settings.turbulence_length_scale_m)
        mesh_setup = wand_3d_text(f"{stem}.AGF", mesh.blade_points, STREAM_TUBE_SPAN_PLANES, mesh.upstream_points,
                                  mesh.downstream_points, mesh.pitchwise_points, row.viscous_endwalls,
                                  row.tip_clearance_m)
    else:
        geometry = agf_text(case, settings, stem)
        mesh_setup = wand_text(f"{stem}.AGF", mesh)
    (directory / f"{stem}.AGF").write_text(geometry, encoding="ascii")
    (directory / f"{stem}.WAND").write_text(mesh_setup, encoding="ascii")
    (directory / f"{stem}.LEO").write_text(leo_text(f"{stem}.REST", settings), encoding="ascii")
    return stem
