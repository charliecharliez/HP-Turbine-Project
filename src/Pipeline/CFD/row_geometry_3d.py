"""Stage flow path, stacked blade sections and the Code Wand 3D row file (.AGF with x, r*theta, r sections)."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from Constraints.boundary_conditions import boundary_conditions
from Helpers.stage_solver import StageSolution
from Pipeline.Airfoil.airfoil import BladeRow, BladeSection

MM_PER_M = 1e3
AXIAL_GAP_RATIO = 0.3  # vane-rotor axial gap / vane midspan axial chord
ENDWALL_POINTS = 61
BOUNDARY_LINE_OVERHANG = 0.5  # boundary lines reach this fraction of the largest blade height past each endwall
INLET_BOUNDARY_LAYER = 0.02  # fraction of span, for viscous endwalls


# ---------------------------------------------------------------------------
# Flow path
# ---------------------------------------------------------------------------
def smoothstep(fraction: np.ndarray | float) -> np.ndarray | float:
    """C1 ramp from 0 to 1 over a fraction from 0 to 1, flat outside it."""
    clipped = np.clip(fraction, 0.0, 1.0)
    return clipped * clipped * (3 - 2 * clipped)


@dataclass(frozen=True)
class FlowPath:
    """Meridional stage flow path in m: the station 2 annulus through the vane and gap, a smooth flare across the rotor."""

    vane_leading_edge: float
    vane_trailing_edge: float
    rotor_leading_edge: float
    rotor_trailing_edge: float
    hub_radius_vane: float
    tip_radius_vane: float
    hub_radius_rotor_exit: float
    tip_radius_rotor_exit: float

    def _flare(self, axial_position: np.ndarray | float) -> np.ndarray | float:
        span = self.rotor_trailing_edge - self.rotor_leading_edge
        return smoothstep((np.asarray(axial_position) - self.rotor_leading_edge) / span)

    def hub_radius(self, axial_position: np.ndarray | float) -> np.ndarray | float:
        change = self.hub_radius_rotor_exit - self.hub_radius_vane
        return self.hub_radius_vane + change * self._flare(axial_position)

    def tip_radius(self, axial_position: np.ndarray | float) -> np.ndarray | float:
        change = self.tip_radius_rotor_exit - self.tip_radius_vane
        return self.tip_radius_vane + change * self._flare(axial_position)

    def mean_radius(self, axial_position: np.ndarray | float) -> np.ndarray | float:
        return (self.hub_radius(axial_position) + self.tip_radius(axial_position)) / 2

    def height(self, axial_position: np.ndarray | float) -> np.ndarray | float:
        return self.tip_radius(axial_position) - self.hub_radius(axial_position)

    @property
    def interface(self) -> float:
        """Mid-gap plane between the vane and rotor domains."""
        return (self.vane_trailing_edge + self.rotor_leading_edge) / 2


def axial_extent(section: BladeSection) -> float:  # m
    outline = section.airfoil.coordinates() * section.axial_chord
    return float(np.ptp(outline[:, 0]))


def stage_flow_path(stage: StageSolution) -> FlowPath:
    final = stage.final
    meanline = final.meanline
    vane_midspan = final.stator.midspan
    vane_extent = axial_extent(vane_midspan)
    rotor_leading_edge = vane_extent + AXIAL_GAP_RATIO * vane_midspan.axial_chord
    return FlowPath(
        vane_leading_edge=0.0,
        vane_trailing_edge=vane_extent,
        rotor_leading_edge=rotor_leading_edge,
        rotor_trailing_edge=rotor_leading_edge + axial_extent(final.rotor.midspan),
        hub_radius_vane=meanline.D_hub_2 / 2,
        tip_radius_vane=meanline.D_tip_2 / 2,
        hub_radius_rotor_exit=meanline.D_hub_3 / 2,
        tip_radius_rotor_exit=meanline.D_tip_3 / 2,
    )


# ---------------------------------------------------------------------------
# Blade sections
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Section3D:
    """Closed section outline at one radius; x axial and r*theta along rotation, in m."""

    radius: float
    x: np.ndarray
    r_theta: np.ndarray


def area_centroid(outline: np.ndarray) -> np.ndarray:
    x, y = outline[:, 0], outline[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = cross.sum() / 2
    return np.array([((x + x_next) * cross).sum(), ((y + y_next) * cross).sum()]) / (6 * area)


def open_outline(section: BladeSection) -> np.ndarray:  # m
    outline = section.airfoil.coordinates() * section.axial_chord
    return outline[:-1] if np.allclose(outline[0], outline[-1]) else outline


def stacked_sections(row: BladeRow, leading_edge: float) -> tuple[Section3D, ...]:
    """Hub, midspan and tip sections stacked on their area centroids, with the midspan leading edge at leading_edge."""
    midspan_outline = open_outline(row.midspan)
    midspan_centroid = area_centroid(midspan_outline)
    midspan_angle = midspan_centroid[1] / row.midspan.flow.radius
    axial_shift = leading_edge - midspan_outline[:, 0].min()
    sections = []
    for section in (row.hub, row.midspan, row.tip):
        outline = open_outline(section)
        centroid = area_centroid(outline)
        radius = section.flow.radius
        sections.append(Section3D(
            radius=radius,
            x=outline[:, 0] - centroid[0] + midspan_centroid[0] + axial_shift,
            r_theta=outline[:, 1] - centroid[1] + radius * midspan_angle,
        ))
    return tuple(sections)


def repeated_section(outline: np.ndarray, radii: tuple[float, ...], leading_edge: float) -> tuple[Section3D, ...]:
    """One 2D outline placed unchanged at several radii, leading edge at leading_edge."""
    axial_shift = leading_edge - outline[:, 0].min()
    return tuple(Section3D(radius=radius, x=outline[:, 0] + axial_shift, r_theta=outline[:, 1].copy())
                 for radius in radii)


# ---------------------------------------------------------------------------
# 3D row case
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RowInlet:
    """Uniform row inlet in the frame the row is solved in; angle in deg from axial, positive along rotation."""

    total_pressure_pa: float
    total_temperature_k: float
    mach: float
    flow_angle_deg: float


@dataclass(frozen=True)
class Row3DCase:
    name: str
    blade_count: int
    sections: tuple[Section3D, ...]
    endwall_x: np.ndarray  # m
    hub_radius: np.ndarray  # m, at endwall_x
    tip_radius: np.ndarray  # m, at endwall_x
    inlet_x: float  # m
    exit_x: float  # m
    shaft_speed_rpm: float  # positive along the code's tangential direction
    inlet: RowInlet
    exit_static_pressure_pa: float
    gamma: float
    molecular_weight_kg_kmol: float
    tip_clearance_m: float
    viscous_endwalls: bool

    def __post_init__(self) -> None:
        if not self.name.isalnum():
            raise ValueError(f"case name must be alphanumeric for the ADS input files, got {self.name!r}")
        point_counts = {len(section.x) for section in self.sections}
        if len(point_counts) != 1:
            raise ValueError(f"every section needs the same number of points, got {sorted(point_counts)}")
        if not self.endwall_x[0] < self.inlet_x < self.exit_x < self.endwall_x[-1]:
            raise ValueError("the endwalls must extend past both domain boundaries")


RadiusOfAxialPosition = Callable[[np.ndarray], np.ndarray]


def endwall_samples(hub_radius: RadiusOfAxialPosition, tip_radius: RadiusOfAxialPosition, start: float,
                    end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axial_positions = np.linspace(start, end, ENDWALL_POINTS)
    return axial_positions, np.asarray(hub_radius(axial_positions)), np.asarray(tip_radius(axial_positions))


def tip_clearance(stage: StageSolution) -> float:  # m
    return boundary_conditions.rotor_tip_clearance_ratio * stage.final.meanline.blade_height_3


# ---------------------------------------------------------------------------
# Code Wand 3D .AGF
# ---------------------------------------------------------------------------
def _division(names: tuple[str, ...], values: tuple[object, ...]) -> list[str]:
    return [" *" + " ".join(f"{name:<9}" for name in names), " " + " ".join(f"{value!s:<9}" for value in values)]


def _mm(value: float) -> str:
    return f"{value * MM_PER_M:.6f}"


def agf_3d_text(case: Row3DCase, turbulence_intensity: float, turbulence_length_scale_m: float) -> str:
    """Row geometry and aerodynamics in metric units, sections as x, r*theta, r loops (ITY=5)."""
    point_count = len(case.sections[0].x)
    clearance = 1 if case.tip_clearance_m > 0 else 0
    boundary_layer = INLET_BOUNDARY_LAYER if case.viscous_endwalls else 0.0
    overhang = BOUNDARY_LINE_OVERHANG * float(np.max(case.tip_radius - case.hub_radius))
    lowest_radius = float(np.min(case.hub_radius)) - overhang
    highest_radius = float(np.max(case.tip_radius)) + overhang
    inlet = case.inlet
    lines = ["*TITLE", case.name]
    lines += _division(("NBLADE", "NBNOD", "NSPAN", "ITY", "IYM", "TCLS", "HCLS", "LETE", "ISPLIT"),
                       (case.blade_count, point_count, len(case.sections), 5, 0, clearance, 0, 0, 0))
    lines += _division(("UNITS", "NPROF", "IFANG", "HBL", "TBL", "TFREE", "LFREE"),
                       (1, 1, 0, boundary_layer, boundary_layer, f"{turbulence_intensity:.4f}",
                        f"{turbulence_length_scale_m * MM_PER_M:.4f}"))
    lines += _division(("RPMS", "GA", "PSOT", "TWAL", "MOLWT"),
                       (f"{case.shaft_speed_rpm:.3f}", f"{case.gamma:.5f}", f"{case.exit_static_pressure_pa:.3f}",
                        0.0, f"{case.molecular_weight_kg_kmol:.4f}"))
    lines += _division(("PSPAN", "MACHIN", "PTIN", "TTIN", "ALPIN", "PHIIN"),
                       (50.0, f"{inlet.mach:.5f}", f"{inlet.total_pressure_pa:.3f}",
                        f"{inlet.total_temperature_k:.4f}", f"{inlet.flow_angle_deg:.5f}", 0.0))
    lines += _division(("XHUP", "RHUP", "XTUP", "RTUP"),
                       (_mm(case.inlet_x), _mm(lowest_radius), _mm(case.inlet_x), _mm(highest_radius)))
    lines += _division(("XHDW", "RHDW", "XTDW", "RTDW"),
                       (_mm(case.exit_x), _mm(lowest_radius), _mm(case.exit_x), _mm(highest_radius)))
    lines += _division(("XSHIFT", "ROTA", "XSCALE", "YSCALE", "ZSCALE", "RPMID", "EWROT"), (0, 0, 1, 1, 1, 0, 0))
    lines += _division(("TLECL", "TMCCL", "TTECL"), (_mm(case.tip_clearance_m),) * 3)
    lines += _division(("HLECL", "HMCCL", "HTECL"), (0, 0, 0))
    lines += _division(("NHT", "XREF", "IENDWALL"), (len(case.endwall_x), 0, 0))
    lines += ["*ENDWALL", " > XL      RL        XU        RU"]
    lines += [f" {_mm(x)}  {_mm(hub)}  {_mm(x)}  {_mm(tip)}"
              for x, hub, tip in zip(case.endwall_x, case.hub_radius, case.tip_radius)]
    for number, section in enumerate(case.sections, start=1):
        lines += [f"*SECTION\t{number}", f"- SECTION - {number}\t{point_count}",
                  ">----RAD------XOFF------YOFF------ROTD----CONEANGLE----",
                  " 0.0000    0.0000    0.0000    0.0000    0.0000", " x         rt        r"]
        lines += [f"{_mm(x)}\t{_mm(r_theta)}\t{_mm(section.radius)}" for x, r_theta in zip(section.x, section.r_theta)]
    return "\n".join(lines) + "\n"


def wand_3d_text(geometry_file_name: str, blade_points: int, span_planes: int, upstream_points: int,
                 downstream_points: int, pitchwise_points: int, viscous_endwalls: bool, tip_clearance_m: float) -> str:
    """Code Wand setup of one 3D row in cylindrical coordinates with an OHH mesh solved to the wall."""
    endwall_type = 0 if viscous_endwalls else 3
    clearance_mesh = 2 if tip_clearance_m > 0 else 0
    point_counts = (upstream_points, downstream_points, pitchwise_points)
    lines = _division(("ITYPE", "OUTYPE", "IGRID", "IPOSS", "ICLS", "IWAL", "IFAN"),
                      (-3, 8, 1, 1, clearance_mesh, 0, 3))
    lines += _division(("MBLD", "KSPAN", "FUTURE", "FUTURE", "EWALTYPE"),
                       (blade_points, span_planes, 1, 0, endwall_type))
    lines += _division(("IUP", "IDW", "JPITCH"), point_counts)
    lines += _division(("NFILES", "IPLOT"), (1, 0))
    lines += ["FILENAME", geometry_file_name]
    lines += _division(("IUP", "IDW", "JPITCH"), point_counts)
    return "\n".join(lines) + "\n"


def blade_count_for_pitch(radius: float, pitch: float) -> int:
    return max(1, round(2 * math.pi * radius / pitch))
