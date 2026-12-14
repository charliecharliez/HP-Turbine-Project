"""Boundary-layer separation and overspeed measures of the suction side from a blade-to-blade CFD result."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Pipeline.CFD.leo_results import BladeToBladeResult, SurfaceSide

STAGNATION_REGION = 0.05  # x / axial chord upstream of which a sign change of Cf is the stagnation point


@dataclass(frozen=True)
class SuctionSideFlow:
    separated_fraction: float  # share of the axial chord, downstream of the stagnation region, with Cf <= 0
    separation_start: float | None  # x / axial chord where Cf first drops to zero
    peak_mach: float
    peak_mach_position: float  # x / axial chord

    @property
    def separated(self) -> bool:
        return self.separated_fraction > 0


def suction_side_flow(side: SurfaceSide) -> SuctionSideFlow:
    position = side.axial_fraction
    friction = side.skin_friction
    peak = int(np.argmax(side.isentropic_mach))
    downstream = position[1:] > STAGNATION_REGION
    midpoint_friction = (friction[1:] + friction[:-1]) / 2
    intervals = np.abs(np.diff(position))
    separated = downstream & (midpoint_friction <= 0)
    separated_points = (position > STAGNATION_REGION) & (friction <= 0)
    start = float(position[separated_points][0]) if separated_points.any() else None
    extent = float(intervals[separated].sum())
    available = float(intervals[downstream].sum())
    return SuctionSideFlow(
        separated_fraction=extent / available if available > 0 else 0.0,
        separation_start=start,
        peak_mach=float(side.isentropic_mach[peak]),
        peak_mach_position=float(position[peak]),
    )


def result_suction_flow(result: BladeToBladeResult, axial_chord_m: float) -> SuctionSideFlow:
    suction, _ = result.surface.sides(axial_chord_m)
    return suction_side_flow(suction)
