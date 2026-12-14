"""Search space of the rotor midspan airfoil: ranges, and the mapping from a search vector to a candidate."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

from Pipeline.Airfoil.airfoil import AirfoilSide, BladeRow, ProfileShape
from Pipeline.Losses.losses_solver import zweifel_pitch_chord


def repitched_row(row: BladeRow, zweifel: float) -> BladeRow:
    """The row with its midspan pitch and blade count set by a target Zweifel coefficient at its axial chord."""
    midspan = row.midspan
    target_pitch = zweifel_pitch_chord(midspan.flow.inlet_angle, midspan.flow.exit_angle, 1.0,
                                       zweifel) * midspan.axial_chord
    blade_count = max(1, round(2 * math.pi * midspan.flow.radius / target_pitch))
    pitch = 2 * math.pi * midspan.flow.radius / blade_count
    return replace(row, blade_count=blade_count, target_zweifel=zweifel, target_midspan_pitch=target_pitch,
                   midspan=replace(midspan, pitch=pitch))


@dataclass(frozen=True)
class RotorAirfoilCandidate:
    """Everything the CFD airfoil search varies; angles in deg, lengths in axial chords."""

    shape: ProfileShape
    stagger: float
    exit_metal_angle: float
    zweifel: float


@dataclass(frozen=True)
class AirfoilSearchBounds:
    """Inclusive search ranges; offsets are added to the starting airfoil's stagger and exit metal angle."""

    stagger_offset: tuple[float, float] = (-6.0, 6.0)  # deg
    exit_metal_angle_offset: tuple[float, float] = (-3.0, 3.0)  # deg
    zweifel: tuple[float, float] = (0.8, 1.2)
    le_radius: tuple[float, float] = (0.04, 0.14)
    te_diam: tuple[float, float] = (0.02, 0.04)
    suction_alpha: tuple[float, float] = (15.0, 45.0)  # deg
    suction_epsilon: tuple[float, float] = (0.0, 10.0)  # deg
    suction_alpha_chord_ratio: tuple[float, float] = (0.05, 0.20)
    suction_epsilon_chord_ratio: tuple[float, float] = (0.25, 0.45)
    suction_line_start_chord_ratio: tuple[float, float] = (0.55, 0.85)
    pressure_alpha: tuple[float, float] = (0.0, 15.0)  # deg
    pressure_epsilon: tuple[float, float] = (3.0, 12.0)  # deg

    def __post_init__(self) -> None:
        for name in self.names:
            limits = getattr(self, name)
            if not isinstance(limits, tuple) or len(limits) != 2:
                raise ValueError(f"{name} must contain a lower and upper bound")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in limits):
                raise ValueError(f"{name} bounds must be finite numbers")
            if limits[0] >= limits[1]:
                raise ValueError(f"{name} lower bound must be less than its upper bound")
        if self.zweifel[0] < 0.8 or self.zweifel[1] > 1.2:
            raise ValueError("zweifel bounds must be within [0.8, 1.2]")
        for name in ("le_radius", "te_diam"):
            if getattr(self, name)[0] < 0:
                raise ValueError(f"{name} bounds must not be negative")
        for name in ("suction_alpha", "suction_epsilon", "pressure_alpha", "pressure_epsilon"):
            lower, upper = getattr(self, name)
            if lower <= -90 or upper >= 90:
                raise ValueError(f"{name} bounds must be within (-90, 90) degrees")
        for name in ("suction_alpha_chord_ratio", "suction_epsilon_chord_ratio", "suction_line_start_chord_ratio"):
            lower, upper = getattr(self, name)
            if lower <= 0 or upper >= 1:
                raise ValueError(f"{name} bounds must be within (0, 1)")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(item.name for item in fields(self))

    def scipy_bounds(self) -> list[tuple[float, float]]:
        return [getattr(self, name) for name in self.names]

    def raw_vector(self, start: RotorAirfoilCandidate, candidate: RotorAirfoilCandidate) -> np.ndarray:
        """Search vector of a candidate, which may lie outside the ranges."""
        values = {
            "stagger_offset": candidate.stagger - start.stagger,
            "exit_metal_angle_offset": candidate.exit_metal_angle - start.exit_metal_angle,
            "zweifel": candidate.zweifel,
            "le_radius": candidate.shape.le_radius,
            "te_diam": candidate.shape.te_diam,
            "suction_alpha": candidate.shape.suction.alpha,
            "suction_epsilon": candidate.shape.suction.epsilon,
            "suction_alpha_chord_ratio": candidate.shape.suction.alpha_chord_ratio,
            "suction_epsilon_chord_ratio": candidate.shape.suction.epsilon_chord_ratio,
            "suction_line_start_chord_ratio": candidate.shape.suction.line_start_chord_ratio,
            "pressure_alpha": candidate.shape.pressure.alpha,
            "pressure_epsilon": candidate.shape.pressure.epsilon,
        }
        return np.array([values[name] for name in self.names])

    def vector(self, start: RotorAirfoilCandidate, candidate: RotorAirfoilCandidate) -> np.ndarray:
        """Search vector of a candidate, clipped into the ranges."""
        limits = np.array(self.scipy_bounds())
        return np.clip(self.raw_vector(start, candidate), limits[:, 0], limits[:, 1])

    def candidate(self, start: RotorAirfoilCandidate, vector: np.ndarray) -> RotorAirfoilCandidate:
        """Candidate a search vector describes; the starting airfoil keeps what the search does not vary."""
        values = dict(zip(self.names, (float(value) for value in vector), strict=True))
        suction: AirfoilSide = replace(
            start.shape.suction,
            alpha=values["suction_alpha"],
            epsilon=values["suction_epsilon"],
            alpha_chord_ratio=values["suction_alpha_chord_ratio"],
            epsilon_chord_ratio=values["suction_epsilon_chord_ratio"],
            line_start_chord_ratio=values["suction_line_start_chord_ratio"],
        )
        pressure: AirfoilSide = replace(start.shape.pressure, alpha=values["pressure_alpha"],
                                        epsilon=values["pressure_epsilon"])
        shape = ProfileShape(values["le_radius"], values["te_diam"], suction, pressure)
        return RotorAirfoilCandidate(
            shape=shape,
            stagger=start.stagger + values["stagger_offset"],
            exit_metal_angle=start.exit_metal_angle + values["exit_metal_angle_offset"],
            zweifel=values["zweifel"],
        )
