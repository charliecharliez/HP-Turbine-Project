from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from matplotlib.path import Path

from Pipeline.Airfoil.airfoil import Airfoil, BladeSection
from Pipeline.Airfoil.bezier import bezier_curvature, bezier_curvature_slope, bezier_derivative

POSITION_TOLERANCE = 1e-8  # axial chords
TANGENT_TOLERANCE = 1e-5  # sine of angle
CURVATURE_TOLERANCE = 1e-6  # curvature times chord, and its slope along the surface times chord squared
PITCH_RELATIVE_TOLERANCE = 1e-9
PROFILE_POINTS_PER_SIDE = 100
TRAILING_EDGE_ARC_POINTS = 30


@dataclass(frozen=True)
class GeometryCheck:
    name: str
    passed: bool
    value: float | None
    tolerance: float | None
    detail: str


@dataclass(frozen=True)
class SectionGeometry:
    coordinates: np.ndarray
    checks: tuple[GeometryCheck, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


def _cross(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0]


def _point_segment_distances(points: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    directions = ends - starts
    lengths_squared = np.sum(directions * directions, axis=-1)
    offsets = points - starts
    fractions = np.clip(np.sum(offsets * directions, axis=-1) / lengths_squared, 0.0, 1.0)
    return np.linalg.norm(offsets - fractions[..., None] * directions, axis=-1)


def _segment_distances(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    a = first[:-1, None, :]
    b = first[1:, None, :]
    c = second[None, :-1, :]
    d = second[None, 1:, :]
    distances = np.minimum.reduce((
        _point_segment_distances(a, c, d),
        _point_segment_distances(b, c, d),
        _point_segment_distances(c, a, b),
        _point_segment_distances(d, a, b),
    ))
    ac = _cross(b - a, c - a)
    ad = _cross(b - a, d - a)
    ca = _cross(d - c, a - c)
    cb = _cross(d - c, b - c)
    crossing = (((ac > 0) & (ad < 0)) | ((ac < 0) & (ad > 0))) & (
        ((ca > 0) & (cb < 0)) | ((ca < 0) & (cb > 0))
    )
    return np.where(crossing, 0.0, distances)


def _compact_outline(coordinates: np.ndarray) -> np.ndarray:
    keep = np.r_[True, np.linalg.norm(np.diff(coordinates, axis=0), axis=1) > POSITION_TOLERANCE]
    points = coordinates[keep]
    if len(points) > 1 and np.linalg.norm(points[-1] - points[0]) <= POSITION_TOLERANCE:
        points[-1] = points[0]
    else:
        points = np.vstack((points, points[0]))
    return points


def _outline_checks(coordinates: np.ndarray) -> tuple[GeometryCheck, ...]:
    finite = coordinates.ndim == 2 and coordinates.shape[1:] == (2,) and len(coordinates) >= 4
    finite = bool(finite and np.isfinite(coordinates).all())
    checks = [GeometryCheck("finite_coordinates", finite, None, None, "At least four finite 2D points.")]
    if not finite:
        return tuple(checks)

    closure = float(np.linalg.norm(coordinates[-1] - coordinates[0]))
    checks.append(GeometryCheck(
        "closed_outline", closure <= POSITION_TOLERANCE, closure, POSITION_TOLERANCE,
        "Distance between the first and last points in axial chords.",
    ))
    outline = _compact_outline(coordinates)
    if len(outline) < 4:
        checks.append(GeometryCheck("nondegenerate_area", False, 0.0, POSITION_TOLERANCE**2,
                                    "The outline has fewer than three distinct vertices."))
        return tuple(checks)
    area = abs(float(np.sum(_cross(outline[:-1], outline[1:])))) / 2
    checks.append(GeometryCheck(
        "nondegenerate_area", area > POSITION_TOLERANCE**2, area, POSITION_TOLERANCE**2,
        "Sampled polygon area in squared axial chords.",
    ))
    distances = _segment_distances(outline, outline)
    count = len(outline) - 1
    indices = np.arange(count)
    eligible = np.abs(indices[:, None] - indices[None, :]) > 1
    eligible[0, -1] = eligible[-1, 0] = False
    edges = np.diff(outline, axis=0)
    next_edges = np.roll(edges, -1, axis=0)
    edge_lengths = np.linalg.norm(edges, axis=1)
    next_lengths = np.roll(edge_lengths, -1)
    backtracking = (
        (np.abs(_cross(edges, next_edges)) <= POSITION_TOLERANCE * np.maximum(edge_lengths, next_lengths))
        & (np.sum(edges * next_edges, axis=1) < 0)
    )
    intersects = bool(np.any(distances[eligible] <= POSITION_TOLERANCE) or np.any(backtracking))
    checks.append(GeometryCheck(
        "self_intersection", not intersects, None, POSITION_TOLERANCE,
        "Nonadjacent sampled edges must not cross or touch.",
    ))
    return tuple(checks)


def _join_checks(section: BladeSection) -> tuple[GeometryCheck, ...]:
    airfoil = section.airfoil
    suction = airfoil.suction_side(2)
    pressure = airfoil.pressure_side(2)
    arc = airfoil.trailing_edge_arc(3)
    positions = np.vstack((suction, pressure, arc, airfoil.te_circle.center))
    if not np.isfinite(positions).all():
        return (GeometryCheck("surface_joins", False, None, POSITION_TOLERANCE,
                              "Surface or trailing-edge join coordinates are non-finite."),)
    join_error = max(
        float(np.linalg.norm(suction[0] - pressure[0])),
        float(np.linalg.norm(suction[0])),
        float(np.linalg.norm(suction[-1] - arc[0])),
        float(np.linalg.norm(pressure[-1] - arc[-1])),
    )
    checks = [GeometryCheck(
        "surface_joins", join_error <= POSITION_TOLERANCE, join_error, POSITION_TOLERANCE,
        "Maximum leading-edge origin and surface-to-trailing-edge position mismatch in axial chords.",
    )]
    errors: list[float] = []
    if airfoil.le_radius > 0:
        first = bezier_derivative(airfoil.suction_control_points, 0.0)[0]
        second = bezier_derivative(airfoil.pressure_control_points, 0.0)[0]
        norm = float(np.linalg.norm(first) * np.linalg.norm(second))
        if norm <= 0 or not math.isfinite(norm) or float(np.dot(first, second)) >= 0:
            errors.append(math.inf)
        else:
            errors.append(abs(float(_cross(first, second))) / norm)
    if airfoil.te_circle.radius > 0:
        arc_start = arc[0] - airfoil.te_circle.center
        arc_middle = arc[1] - airfoil.te_circle.center
        arc_direction = float(_cross(arc_start, arc_middle))
        suction_line = airfoil.suction_te_point - airfoil.suction_control_points[-1]
        pressure_line = airfoil.pressure_te_point - airfoil.pressure_control_points[-1]
        for line_direction, endpoint, expected_direction in (
            (suction_line, suction[-1], 1.0),
            (pressure_line, pressure[-1], -1.0),
        ):
            radial = endpoint - airfoil.te_circle.center
            norm = float(np.linalg.norm(line_direction) * np.linalg.norm(radial))
            arc_tangent = math.copysign(1.0, arc_direction) * np.array([-radial[1], radial[0]])
            if (norm <= 0 or not math.isfinite(norm) or arc_direction == 0
                    or expected_direction * float(np.dot(line_direction, arc_tangent)) <= 0):
                errors.append(math.inf)
            else:
                errors.append(abs(float(np.dot(line_direction, radial))) / norm)
    tangent_error = max(errors, default=0.0)
    checks.append(GeometryCheck(
        "surface_tangency", math.isfinite(tangent_error) and tangent_error <= TANGENT_TOLERANCE,
        tangent_error if math.isfinite(tangent_error) else None, TANGENT_TOLERANCE,
        "Maximum tangent mismatch at rounded edges; sharp edges are exempt.",
    ))
    return tuple(checks)


def _line_junction_checks(airfoil: Airfoil) -> tuple[GeometryCheck, ...]:
    """Tangent, curvature and curvature-slope continuity where each side's Bezier meets its straight TE line."""
    tangent_errors: list[float] = []
    curvature_errors: list[float] = []
    for control_points, te_point in ((airfoil.suction_control_points, airfoil.suction_te_point),
                                     (airfoil.pressure_control_points, airfoil.pressure_te_point)):
        end_derivative = bezier_derivative(control_points, 1.0)[0]
        line_direction = te_point - control_points[-1]
        norm = float(np.linalg.norm(end_derivative) * np.linalg.norm(line_direction))
        if norm <= 0 or not math.isfinite(norm) or float(np.dot(end_derivative, line_direction)) <= 0:
            tangent_errors.append(math.inf)
        else:
            tangent_errors.append(abs(float(_cross(end_derivative, line_direction))) / norm)
        end_curvature = abs(float(bezier_curvature(control_points, 1.0)[0])) * airfoil.chord_length
        end_curvature_slope = abs(float(bezier_curvature_slope(control_points, 1.0)[0])) * airfoil.chord_length**2
        curvature_errors.append(max(end_curvature, end_curvature_slope))

    tangent_error = max(tangent_errors)
    curvature_error = max(curvature_errors)
    return (
        GeometryCheck(
            "line_junction_tangency", math.isfinite(tangent_error) and tangent_error <= TANGENT_TOLERANCE,
            tangent_error if math.isfinite(tangent_error) else None, TANGENT_TOLERANCE,
            "Maximum tangent mismatch where a side's Bezier meets its straight TE line.",
        ),
        GeometryCheck(
            "line_junction_curvature", math.isfinite(curvature_error) and curvature_error <= CURVATURE_TOLERANCE,
            curvature_error if math.isfinite(curvature_error) else None, CURVATURE_TOLERANCE,
            "Maximum of |curvature| x chord and |curvature slope| x chord squared where the Bezier meets "
            "its straight TE line, which has neither.",
        ),
    )


def validate_section(section: BladeSection, blade_count: int) -> SectionGeometry:
    coordinates = section.airfoil.coordinates(PROFILE_POINTS_PER_SIDE, TRAILING_EDGE_ARC_POINTS)
    checks = list(_outline_checks(coordinates))
    scale_valid = math.isfinite(section.axial_chord) and section.axial_chord > 0
    normalized = math.isclose(section.airfoil.camberline.axial_chord, 1.0, abs_tol=POSITION_TOLERANCE)
    checks.append(GeometryCheck(
        "coordinate_scale", scale_valid and normalized,
        section.axial_chord if math.isfinite(section.axial_chord) else None, POSITION_TOLERANCE,
        "Positive axial chord in meters and a unit-axial-chord profile.",
    ))
    checks.extend(_join_checks(section))
    checks.extend(_line_junction_checks(section.airfoil))
    pitch_valid = (
        isinstance(blade_count, int) and not isinstance(blade_count, bool) and blade_count > 0
        and math.isfinite(section.flow.radius) and section.flow.radius > 0
        and math.isfinite(section.pitch) and section.pitch > 0
    )
    expected_pitch = 2 * math.pi * section.flow.radius / blade_count if pitch_valid else None
    pitch_error = abs(section.pitch - expected_pitch) / expected_pitch if expected_pitch is not None else None
    checks.append(GeometryCheck(
        "pitch_consistency", pitch_error is not None and pitch_error <= PITCH_RELATIVE_TOLERANCE,
        pitch_error, PITCH_RELATIVE_TOLERANCE, "Relative difference from 2*pi*radius/blade_count.",
    ))
    outline_valid = all(check.passed for check in checks if check.name in (
        "finite_coordinates", "closed_outline", "nondegenerate_area", "self_intersection"
    ))
    if outline_valid and scale_valid and pitch_valid:
        outline = _compact_outline(coordinates)
        neighbor = outline + np.array([0.0, section.pitch / section.axial_chord])
        distance = float(np.min(_segment_distances(outline, neighbor)))
        contained = Path(outline).contains_point(neighbor[0]) or Path(neighbor).contains_point(outline[0])
        checks.append(GeometryCheck(
            "periodic_clearance", not contained and distance > POSITION_TOLERANCE,
            0.0 if contained else distance, POSITION_TOLERANCE,
            "Minimum sampled distance to the pitch-translated neighbor in axial chords; overlap fails.",
        ))
    else:
        checks.append(GeometryCheck(
            "periodic_clearance", False, None, POSITION_TOLERANCE,
            "Not evaluated because the outline, pitch, or axial scale is invalid.",
        ))
    return SectionGeometry(coordinates, tuple(checks))
