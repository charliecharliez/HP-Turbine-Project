from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from matplotlib.path import Path
from scipy.optimize import brentq, minimize, minimize_scalar, root
from scipy.spatial import KDTree

from Pipeline.Airfoil.bezier import bezier_derivative, bezier_points
from Pipeline.Airfoil.camberline import Camberline
from Pipeline.Empirical.StaggerKO import beta_1_range, beta_2_range, get_stagger
from Pipeline.Losses.losses_solver import AirfoilParams, RowKind, to_kacker_okapuu_angles, zweifel_pitch_chord
from Pipeline.Meanline.gas_props import GAS, AirState
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import SpanwiseFlow

__all__ = ["Airfoil", "AirfoilSide", "BladeRow", "BladeRowDesign", "BladeSection", "OffsetPoint",
           "ProfileShape", "SectionFlow", "TrailingEdgeCircle", "blade_row", "estimated_airfoil_params",
           "print_blade_row", "rotor_row", "section_buildable", "stagger_chart_covers", "stator_row"]

_SUCTION_SIDE = 1.0  # sign along the camber suction normals
_PRESSURE_SIDE = -1.0
_OUTLINE_POINTS_PER_SIDE = 2000  # resolution of the outline for the inscribed-circle search
_SEARCH_GRID_SIZE = 60  # grid points per axis seeding the inscribed-circle search


# Lengths in the units of the camberline's axial chord; angles in deg, + away from the camberline.
# Chord ratio: x/c along the camberline's chord. Offsets d: distance along the camber normal.
@dataclass(frozen=True)
class OffsetPoint:
    """Control point on the camber normal at chord_ratio, offset by d to its side."""

    chord_ratio: float
    offset: float


@dataclass(frozen=True)
class AirfoilSide:
    """Control points of one side: alpha point, interior points and epsilon point."""

    alpha: float  # deg, camber LE tangent to the line from the LE point to the alpha point
    epsilon: float  # deg, camber TE tangent to the line from the TE apex to the epsilon point
    alpha_chord_ratio: float
    epsilon_chord_ratio: float
    interior_points: tuple[OffsetPoint, ...] = ()  # between the alpha and epsilon points

    def __post_init__(self) -> None:
        for name in ("alpha", "epsilon"):
            angle = getattr(self, name)
            if not -90 < angle < 90:
                raise ValueError(f"{name} must lie strictly between -90 and 90 deg, got {angle}")

        chord_ratios = self.chord_ratios
        if not (0 < chord_ratios[0] and chord_ratios[-1] < 1 and np.all(np.diff(chord_ratios) > 0)):
            raise ValueError(
                f"Chord ratios must increase strictly from the alpha point to the epsilon point "
                f"within (0, 1), got {[round(ratio, 4) for ratio in chord_ratios]}"
            )

    @property
    def chord_ratios(self) -> list[float]:
        """Chord ratios of the alpha, interior and epsilon points, in order."""
        interior_ratios = [point.chord_ratio for point in self.interior_points]
        return [self.alpha_chord_ratio, *interior_ratios, self.epsilon_chord_ratio]


@dataclass(frozen=True)
class TrailingEdgeCircle:
    """Circle tangent to both sides that rounds off the sharp TE apex, passing through the camber TE."""

    center: np.ndarray
    radius: float
    suction_parameter: float  # Bezier parameter of the suction-side tangent point
    pressure_parameter: float  # Bezier parameter of the pressure-side tangent point


# Each side is a Bezier curve from the camber LE to a TE apex common to both sides, which lies beyond
# the camber TE along the exit metal angle. Every control point in between lies on a camber normal,
# offset by its d to that side. A circle tangent to both sides and through the camber TE rounds off
# the apex; each side ends at its tangent point.
@dataclass(frozen=True)
class Airfoil:
    """Suction and pressure sides as Bezier curves offset orthogonally from a camberline."""

    camberline: Camberline
    le_radius: float  # d of both sides' control points beside the camber LE
    te_diam: float  # diameter of the trailing-edge circle
    suction: AirfoilSide
    pressure: AirfoilSide
    te_extension: float = field(init=False)  # TE apex distance beyond the camber TE
    te_circle: TrailingEdgeCircle = field(init=False)

    def __post_init__(self) -> None:
        for name in ("le_radius", "te_diam"):
            length = getattr(self, name)
            if length < 0:
                raise ValueError(f"{name} must not be negative, got {length}")
        te_extension, te_circle = self._solve_trailing_edge()
        object.__setattr__(self, "te_extension", te_extension)
        object.__setattr__(self, "te_circle", te_circle)

    @cached_property
    def chord_length(self) -> float:
        """Camberline chord, the reference length of every chord ratio."""
        return self.camberline.chord

    @cached_property
    def max_thickness(self) -> float:
        """Diameter of the largest circle inscribed in the profile."""
        _, radius = self._max_inscribed_circle
        return 2 * radius

    @cached_property
    def chord_ratio_at_max_thick(self) -> float:
        """Chord ratio x/c of the centre of the largest inscribed circle."""
        center, _ = self._max_inscribed_circle
        chord_direction = self.camberline.trailing_edge / self.chord_length
        return float(center @ chord_direction) / self.chord_length

    @cached_property
    def _max_inscribed_circle(self) -> tuple[np.ndarray, float]:
        outline = self.coordinates(_OUTLINE_POINTS_PER_SIDE)
        boundary = Path(outline)
        nearest_boundary = KDTree(outline)

        def inscribed_radius(center: np.ndarray) -> float:
            distance, _ = nearest_boundary.query(center)
            return float(distance) if boundary.contains_point((center[0], center[1])) else -float(distance)

        lower_corner = outline.min(axis=0)
        upper_corner = outline.max(axis=0)
        axes = [np.linspace(low, high, _SEARCH_GRID_SIZE) for low, high in zip(lower_corner, upper_corner)]
        candidates = np.column_stack([grid.ravel() for grid in np.meshgrid(*axes)])
        candidates = candidates[boundary.contains_points(candidates)]
        distances, _ = nearest_boundary.query(candidates)
        best_candidate = candidates[np.argmax(distances)]

        refined = minimize(lambda center: -inscribed_radius(center), best_candidate, method="Nelder-Mead",
                           options={"xatol": 1e-9, "fatol": 1e-12})
        return refined.x, inscribed_radius(refined.x)

    # ============================================================ control points
    @cached_property
    def suction_control_points(self) -> np.ndarray:
        return self._control_points(self.suction, _SUCTION_SIDE, self.te_extension)

    @cached_property
    def pressure_control_points(self) -> np.ndarray:
        return self._control_points(self.pressure, _PRESSURE_SIDE, self.te_extension)

    @property
    def te_apex(self) -> np.ndarray:
        return self._te_apex(self.te_extension)

    def _te_apex(self, te_extension: float) -> np.ndarray:
        te_tangent = self.camberline.unit_tangents(1.0)[0]
        return self.camberline.trailing_edge + te_extension * te_tangent

    def _control_points(self, side: AirfoilSide, side_sign: float,
                        te_extension: float) -> np.ndarray:
        camberline = self.camberline
        chord_ratios = np.array([0.0, *side.chord_ratios, 1.0])
        feet = camberline.points_at_chordratios(chord_ratios)  # camber points under each control point
        normals = side_sign * camberline.suction_normals(chord_ratios)
        le_tangent, te_tangent = camberline.unit_tangents(np.array([0.0, 1.0]))

        le_point = feet[0] + self.le_radius * normals[0]
        te_apex = self._te_apex(te_extension)
        alpha_line = _rotate_toward(le_tangent, normals[0], side.alpha)
        epsilon_line = _rotate_toward(-te_tangent, normals[-1], side.epsilon)
        alpha_point = _meet_camber_normal(le_point, alpha_line, feet[1], normals[1])
        epsilon_point = _meet_camber_normal(te_apex, epsilon_line, feet[-2], normals[-2])
        interior_points = [foot + point.offset * normal for point, foot, normal
                           in zip(side.interior_points, feet[2:-2], normals[2:-2])]
        return np.vstack((feet[0], le_point, alpha_point, *interior_points, epsilon_point,
                          te_apex))

    # ================================================================== surfaces
    def suction_side(self, n_points: int = 100) -> np.ndarray:
        """Suction side from the camber LE to its tangent point on the trailing-edge circle."""
        parameters = np.linspace(0.0, self.te_circle.suction_parameter, n_points)
        return bezier_points(self.suction_control_points, parameters)

    def pressure_side(self, n_points: int = 100) -> np.ndarray:
        """Pressure side from the camber LE to its tangent point on the trailing-edge circle."""
        parameters = np.linspace(0.0, self.te_circle.pressure_parameter, n_points)
        return bezier_points(self.pressure_control_points, parameters)

    def trailing_edge_arc(self, n_points: int = 30) -> np.ndarray:
        """Arc of the trailing-edge circle from the suction to the pressure tangent point, round the apex side."""
        circle = self.te_circle
        suction_end = self.suction_side(2)[-1]
        pressure_end = self.pressure_side(2)[-1]
        start_angle = _polar_angle(suction_end - circle.center)
        end_angle = _polar_angle(pressure_end - circle.center)
        apex_angle = _polar_angle(self.te_apex - circle.center)

        counterclockwise_sweep = (end_angle - start_angle) % (2 * math.pi)
        apex_on_counterclockwise_arc = (apex_angle - start_angle) % (2 * math.pi) < counterclockwise_sweep
        sweep = counterclockwise_sweep if apex_on_counterclockwise_arc else counterclockwise_sweep - 2 * math.pi
        angles = start_angle + np.linspace(0.0, sweep, n_points)
        return circle.center + circle.radius * np.column_stack((np.cos(angles), np.sin(angles)))

    def coordinates(
        self,
        n_points_per_side: int = 100,
        n_trailing_edge_arc_samples: int = 30,
    ) -> np.ndarray:
        """Closed loop: LE along the suction side, round the trailing-edge arc, back along the pressure side."""
        suction_side = self.suction_side(n_points_per_side)
        trailing_edge_arc = self.trailing_edge_arc(n_trailing_edge_arc_samples)[1:-1]
        pressure_side_reversed = self.pressure_side(n_points_per_side)[::-1]
        return np.vstack((suction_side, trailing_edge_arc, pressure_side_reversed))

    # ============================================================= trailing edge
    def _solve_trailing_edge(self) -> tuple[float, TrailingEdgeCircle]:
        """TE apex distance and the circle tangent to both sides there that passes through the camber TE."""
        radius = self.te_diam / 2
        camber_te = self.camberline.trailing_edge
        if radius == 0:
            return 0.0, TrailingEdgeCircle(camber_te, 0.0, 1.0, 1.0)

        suction_at_zero, suction_rate = self._control_points_linear_in_extension(self.suction,
                                                                                 _SUCTION_SIDE)
        pressure_at_zero, pressure_rate = self._control_points_linear_in_extension(self.pressure,
                                                                                   _PRESSURE_SIDE)
        te_tangent = self.camberline.unit_tangents(1.0)[0]
        toward_suction = self.camberline.suction_normals(1.0)[0]

        def circle_center(lateral_parameter: float) -> np.ndarray:
            to_camber_te = _downstream_direction(te_tangent, toward_suction, lateral_parameter)
            return camber_te - radius * to_camber_te

        def residuals(unknowns: np.ndarray) -> np.ndarray:
            te_extension, suction_parameter, pressure_parameter, lateral_parameter = unknowns
            suction_points = suction_at_zero + te_extension * suction_rate
            pressure_points = pressure_at_zero + te_extension * pressure_rate
            suction_center = _inward_offset(suction_points, suction_parameter, -toward_suction, radius)
            pressure_center = _inward_offset(pressure_points, pressure_parameter, toward_suction, radius)
            center = circle_center(lateral_parameter)
            return np.concatenate((suction_center - center, pressure_center - center))

        initial_guess = self._straight_wedge_estimate(radius, suction_at_zero, suction_rate,
                                                      pressure_at_zero, pressure_rate)
        solution = root(residuals, initial_guess)
        te_extension, suction_parameter, pressure_parameter, lateral_parameter = solution.x
        if not (solution.success and te_extension >= 0 and 0 < suction_parameter < 1
                and 0 < pressure_parameter < 1):
            raise ValueError("No trailing-edge circle of this diameter fits between the suction and "
                             "pressure sides through the camber TE; reduce te_diam")
        circle = TrailingEdgeCircle(circle_center(lateral_parameter), radius, float(suction_parameter),
                                    float(pressure_parameter))
        return float(te_extension), circle

    def _control_points_linear_in_extension(self, side: AirfoilSide,
                                            side_sign: float) -> tuple[np.ndarray, np.ndarray]:
        """Control points at zero TE extension and their rate of change with it; both are exact."""
        unit_extension = self.camberline.axial_chord
        at_zero = self._control_points(side, side_sign, 0.0)
        at_unit = self._control_points(side, side_sign, unit_extension)
        return at_zero, (at_unit - at_zero) / unit_extension

    def _straight_wedge_estimate(self, radius: float, suction_at_zero: np.ndarray,
                                 suction_rate: np.ndarray, pressure_at_zero: np.ndarray,
                                 pressure_rate: np.ndarray) -> np.ndarray:
        """TE extension, tangent-point parameters and lateral parameter if both sides were their straight epsilon lines."""
        half_wedge = math.radians(self.suction.epsilon + self.pressure.epsilon) / 2
        bisector_skew = math.radians(self.suction.epsilon - self.pressure.epsilon) / 2
        if not abs(math.sin(bisector_skew)) < math.sin(half_wedge):
            raise ValueError("Both epsilon_ss and epsilon_ps must be positive to fit a trailing-edge "
                             "circle through the camber TE")

        apex_to_center = radius / math.sin(half_wedge)
        skew_ratio = math.sin(bisector_skew) / math.sin(half_wedge)
        te_extension = apex_to_center * math.cos(bisector_skew) - radius * math.sqrt(1 - skew_ratio**2)
        apex_to_tangent_point = radius / math.tan(half_wedge)
        suction_points = suction_at_zero + te_extension * suction_rate
        pressure_points = pressure_at_zero + te_extension * pressure_rate
        return np.array([te_extension,
                         _parameter_before_end(suction_points, apex_to_tangent_point),
                         _parameter_before_end(pressure_points, apex_to_tangent_point),
                         math.atanh(-skew_ratio)])


def _rotate_toward(direction: np.ndarray, normal: np.ndarray, angle: float) -> np.ndarray:
    radians = math.radians(angle)
    return math.cos(radians) * direction + math.sin(radians) * normal


def _meet_camber_normal(origin: np.ndarray, direction: np.ndarray, foot: np.ndarray,
                        normal: np.ndarray) -> np.ndarray:
    """Point where the line from origin along direction crosses the camber normal through foot."""
    line_and_normal = np.column_stack((direction, -normal))
    distance_along_line, _ = np.linalg.solve(line_and_normal, foot - origin)
    if distance_along_line <= 0:
        raise ValueError("An alpha or epsilon line points away from the camber normal at its "
                         "chord ratio; reduce the angle or move the point")
    return origin + distance_along_line * direction


def _inward_offset(control_points: np.ndarray, parameter: float, inward: np.ndarray,
                   distance: float) -> np.ndarray:
    """Point at distance along the curve normal that faces the inward direction."""
    point = bezier_points(control_points, parameter)[0]
    tangent = bezier_derivative(control_points, parameter)[0]
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    return point + distance * math.copysign(1.0, normal @ inward) * normal


def _parameter_before_end(control_points: np.ndarray, distance: float) -> float:
    """Bezier parameter roughly the given distance before the curve's end, along its last leg."""
    degree = len(control_points) - 1
    last_leg = float(np.linalg.norm(control_points[-1] - control_points[-2]))
    return float(np.clip(1.0 - distance / (degree * last_leg), 0.5, 0.999))


def _downstream_direction(tangent: np.ndarray, normal: np.ndarray,
                          lateral_parameter: float) -> np.ndarray:
    """Unit vector whose tangent component stays positive; tanh(lateral_parameter) is its normal component."""
    normal_component = math.tanh(lateral_parameter)
    return math.sqrt(1 - normal_component**2) * tangent + normal_component * normal


def _polar_angle(vector: np.ndarray) -> float:  # rad
    return math.atan2(vector[1], vector[0])


# ============================================================================================
# Blade rows: Zweifel pitch, blade count, KO stagger, Bezier profile and measured throat at
# hub, midspan and tip
# ============================================================================================
SPAN_FRACTIONS = {"hub": 0.0, "midspan": 0.5, "tip": 1.0}
THROAT_SAMPLES = 400
MAX_DEVIATION = 10.0  # deg, search range of the exit metal angle about the exit flow angle
BRACKET_STEP = 1.0  # deg
METAL_ANGLE_TOLERANCE = 1e-6  # deg


# ============================================================== design choices
@dataclass(frozen=True)
class ProfileShape:
    """Bezier profile parameterization, with lengths in axial chords."""

    le_radius: float = 0.1
    te_diam: float = 0.03
    suction: AirfoilSide = AirfoilSide(alpha=25.0, epsilon=8.0, alpha_chord_ratio=0.10, epsilon_chord_ratio=0.80,
                                       interior_points=(OffsetPoint(0.35, 0.35),))
    pressure: AirfoilSide = AirfoilSide(alpha=5.0, epsilon=2.0, alpha_chord_ratio=0.10, epsilon_chord_ratio=0.80,
                                        interior_points=(OffsetPoint(0.50, -0.08),))


@dataclass(frozen=True)
class BladeRowDesign:
    aspect_ratio: float  # h / c at midspan
    zweifel: float = 0.8  # target at midspan, before rounding the blade count
    shape: ProfileShape = field(default_factory=ProfileShape)

    def __post_init__(self) -> None:
        if isinstance(self.aspect_ratio, bool) or not isinstance(self.aspect_ratio, (int, float)):
            raise ValueError(f"aspect_ratio must be a finite positive number, got {self.aspect_ratio!r}")
        if not math.isfinite(float(self.aspect_ratio)) or float(self.aspect_ratio) <= 0:
            raise ValueError(f"aspect_ratio must be a finite positive number, got {self.aspect_ratio}")
        if isinstance(self.zweifel, bool) or not isinstance(self.zweifel, (int, float)):
            raise ValueError(f"zweifel must be a finite number from 0.8 to 1.2, got {self.zweifel!r}")
        if not math.isfinite(float(self.zweifel)) or not 0.8 <= float(self.zweifel) <= 1.2:
            raise ValueError(f"zweifel must be between 0.8 and 1.2, got {self.zweifel}")


STATOR_DESIGN = BladeRowDesign(aspect_ratio=1.0)
ROTOR_DESIGN = BladeRowDesign(aspect_ratio=1.2)


# ===================================================================== records
@dataclass(frozen=True)
class SectionFlow:
    """Row-frame flow at one span; angles in deg signed positive along rotation."""

    span_fraction: float
    radius: float  # m, at row exit
    inlet_angle: float
    exit_angle: float
    exit_mach: float
    gamma: float = 1.4
    total_pressure_ratio: float = 1.0  # row-exit over throat total pressure in the row frame, exp(-row entropy rise / R)

    def __post_init__(self) -> None:
        if not 0 < self.total_pressure_ratio <= 1:
            raise ValueError(f"total_pressure_ratio must be in (0, 1], got {self.total_pressure_ratio}")


@dataclass(frozen=True)
class BladeSection:
    """One spanwise blade section; lengths in m, airfoil coordinates in axial chords, zero incidence, exit metal angle set by the throat."""

    flow: SectionFlow
    airfoil: Airfoil
    axial_chord: float
    pitch: float
    throat: float
    throat_exit_angle: float  # deg, unsigned exit flow angle the throat sets

    def __post_init__(self) -> None:
        for name in ("axial_chord", "pitch", "throat"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not math.isfinite(self.throat_exit_angle):
            raise ValueError(f"throat_exit_angle must be finite, got {self.throat_exit_angle}")
        if abs(self.throat_exit_angle - abs(self.flow.exit_angle)) > METAL_ANGLE_TOLERANCE:
            raise ValueError(
                "throat exit angle must match the exit flow angle within "
                f"{METAL_ANGLE_TOLERANCE:g} deg"
            )

    @property
    def stagger(self) -> float:  # deg
        return self.airfoil.camberline.stagger

    @property
    def chord(self) -> float:
        return self.airfoil.camberline.chord * self.axial_chord

    @property
    def pitch_chord(self) -> float:
        return self.pitch / self.chord

    @property
    def throat_pitch(self) -> float:
        return self.throat / self.pitch

    @property
    def incidence(self) -> float:
        return self.airfoil.camberline.inlet_metal_angle - self.flow.inlet_angle

    @property
    def trailing_edge_throat(self) -> float:
        return self.airfoil.te_diam * self.axial_chord / self.throat

    @property
    def trailing_edge_thickness(self) -> float:
        return self.airfoil.te_diam * self.axial_chord

    @property
    def geometry_warnings(self) -> tuple[str, ...]:
        ratio = self.trailing_edge_throat
        if not 0 <= ratio <= 0.4:
            return (
                "Fig. 14: t_TE/o "
                f"{ratio:.6g} outside Kacker-Okapuu applicability range 0-0.4",
            )
        return ()

    @property
    def max_thickness_chord(self) -> float:
        return self.airfoil.max_thickness / self.airfoil.chord_length

    @property
    def zweifel(self) -> float:
        return zweifel_coefficient(self.flow.inlet_angle, self.flow.exit_angle, self.pitch / self.axial_chord)

    @property
    def deviation(self) -> float:  # deg, signed exit metal angle minus signed exit flow angle
        return self.airfoil.camberline.exit_metal_angle - self.flow.exit_angle


@dataclass(frozen=True)
class BladeRow:
    kind: RowKind
    blade_count: int
    height: float  # m, at row exit
    hub: BladeSection
    midspan: BladeSection
    tip: BladeSection
    target_aspect_ratio: float
    target_zweifel: float
    target_midspan_pitch: float
    target_midspan_pitch_chord: float
    midpoint_pitch_rounding_error: float

    @property
    def sections(self) -> dict[str, BladeSection]:
        return {"hub": self.hub, "midspan": self.midspan, "tip": self.tip}

    def airfoil_params(self) -> AirfoilParams:
        """Midspan parameters in the form the Losses module reads, reproducing the rounded pitch."""
        section = self.midspan
        return AirfoilParams(
            aspect_ratio=self.height / section.chord,
            axial_chord_ratio=section.axial_chord / section.chord,
            zweifel=section.zweifel,
            max_thickness_chord=section.max_thickness_chord,
            trailing_edge_throat=section.trailing_edge_throat,
            trailing_edge_thickness_m=section.trailing_edge_thickness,
            throat_m=section.throat,
            inlet_metal_angle=section.airfoil.camberline.inlet_metal_angle,
        )


# ================================================================ correlations
def kacker_okapuu_stagger(inlet_metal_angle: float, exit_metal_angle: float) -> float:
    """Signed stagger [deg] from KO Fig. 5 for signed metal angles [deg]."""
    ko_inlet, ko_exit = to_kacker_okapuu_angles(inlet_metal_angle, exit_metal_angle)
    return math.copysign(get_stagger(ko_inlet, ko_exit), exit_metal_angle)


def zweifel_coefficient(inlet_angle: float, exit_angle: float, pitch_axial_chord: float) -> float:
    unit_zweifel_pitch_axial_chord = zweifel_pitch_chord(inlet_angle, exit_angle, axial_chord_ratio=1.0, zweifel=1.0)
    return pitch_axial_chord / unit_zweifel_pitch_axial_chord


def isentropic_area_ratio(mach: float, gamma: float) -> float:
    """A / A* at the given Mach number."""
    stagnation_term = 2 / (gamma + 1) * (1 + (gamma - 1) / 2 * mach**2)
    return stagnation_term ** ((gamma + 1) / (2 * (gamma - 1))) / mach


def throat_exit_angle(throat_pitch: float, exit_mach: float, gamma: float,
                      total_pressure_ratio: float = 1.0) -> float:
    """Unsigned exit flow angle [deg] from throat-to-exit continuity: cos a = (o/s) (A/A* past Mach 1) / (P0_exit/P0_throat)."""
    area_ratio = isentropic_area_ratio(exit_mach, gamma) if exit_mach > 1 else 1.0
    return math.degrees(math.acos(min(1.0, throat_pitch * area_ratio / total_pressure_ratio)))


def row_total_pressure_ratio(inlet_state: AirState | None, exit_state: AirState | None) -> float:
    """Row-frame exit-to-inlet total pressure ratio at equal total enthalpy, from the row's entropy rise."""
    if inlet_state is None or exit_state is None:
        return 1.0
    entropy_rise = max(0.0, exit_state.entropy_j_kg_k - inlet_state.entropy_j_kg_k)
    return math.exp(-entropy_rise / exit_state.gas_constant_j_kg_k)


# ================================================ profile measurements (in axial chords)
def measure_throat(airfoil: Airfoil, pitch: float) -> float:
    """Shortest distance from the trailing-edge circle to the suction side of the neighbouring blade one pitch away."""
    camberline = airfoil.camberline
    turning_direction = math.copysign(1.0, camberline.exit_metal_angle - camberline.inlet_metal_angle)
    neighbour_suction_points = airfoil.suction_control_points + np.array([0.0, turning_direction * pitch])
    circle = airfoil.te_circle

    def gap(parameters: np.ndarray | float) -> np.ndarray:
        points = bezier_points(neighbour_suction_points, parameters)
        return np.linalg.norm(points - circle.center, axis=1) - circle.radius

    parameters = np.linspace(0.0, circle.suction_parameter, THROAT_SAMPLES)
    nearest = int(np.argmin(gap(parameters)))
    bracket = (parameters[max(nearest - 1, 0)], parameters[min(nearest + 1, THROAT_SAMPLES - 1)])
    refined = minimize_scalar(lambda parameter: float(gap(parameter)[0]), bounds=bracket, method="bounded")
    return float(refined.fun)


# ======================================================= spanwise flow -> blade rows
def stator_section_flows(flow: SpanwiseFlow) -> list[SectionFlow]:
    total_pressure_ratio = row_total_pressure_ratio(flow.inlet_air_state, flow.stator_exit_air_state)
    sections = []
    for span_fraction in SPAN_FRACTIONS.values():
        stator_exit = flow.at_span(span_fraction).stator_exit
        sections.append(SectionFlow(span_fraction, stator_exit.radius, flow.stator_inlet_angle,
                                    stator_exit.absolute_angle, stator_exit.mach, stator_exit.gamma,
                                    total_pressure_ratio))
    return sections


def rotor_section_flows(flow: SpanwiseFlow) -> list[SectionFlow]:
    total_pressure_ratio = row_total_pressure_ratio(flow.stator_exit_air_state, flow.rotor_exit_air_state)
    sections = []
    for span_fraction in SPAN_FRACTIONS.values():
        span = flow.at_span(span_fraction)
        sections.append(SectionFlow(span_fraction, span.rotor_exit.radius, span.stator_exit.relative_angle,
                                    span.rotor_exit.relative_angle, span.rotor_exit.relative_mach,
                                    span.rotor_exit.gamma, total_pressure_ratio))
    return sections


def stagger_chart_covers(inlet_angle: float, exit_angle: float) -> bool:
    """Whether KO Fig. 5 covers these signed metal angles [deg]."""
    ko_inlet, ko_exit = to_kacker_okapuu_angles(inlet_angle, exit_angle)
    lowest_exit, highest_exit = beta_2_range()
    if not lowest_exit <= ko_exit <= highest_exit:
        return False
    lowest_inlet, highest_inlet = beta_1_range(ko_exit)
    return lowest_inlet <= ko_inlet <= highest_inlet


def section_buildable(inlet_angle: float, exit_angle: float) -> bool:
    """Whether KO Fig. 5 covers these signed angles [deg] and the camberline through them does not double back."""
    if not stagger_chart_covers(inlet_angle, exit_angle):
        return False
    try:
        Camberline(1.0, kacker_okapuu_stagger(inlet_angle, exit_angle), inlet_angle, exit_angle)
    except ValueError:
        return False
    return True


def estimated_airfoil_params(design: BladeRowDesign, inlet_angle: float, exit_angle: float) -> AirfoilParams:
    """Midspan parameters without building the profile: KO stagger at the flow angles, Losses' default thickness ratios."""
    stagger = kacker_okapuu_stagger(inlet_angle, exit_angle)
    return AirfoilParams(aspect_ratio=design.aspect_ratio, axial_chord_ratio=math.cos(math.radians(stagger)),
                         zweifel=design.zweifel)


def section_airfoil(flow: SectionFlow, exit_metal_angle: float, shape: ProfileShape) -> Airfoil:
    """Profile in axial chords at zero incidence, with the KO stagger of its metal angles."""
    stagger = kacker_okapuu_stagger(flow.inlet_angle, exit_metal_angle)
    camberline = Camberline(1.0, stagger, flow.inlet_angle, exit_metal_angle)
    return Airfoil(camberline, shape.le_radius, shape.te_diam, shape.suction, shape.pressure)


def solve_exit_metal_angle(flow: SectionFlow, pitch_axial_chord: float, shape: ProfileShape) -> float:
    """Signed exit metal angle [deg] whose measured throat turns the flow to its exit flow angle."""
    exit_direction = math.copysign(1.0, flow.exit_angle)
    lowest_chart_angle, highest_chart_angle = beta_2_range()
    lowest_magnitude = max(lowest_chart_angle, abs(flow.exit_angle) - MAX_DEVIATION)
    highest_magnitude = min(highest_chart_angle, abs(flow.exit_angle) + MAX_DEVIATION)

    def exit_angle_error(metal_angle_magnitude: float) -> float:
        airfoil = section_airfoil(flow, exit_direction * metal_angle_magnitude, shape)
        throat_pitch = measure_throat(airfoil, pitch_axial_chord) / pitch_axial_chord
        return (throat_exit_angle(throat_pitch, flow.exit_mach, flow.gamma, flow.total_pressure_ratio)
                - abs(flow.exit_angle))

    try:
        bracket = sign_change_bracket(exit_angle_error, abs(flow.exit_angle), lowest_magnitude, highest_magnitude)
        magnitude = brentq(exit_angle_error, *bracket, xtol=METAL_ANGLE_TOLERANCE)
    except ValueError as error:
        raise ValueError(f"No exit metal angle within {lowest_magnitude:.1f}-{highest_magnitude:.1f} deg sets "
                         f"the throat for the {flow.exit_angle:.2f} deg exit flow at span fraction "
                         f"{flow.span_fraction:g}") from error
    return exit_direction * magnitude


def sign_change_bracket(increasing_error: Callable[[float], float], start: float, lowest: float,
                        highest: float) -> tuple[float, float]:
    """Step from start toward the root of an increasing error until its sign changes, within [lowest, highest]."""
    previous = min(max(start, lowest), highest)
    previous_error = increasing_error(previous)
    step = BRACKET_STEP if previous_error < 0 else -BRACKET_STEP
    while True:
        current = min(max(previous + step, lowest), highest)
        if current == previous:
            raise ValueError(f"The error keeps its sign from {start:g} to the end of [{lowest:g}, {highest:g}]")
        current_error = increasing_error(current)
        if current_error * previous_error <= 0:
            return min(previous, current), max(previous, current)
        previous, previous_error = current, current_error


def blade_section(flow: SectionFlow, axial_chord: float, pitch: float, shape: ProfileShape) -> BladeSection:
    exit_metal_angle = solve_exit_metal_angle(flow, pitch / axial_chord, shape)
    airfoil = section_airfoil(flow, exit_metal_angle, shape)
    throat = measure_throat(airfoil, pitch / axial_chord) * axial_chord
    return BladeSection(
        flow=flow,
        airfoil=airfoil,
        axial_chord=axial_chord,
        pitch=pitch,
        throat=throat,
        throat_exit_angle=throat_exit_angle(throat / pitch, flow.exit_mach, flow.gamma, flow.total_pressure_ratio),
    )


def blade_row(kind: RowKind, section_flows: list[SectionFlow], height: float, design: BladeRowDesign) -> BladeRow:
    """Axial chord from the midspan aspect ratio at its throat-matched stagger; blade count from the midspan Zweifel pitch."""
    midspan = section_flows[1]
    zweifel_pitch_axial_chord = zweifel_pitch_chord(midspan.inlet_angle, midspan.exit_angle, 1.0, design.zweifel)
    midspan_metal_angle = solve_exit_metal_angle(midspan, zweifel_pitch_axial_chord, design.shape)
    midspan_stagger = kacker_okapuu_stagger(midspan.inlet_angle, midspan_metal_angle)
    chord = height / design.aspect_ratio
    axial_chord = chord * math.cos(math.radians(midspan_stagger))

    zweifel_pitch = zweifel_pitch_axial_chord * axial_chord
    blade_count = max(1, round(2 * math.pi * midspan.radius / zweifel_pitch))

    hub, mid, tip = (blade_section(section, axial_chord, 2 * math.pi * section.radius / blade_count,
                                   design.shape) for section in section_flows)
    actual_midspan_pitch = 2 * math.pi * midspan.radius / blade_count
    rounding_error = abs(actual_midspan_pitch - zweifel_pitch) / zweifel_pitch
    target_pitch_chord = zweifel_pitch / chord
    return BladeRow(
        kind,
        blade_count,
        height,
        hub,
        mid,
        tip,
        design.aspect_ratio,
        design.zweifel,
        zweifel_pitch,
        target_pitch_chord,
        rounding_error,
    )


def stator_row(flow: SpanwiseFlow, design: BladeRowDesign = STATOR_DESIGN) -> BladeRow:
    height = flow.annulus[2].tip_radius - flow.annulus[2].hub_radius
    return blade_row("stator", stator_section_flows(flow), height, design)


def rotor_row(flow: SpanwiseFlow, design: BladeRowDesign = ROTOR_DESIGN) -> BladeRow:
    height = flow.annulus[3].tip_radius - flow.annulus[3].hub_radius
    return blade_row("rotor", rotor_section_flows(flow), height, design)


# =================================================================== reporting
BLADE_TABLE_ROWS: tuple[tuple[str, Callable[[BladeSection], float], str], ...] = (
    ("Radius [mm]", lambda section: section.flow.radius * 1e3, ".2f"),
    ("Inlet flow [deg]", lambda section: section.flow.inlet_angle, ".2f"),
    ("Inlet metal [deg]", lambda section: section.airfoil.camberline.inlet_metal_angle, ".2f"),
    ("Incidence [deg]", lambda section: section.incidence, ".2f"),
    ("Exit flow [deg]", lambda section: section.flow.exit_angle, ".2f"),
    ("Exit metal [deg]", lambda section: section.airfoil.camberline.exit_metal_angle, ".2f"),
    ("Stagger [deg]", lambda section: section.stagger, ".2f"),
    ("Chord [mm]", lambda section: section.chord * 1e3, ".3f"),
    ("Axial chord [mm]", lambda section: section.axial_chord * 1e3, ".3f"),
    ("Pitch [mm]", lambda section: section.pitch * 1e3, ".3f"),
    ("Throat [mm]", lambda section: section.throat * 1e3, ".3f"),
    ("s/c", lambda section: section.pitch_chord, ".3f"),
    ("Zweifel", lambda section: section.zweifel, ".3f"),
    ("o/s", lambda section: section.throat_pitch, ".4f"),
    ("t_TE/o", lambda section: section.trailing_edge_throat, ".4f"),
    ("t_max/c", lambda section: section.max_thickness_chord, ".4f"),
    ("Exit Mach (row)", lambda section: section.flow.exit_mach, ".3f"),
    ("Throat exit [deg]", lambda section: section.throat_exit_angle, ".2f"),
    ("Deviation metal-flow [deg]", lambda section: section.deviation, ".2f"),
)


def print_blade_row(row: BladeRow) -> None:
    sections = row.sections
    print(f"{row.kind}: {row.blade_count} blades, height {row.height * 1e3:.2f} mm")
    print(
        f"  G01 targets: aspect ratio h/c {row.target_aspect_ratio:.3f}, "
        f"Zweifel {row.target_zweifel:.3f}"
    )
    print(
        f"  G01 pitch: target {row.target_midspan_pitch * 1e3:.3f} mm "
        f"(s/c {row.target_midspan_pitch_chord:.3f}), "
        f"actual {row.midspan.pitch * 1e3:.3f} mm "
        f"(s/c {row.midspan.pitch_chord:.3f}), "
        f"rounding error {row.midpoint_pitch_rounding_error:.3%}"
    )
    print(f"{'Quantity':<20}" + "".join(f"{name:>12}" for name in sections))
    print("-" * (20 + 12 * len(sections)))
    for label, value_of, number_format in BLADE_TABLE_ROWS:
        print(f"{label:<20}" + "".join(f"{value_of(section):>12{number_format}}" for section in sections.values()))
    for name, section in sections.items():
        for warning in section.geometry_warnings:
            print(f"  G03 {name}: {warning}")


