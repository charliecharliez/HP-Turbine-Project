from __future__ import annotations

import math

import numpy as np

__all__ = ["bezier_curvature", "bezier_curvature_slope", "bezier_curve", "bezier_derivative", "bezier_points"]


def bezier_curve(control_points: np.ndarray, n_points: int = 200) -> np.ndarray:
    """Evaluate a Bezier curve of any degree at n_points evenly spaced parameter values."""
    return bezier_points(control_points, np.linspace(0.0, 1.0, n_points))


def bezier_points(control_points: np.ndarray, parameters: np.ndarray | float) -> np.ndarray:
    """Evaluate a Bezier curve of any degree at the given parameter values in [0, 1]."""
    control_points = np.asarray(control_points, dtype=float)
    degree = len(control_points) - 1
    t = np.atleast_1d(np.asarray(parameters, dtype=float))[:, np.newaxis]
    index = np.arange(degree + 1)
    binomials = np.array([math.comb(degree, i) for i in index])
    bernstein_basis = binomials * t**index * (1.0 - t) ** (degree - index)
    return bernstein_basis @ control_points


def bezier_derivative(control_points: np.ndarray, parameters: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Derivative of the given order of a Bezier curve with respect to its parameter, at the given values."""
    control_points = np.asarray(control_points, dtype=float)
    degree = len(control_points) - 1
    return math.perm(degree, order) * bezier_points(np.diff(control_points, n=order, axis=0), parameters)


def bezier_curvature(control_points: np.ndarray, parameters: np.ndarray | float) -> np.ndarray:
    """Signed curvature, positive where the curve turns counterclockwise, at the given parameter values."""
    velocity = bezier_derivative(control_points, parameters)
    acceleration = bezier_derivative(control_points, parameters, order=2)
    return _cross(velocity, acceleration) / np.linalg.norm(velocity, axis=1) ** 3


def bezier_curvature_slope(control_points: np.ndarray, parameters: np.ndarray | float) -> np.ndarray:
    """Rate of change of the signed curvature with arc length, at the given parameter values."""
    velocity = bezier_derivative(control_points, parameters)
    acceleration = bezier_derivative(control_points, parameters, order=2)
    jerk = bezier_derivative(control_points, parameters, order=3)
    speed = np.linalg.norm(velocity, axis=1)
    turning = _cross(velocity, acceleration)
    stretching = np.sum(velocity * acceleration, axis=1)
    return _cross(velocity, jerk) / speed**4 - 3 * turning * stretching / speed**6


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
