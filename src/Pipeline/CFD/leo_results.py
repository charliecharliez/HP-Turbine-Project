"""Reads Code Leo output files of a metric blade-to-blade run into SI-unit records."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from Pipeline.CFD.blade_to_blade import isentropic_mach
from Pipeline.CFD.leo_runner import CaseRun

M_PER_MM = 1e-3
PA_PER_KPA = 1e3
LOSS_CHANGE_TOLERANCE = 1e-3  # spread of Y over the last quarter of the printed history
MASS_FLOW_IMBALANCE_TOLERANCE = 5e-3  # (inlet - exit) / inlet mass flow
SETTLING_FRACTION = 0.25  # trailing share of the history judged for convergence

StationName = Literal["upstream", "leading_edge", "trailing_edge", "downstream"]
STATION_LABELS: dict[str, StationName] = {
    "UPSTREAM": "upstream",
    "LEAD-EDGE": "leading_edge",
    "TRAIL-EDGE": "trailing_edge",
    "DWSTREAM": "downstream",
}


def _numeric_row(line: str, column_count: int) -> list[float] | None:
    tokens = line.split()
    if len(tokens) != column_count or not tokens[0].lstrip("-").isdigit():
        return None
    try:
        return [float(token) for token in tokens]
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Airfoil surface (.LOAD)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SurfaceSide:
    name: Literal["suction", "pressure"]
    axial_fraction: np.ndarray  # x / axial chord from the leading edge
    isentropic_mach: np.ndarray
    static_pressure_pa: np.ndarray
    y_plus: np.ndarray
    skin_friction: np.ndarray  # Cf; zero or negative where the boundary layer is separated


@dataclass(frozen=True)
class SurfaceDistribution:
    """Wall values around the airfoil, starting at the trailing edge."""

    x_m: np.ndarray
    y_m: np.ndarray
    static_pressure_pa: np.ndarray
    isentropic_mach: np.ndarray
    y_plus: np.ndarray
    skin_friction: np.ndarray

    def sides(self, axial_chord_m: float) -> tuple[SurfaceSide, SurfaceSide]:
        """Suction and pressure sides split at the leading edge; the suction side carries the lower mean pressure."""
        leading_edge = int(np.argmin(self.x_m))
        halves = (np.arange(leading_edge, -1, -1), np.arange(leading_edge, len(self.x_m)))
        mean_pressures = [float(np.mean(self.static_pressure_pa[indices])) for indices in halves]
        suction_indices, pressure_indices = halves if mean_pressures[0] < mean_pressures[1] else halves[::-1]
        leading_edge_x = self.x_m[leading_edge]

        def side(name: Literal["suction", "pressure"], indices: np.ndarray) -> SurfaceSide:
            return SurfaceSide(
                name=name,
                axial_fraction=(self.x_m[indices] - leading_edge_x) / axial_chord_m,
                isentropic_mach=self.isentropic_mach[indices],
                static_pressure_pa=self.static_pressure_pa[indices],
                y_plus=self.y_plus[indices],
                skin_friction=self.skin_friction[indices],
            )

        return side("suction", suction_indices), side("pressure", pressure_indices)


LOAD_COLUMNS = ("X", "Y", "Z", "S", "PS", "PS/PT", "Cp", "M-Isen", "Twall", "Tadb", "Cf", "Stn", "Htc",
                "Yplus", "Kplane", "CP2")
CYLINDRICAL_LOAD_COLUMNS = ("X", "R*THETA", "R", *LOAD_COLUMNS[3:])


def read_surface(load_path: Path) -> SurfaceDistribution:
    """Wall values on the middle of the span planes Code Leo prints; y is r*theta for a cylindrical mesh."""
    rows: list[list[float]] = []
    header_found = False
    for line in load_path.read_text(encoding="latin-1").splitlines():
        tokens = line.split()
        if tuple(tokens) in (LOAD_COLUMNS, CYLINDRICAL_LOAD_COLUMNS):
            if header_found:
                break
            header_found = True
            continue
        if header_found:
            values = _surface_row(tokens)
            if values is not None:
                rows.append(values)
    if not rows:
        raise ValueError(f"no airfoil surface data in {load_path}")
    all_planes = np.array(rows)
    column = {name: index for index, name in enumerate(LOAD_COLUMNS)}
    printed_planes = np.unique(all_planes[:, column["Kplane"]])
    middle_plane = printed_planes[len(printed_planes) // 2]
    data = all_planes[all_planes[:, column["Kplane"]] == middle_plane]
    return SurfaceDistribution(
        x_m=data[:, column["X"]] * M_PER_MM,
        y_m=data[:, column["Y"]] * M_PER_MM,
        static_pressure_pa=data[:, column["PS"]] * PA_PER_KPA,
        isentropic_mach=data[:, column["M-Isen"]],
        y_plus=data[:, column["Yplus"]],
        skin_friction=data[:, column["Cf"]],
    )


def _surface_row(tokens: list[str]) -> list[float] | None:
    if len(tokens) != len(LOAD_COLUMNS):
        return None
    try:
        return [float(token) for token in tokens]
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Pitchwise mixed-out stations (.MIXEDAVG)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MixedOutStation:
    """Fully mixed-out pitchwise average in the row frame."""

    name: StationName
    axial_position_m: float
    mach: float
    flow_angle_deg: float  # from axial, positive toward +y
    total_pressure_pa: float
    total_temperature_k: float
    static_pressure_pa: float
    gamma: float


MIDSPAN_PERCENT = 50.0


def read_mixed_out_stations(mixed_average_path: Path) -> dict[StationName, MixedOutStation]:
    """Each station's pitchwise mixed-out state on the span plane nearest midspan."""
    span_rows: dict[str, list[dict[str, float]]] = {}
    header: list[str] | None = None
    for line in mixed_average_path.read_text(encoding="latin-1").splitlines():
        tokens = line.split()
        if tokens and tokens[0] in STATION_LABELS and "Mrel" in tokens:
            header = tokens
            span_rows[header[0]] = []
            continue
        if header is None:
            continue
        values = _numeric_row(line, len(header))
        if values is None:
            if span_rows[header[0]] and not tokens[:1] == ["STATION"]:
                header = None
            continue
        span_rows[header[0]].append(dict(zip(header[1:], values[1:])))

    stations: dict[StationName, MixedOutStation] = {}
    for label, rows in span_rows.items():
        if not rows:
            continue
        column = min(rows, key=lambda row: abs(row["Span"] - MIDSPAN_PERCENT))
        name = STATION_LABELS[label]
        stations[name] = MixedOutStation(
            name=name,
            axial_position_m=column["Xav"] * M_PER_MM,
            mach=column["Mrel"],
            flow_angle_deg=column["Beta*"],
            total_pressure_pa=column["Ptab"] * PA_PER_KPA,
            total_temperature_k=column["Ttab"],
            static_pressure_pa=column["Ps"] * PA_PER_KPA,
            gamma=column["GA"],
        )
    missing = set(STATION_LABELS.values()) - set(stations)
    if missing:
        raise ValueError(f"{mixed_average_path} lacks the stations {sorted(missing)}")
    return stations


# ---------------------------------------------------------------------------
# Convergence (.OVERALL and .CONVERGENCE)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PerformanceHistory:
    iterations: np.ndarray
    inlet_mass_flow_kg_s: np.ndarray
    exit_mass_flow_kg_s: np.ndarray
    loss_coefficient: np.ndarray  # Y = (P01 - P02) / (P02 - P2) between the boundaries


def read_performance_history(overall_path: Path) -> PerformanceHistory:
    header: list[str] | None = None
    rows: list[list[float]] = []
    for line in overall_path.read_text(encoding="latin-1").splitlines():
        tokens = line.split()
        if tokens[:2] == ["ITS", "FLOW-UP"]:
            header = tokens
            continue
        if header is not None:
            values = _numeric_row(line, len(header))
            if values is not None:
                rows.append(values)
    if header is None or not rows:
        raise ValueError(f"no performance history in {overall_path}")
    data = np.array(rows)
    column = {name: index for index, name in enumerate(header)}
    return PerformanceHistory(
        iterations=data[:, column["ITS"]].astype(int),
        inlet_mass_flow_kg_s=data[:, column["FLOW-UP"]],
        exit_mass_flow_kg_s=data[:, column["FLOW-DW"]],
        loss_coefficient=data[:, column["Omg_DW"]],
    )


@dataclass(frozen=True)
class ResidualHistory:
    """RMS residuals of the conservation equations at every iteration."""

    iterations: np.ndarray
    density: np.ndarray
    axial_momentum: np.ndarray
    tangential_momentum: np.ndarray
    energy: np.ndarray


RESIDUAL_COLUMNS = ("ITS", "RHO", "RHO*U", "RHO*V", "RHO*W", "RHO*E", "X", "Y", "Z", "NODE#",
                    "RHO-RMS", "RU-RMS", "RV-RMS", "RW-RMS", "RE-RMS")


def read_residual_history(convergence_path: Path) -> ResidualHistory:
    rows: list[list[float]] = []
    table_started = False
    for line in convergence_path.read_text(encoding="latin-1").splitlines():
        if tuple(line.split()) == RESIDUAL_COLUMNS:
            table_started = True
            continue
        if table_started:
            values = _numeric_row(line, len(RESIDUAL_COLUMNS))
            if values is not None:
                rows.append(values)
    if not rows:
        raise ValueError(f"no residual history in {convergence_path}")
    data = np.array(rows)
    column = {name: index for index, name in enumerate(RESIDUAL_COLUMNS)}
    return ResidualHistory(
        iterations=data[:, column["ITS"]].astype(int),
        density=data[:, column["RHO-RMS"]],
        axial_momentum=data[:, column["RU-RMS"]],
        tangential_momentum=data[:, column["RV-RMS"]],
        energy=data[:, column["RE-RMS"]],
    )


# ---------------------------------------------------------------------------
# Mesh and flow field (ads-vtk export)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SolutionBlock:
    """One structured mesh block on its middle span plane; arrays indexed [j, i]."""

    x_m: np.ndarray
    y_m: np.ndarray
    mach: np.ndarray
    density: np.ndarray  # in the units ads-vtk writes; only its gradient is plotted

    @property
    def density_gradient(self) -> np.ndarray:  # density units per m
        """Numerical schlieren: |grad rho| from the structured-grid chain rule."""
        x_i, x_j = np.gradient(self.x_m, axis=1), np.gradient(self.x_m, axis=0)
        y_i, y_j = np.gradient(self.y_m, axis=1), np.gradient(self.y_m, axis=0)
        density_i, density_j = np.gradient(self.density, axis=1), np.gradient(self.density, axis=0)
        jacobian = x_i * y_j - x_j * y_i
        with np.errstate(divide="ignore", invalid="ignore"):
            density_x = (density_i * y_j - density_j * y_i) / jacobian
            density_y = (density_j * x_i - density_i * x_j) / jacobian
        return np.hypot(density_x, density_y)


def _point_array(grid: object, prefix: str, shape: tuple[int, int, int]) -> np.ndarray:
    from vtkmodules.util.numpy_support import vtk_to_numpy

    point_data = grid.GetPointData()
    name = next(
        point_data.GetArrayName(index)
        for index in range(point_data.GetNumberOfArrays())
        if point_data.GetArrayName(index).startswith(prefix)
    )
    return vtk_to_numpy(point_data.GetArray(name)).reshape(shape)[shape[0] // 2]


def read_solution_blocks(multiblock_path: Path) -> tuple[SolutionBlock, ...]:
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOXML import vtkXMLStructuredGridReader

    blocks = []
    for data_set in ElementTree.parse(multiblock_path).getroot().iter("DataSet"):
        reader = vtkXMLStructuredGridReader()
        reader.SetFileName(str(multiblock_path.parent / data_set.attrib["file"]))
        reader.Update()
        grid = reader.GetOutput()
        dimensions = [0, 0, 0]
        grid.GetDimensions(dimensions)
        shape = (dimensions[2], dimensions[1], dimensions[0])
        points = vtk_to_numpy(grid.GetPoints().GetData()).reshape(*shape, 3)[shape[0] // 2]
        blocks.append(SolutionBlock(
            x_m=points[..., 0] * M_PER_MM,
            y_m=points[..., 1] * M_PER_MM,
            mach=_point_array(grid, "Relative Mach", shape),
            density=_point_array(grid, "Density", shape),
        ))
    return tuple(blocks)


# ---------------------------------------------------------------------------
# Case result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BladeToBladeResult:
    run: CaseRun
    surface: SurfaceDistribution
    stations: dict[StationName, MixedOutStation]
    performance: PerformanceHistory
    residuals: ResidualHistory
    node_count: int  # blade-to-blade plane

    @property
    def inlet(self) -> MixedOutStation:
        return self.stations["upstream"]

    @property
    def exit(self) -> MixedOutStation:
        return self.stations["downstream"]

    @property
    def kinetic_loss_coefficient(self) -> float:
        """Mixed-out xi = 1 - V^2 / V_is^2 at the exit static pressure."""
        exponent = (self.exit.gamma - 1) / self.exit.gamma
        actual_drop = 1 - (self.exit.static_pressure_pa / self.exit.total_pressure_pa) ** exponent
        ideal_drop = 1 - (self.exit.static_pressure_pa / self.inlet.total_pressure_pa) ** exponent
        return 1 - actual_drop / ideal_drop

    @property
    def loss_coefficient(self) -> float:
        """Mixed-out Y = (P01 - P02) / (P02 - P2) between the inlet and exit boundaries."""
        inlet_total_pressure = self.stations["upstream"].total_pressure_pa
        return (inlet_total_pressure - self.exit.total_pressure_pa) / (
            self.exit.total_pressure_pa - self.exit.static_pressure_pa
        )

    @property
    def isentropic_exit_mach(self) -> float:
        pressure_ratio = self.stations["upstream"].total_pressure_pa / self.exit.static_pressure_pa
        return isentropic_mach(pressure_ratio, self.exit.gamma)

    @property
    def mass_flow_imbalance(self) -> float:
        inlet = self.performance.inlet_mass_flow_kg_s[-1]
        return float((inlet - self.performance.exit_mass_flow_kg_s[-1]) / inlet)

    @property
    def loss_change(self) -> float:
        """Spread of the loss coefficient over the last quarter of the printed history."""
        history = self.performance.loss_coefficient
        settling_count = max(2, math.ceil(SETTLING_FRACTION * len(history)))
        settling = history[-settling_count:]
        return float(settling.max() - settling.min())

    @property
    def diverged(self) -> bool:
        """A non-finite value in the loss history or the mixed-out exit results."""
        exit_values = (self.loss_coefficient, self.exit.mach, self.exit.flow_angle_deg)
        finite_history = bool(np.all(np.isfinite(self.performance.loss_coefficient)))
        return not (finite_history and all(math.isfinite(value) for value in exit_values))

    @property
    def converged(self) -> bool:
        return (
            not self.diverged
            and self.loss_change < LOSS_CHANGE_TOLERANCE
            and abs(self.mass_flow_imbalance) < MASS_FLOW_IMBALANCE_TOLERANCE
        )

    @property
    def maximum_y_plus(self) -> float:
        return float(self.surface.y_plus.max())

    @property
    def mean_y_plus(self) -> float:
        return float(self.surface.y_plus.mean())


NODE_COUNT_PATTERN = re.compile(r"TOTAL NUMBER OF NODES FOR THIS CASE\s*=\s*(\d+)")


def read_node_count(convergence_path: Path, span_planes: int) -> int:
    """Nodes on one blade-to-blade plane of a mesh with span_planes planes."""
    match = NODE_COUNT_PATTERN.search(convergence_path.read_text(encoding="latin-1"))
    if match is None:
        raise ValueError(f"no node count in {convergence_path}")
    return int(match.group(1)) // span_planes


def read_case_result(run: CaseRun) -> BladeToBladeResult:
    return BladeToBladeResult(
        run=run,
        surface=read_surface(run.output("LOAD")),
        stations=read_mixed_out_stations(run.output("MIXEDAVG")),
        performance=read_performance_history(run.output("OVERALL")),
        residuals=read_residual_history(run.output("CONVERGENCE")),
        node_count=read_node_count(run.output("CONVERGENCE"), run.span_planes),
    )
