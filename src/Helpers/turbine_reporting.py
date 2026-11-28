from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt

from Helpers.design_models import BAR_TO_PA
from Helpers.stage_solver import StageSolution
from Helpers.velocity_triangle import VelocityTriangle


@dataclass(frozen=True)
class AnnulusReport:
    hub_radius_m: float
    tip_radius_m: float
    hub_diameter_m: float
    tip_diameter_m: float
    blade_height_m: float
    area_m2: float


@dataclass(frozen=True)
class VelocityReport:
    axial_velocity_m_s: float
    tangential_velocity_m_s: float
    speed_m_s: float
    flow_angle_deg: float
    mach: float


@dataclass(frozen=True)
class StationReport:
    stage_index: int
    station_index: int
    location: str
    static_pressure_pa: float
    static_temperature_k: float
    annulus: AnnulusReport
    blade_speed_m_s: float
    absolute_velocity: VelocityReport
    relative_velocity: VelocityReport

    @property
    def station_id(self) -> str:
        return f"({self.stage_index}, {self.station_index})"


@dataclass(frozen=True)
class StageReport:
    stage_index: int
    stations: tuple[StationReport, ...]


@dataclass(frozen=True)
class SpanwiseTriangleReport:
    station_index: int
    span_name: str
    span_fraction: float
    radius_m: float
    blade_speed_m_s: float
    absolute_axial_velocity_m_s: float
    absolute_tangential_velocity_m_s: float
    absolute_speed_m_s: float
    absolute_flow_angle_deg: float
    relative_axial_velocity_m_s: float
    relative_tangential_velocity_m_s: float
    relative_speed_m_s: float
    relative_flow_angle_deg: float
    absolute_mach: float
    relative_mach: float


def _annulus_report(
    hub_diameter_m: float,
    tip_diameter_m: float,
    blade_height_m: float,
    area_m2: float,
) -> AnnulusReport:
    return AnnulusReport(
        hub_radius_m=hub_diameter_m / 2,
        tip_radius_m=tip_diameter_m / 2,
        hub_diameter_m=hub_diameter_m,
        tip_diameter_m=tip_diameter_m,
        blade_height_m=blade_height_m,
        area_m2=area_m2,
    )


def _velocity_report(speed_m_s: float, angle_deg: float, mach: float) -> VelocityReport:
    angle_rad = math.radians(angle_deg)
    return VelocityReport(
        axial_velocity_m_s=speed_m_s * math.cos(angle_rad),
        tangential_velocity_m_s=speed_m_s * math.sin(angle_rad),
        speed_m_s=speed_m_s,
        flow_angle_deg=angle_deg,
        mach=mach,
    )


def build_stage_reports(stages: Sequence[StageSolution]) -> tuple[StageReport, ...]:
    reports = []
    for stage_index, stage in enumerate(stages, start=1):
        meanline = stage.final.meanline
        inputs = stage.final.inputs
        station_2_area = 2 * math.pi * inputs.radius_2 * meanline.blade_height_2
        station_2 = StationReport(
            stage_index=stage_index,
            station_index=2,
            location="stator_exit_rotor_inlet",
            static_pressure_pa=meanline.P_s2 * BAR_TO_PA,
            static_temperature_k=meanline.T_2,
            annulus=_annulus_report(
                meanline.D_hub_2,
                meanline.D_tip_2,
                meanline.blade_height_2,
                station_2_area,
            ),
            blade_speed_m_s=meanline.u_2,
            absolute_velocity=_velocity_report(
                meanline.v_2,
                meanline.alpha_2,
                meanline.M_2,
            ),
            relative_velocity=_velocity_report(
                meanline.w_2,
                meanline.beta_2,
                meanline.M_2rel,
            ),
        )
        station_3 = StationReport(
            stage_index=stage_index,
            station_index=3,
            location="rotor_exit",
            static_pressure_pa=meanline.P_s3 * BAR_TO_PA,
            static_temperature_k=meanline.T_3,
            annulus=_annulus_report(
                meanline.D_hub_3,
                meanline.D_tip_3,
                meanline.blade_height_3,
                meanline.area_3,
            ),
            blade_speed_m_s=meanline.u_3,
            absolute_velocity=_velocity_report(
                meanline.v_3,
                meanline.alpha_3,
                meanline.M_3,
            ),
            relative_velocity=_velocity_report(
                meanline.w_3,
                meanline.beta_3,
                meanline.M_3rel,
            ),
        )
        reports.append(StageReport(stage_index, (station_2, station_3)))
    return tuple(reports)


def build_spanwise_triangle_reports(stage: StageSolution) -> tuple[SpanwiseTriangleReport, ...]:
    reports: list[SpanwiseTriangleReport] = []
    flow = stage.final.spanwise_flow
    for span_name, position in (
        ("hub", flow.hub),
        ("midspan", flow.midspan),
        ("tip", flow.tip),
    ):
        for station_index, state in (
            (2, position.stator_exit),
            (3, position.rotor_exit),
        ):
            if not math.isfinite(state.axial_velocity) or state.axial_velocity <= 0:
                raise ValueError(
                    f"stage {stage.design.stage_index} {span_name} station {station_index} "
                    f"has invalid axial velocity {state.axial_velocity}"
                )
            if not all(
                math.isfinite(value)
                for value in (
                    state.tangential_velocity,
                    state.blade_speed,
                    state.mach,
                    state.relative_mach,
                )
            ):
                raise ValueError(
                    f"stage {stage.design.stage_index} {span_name} station {station_index} "
                    "has a non-finite velocity or Mach value"
                )
            reports.append(
                SpanwiseTriangleReport(
                    station_index=station_index,
                    span_name=span_name,
                    span_fraction=position.span_fraction,
                    radius_m=state.radius,
                    blade_speed_m_s=state.blade_speed,
                    absolute_axial_velocity_m_s=state.axial_velocity,
                    absolute_tangential_velocity_m_s=state.tangential_velocity,
                    absolute_speed_m_s=state.absolute_speed,
                    absolute_flow_angle_deg=state.absolute_angle,
                    relative_axial_velocity_m_s=state.axial_velocity,
                    relative_tangential_velocity_m_s=state.relative_tangential_velocity,
                    relative_speed_m_s=state.relative_speed,
                    relative_flow_angle_deg=state.relative_angle,
                    absolute_mach=state.mach,
                    relative_mach=state.relative_mach,
                )
            )
    return tuple(reports)


def spanwise_triangle_snapshot(report: SpanwiseTriangleReport) -> dict[str, float | int | str]:
    return {
        "station_index": report.station_index,
        "span_fraction": report.span_fraction,
        "radius_m": report.radius_m,
        "blade_speed_m_s": report.blade_speed_m_s,
        "absolute_axial_velocity_m_s": report.absolute_axial_velocity_m_s,
        "absolute_tangential_velocity_m_s": report.absolute_tangential_velocity_m_s,
        "absolute_speed_m_s": report.absolute_speed_m_s,
        "absolute_flow_angle_deg": report.absolute_flow_angle_deg,
        "relative_axial_velocity_m_s": report.relative_axial_velocity_m_s,
        "relative_tangential_velocity_m_s": report.relative_tangential_velocity_m_s,
        "relative_speed_m_s": report.relative_speed_m_s,
        "relative_flow_angle_deg": report.relative_flow_angle_deg,
        "absolute_mach": report.absolute_mach,
        "relative_mach": report.relative_mach,
    }


def print_spanwise_triangle_table(stage: StageSolution, stage_count: int | None = None) -> None:
    stage_index = stage.design.stage_index
    title = f"Stage {stage_index}"
    if stage_count is not None:
        title += f" of {stage_count}"
    print(f"\nSpanwise velocity triangles: {title} (C absolute; W rotor-relative)")
    print(
        f"{'Station':<10}{'Span':<10}{'U [m/s]':>10}{'C_x [m/s]':>12}"
        f"{'C_theta [m/s]':>15}{'C [m/s]':>11}{'alpha [deg]':>13}"
        f"{'W_x [m/s]':>12}{'W_theta [m/s]':>15}{'W [m/s]':>11}"
        f"{'beta [deg]':>12}{'M_C':>8}{'M_W':>8}"
    )
    for report in build_spanwise_triangle_reports(stage):
        station_id = f"({stage_index}, {report.station_index})"
        print(
            f"{station_id:<10}"
            f"{report.span_name:<10}"
            f"{report.blade_speed_m_s:>10.2f}"
            f"{report.absolute_axial_velocity_m_s:>12.2f}"
            f"{report.absolute_tangential_velocity_m_s:>15.2f}"
            f"{report.absolute_speed_m_s:>11.2f}"
            f"{report.absolute_flow_angle_deg:>13.2f}"
            f"{report.relative_axial_velocity_m_s:>12.2f}"
            f"{report.relative_tangential_velocity_m_s:>15.2f}"
            f"{report.relative_speed_m_s:>11.2f}"
            f"{report.relative_flow_angle_deg:>12.2f}"
            f"{report.absolute_mach:>8.3f}"
            f"{report.relative_mach:>8.3f}"
        )


def plot_spanwise_velocity_triangles(stage: StageSolution, stage_count: int | None = None) -> None:
    stage_index = stage.design.stage_index
    title = f"Stage {stage_index}"
    if stage_count is not None:
        title += f" of {stage_count}"
    figure, axes = plt.subplots(3, 2, figsize=(12, 12), squeeze=False)
    reports = build_spanwise_triangle_reports(stage)
    for row_index, span_name in enumerate(("hub", "midspan", "tip")):
        for column_index, station_index in enumerate((2, 3)):
            report = next(
                item
                for item in reports
                if item.span_name == span_name and item.station_index == station_index
            )
            triangle = VelocityTriangle(
                U=report.blade_speed_m_s,
                C_m=report.absolute_axial_velocity_m_s,
                C_u=report.absolute_tangential_velocity_m_s,
                station=station_index,
            )
            triangle.plot(
                ax=axes[row_index, column_index],
                title=f"{title}: {span_name}, station {station_index}",
                precision=1,
                legend=True,
            )
    figure.tight_layout()
    plt.show()


def print_stage_station_report(report: StageReport) -> None:
    print("\nMeanline annulus geometry")
    print(
        f"{'Station':<12}{'Location':<28}{'Hub radius [m]':>16}{'Tip radius [m]':>16}"
        f"{'Hub diameter [m]':>18}{'Tip diameter [m]':>18}{'Blade height [m]':>18}{'Area [m^2]':>14}"
    )
    for station in report.stations:
        annulus = station.annulus
        print(
            f"{station.station_id:<12}{station.location:<28}{annulus.hub_radius_m:>16.5f}"
            f"{annulus.tip_radius_m:>16.5f}{annulus.hub_diameter_m:>18.5f}"
            f"{annulus.tip_diameter_m:>18.5f}{annulus.blade_height_m:>18.5f}{annulus.area_m2:>14.6f}"
        )

    print("\nMeanline velocity triangles (C absolute; W rotor-relative)")
    print(
        f"{'Station':<12}{'Location':<28}{'U [m/s]':>10}{'C_x [m/s]':>12}"
        f"{'C_theta [m/s]':>15}{'C [m/s]':>11}{'alpha [deg]':>13}"
        f"{'W_x [m/s]':>12}{'W_theta [m/s]':>15}{'W [m/s]':>11}"
        f"{'beta [deg]':>12}{'M_C abs':>10}{'M_W rel':>10}"
    )
    for station in report.stations:
        absolute = station.absolute_velocity
        relative = station.relative_velocity
        print(
            f"{station.station_id:<12}{station.location:<28}{station.blade_speed_m_s:>10.2f}"
            f"{absolute.axial_velocity_m_s:>12.2f}{absolute.tangential_velocity_m_s:>15.2f}"
            f"{absolute.speed_m_s:>11.2f}{absolute.flow_angle_deg:>13.2f}"
            f"{relative.axial_velocity_m_s:>12.2f}{relative.tangential_velocity_m_s:>15.2f}"
            f"{relative.speed_m_s:>11.2f}{relative.flow_angle_deg:>12.2f}"
            f"{absolute.mach:>10.3f}{relative.mach:>10.3f}"
        )
