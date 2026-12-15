from __future__ import annotations

import base64
import copy
import functools
import io
import json
import math
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from flask import abort, send_from_directory
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from Constraints.boundary_conditions import boundary_conditions
from Helpers.design_space import VariableBounds
from Helpers.velocity_triangle import VelocityTriangle
from Pipeline.Airfoil.airfoil_space import AirfoilSearchBounds
from Pipeline.Airfoil.visualizer import _ALL_SLIDERS, editor_layout, register_callbacks
from Pipeline.CFD.airfoil_optimizer import DEFAULT_GENERATIONS, DEFAULT_POPULATION
from Pipeline.CFD.leo_files import SolverSettings
from Pipeline.CFD.leo_runner import ADS_BIN_ENVIRONMENT_VARIABLE, ads_cfd_available
from Pipeline.CFD.row_geometry_3d import AXIAL_GAP_RATIO, FlowPath
from Pipeline.Empirical.SmithChart import contour_curves, iso_efficiency_line
from Runner.cfd_outputs import CFD_DIRECTORY_NAME, CFD_REPORT_NAME
from UI.jobs import (
    ALL_CORES, airfoil_search_bounds, candidate_design_values, cfd_optimization_request, cfd_request,
    design_configuration, list_runs, optimization_bounds, read_json, run_directory, start_job,
)
from UI import jobs, workflow
from UI.geometry import editor_rows, linked_alpha, linked_beta, require_current_interface, row_id

CFD_FLOW_PLOTS = (
    ("isentropic_mach", "Surface isentropic Mach number against the meanline"),
    ("mach_field", "Mach number field, finest mesh"),
    ("schlieren", "Numerical schlieren (shock system), finest mesh"),
)
CFD_NUMERICS_PLOTS = (
    ("convergence", "Residual and loss-coefficient histories"),
    ("mesh", "Coarse and fine meshes"),
    ("mesh_detail", "Leading- and trailing-edge mesh detail"),
    ("y_plus", "Wall y+"),
)
CFD_MODEL_LABELS = {"2d": "2D blade-to-blade", "quasi_3d": "Quasi-3D stream tube, five span planes"}
DEFAULT_CFD_WORKERS = 8  # every solve of a two-stage design at once: four rows on two meshes


DEFAULT_SHAFT_SPEED = 12710.0  # rpm
MAIN_FLOW_PERCENT_LABEL = f"% of {boundary_conditions.m_dot:g} kg/s"
FIELDS = (
    ("degree_of_reaction", "Degree of reaction", 0.25, 0.01),
    ("radius_2_m", "Stator-exit mean radius (m)", 0.3745, 0.0001),
    ("radius_3_m", "Rotor-exit mean radius (m)", 0.3751, 0.0001),
    ("stator_exit_angle_deg", "Stator-exit absolute flow angle (deg)", 70.3, 0.1),
    ("rotor_exit_metal_angle_deg", "Rotor-exit relative flow angle (deg)", -69.9, 0.1),
    ("stator_midspan_aspect_ratio", "Stator midspan aspect ratio", 1.0, 0.01),
    ("rotor_midspan_aspect_ratio", "Rotor midspan aspect ratio", 1.2, 0.01),
    ("stator_zweifel", "Stator target Zweifel coefficient", 0.8, 0.01),
    ("rotor_zweifel", "Rotor target Zweifel coefficient", 0.8, 0.01),
    ("stator_kinetic_loss_fraction", "Initial stator kinetic loss", 0.08, 0.01),
    ("rotor_kinetic_loss_fraction", "Initial rotor kinetic loss", 0.10, 0.01),
)

SWEEP_FIELDS = (
    ("blade_speeds", "Blade speeds (m/s)", ""),
    ("shaft_speeds", "Shaft speeds (rpm)", ""),
    ("radius_ratios", "Rotor/stator mean radius ratios", ""),
    ("reactions", "Degrees of reaction", "0.2, 0.3, 0.4"),
    ("stator_exit_angles", "Stator-exit angles (deg)", ""),
    ("rotor_exit_angles", "Rotor-exit angles (deg)", ""),
)

AIRFOIL_BOUND_FIELDS = (
    ("stagger_offset", "Stagger offset from the loaded airfoil (deg)"),
    ("exit_metal_angle_offset", "Exit metal angle offset from the loaded airfoil (deg)"),
    ("zweifel", "Rotor target Zweifel"),
    ("le_radius", "Leading-edge radius (axial chords)"),
    ("te_diam", "Trailing-edge diameter (axial chords)"),
    ("suction_alpha", "Suction side alpha (deg)"),
    ("suction_epsilon", "Suction side epsilon (deg)"),
    ("suction_alpha_chord_ratio", "Suction side alpha point chord ratio"),
    ("suction_epsilon_chord_ratio", "Suction side epsilon point chord ratio"),
    ("suction_line_start_chord_ratio", "Suction side TE line start chord ratio"),
    ("pressure_alpha", "Pressure side alpha (deg)"),
    ("pressure_epsilon", "Pressure side epsilon (deg)"),
)

OPTIMIZER_BOUND_FIELDS = (
    ("shaft_speed", "Shaft speed (rpm)"),
    ("blade_speed", "Blade speed (m/s)"),
    ("radius_ratio", "Rotor/stator mean radius ratio"),
    ("reaction", "Degree of reaction"),
    ("stator_exit_angle", "Stator-exit angle (deg)"),
    ("rotor_exit_angle", "Rotor-exit angle (deg)"),
    ("expansion_share", "Expansion share (two stages only)"),
    ("stator_aspect_ratio", "Stator midspan aspect ratio (single stage only)"),
    ("rotor_aspect_ratio", "Rotor midspan aspect ratio (single stage only)"),
    ("stator_zweifel", "Stator target Zweifel (single stage only)"),
    ("rotor_zweifel", "Rotor target Zweifel (single stage only)"),
)


def optimizer_range_fields() -> html.Details:
    bounds = VariableBounds()
    return html.Details([
        html.Summary("Optimizer search ranges"),
        html.P("Aspect ratio is blade height / true chord at midspan. Zweifel bounds must stay within 0.8–1.2. "
               "For two stages, row geometry stays fixed at the stage 1 settings."),
        html.Div([
            number_field(f"optimizer-{key}-{end}", f"{label} {end}", value,
                         0.01 if key.endswith(("aspect_ratio", "zweifel")) else "any")
            for key, label in OPTIMIZER_BOUND_FIELDS
            for end, value in zip(("minimum", "maximum"), getattr(bounds, key))
        ], className="field-grid"),
    ])


def airfoil_range_fields() -> html.Details:
    bounds = AirfoilSearchBounds()
    return html.Details([
        html.Summary("Airfoil search ranges"),
        html.P("Searched for the stage 1 rotor at midspan. Offsets are added to the loaded airfoil. "
               "Zweifel bounds must stay within 0.8–1.2; the rest of the loaded profile is kept."),
        html.Div([
            number_field(f"airfoil-{key}-{end}", f"{label} {end}", value, 0.01 if key == "zweifel" else "any")
            for key, label in AIRFOIL_BOUND_FIELDS
            for end, value in zip(("minimum", "maximum"), getattr(bounds, key))
        ], className="field-grid"),
    ])


def number_field(identifier: str, label: str, value: float, step: float | str, *, starts_row: bool = False) -> html.Label:
    return html.Label(
        [html.Span(label), dcc.Input(id=identifier, type="number", value=value, step=step)],
        className="field stage-geometry-start" if starts_row else "field",
    )


def stage_fields(index: int) -> html.Section:
    regular = [item for item in FIELDS if "kinetic_loss" not in item[0]]
    advanced = [item for item in FIELDS if "kinetic_loss" in item[0]]
    return html.Section([
        html.H3(f"Stage {index}"),
        html.Div([
            number_field(f"s{index}-{key}", label, value, step, starts_row=key == "stator_midspan_aspect_ratio")
            for key, label, value, step in regular
        ], className="field-grid"),
        html.Label([
            html.Span("Vortex law"),
            dcc.Dropdown(
                id=f"s{index}-vortex_law",
                options=[
                    {"label": "Free vortex", "value": "free_vortex"},
                    {"label": "Exponential", "value": "exponential"},
                    {"label": "First power", "value": "first_power"},
                ],
                value="free_vortex",
                clearable=False,
            ),
        ], className="field"),
        html.Details([
            html.Summary("Advanced: Initial Loss Estimates"),
            html.Div([
                number_field(f"s{index}-{key}", label, value, step)
                for key, label, value, step in advanced
            ], className="field-grid"),
        ]),
    ], id=f"stage-{index}", className="stage")


def boundary_panel() -> html.Div:
    bc = boundary_conditions
    return html.Div([
        html.Strong("Project conditions"),
        html.P(
            f"Inlet: {bc.T_01:g} K, {bc.P_01:g} bar, {bc.m_dot:g} kg/s, axial flow. "
            f"Total-to-static pressure ratio: {bc.pressure_ratio_TS:g}. "
            f"Tip clearance: {bc.rotor_tip_clearance_ratio:.0%} of blade height."
        ),
        html.P(
            f"Limits: mean blade speed {bc.max_mean_blade_speed:g} m/s; "
            f"rotor AN² {bc.max_AN2:.2g} m² rpm²; metal {bc.max_metal_temperature:g} K. "
            f"Coolant: compressor delivery at {bc.T_0_coolant:g} K, {bc.P_0_coolant:g} bar."
        ),
    ], className="notice")


def cooling_panel() -> html.Div:
    return html.Div([
        dcc.Checklist(
            id="design-cooling",
            options=[
                {"label": f" Cool every row: coolant sized to hold the metal at "
                          f"{boundary_conditions.max_metal_temperature:g} K (m* method with film cooling)",
                 "value": "cooled"},
                {"label": " Compare with the same design solved uncooled (one extra solve, about 1–2 minutes)",
                 "value": "compare"},
            ],
            value=["cooled", "compare"],
        ),
        html.P(
            "Cooled runs include each row's heat pickup, Hartsel mixing loss and rotor pumping work, and check that "
            "the coolant supply pressure reaches each row's inlet total pressure. Uncooled runs report cooling and "
            "metal temperature as not checked. Optimization uses the same cooling choice."
        ),
    ], className="notice")


def cfd_panel() -> html.Div:
    available = ads_cfd_available()
    note = (
        "Solves every stage's vane and rotor at midspan on a coarse and a fine mesh, in a stream "
        "tube that follows the meanline blade height so each row runs at its design inlet condition. At 12000 "
        "iterations a stage takes about 2 minutes with the 2D model and 3 to 5 with the quasi-3D model. Both give "
        "the same inlet Mach, exit angle and exit Mach; the 2D losses read 0.01 to 0.03 high, so use the "
        "quasi-3D model for loss values. CFD uses the edited profiles with boundary conditions and meanline "
        "comparisons from the selected design; edited geometry may produce different flow."
        if available else
        f"ADS CFD Code Leo was not found; install it or set {ADS_BIN_ENVIRONMENT_VARIABLE} to enable CFD."
    )
    return html.Div([
        dcc.Checklist(
            id="run-cfd",
            options=[{"label": " Finish with midspan blade-to-blade CFD (ADS CFD Code Leo)", "value": "cfd",
                      "disabled": not available}],
            value=[],
            style={"display": "none"},
        ),
        html.Div([
            html.Label([
                html.Span("Blade-to-blade model"),
                dcc.Dropdown(
                    id="cfd-model",
                    options=[{"label": label, "value": model} for model, label in CFD_MODEL_LABELS.items()],
                    value=SolverSettings().model,
                    clearable=False,
                ),
            ], className="field"),
            number_field("cfd-iterations", "CFD iterations per solve", SolverSettings().iterations, 1000),
            number_field("cfd-workers", "Simultaneous CFD solves", DEFAULT_CFD_WORKERS, 1),
        ], className="field-grid"),
        html.P(note),
        html.Button("Run CFD", id="run-workflow-cfd", n_clicks=0, disabled=not available),
        html.Div(id="workflow-cfd-results"),
        html.H3("Airfoil optimization with CFD"),
        html.P(
            "Searches the stage 1 rotor's profile shape, stagger, exit metal angle and Zweifel (its blade count) "
            "on the coarse mesh for low loss without suction-side separation, starting from the loaded airfoil "
            "and solving it as Run CFD does. It then loads the best geometry into the editor and verifies it on "
            "both meshes. Run it on a verified feasible design or candidate. The search solves "
            f"{DEFAULT_POPULATION} airfoils for the first population and again for each generation, at about a "
            "minute per solve; parallel solves shorten it."
        ),
        html.Div([
            number_field("cfd-optimizer-generations", "Search generations", DEFAULT_GENERATIONS, 1),
        ], className="field-grid"),
        dcc.Checklist(
            id="cfd-optimizer-all-cores",
            options=[{"label": f" Evaluate airfoils on all CPU cores ({os.cpu_count()} available)", "value": "all"}],
            value=["all"],
        ),
        airfoil_range_fields(),
        html.Button("Optimize airfoil with CFD", id="run-cfd-optimization", n_clicks=0, disabled=not available),
        html.Div(id="cfd-optimization-message", role="status"),
        html.Div(id="cfd-optimization-status", role="status"),
    ], className="notice")


def run_options(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"label": f"{record.get('created', '')[:19]} · {record.get('kind', 'unknown')} · "
                  f"{record.get('status', 'unknown')} · {record['id'][:8]}",
         "value": record["id"]}
        for record in records
    ]


def make_layout() -> html.Div:
    return html.Div([
        html.Header([
            html.Div([html.P("ME 533: Turbomachinery II", className="eyebrow"),
                      html.H1("HP Turbine Design")]),
            html.P("Andrew Fontanetta, Daniel Bennett, Charlie Zhu", className="header-note"),
        ], className="header"),
        html.Main([
            html.Section([
                html.Div([html.Span("01", className="step"), html.H2("Design Inputs")], className="section-title"),
                boundary_panel(),
                html.Div([
                    html.Label([
                        html.Span("Number of stages"),
                        dcc.RadioItems(
                            id="stage-count", options=[{"label": "One", "value": 1},
                                                       {"label": "Two", "value": 2}],
                            value=1, inline=True, className="stage-choice",
                        ),
                    ], className="field"),
                    number_field("shaft-speed", "Shaft speed (rpm)", DEFAULT_SHAFT_SPEED, 10),
                    html.Label([
                        html.Span("Stage 1 expansion share"),
                        dcc.Input(id="first-share", type="number", value=0.5, step=0.05, min=0, max=1),
                    ], id="share-field", className="field"),
                ], className="field-grid"),
                stage_fields(1),
                stage_fields(2),
                cooling_panel(),
                html.Div([
                    html.Button("Run design", id="run-design", n_clicks=0, className="primary"),
                    html.Button("Rerun design with edited geometry", id="rerun-geometry", n_clicks=0),
                    html.Div(id="submit-message", role="status"),
                ], className="actions"),
                html.H3("Optimization"),
                html.P(
                    "Uses the current stage count, stage 1 vortex law and cooling choice. For one stage, the optimizer "
                    "varies each row's aspect ratio and Zweifel target. For two stages, row geometry "
                    "remains fixed at the stage 1 settings. "
                    "Even a small search can take substantial time."
                ),
                html.Div([
                    html.Label([
                        html.Span("Objective"),
                        dcc.Dropdown(
                            id="optimization-mode",
                            options=[{"label": "Total-to-static efficiency", "value": "efficiency"},
                                     {"label": "Total-to-total efficiency", "value": "efficiency_total_to_total"},
                                     {"label": "Power", "value": "power"},
                                     {"label": "Total-to-static efficiency–power Pareto", "value": "pareto"}],
                            value="efficiency", clearable=False,
                        ),
                    ], className="field"),
                    number_field("generations", "Maximum generations", 10, 1),
                ], className="field-grid"),
                dcc.Checklist(
                    id="optimization-all-cores",
                    options=[{"label": f" Screen designs on all CPU cores ({os.cpu_count()} available)",
                              "value": "all"}],
                    value=["all"],
                ),
                html.Button("Run optimization", id="run-optimization", n_clicks=0),
                optimizer_range_fields(),
                html.Label([
                    html.Span("Selected run"),
                    dcc.Dropdown(id="run-selector", placeholder="Run a design or select a saved run",
                                 options=run_options(list_runs()),
                                 persistence=True, persistence_type="session"),
                ], className="field"),
                html.Div(id="results", children=html.P("Run a design to view results here.")),
                html.Div(id="optimization-candidate-report"),
                html.Div(id="workflow-candidate-result"),
            ], className="panel"),
            html.Section([
                html.Div([html.Span("02", className="step"), html.H2("Airfoil Geometry")], className="section-title"),
                html.P("Select a completed design or a candidate on the optimization graph. "
                       "The stator exit and rotor inlet angles are linked through the velocity triangle."),
                html.Label([
                    html.Span("Optimization candidate"),
                    dcc.Dropdown(id="candidate-selector", placeholder="Select an optimization candidate",
                                 persistence=True, persistence_type="session"),
                ], className="field"),
                html.Div(id="geometry-message", role="status"),
                html.Div(id="angle-link-message", role="status"),
                html.Div(id="row-editors"),
            ], className="panel"),
            html.Section([
                html.Div([html.Span("03", className="step"), html.H2("CFD")], className="section-title"),
                cfd_panel(),
                html.Div(id="workflow-status", role="status"),
                html.Div(id="workflow-start-message", role="status"),
            ], className="panel"),
            html.Section([
                html.Details([
                    html.Summary("Optional tool: sweep"),
                    html.Div([
                        html.H3("Single-stage design sweep"),
                        html.P(
                            "Enter comma-separated values for any variables to sweep. Leave a field blank "
                            "to use the current design value. The grid evaluates every combination; "
                            "large grids can take a long time. The existing sweep supports one stage only."
                        ),
                        html.Div([
                            html.Label([
                                html.Span(label),
                                dcc.Input(id=f"sweep-{key}", type="text", value=value,
                                          placeholder="Current design value"),
                            ], className="field")
                            for key, label, value in SWEEP_FIELDS
                        ], className="field-grid"),
                        html.Button("Run sweep", id="run-sweep", n_clicks=0),
                    ], className="tools"),
                ]),
            ], className="panel"),
            html.Section([
                html.Details([
                    html.Summary("Compare saved design runs"),
                    html.P("Select two saved design runs. Results are comparable only where assumptions and inputs agree."),
                    html.Div([
                        dcc.Dropdown(id="compare-a", placeholder="First run"),
                        dcc.Dropdown(id="compare-b", placeholder="Second run"),
                    ], className="field-grid"),
                    html.Div(id="comparison"),
                ]),
            ], className="panel"),
        ], className="workspace"),
        dcc.Store(id="displayed-run"),
        dcc.Store(id="workflow-selection"),
        dcc.Store(id="geometry-draft"),
        dcc.Interval(id="refresh", interval=2000),
    ])


SPAN_LOCATIONS = ("hub", "midspan", "tip")
TRIANGLE_FIGURE_SIZE = (12.2, 6.5)  # in, the combined-triangle axes plus its legend
TRIANGLE_DPI = 110


def span_triangles(stage: dict[str, Any], location: str) -> tuple[VelocityTriangle, VelocityTriangle]:
    """Stator-exit (2) and rotor-exit (3) triangles at one span, from the report's signed components."""
    position = stage["spanwise_profile"]["positions"][location]
    triangles = []
    for key, station in (("stator_exit", 2), ("rotor_exit", 3)):
        record = position[key]["velocity_triangle"]
        triangles.append(VelocityTriangle(
            U=record["blade_speed_m_s"],
            C_m=record["absolute_axial_velocity_m_s"],
            C_u=record["absolute_tangential_velocity_m_s"],
            station=station,
        ))
    return triangles[0], triangles[1]


MATPLOTLIB_LOCK = threading.Lock()  # matplotlib's font rendering is not thread-safe across server requests


@functools.lru_cache(maxsize=64)
def velocity_triangle_image(stator_exit: VelocityTriangle, rotor_exit: VelocityTriangle, title: str) -> str:
    """Combined station 2 and 3 diagram in the VelocityTriangle convention, as a PNG data URI."""
    with MATPLOTLIB_LOCK:
        figure = Figure(figsize=TRIANGLE_FIGURE_SIZE, layout="constrained")
        FigureCanvasAgg(figure)
        VelocityTriangle.plot_combined(stator_exit, rotor_exit, ax=figure.add_subplot(), title=title)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=TRIANGLE_DPI, bbox_inches="tight", pad_inches=0.15)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def velocity_triangle_figures(stage: dict[str, Any]) -> list[Any]:
    """Annotated diagrams per span; a saved report the diagrams cannot read gets a note instead of an error."""
    figures: list[Any] = []
    for location in SPAN_LOCATIONS:
        try:
            stator_exit, rotor_exit = span_triangles(stage, location)
        except (KeyError, TypeError, ValueError) as error:
            return [html.P(f"Annotated velocity triangles are unavailable for this report: {error}")]
        title = f"{location.title()}: stator exit (2, solid) and rotor exit (3, dashed)"
        figures.append(html.Figure([
            html.Img(src=velocity_triangle_image(stator_exit, rotor_exit, title),
                     alt=f"{location} velocity triangles at stations 2 and 3", style={"width": "100%"}),
        ]))
    return figures


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.5g}" if math.isfinite(value) else "Unavailable"
    if value is None:
        return "Unavailable"
    return str(value)


def table(headers: list[str], rows: list[list[Any]]) -> html.Div:
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th(header) for header in headers])),
        html.Tbody([html.Tr([html.Td(format_value(value)) for value in row]) for row in rows]),
    ]), className="table-wrap")


def artifact_links(run_id: str, directory: Path) -> html.Div:
    files = sorted(path for path in directory.iterdir() if path.suffix in (".json", ".csv", ".png", ".log"))
    links = [
        html.A(path.name, href=f"/ui-artifact/{run_id}/{path.name}", target="_blank")
        for path in files
    ]
    links.extend(
        html.A(f"{CFD_DIRECTORY_NAME}/{path.name}", href=f"/ui-cfd-artifact/{run_id}/{path.name}", target="_blank")
        for path in cfd_artifact_files(directory)
    )
    return html.Div(links, className="artifact-links")


def cfd_artifact_folders(directory: Path) -> tuple[Path, Path, Path]:
    cfd_directory = directory / CFD_DIRECTORY_NAME
    return cfd_directory, cfd_directory / "plots", cfd_directory / "data"


def cfd_artifact_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for folder in cfd_artifact_folders(directory) if folder.is_dir()
        for path in folder.iterdir() if path.suffix in (".json", ".png", ".csv")
    )


SECTION_COLORS = {"hub": "#2a78d6", "midspan": "#1baf7a", "tip": "#eb6834"}


AIRFOIL_EXPORT = {"format": "png", "width": 1600, "height": 700, "scale": 2}  # px, slide-sized download
ROW_KINDS = ("stator", "rotor")


def section_status(row: dict[str, Any]) -> str:
    failed = [
        location for location in SPAN_LOCATIONS
        if row["sections"][location].get("geometry_validation", {}).get("passed") is False
    ]
    return f"FAIL: {', '.join(failed)}" if failed else "all sections pass"


def airfoil_overlay_figure(stage: dict[str, Any]) -> go.Figure | None:
    """Stator and rotor hub, midspan and tip sections side by side with one shared legend; None without coordinates."""
    rows = [stage.get(f"{kind}_row", {}) for kind in ROW_KINDS]
    if not all(
        row.get("sections", {}).get(location, {}).get("profile", {}).get("coordinates_axial_chords")
        for row in rows for location in SPAN_LOCATIONS
    ):
        return None
    titles = [f"{kind.title()} ({section_status(row)})" for kind, row in zip(ROW_KINDS, rows)]
    figure = make_subplots(rows=1, cols=2, subplot_titles=titles, horizontal_spacing=0.08)
    for column, row in enumerate(rows, start=1):
        for location in SPAN_LOCATIONS:
            section = row["sections"][location]
            coordinates = section["profile"]["coordinates_axial_chords"]
            x = [point[0] for point in coordinates]
            y = [point[1] for point in coordinates]
            color = SECTION_COLORS[location]
            figure.add_trace(go.Scatter(
                x=x, y=y, mode="lines", name=location.title(), legendgroup=location, showlegend=column == 1,
                legendrank=SPAN_LOCATIONS.index(location), line={"color": color, "width": 2},
            ), row=1, col=column)
            pitch = section.get("pitch_m")
            axial_chord = section.get("axial_chord_m")
            if isinstance(pitch, (int, float)) and isinstance(axial_chord, (int, float)) and axial_chord > 0:
                figure.add_trace(go.Scatter(
                    x=x, y=[value + pitch / axial_chord for value in y], mode="lines",
                    name="Periodic neighbor (dashed)", legendgroup="neighbor",
                    showlegend=column == 1 and location == SPAN_LOCATIONS[0], legendrank=len(SPAN_LOCATIONS),
                    line={"color": color, "width": 1, "dash": "dash"},
                ), row=1, col=column)
        axis_suffix = "" if column == 1 else str(column)
        figure.update_xaxes(title_text="Axial x/c", row=1, col=column)
        figure.update_yaxes(title_text="Tangential y/c", scaleanchor=f"x{axis_suffix}", scaleratio=1,
                            row=1, col=column)
    figure.update_layout(
        title=f"Stage {stage.get('stage_index', 1)} airfoil sections: hub, midspan and tip", height=560,
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.15},
        margin={"l": 50, "r": 20, "t": 70, "b": 80},
    )
    return figure


def annulus_channel_figure(stage: dict[str, Any]) -> go.Figure | None:
    rows = [stage.get(f"{kind}_row", {}) for kind in ROW_KINDS]
    extents = []
    chords = []
    for row in rows:
        section = row.get("sections", {}).get("midspan", {})
        chord = section.get("axial_chord_m")
        coordinates = section.get("profile", {}).get("coordinates_axial_chords", [])
        if not isinstance(chord, (int, float)) or not math.isfinite(chord) or chord <= 0 or not coordinates:
            return None
        x_values = [point[0] for point in coordinates if isinstance(point, (list, tuple)) and len(point) == 2]
        if len(x_values) != len(coordinates) or not all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in x_values
        ):
            return None
        extent = (max(x_values) - min(x_values)) * chord
        if extent <= 0:
            return None
        extents.append(extent)
        chords.append(chord)
    positions = stage.get("spanwise_profile", {}).get("positions", {})
    radii = [
        positions.get(location, {}).get(station, {}).get("radius_m")
        for station in ("stator_exit", "rotor_exit") for location in ("hub", "tip")
    ]
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in radii):
        return None
    hub_vane, tip_vane, hub_exit, tip_exit = radii
    if hub_vane >= tip_vane or hub_exit >= tip_exit:
        return None
    vane_end = extents[0]
    rotor_start = vane_end + AXIAL_GAP_RATIO * chords[0]
    path = FlowPath(0.0, vane_end, rotor_start, rotor_start + extents[1],
                    hub_vane, tip_vane, hub_exit, tip_exit)
    x = np.concatenate((np.linspace(0.0, vane_end, 50),
                        np.linspace(vane_end, rotor_start, 15)[1:],
                        np.linspace(rotor_start, path.rotor_trailing_edge, 50)[1:]))
    hub = np.asarray(path.hub_radius(x))
    tip = np.asarray(path.tip_radius(x))
    mean = np.asarray(path.mean_radius(x))
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=hub, mode="lines", name="Hub", line={"color": SECTION_COLORS["hub"]}))
    figure.add_trace(go.Scatter(x=x, y=tip, mode="lines", name="Tip", line={"color": SECTION_COLORS["tip"]},
                                fill="tonexty", fillcolor="rgba(27,175,122,0.2)"))
    figure.add_trace(go.Scatter(x=x, y=mean, mode="lines", name="Mean",
                                line={"color": SECTION_COLORS["midspan"], "dash": "dash"}))
    for label, position in (("Stator LE", path.vane_leading_edge), ("Stator TE", path.vane_trailing_edge),
                            ("Rotor LE", path.rotor_leading_edge), ("Rotor TE", path.rotor_trailing_edge)):
        lower = float(path.hub_radius(position))
        upper = float(path.tip_radius(position))
        figure.add_shape(type="line", x0=position, x1=position, y0=lower, y1=upper,
                         line={"color": "black", "width": 1})
        figure.add_annotation(x=position, y=upper, text=label, showarrow=False, yshift=10)
    figure.update_layout(title=f"Stage {stage['stage_index']} annulus channel", height=560,
                         xaxis_title="Axial position (m)", yaxis_title="Radius (m)",
                         yaxis={"scaleanchor": "x", "scaleratio": 1})
    return figure


def plot_card(source: str, caption: str, alt: str) -> html.Figure:
    """A captioned plot thumbnail that opens the full-size image in a new tab."""
    image = html.A(html.Img(src=source, alt=alt), href=source, target="_blank", title="Open full size")
    return html.Figure([image, html.Figcaption(caption)], className="plot-card")


def cfd_plot_grid(run_id: str, row: dict[str, Any], plots: tuple[tuple[str, str], ...],
                  point_id: str | None = None) -> html.Div:
    cards: list[Any] = []
    for name, caption in plots:
        if name not in row["plots"]:
            cards.append(html.P(f"{row['case']} {caption.lower()} is unavailable: every mesh diverged."))
            continue
        filename = Path(row["plots"][name]).name
        url = (f"/ui-cfd-artifact/{run_id}/{filename}" if point_id is None else
               f"/ui-candidate-cfd-artifact/{run_id}/{point_id}/{filename}")
        cards.append(plot_card(url, caption, f"{row['case']} {caption}"))
    return html.Div(cards, className="plot-grid")


def cfd_results(run_id: str, directory: Path, point_id: str | None = None) -> list[Any]:
    report_path = directory / CFD_DIRECTORY_NAME / CFD_REPORT_NAME
    if not report_path.exists():
        return []
    report = read_json(report_path)
    model = report["settings"].get("model", "cascade")
    content: list[Any] = [
        html.H3("Midspan blade-to-blade CFD"),
        html.P(f"{report['solver']} · {CFD_MODEL_LABELS.get(model, model.replace('_', ' '))} model · "
               f"{report['settings']['iterations']} iterations per solve · all solves settled: {report['converged']}"),
        html.P("Meanline losses are the Kacker-Okapuu Y and kinetic loss xi without their secondary part; "
               "2D CFD has no endwalls."),
    ]
    for row in report["rows"]:
        prediction = row["inputs"]["meanline_prediction"]
        rows = [
            [grid["mesh"]["name"], grid["converged"], grid["node_count"], grid["inlet_mach"],
             grid["loss_coefficient"], grid["kinetic_loss_coefficient"], grid["exit_flow_angle_deg"],
             grid["exit_mach"], grid["isentropic_exit_mach"], grid["maximum_y_plus"]]
            for grid in row["grids"]
        ]
        rows.append(["meanline", "—", "—", row["inputs"]["inlet_mach"],
                     prediction["kacker_okapuu_loss_coefficient_without_secondary"],
                     prediction["kinetic_loss_coefficient_without_secondary"],
                     prediction["exit_flow_angle_deg"], prediction["exit_mach"],
                     prediction["isentropic_exit_mach"], "—"])
        content.extend([
            html.H4(f"{row['case']} ({row['inputs']['frame'].replace('_', ' ')} frame)"),
            table(["Mesh", "Settled", "Nodes", "Inlet Mach", "Loss Y", "Loss xi", "Exit angle (deg)",
                   "Exit Mach", "Isentropic exit Mach", "Max y+"], rows),
            html.Ul([html.Li(warning) for warning in row.get("warnings", [])], className="warnings"),
        ])
        content.append(cfd_plot_grid(run_id, row, CFD_FLOW_PLOTS, point_id))
        content.append(html.Details([
            html.Summary(f"{row['case']} mesh and convergence"),
            cfd_plot_grid(run_id, row, CFD_NUMERICS_PLOTS, point_id),
        ]))
    content.append(html.Details([
        html.Summary("CFD assumptions"),
        html.Ul([html.Li(item) for item in report["assumptions"]]),
    ]))
    return content


COOLANT_ROW_COLUMNS = (
    ("Coolant (kg/s)", "coolant_mass_flow_kg_s"),
    (MAIN_FLOW_PERCENT_LABEL, "main_flow_percentage"),
    ("Limiting gas temperature (K)", "limiting_gas_temperature_k"),
    ("Coolant temperature, row frame (K)", "coolant_temperature_k"),
    ("Peak m*", "peak_mass_ratio"),
    ("h_g (W/m² K)", "heat_transfer_coefficient_w_m2_k"),
    ("Stanton number", "stanton_number"),
    ("Wetted area (m²)", "wetted_area_m2"),
    ("Supply P_c/P_0", "supply_pressure_ratio"),
    ("Mixing loss Y", "mixing_pressure_loss_coefficient"),
    ("Jet speed (m/s)", "ejection_speed_m_s"),
)


def coolant_rows_table(rows: list[dict[str, Any]]) -> Any:
    body = [[label, *[row[key] for row in rows]] for label, key in COOLANT_ROW_COLUMNS]
    body.append(["Historical % (ME533, context only)",
                 *[f"{row['historical_percentage_range'][0]:g}–{row['historical_percentage_range'][1]:g}"
                   for row in rows]])
    body.append(["m* above historical 2.8", *[row["exceeds_historical_mass_ratio"] for row in rows]])
    return table(["Quantity", *[f"Stage {row['stage_index']} {row['row_kind']}" for row in rows]], body)


def stage_cooling_view(cooling: dict[str, Any] | None) -> list[Any]:
    if not cooling:
        return [html.H4("Cooling"), html.P("Uncooled stage: cooling and metal temperature not checked.")]
    return [
        html.H4("Cooling"),
        coolant_rows_table(cooling["rows"]),
        table(["Quantity", "Value"], [
            ["Vane coolant heat pickup (J/kg)", cooling["vane_heat_pickup_j_kg"]],
            ["Rotor coolant heat pickup (J/kg)", cooling["rotor_heat_pickup_j_kg"]],
            ["Rotor jet relative swirl (m/s)", cooling["rotor_ejection_relative_swirl_m_s"]],
            ["Rotor coolant pumping work (J/kg)", cooling["rotor_coolant_pumping_work_j_kg"]],
        ]),
    ]


def cooling_penalty_view(result: dict[str, Any]) -> list[Any]:
    penalty = result.get("cooling_penalty")
    if not penalty:
        return []
    uncooled = penalty["uncooled"]
    cooled = penalty["cooled"]
    rows = [
        [label, uncooled[key], cooled[key], cooled[key] - uncooled[key]]
        for label, key in (
            ("Specific work (J/kg main flow)", "specific_work_j_kg"),
            ("Power (W)", "power_w"),
            ("Total-to-total efficiency", "total_to_total_efficiency"),
            ("Total-to-static efficiency", "total_to_static_efficiency"),
        )
    ]
    return [
        html.H3("Cooling penalty"),
        html.P(penalty["basis"]),
        table(["Result", "Uncooled", "Cooled", "Change"], rows),
        table(["Quantity", "Value"], [
            ["Total coolant (kg/s)", penalty["coolant_mass_flow_kg_s"]],
            [f"Total coolant ({MAIN_FLOW_PERCENT_LABEL})", penalty["coolant_main_flow_percentage"]],
            ["Compressor delivery, main flow plus coolant (kg/s)", penalty["compressor_delivery_mass_flow_kg_s"]],
            ["Uncooled comparison converged", uncooled["converged"]],
        ]),
    ]


def total_coolant_percentage(report: dict[str, Any]) -> float | None:
    coolings = [stage.get("cooling") for stage in report.get("stages", [])]
    if not coolings or not all(coolings):
        return None
    return math.fsum(row["main_flow_percentage"] for cooling in coolings for row in cooling["rows"])


def design_results(run_id: str, directory: Path, candidate_report_id: str | None = None) -> list[Any]:
    report_path = directory / "turbine_report.json"
    record_path = directory / "turbine_run_record.json"
    if not report_path.exists():
        return [html.P("No turbine report is available for this run.")]
    report = read_json(report_path)
    record = read_json(record_path) if record_path.exists() else {}
    performance = report["performance"]
    content: list[Any] = [
        html.Div([
            html.Div([html.Span(label), html.Strong(format_value(performance[key]))], className="metric")
            for label, key in (
                ("Total-to-static efficiency", "total_to_static_efficiency"),
                ("Total-to-total efficiency", "total_to_total_efficiency"),
                ("Power (W)", "power_w"),
                ("Specific work (J/kg)", "specific_work_j_kg"),
            )
        ], className="metrics"),
        html.P(f"Converged: {report['converged']} · Feasible under checked constraints: {report['feasible']}"),
        html.Ul([html.Li(warning) for warning in record.get("warnings", [])], className="warnings"),
        html.H3("Checked constraints"),
        table(["Scope", "Constraint", "Value", "Limit", "Passed"], [
            [item["scope"], item["name"], item["value"], item["limit"], item["satisfied"]]
            for item in report["constraints"]
        ]),
        *cooling_penalty_view(record.get("result") or {}),
    ]
    if not record_path.exists():
        content.insert(1, html.P(
            "The run record is unavailable; inputs, assumptions and warnings may be incomplete.",
            className="error",
        ))
    if candidate_report_id is None:
        content.insert(3, html.Details([
            html.Summary("Inputs and assumptions"),
            html.Pre(json.dumps({"inputs": record.get("input_snapshot"),
                                 "assumptions": record.get("assumptions", [])}, indent=2)),
        ]))
    else:
        inputs = record.get("input_snapshot", {})
        input_rows = [
            [f"Stage {stage['stage_index']}", key.replace("_", " "), value]
            for stage in inputs.get("stages", [])
            for key, value in stage.items()
            if key not in ("stage_index", "exit_flow_limits")
        ]
        input_rows.extend([
            ["Turbine", "pressure ratio", inputs.get("turbine_pressure_ratio")],
            ["Turbine", "expansion shares", inputs.get("expansion_shares")],
        ])
        content[3:3] = [
            html.H3("Design inputs"),
            table(["Scope", "Input", "Value"], input_rows),
            html.H4("Assumptions"),
            html.Ul([html.Li(item) for item in record.get("assumptions", [])]),
        ]
        if record.get("result", {}).get("geometry_exports_succeeded") is False:
            content.insert(3, html.P(
                "Some blade geometry failed validation; CFD geometry export may be unavailable.",
                className="error",
            ))
    for stage in report["stages"]:
        index = stage["stage_index"]
        span_rows = []
        for location in ("hub", "midspan", "tip"):
            span = stage["spanwise_profile"]["positions"][location]
            for label, key in (("Stator exit / rotor inlet", "stator_exit"), ("Rotor exit", "rotor_exit")):
                state = span[key]
                velocity = state["velocity_triangle"]
                span_rows.append([
                    location.title(), label, state["radius_m"], state["static_temperature_k"],
                    velocity["absolute_speed_m_s"], velocity["relative_speed_m_s"],
                    state["absolute_mach"], state["relative_mach"],
                ])
        loss_names = set(stage["stator_loss"]["pressure_loss_components"])
        loss_names.update(stage["rotor_loss"]["pressure_loss_components"])
        content.extend([
            html.H3(f"Stage {index}"),
            table(["Quantity", "Value"], [
                ["Reaction", stage["degree_of_reaction"]],
                ["Flow coefficient", stage["flow_coefficient"]],
                ["Loading coefficient", stage["loading_coefficient"]],
                ["Stator blade count", stage.get("stator_row", {}).get("blade_count")],
                ["Rotor blade count", stage.get("rotor_row", {}).get("blade_count")],
                ["Specific work (J/kg)", stage["specific_work_j_kg"]],
                ["Total-to-static efficiency", stage["total_to_static_efficiency"]],
                ["Total-to-total efficiency", stage["total_to_total_efficiency"]],
                ["Loss iterations", stage["iteration_count"]],
            ]),
            html.H4("Rotor degree of reaction"),
            table(["Span", "Degree of reaction"], [
                [location.title(), stage["spanwise_profile"]["positions"][location].get("degree_of_reaction")]
                for location in SPAN_LOCATIONS
            ]),
            html.H4("Spanwise flow"),
            table(["Span", "Station", "Radius (m)", "Static temperature (K)", "C (m/s)", "W (m/s)",
                   "Absolute Mach", "Relative Mach"], span_rows),
            html.H4("Row pressure-loss components"),
            table(["Component", "Stator", "Rotor"], [
                [name, stage["stator_loss"]["pressure_loss_components"].get(name),
                 stage["rotor_loss"]["pressure_loss_components"].get(name)]
                for name in sorted(loss_names)
            ]),
            *stage_cooling_view(stage.get("cooling")),
            html.H4("Annotated velocity triangles"),
            html.P("Angles from meridional, + in the direction of U"),
            *velocity_triangle_figures(stage),
            html.H4("Airfoil geometry"),
        ])
        geometry_cards: list[Any] = []
        channel_cards: list[Any] = []
        overlay = airfoil_overlay_figure(stage)
        if overlay is not None:
            export = {**AIRFOIL_EXPORT, "filename": f"stage_{index}_airfoil_sections"}
            content.append(dcc.Graph(figure=overlay, config={"displaylogo": False, "toImageButtonOptions": export}))
        for kind in ("stator", "rotor"):
            if candidate_report_id is not None:
                row = stage[f"{kind}_row"]
                row_keys = (
                    "blade_count", "height_m", "midspan_chord_m", "midspan_axial_chord_m",
                    "target_midspan_aspect_ratio", "target_zweifel", "actual_midspan_pitch_m",
                    "actual_midspan_pitch_chord",
                )
                section_keys = (
                    "radius_m", "axial_chord_m", "pitch_m", "inlet_flow_angle_deg", "inlet_metal_angle_deg",
                    "exit_flow_angle_deg", "exit_metal_angle_deg", "stagger_deg", "throat_m",
                    "trailing_edge_thickness_m",
                )
                content.extend([
                    html.H5(f"{kind.title()} geometry values"),
                    table(["Quantity", "Value"], [[key.replace("_", " "), row[key]] for key in row_keys]),
                    table(["Section", *[key.replace("_", " ") for key in section_keys], "Geometry passed"], [
                        [location.title(), *[row["sections"][location][key] for key in section_keys],
                         row["sections"][location]["geometry_validation"]["passed"]]
                        for location in ("hub", "midspan", "tip")
                    ]),
                ])
            filename = f"stage_{index}_{kind}_geometry.png"
            if overlay is None:
                if (directory / filename).is_file():
                    image_url = (
                        f"/ui-artifact/{run_id}/{filename}" if candidate_report_id is None else
                        f"/ui-candidate-geometry/{run_id}/{candidate_report_id}/{filename}"
                    )
                    geometry_cards.append(plot_card(
                        image_url,
                        kind.title(),
                        f"Stage {index} {kind} hub, midspan and tip airfoils",
                    ))
                else:
                    geometry_cards.append(html.P(f"Stage {index} {kind} geometry plot is unavailable."))
            channel_filename = f"stage_{index}_{kind}_channel.png"
            if (directory / channel_filename).is_file():
                channel_url = (
                    f"/ui-artifact/{run_id}/{channel_filename}" if candidate_report_id is None else
                    f"/ui-candidate-geometry/{run_id}/{candidate_report_id}/{channel_filename}"
                )
                channel_cards.append(plot_card(
                    channel_url,
                    f"{kind.title()} annulus channel",
                    f"Stage {index} {kind} meridional annulus channel",
                ))
        content.append(html.Div(geometry_cards, className="plot-grid"))
        channel = annulus_channel_figure(stage)
        content.append(html.H4("Annulus channel geometry"))
        if channel is not None:
            export = {**AIRFOIL_EXPORT, "filename": f"stage_{index}_annulus_channel"}
            content.append(dcc.Graph(figure=channel, config={"displaylogo": False, "toImageButtonOptions": export}))
        else:
            content.append(html.P("Combined annulus channel geometry is unavailable for this saved report."))
            if channel_cards:
                content.append(html.Div(channel_cards, className="plot-grid"))
        if candidate_report_id is None:
            content.append(html.Details([
                html.Summary("Full stage results and loss breakdown"),
                html.Pre(json.dumps(stage, indent=2)),
            ]))
    if candidate_report_id is None:
        content.extend([html.H3("Run files"), artifact_links(run_id, directory)])
    return content


SMITH_CHART_KEYS = ("flow_coefficient", "loading_coefficient", "total_to_total_efficiency")
SMITH_CONTOUR_COLOR = "#c8c8c8"
ISO_LINE_COLOR = "#d1495b"


def verified_candidate(candidate: dict[str, Any]) -> bool:
    return (
        candidate.get("status") == "feasible"
        and candidate.get("verification") == "verified"
        and candidate.get("converged") is True
    )


def eligible_candidate(candidate: dict[str, Any]) -> bool:
    return verified_candidate(candidate) and all(
        isinstance(candidate.get(key), (int, float))
        and not isinstance(candidate.get(key), bool)
        and math.isfinite(candidate[key])
        for key in SMITH_CHART_KEYS
    )


def chart_position(candidate: dict[str, Any]) -> tuple[float, float]:
    return candidate["flow_coefficient"], candidate["loading_coefficient"]


def smith_chart_figure(run_id: str, candidates: list[dict[str, Any]]) -> go.Figure:
    figure = go.Figure()
    for efficiency, curve in contour_curves().items():
        figure.add_trace(go.Scatter(
            x=curve[:, 0], y=curve[:, 1], mode="lines", line={"color": SMITH_CONTOUR_COLOR, "width": 1},
            hoverinfo="skip", showlegend=False,
        ))
        figure.add_annotation(
            x=curve[-1, 0], y=curve[-1, 1], text=f"{efficiency:.2f}", showarrow=False,
            font={"size": 10, "color": "#888888"}, xanchor="left",
        )

    iso_levels = sorted({round(item["total_to_total_efficiency"], 4) for item in candidates})
    for index, efficiency in enumerate(iso_levels):
        line = iso_efficiency_line(efficiency)
        if line is None:
            continue
        figure.add_trace(go.Scatter(
            x=line[:, 0], y=line[:, 1], mode="lines", line={"color": ISO_LINE_COLOR, "width": 1.5, "dash": "dash"},
            name="Candidate iso-efficiency lines", legendgroup="iso", showlegend=index == 0,
            hoverinfo="skip",
        ))
        figure.add_annotation(
            x=line[0, 0], y=line[0, 1], text=f"{efficiency:.3f}", showarrow=False,
            font={"size": 10, "color": ISO_LINE_COLOR}, xanchor="right",
        )

    positions: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for candidate in candidates:
        positions.setdefault(chart_position(candidate), []).append(candidate)
    groups = list(positions.values())
    figure.add_trace(go.Scatter(
        x=[group[0]["flow_coefficient"] for group in groups],
        y=[group[0]["loading_coefficient"] for group in groups],
        text=[", ".join(item.get("point_id", item["candidate_id"]) for item in group) for group in groups],
        customdata=[[run_id, group[0].get("point_id")] for group in groups],
        mode="markers+text",
        textposition="top center",
        name="Feasible candidates",
        marker={"color": "#1f4e79", "size": 9},
        hovertext=[
            f"{', '.join(item.get('point_id', item['candidate_id']) for item in group)}"
            f"<br>Flow coefficient: {group[0]['flow_coefficient']:.3f}"
            f"<br>Loading coefficient: {group[0]['loading_coefficient']:.3f}"
            f"<br>Total-to-total efficiency: {group[0]['total_to_total_efficiency']:.4f}"
            for group in groups
        ],
        hovertemplate="%{hovertext}<extra></extra>",
    ))
    figure.update_layout(
        title="Verified feasible candidates on the Smith chart (total-to-total efficiency)",
        xaxis_title="Flow coefficient φ = Vₐ/U", yaxis_title="Loading coefficient ψ = ΔH/U²",
    )
    return figure


def optimization_results(run_id: str, data: dict[str, Any]) -> list[Any]:
    candidates = [item for item in data["candidates"] if eligible_candidate(item)]
    figure = smith_chart_figure(run_id, candidates)
    searches = data.get("searches", [])
    counts = [item.get("population_size") for item in searches]
    population = sum(counts) if counts and all(isinstance(count, int) for count in counts) else len(data["candidates"])
    content: list[Any] = [
        dcc.Graph(id="optimization-plot", figure=figure, config={"displaylogo": False}),
        html.P(f"Final population size: {population}"),
    ]
    if len(searches) > 1 and all(isinstance(count, int) for count in counts):
        content.append(html.P(" · ".join(
            f"{search['mode'].title()}: {count}" for search, count in zip(searches, counts)
        )))
    if not candidates:
        legacy = any(verified_candidate(item) for item in data["candidates"])
        content.append(html.P(
            "These verified candidates were saved without Smith chart coordinates. Run the optimization again."
            if legacy else "No feasible, verified, converged candidates are available."
        ))
    else:
        content.append(html.P("Select a point to view its design report and blade geometry."))
    content.extend([
        html.Details([html.Summary("Candidate details and search information"),
                      html.Pre(json.dumps(data, indent=2))]),
    ])
    return content


def exploration_results(run_id: str, directory: Path) -> list[Any]:
    path = directory / "exploration.json"
    if not path.exists():
        return [html.P("No exploration results are available.")]
    data = read_json(path)
    candidates = data["candidates"]
    if data["kind"] == "optimization":
        return optimization_results(run_id, data)
    rows = [[item["shaft_speed_rpm"], item["radius_2_m"], item["radius_3_m"],
                 item["reaction"], item["stator_exit_angle_deg"], item["rotor_exit_angle_deg"],
                 item["screened_efficiency"], item["screened_feasible"],
                 item["verification"], item["verified_converged"], item["verified_feasible"],
                 item["verified_efficiency"], item["screening_error"] or item["verification_error"]]
                for item in candidates]
    result = table(["Shaft speed (rpm)", "Stator radius (m)", "Rotor radius (m)", "Reaction",
                        "Stator angle (deg)", "Rotor angle (deg)", "Screened efficiency", "Screened feasible", "Verification",
                        "Converged", "Verified feasible", "Verified efficiency", "Error"], rows)
    content: list[Any] = [
        html.P("Screened candidates are estimates; only verified candidates have completed the full solver loop."),
        result,
    ]
    content.extend([
        html.H4("Candidate details"),
        html.Div([
            html.Details([
                html.Summary(
                    f"Candidate {item.get('candidate_id', index + 1)} · {item['verification']}"
                ),
                html.Pre(json.dumps(item, indent=2)),
            ]) for index, item in enumerate(candidates)
        ]),
        html.Details([html.Summary("Candidate details and search information"),
                      html.Pre(json.dumps(data, indent=2))]),
    ])
    return content


def candidate_report_directory(directory: Path, data: dict[str, Any], report_id: str) -> Path:
    if not re.fullmatch(r"(efficiency|efficiency_total_to_total|power)-[12]-[1-9][0-9]*", report_id):
        raise ValueError("Invalid candidate report identifier")
    if not any(item.get("report_id") == report_id and verified_candidate(item) for item in data["candidates"]):
        raise ValueError("Candidate report is not available in this optimization run")
    root = (directory / "candidates").resolve()
    report_directory = (root / report_id).resolve()
    if root.parent != directory.resolve() or report_directory.parent != root:
        raise ValueError("Invalid candidate report location")
    return report_directory


def selected_candidate_results(run_id: str | None, click_data: Any) -> list[Any]:
    if not run_id or not isinstance(click_data, dict):
        return []
    try:
        points = click_data["points"]
        customdata = points[0]["customdata"]
        if not isinstance(customdata, list) or len(customdata) != 2 or customdata[0] != run_id:
            return []
        point_id = customdata[1]
        if not isinstance(point_id, str):
            return [html.P("This saved optimization has no candidate report. Run optimization again.")]
        directory = run_directory(run_id)
        data = read_json(directory / "exploration.json")
        selected = next(
            (item for item in data["candidates"] if item.get("point_id") == point_id and eligible_candidate(item)),
            None,
        )
        if selected is None:
            raise ValueError("The selected candidate is not available")
        matching = [
            item for item in data["candidates"]
            if eligible_candidate(item) and chart_position(item) == chart_position(selected)
        ]
        content: list[Any] = []
        for item in matching:
            report_id = item.get("report_id")
            if not isinstance(report_id, str):
                content.append(html.P(f"Candidate {item['point_id']} has no saved report.", className="error"))
                continue
            report_directory = workflow.design_directory(run_id, item["point_id"])
            content.append(html.H3(f"Candidate {item['point_id']}"))
            content.append(html.Div([
                html.Button(
                    "Use as design inputs",
                    id={"type": "use-candidate", "run": run_id, "point": item["point_id"]},
                    n_clicks=0,
                ),
                html.Span(" Fills the design inputs above."),
            ], className="actions"))
            content.extend(design_results(run_id, report_directory, item["point_id"]))
        return content
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return [html.P(f"Unable to load candidate report: {error}", className="error")]


STAGE_FORM_KEYS = (*[item[0] for item in FIELDS], "vortex_law")


def candidate_form_values(run_id: str, point_id: str) -> list[Any]:
    """Design-form field values for an optimizer candidate, in the order of the form outputs."""
    values = candidate_design_values(run_id, point_id)
    first_share = values["first_share"] if values["stage_count"] == 2 else no_update
    form_values: list[Any] = [values["stage_count"], values["shaft_speed_rpm"], first_share]
    for index in (1, 2):
        stage = values.get(f"stage_{index}")
        form_values.extend(
            stage[key] if stage is not None else no_update
            for key in STAGE_FORM_KEYS
        )
    return form_values


def selected_point_options(run_id: str | None, click_data: Any) -> tuple[list[dict[str, str]], str | None]:
    if not run_id or not isinstance(click_data, dict):
        return [], None
    customdata = click_data["points"][0].get("customdata")
    if not isinstance(customdata, list) or len(customdata) != 2 or customdata[0] != run_id:
        return [], None
    data = read_json(run_directory(run_id) / "exploration.json")
    selected = next((item for item in data["candidates"]
                     if item.get("point_id") == customdata[1] and eligible_candidate(item)), None)
    if selected is None:
        raise ValueError("The selected candidate is unavailable")
    matching = [
        item for item in data["candidates"]
        if eligible_candidate(item) and chart_position(item) == chart_position(selected)
    ]
    options = [{"label": item["point_id"], "value": item["point_id"]} for item in matching]
    return options, options[0]["value"] if len(options) == 1 else None


def collect_geometry(selection: dict[str, Any], slider_states: tuple[Any, ...],
                     interiors: list[Any], interior_ids: list[dict[str, str]]) -> dict[str, Any]:
    rows = copy.deepcopy(selection["rows"])
    expected_ids = selection["editor_ids"]
    if len(slider_states) != 2 * len(_ALL_SLIDERS):
        raise ValueError("The geometry editor state is incomplete")
    for index, spec in enumerate(_ALL_SLIDERS):
        values, identifiers = slider_states[2 * index:2 * index + 2]
        if len(values) != len(expected_ids) or len(identifiers) != len(expected_ids):
            raise ValueError("The geometry editor is still loading")
        for value, identifier in zip(values, identifiers):
            editor = identifier["row"]
            if editor not in expected_ids:
                raise ValueError("The geometry belongs to a different selection")
            rows[expected_ids[editor]]["values"][spec.slider_id] = value
    if len(interiors) != len(expected_ids) or len(interior_ids) != len(expected_ids):
        raise ValueError("The airfoil interior points are unavailable")
    for interior, identifier in zip(interiors, interior_ids):
        editor = identifier["row"]
        if editor not in expected_ids:
            raise ValueError("The geometry belongs to a different selection")
        rows[expected_ids[editor]]["interior_points"] = interior
    workflow.geometry_revision(rows)
    return rows


def progress_view(progress: Any) -> html.Div:
    if progress is None:
        progress = {"phase": "Preparing calculation", "completed": None, "total": None}
    if not isinstance(progress, dict) or not isinstance(progress.get("phase"), str):
        raise ValueError("Invalid run progress")
    phase = progress["phase"]
    completed = progress.get("completed")
    total = progress.get("total")
    bar: Any
    if completed is None and total is None:
        label = phase
        bar = html.Progress(max=1, **{"aria-label": label})
    elif (
        isinstance(completed, int) and not isinstance(completed, bool)
        and isinstance(total, int) and not isinstance(total, bool)
        and 0 <= completed <= total
    ):
        label = f"{phase}: {completed} of {total}"
        bar = (html.Progress(value=completed, max=total, **{"aria-label": label})
               if total else html.Progress(max=1, **{"aria-label": label}))
    else:
        raise ValueError("Invalid run progress counts")
    return html.Div([html.P(label), bar], className="job-progress", role="status", **{"aria-live": "polite"})


def render_run(run_id: str | None, rerun_status: dict[str, Any] | None = None) -> Any:
    if not run_id:
        return html.P("Run a design to view results here.")
    try:
        directory = run_directory(run_id)
        status = read_json(directory / "status.json")
        summary = f"{status['kind'].title()} · {status['status'].replace('_', ' ').title()}"
        if status.get("cfd_status"):
            summary += f" · CFD {status['cfd_status'].replace('_', ' ')}"
        content: list[Any] = [html.P(summary, className="run-status")]
        if status.get("error"):
            content.append(html.P(status["error"], className="error"))
        if status.get("cfd_message"):
            content.append(html.P(status["cfd_message"], className="error"))
        if rerun_status and rerun_status.get("kind") == "rerun" and rerun_status.get("status") in ("queued", "running"):
            counts = rerun_status.get("progress", {})
            content.append(progress_view({"phase": "Running rerun",
                                          "completed": counts.get("completed"), "total": counts.get("total")}))
        if status.get("cooling_message"):
            content.append(html.P(status["cooling_message"], className="error"))
        if status["status"] in ("queued", "running") and status.get("phase") == "cfd":
            content.append(progress_view(status.get("progress")))
            content.append(html.P("The design is solved; midspan CFD is running in a background process."))
        elif status["status"] in ("queued", "running"):
            content.append(progress_view(status.get("progress")))
            content.append(html.P("Calculation is running in a background process."))
        elif status["kind"] == "design":
            content.extend(design_results(run_id, workflow.design_directory(run_id, None)))
        else:
            content.extend(exploration_results(run_id, directory))
        if status["status"] not in ("queued", "running") and status["kind"] != "optimization":
            files_directory = workflow.design_directory(run_id, None) if status["kind"] == "design" else directory
            content.extend([html.H4("Available files"), artifact_links(run_id, files_directory)])
        return content
    except (OSError, ValueError, KeyError, TypeError) as error:
        return html.P(f"Unable to read this run: {error}", className="error")


def compare_runs(first: str | None, second: str | None) -> Any:
    if not first or not second:
        return html.P("Select two design runs.")
    try:
        reports = [read_json(workflow.design_directory(run_id, None) / "turbine_report.json")
                   for run_id in (first, second)]
        keys = (
            ("Stage count", "stage_count"),
            ("Converged", "converged"),
            ("Feasible under checked constraints", "feasible"),
        )
        rows = [[label, reports[0][key], reports[1][key]] for label, key in keys]
        rows.extend([
            [label, reports[0]["performance"][key], reports[1]["performance"][key]]
            for label, key in (
                ("Total-to-static efficiency", "total_to_static_efficiency"),
                ("Total-to-total efficiency", "total_to_total_efficiency"),
                ("Power (W)", "power_w"),
                ("Specific work (J/kg)", "specific_work_j_kg"),
            )
        ])
        rows.append([f"Total coolant ({MAIN_FLOW_PERCENT_LABEL})", *[total_coolant_percentage(report) for report in reports]])
        return table(["Result", first[:8], second[:8]], rows)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return html.P(f"Cannot compare these runs: {error}", className="error")


def create_app() -> Dash:
    app = Dash(__name__, title="HP turbine design", assets_folder=str(Path(__file__).parent / "assets"),
               suppress_callback_exceptions=True)
    app.layout = make_layout
    register_callbacks(app, include_standalone=False)

    @app.server.get("/ui-artifact/<run_id>/<filename>")
    def artifact(run_id: str, filename: str) -> Any:
        try:
            root = run_directory(run_id)
            status = read_json(root / "status.json")
            directory = workflow.design_directory(run_id, None) if status["kind"] == "design" else root
        except (OSError, ValueError, KeyError):
            abort(404)
        if Path(filename).name != filename or not (directory / filename).is_file():
            abort(404)
        return send_from_directory(directory, filename)

    @app.server.get("/ui-cfd-artifact/<run_id>/<filename>")
    def cfd_artifact(run_id: str, filename: str) -> Any:
        try:
            directory = workflow.cfd_directory(run_id, None)
        except (OSError, ValueError, KeyError):
            abort(404)
        if directory is None or Path(filename).name != filename:
            abort(404)
        for folder in cfd_artifact_folders(directory):
            if (folder / filename).is_file():
                return send_from_directory(folder, filename)
        abort(404)

    @app.server.get("/ui-candidate-geometry/<run_id>/<report_id>/<filename>")
    def candidate_geometry(run_id: str, report_id: str, filename: str) -> Any:
        if not re.fullmatch(r"stage_[12]_(stator|rotor)_(geometry|channel)\.png", filename):
            abort(404)
        try:
            report_directory = workflow.design_directory(run_id, report_id)
            image = (report_directory / filename).resolve()
            if image.parent != report_directory or not image.is_file():
                abort(404)
        except (OSError, ValueError, KeyError, TypeError):
            abort(404)
        return send_from_directory(report_directory, filename)

    @app.server.get("/ui-candidate-cfd-artifact/<run_id>/<point_id>/<filename>")
    def candidate_cfd_artifact(run_id: str, point_id: str, filename: str) -> Any:
        if Path(filename).name != filename:
            abort(404)
        try:
            directory = workflow.cfd_directory(run_id, point_id)
            if directory is not None:
                for folder in cfd_artifact_folders(directory):
                    if (folder / filename).is_file():
                        return send_from_directory(folder, filename)
        except (OSError, ValueError, KeyError, TypeError):
            abort(404)
        abort(404)

    @app.callback(
        Output("stage-2", "style"), Output("share-field", "style"),
        Input("stage-count", "value"),
    )
    def show_second_stage(count: int) -> tuple[dict[str, str], dict[str, str]]:
        style = {} if count == 2 else {"display": "none"}
        return style, style

    field_states = [
        State(f"s{index}-{key}", "value")
        for index in (1, 2)
        for key in (*[item[0] for item in FIELDS], "vortex_law")
    ]

    @app.callback(
        Output("run-selector", "options"), Output("run-selector", "value"),
        Output("compare-a", "options"), Output("compare-b", "options"),
        Output("submit-message", "children"),
        Input("refresh", "n_intervals"),
        Input("run-design", "n_clicks"), Input("run-sweep", "n_clicks"),
        Input("run-optimization", "n_clicks"),
        State("run-selector", "value"), State("stage-count", "value"),
        State("shaft-speed", "value"), State("first-share", "value"),
        State("optimization-mode", "value"), State("generations", "value"),
        State("optimization-all-cores", "value"),
        State("run-cfd", "value"), State("cfd-iterations", "value"), State("cfd-workers", "value"),
        State("cfd-model", "value"), State("design-cooling", "value"),
        *[State(f"optimizer-{key}-{end}", "value")
          for key, _ in OPTIMIZER_BOUND_FIELDS for end in ("minimum", "maximum")],
        *[State(f"sweep-{key}", "value") for key, _, _ in SWEEP_FIELDS], *field_states,
    )
    def manage_runs(
        tick: int, design_clicks: int, sweep_clicks: int, optimization_clicks: int,
        selected: str | None, count: int, speed: float, first_share: float,
        mode: str, generations: int, all_cores_choice: list[str] | None, cfd_choice: list[str] | None, cfd_iterations: Any, cfd_workers: Any,
        cfd_model: str, cooling_choice: list[str] | None, *values: Any,
    ) -> tuple[Any, Any, Any, Any, Any]:
        message: Any = no_update
        selected_output: Any = no_update
        if ctx.triggered_id in ("run-design", "run-sweep", "run-optimization"):
            keys = [item[0] for item in FIELDS] + ["vortex_law"]
            design = {"stage_count": count, "shaft_speed_rpm": speed, "first_share": first_share}
            bounds_count = 2 * len(OPTIMIZER_BOUND_FIELDS)
            range_values = values[:bounds_count]
            sweep_values = dict(zip((item[0] for item in SWEEP_FIELDS),
                                    values[bounds_count:bounds_count + len(SWEEP_FIELDS)]))
            stage_values = values[bounds_count + len(SWEEP_FIELDS):]
            for index in (1, 2):
                offset = (index - 1) * len(keys)
                design[f"stage_{index}"] = dict(zip(keys, stage_values[offset:offset + len(keys)]))
                design[f"stage_{index}"]["cooled"] = "cooled" in (cooling_choice or [])
            try:
                design_configuration(design)
                kind = {"run-design": "design", "run-sweep": "sweep",
                        "run-optimization": "optimization"}[ctx.triggered_id]
                request = {
                    "kind": kind, "design": design, "mode": mode, "generations": generations,
                    "sweep_values": sweep_values,
                    "workers": ALL_CORES if "all" in (all_cores_choice or []) else 1,
                }
                if kind == "optimization":
                    from Helpers.design_optimizer import DesignSpace

                    bounds = {
                        key: (range_values[2 * index], range_values[2 * index + 1])
                        for index, (key, _) in enumerate(OPTIMIZER_BOUND_FIELDS)
                    }
                    validated_bounds = optimization_bounds(bounds)
                    DesignSpace(stage_count=count, bounds=validated_bounds)
                    request["bounds"] = bounds
                if kind == "design":
                    request["cfd"] = cfd_request("cfd" in (cfd_choice or []), cfd_iterations, cfd_workers, cfd_model)
                    request["compare_uncooled"] = {"cooled", "compare"} <= set(cooling_choice or [])
                selected = start_job(request)
                selected_output = selected
                message = html.Span(f"Started {kind} run {selected[:8]}.", className="success")
            except (ValueError, TypeError, KeyError, OSError) as error:
                message = html.Span(str(error), className="error")
        records = list_runs()
        options = run_options(records)
        design_options = [option for option, record in zip(options, records) if record.get("kind") == "design"]
        return options, selected_output, design_options, design_options, message

    @app.callback(
        Output("results", "children"), Output("displayed-run", "data"),
        Input("run-selector", "value"), Input("refresh", "n_intervals"), Input("workflow-selection", "data"),
        State("displayed-run", "data"),
    )
    def update_results(run_id: str | None, tick: int, selection: dict[str, Any] | None,
                       displayed: dict[str, Any] | None) -> tuple[Any, Any]:
        rerun_status = None
        try:
            revision = str((run_directory(run_id) / "status.json").stat().st_mtime_ns) if run_id else None
            if run_id and read_json(run_directory(run_id) / "status.json")["kind"] == "design":
                try:
                    revision += ":" + workflow.report_revision(run_id, None)
                except OSError:
                    revision += ":no-report"
            if run_id and selection and selection["run_id"] == run_id:
                status_path = workflow.target_directory(run_id, selection["point_id"]) / "status.json"
                if status_path.is_file():
                    rerun_status = read_json(status_path)
                    if rerun_status.get("kind") == "rerun" and rerun_status.get("status") in ("queued", "running"):
                        revision += f":{selection['point_id']}:{status_path.stat().st_mtime_ns}"
        except (OSError, ValueError):
            revision = None
        current = {"id": run_id, "revision": revision}
        if displayed == current:
            return no_update, no_update
        return render_run(run_id, rerun_status), current

    @app.callback(
        Output("optimization-candidate-report", "children"),
        Input("optimization-plot", "clickData", allow_optional=True), Input("run-selector", "value"),
    )
    def update_candidate_report(click_data: Any, run_id: str | None) -> list[Any]:
        return selected_candidate_results(run_id, click_data)

    @app.callback(
        Output("candidate-selector", "options"), Output("candidate-selector", "value"),
        Input("optimization-plot", "clickData", allow_optional=True), Input("run-selector", "value"),
        State("candidate-selector", "value"),
    )
    def select_candidate(click_data: Any, run_id: str | None,
                         selected: str | None) -> tuple[list[dict[str, str]], str | None]:
        try:
            if not click_data and run_id and selected:
                status = read_json(run_directory(run_id) / "status.json")
                if status["kind"] == "optimization":
                    data = read_json(run_directory(run_id) / "exploration.json")
                    if any(item.get("point_id") == selected and eligible_candidate(item)
                           for item in data["candidates"]):
                        return [{"label": selected, "value": selected}], selected
            return selected_point_options(run_id, click_data)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return [], None

    @app.callback(
        Output("row-editors", "children"), Output("workflow-selection", "data"),
        Output("geometry-message", "children"),
        Input("run-selector", "value"), Input("candidate-selector", "value"), Input("refresh", "n_intervals"),
        State("workflow-selection", "data"),
    )
    def load_geometry(run_id: str | None, point_id: str | None, tick: int,
                      previous: dict[str, Any] | None) -> tuple[Any, Any, Any]:
        if not run_id:
            return [], None, "Run a design or select a saved run."
        try:
            status = read_json(run_directory(run_id) / "status.json")
            if status["kind"] == "optimization" and not point_id:
                return [], None, "Select a candidate on the optimization graph."
            if status["kind"] == "design":
                point_id = None
            directory = workflow.design_directory(run_id, point_id)
            revision = workflow.report_revision(run_id, point_id)
            proposal = workflow.read_proposal(run_id, point_id)
            proposal_token = proposal["token"] if proposal else None
            if previous and (previous["run_id"], previous["point_id"], previous["revision"],
                             previous.get("proposal")) == (run_id, point_id, revision, proposal_token):
                return no_update, no_update, no_update
            report = read_json(directory / "turbine_report.json")
            if report["converged"] is not True:
                raise ValueError("The selected design did not converge")
            rows = proposal["rows"] if proposal else editor_rows(report)
            editors: list[Any] = []
            identifiers = {}
            for name, row in rows.items():
                identifier = f"{name}|{run_id}|{point_id or 'design'}|{revision}|{proposal_token or ''}"
                identifiers[identifier] = name
                title = name.replace("-", " ").replace("s1", "Stage 1").replace("s2", "Stage 2").title()
                editors.append(html.Section([
                    html.H3(title),
                    editor_layout(True, identifier, row["values"], row["interior_points"]),
                ]))
            selection = {"run_id": run_id, "point_id": point_id, "revision": revision, "proposal": proposal_token,
                         "rows": rows, "editor_ids": identifiers}
            note = ("Stator exit metal angles were set to the exit flow angles. "
                    "This changes the generated geometry and may fail throat closure."
                    if any(row["zero_deviation_adjusted"] for row in rows.values()) else
                    "Geometry loaded from the selected design.")
            if proposal:
                note = (f"Geometry loaded from the airfoil optimization: rotor Zweifel {proposal['rotor_zweifel']:.3f}, "
                        f"{proposal['blade_count']} blades. Run CFD applies that Zweifel while the geometry is "
                        "unchanged; set it as a design input and rerun to adopt it.")
            return editors, selection, note
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            return [], None, html.Span(f"Cannot load geometry: {error}", className="error")

    @app.callback(
        Output({"type": "exit_metal_angle", "row": ALL}, "value"),
        Output({"type": "inlet_metal_angle", "row": ALL}, "value"),
        Output("angle-link-message", "children"),
        Input({"type": "exit_metal_angle", "row": ALL}, "value"),
        Input({"type": "inlet_metal_angle", "row": ALL}, "value"),
        State({"type": "exit_metal_angle", "row": ALL}, "id"),
        State({"type": "inlet_metal_angle", "row": ALL}, "id"),
        State("workflow-selection", "data"),
        prevent_initial_call=True,
    )
    def link_angles(exits: list[float], inlets: list[float], exit_ids: list[dict[str, str]],
                    inlet_ids: list[dict[str, str]], selection: dict[str, Any] | None) -> tuple[Any, Any, Any]:
        triggered = ctx.triggered_id
        if not selection or not isinstance(triggered, dict) or triggered.get("row") not in selection["editor_ids"]:
            raise PreventUpdate
        name = selection["editor_ids"][triggered["row"]]
        stage = int(name[1])
        stator_name = row_id(stage, "stator")
        rotor_name = row_id(stage, "rotor")
        stator_id = next(key for key, value in selection["editor_ids"].items() if value == stator_name)
        rotor_id = next(key for key, value in selection["editor_ids"].items() if value == rotor_name)
        try:
            stator_index = next(i for i, identifier in enumerate(exit_ids) if identifier["row"] == stator_id)
            rotor_index = next(i for i, identifier in enumerate(inlet_ids) if identifier["row"] == rotor_id)
            reference = selection["rows"][stator_name]
            changed_exits = [no_update] * len(exits)
            changed_inlets = [no_update] * len(inlets)
            if name == stator_name and triggered["type"] == "exit_metal_angle":
                beta = linked_beta(exits[stator_index], reference["absolute_speed"], reference["blade_speed"])
                if math.isclose(beta, inlets[rotor_index], abs_tol=1e-10):
                    raise PreventUpdate
                changed_inlets[rotor_index] = beta
            elif name == rotor_name and triggered["type"] == "inlet_metal_angle":
                alpha = linked_alpha(inlets[rotor_index], reference["absolute_speed"],
                                     reference["blade_speed"], exits[stator_index])
                if math.isclose(alpha, exits[stator_index], abs_tol=1e-10):
                    raise PreventUpdate
                changed_exits[stator_index] = alpha
            else:
                raise PreventUpdate
            return changed_exits, changed_inlets, ""
        except (ValueError, TypeError, KeyError, StopIteration) as error:
            return no_update, no_update, html.Span(f"Interface angles cannot be linked: {error}", className="error")

    slider_inputs = [Input({"type": spec.slider_id, "row": ALL}, "value") for spec in _ALL_SLIDERS]
    slider_ids = [State({"type": spec.slider_id, "row": ALL}, "id") for spec in _ALL_SLIDERS]
    slider_states = [item for spec in _ALL_SLIDERS for item in (
        State({"type": spec.slider_id, "row": ALL}, "value"),
        State({"type": spec.slider_id, "row": ALL}, "id"),
    )]

    @app.callback(
        Output("geometry-draft", "data"),
        *slider_inputs, *slider_ids,
        State({"type": "airfoil-interior-points", "row": ALL}, "data"),
        State({"type": "airfoil-interior-points", "row": ALL}, "id"),
        State("workflow-selection", "data"),
    )
    def update_geometry_draft(*args: Any) -> Any:
        count = len(_ALL_SLIDERS)
        selection = args[-1]
        if not selection:
            return None
        paired = tuple(item for pair in zip(args[:count], args[count:2 * count]) for item in pair)
        try:
            return collect_geometry(selection, paired, args[-3], args[-2])
        except (ValueError, TypeError, KeyError):
            return None

    @app.callback(
        Output("workflow-start-message", "children"),
        Input("rerun-geometry", "n_clicks"), Input("run-workflow-cfd", "n_clicks"),
        State("workflow-selection", "data"),
        State("cfd-iterations", "value"), State("cfd-workers", "value"), State("cfd-model", "value"),
        *slider_states,
        State({"type": "airfoil-interior-points", "row": ALL}, "data"),
        State({"type": "airfoil-interior-points", "row": ALL}, "id"),
        prevent_initial_call=True,
    )
    def submit_workflow(rerun_clicks: int, cfd_clicks: int, selection: dict[str, Any] | None,
                        iterations: Any, workers: Any, model: str, *state: Any) -> Any:
        if not selection:
            return html.Span("Select a design and load its geometry first.", className="error")
        try:
            rows = collect_geometry(selection, state[:-2], state[-2], state[-1])
            kind = "rerun" if ctx.triggered_id == "rerun-geometry" else "cfd"
            if kind == "cfd":
                require_current_interface(rows)
            options = cfd_request(True, iterations, workers, model) if kind == "cfd" else None
            workflow.start_workflow(selection["run_id"], selection["point_id"], kind,
                                    selection["revision"], rows, options)
            return html.Span(f"Started {kind}.", className="success")
        except (OSError, ValueError, TypeError, KeyError) as error:
            return html.Span(str(error), className="error")

    airfoil_range_states = [State(f"airfoil-{key}-{end}", "value")
                            for key, _ in AIRFOIL_BOUND_FIELDS for end in ("minimum", "maximum")]

    @app.callback(
        Output("cfd-optimization-message", "children"),
        Input("run-cfd-optimization", "n_clicks"),
        State("workflow-selection", "data"),
        State("cfd-iterations", "value"), State("cfd-workers", "value"), State("cfd-model", "value"),
        State("cfd-optimizer-generations", "value"), State("cfd-optimizer-all-cores", "value"),
        *airfoil_range_states,
        *slider_states,
        State({"type": "airfoil-interior-points", "row": ALL}, "data"),
        State({"type": "airfoil-interior-points", "row": ALL}, "id"),
        prevent_initial_call=True,
    )
    def submit_cfd_optimization(clicks: int, selection: dict[str, Any] | None, iterations: Any, workers: Any,
                                model: str, generations: Any, all_cores_choice: list[str] | None,
                                *state: Any) -> Any:
        if not selection:
            return html.Span("Select a design and load its geometry first.", className="error")
        try:
            range_count = 2 * len(AIRFOIL_BOUND_FIELDS)
            range_values, geometry_state = state[:range_count], state[range_count:]
            rows = collect_geometry(selection, geometry_state[:-2], geometry_state[-2], geometry_state[-1])
            require_current_interface(rows)
            bounds = {key: (range_values[2 * index], range_values[2 * index + 1])
                      for index, (key, _) in enumerate(AIRFOIL_BOUND_FIELDS)}
            options = cfd_optimization_request(iterations, workers, "all" in (all_cores_choice or []), model,
                                               generations, bounds)
            workflow.start_workflow(selection["run_id"], selection["point_id"], "cfd_optimize",
                                    selection["revision"], rows, options)
            return html.Span("Started airfoil optimization.", className="success")
        except (OSError, ValueError, TypeError, KeyError) as error:
            return html.Span(str(error), className="error")

    @app.callback(
        Output("cfd-optimization-status", "children"),
        Input("refresh", "n_intervals"), Input("workflow-selection", "data"),
    )
    def cfd_optimization_status(tick: int, selection: dict[str, Any] | None) -> Any:
        if not selection:
            return ""
        try:
            status_path = workflow.target_directory(selection["run_id"], selection["point_id"]) / "status.json"
            status = read_json(status_path) if status_path.is_file() else {}
            if status.get("kind") != "cfd_optimize":
                return ""
            if status["status"] in ("queued", "running"):
                counts = status.get("progress", {})
                return progress_view({"phase": status.get("phase", "Preparing airfoil optimization"),
                                      "completed": counts.get("completed"), "total": counts.get("total")})
            return html.Span(status.get("message", ""), className="error" if status["status"] == "failed" else "")
        except (OSError, ValueError, KeyError, TypeError) as error:
            return html.Span(f"Cannot read airfoil optimization status: {error}", className="error")

    @app.callback(
        Output("workflow-status", "children"), Output("workflow-cfd-results", "children"),
        Output("workflow-candidate-result", "children"),
        Input("refresh", "n_intervals"), Input("workflow-selection", "data"), Input("geometry-draft", "data"),
    )
    def workflow_results(tick: int, selection: dict[str, Any] | None,
                         draft: dict[str, Any] | None) -> tuple[Any, Any, Any]:
        if not selection:
            return "", "", ""
        try:
            run_id, point_id = selection["run_id"], selection["point_id"]
            target = workflow.target_directory(run_id, point_id)
            status_path = target / "status.json"
            status = read_json(status_path) if status_path.is_file() else {}
            message = status.get("message", status.get("status", ""))
            status_view: Any = html.Span(message, className="error" if status.get("status") == "failed" else "")
            if status.get("kind") == "cfd_optimize":
                status_view = ""
            elif status.get("status") in ("queued", "running"):
                if status["kind"] == "rerun":
                    status_view = ""
                else:
                    counts = status.get("progress", {})
                    status_view = progress_view({"phase": f"Running {status['kind']}",
                                                 "completed": counts.get("completed"), "total": counts.get("total")})
            current = workflow.current_state(target)
            cfd_view: Any = ""
            directory = workflow.cfd_directory(run_id, point_id)
            if directory is not None and (directory / CFD_DIRECTORY_NAME / CFD_REPORT_NAME).is_file():
                expected = current.get("cfd_geometry")
                if expected is None and not any(row["zero_deviation_adjusted"]
                                                for row in selection["rows"].values()):
                    expected = workflow.geometry_revision(selection["rows"])
                if expected is None or draft is None or workflow.geometry_revision(draft) != expected:
                    cfd_view = html.P("CFD results are stale for the current geometry.", className="error")
                else:
                    cfd_view = cfd_results(run_id, directory, point_id)
            candidate_view: Any = ""
            if point_id and current["design"] is not None:
                candidate_view = [html.H3(f"Updated candidate {point_id}"),
                                  *design_results(run_id, workflow.design_directory(run_id, point_id), point_id)]
            return status_view, cfd_view, candidate_view
        except (OSError, ValueError, KeyError, TypeError) as error:
            return html.Span(f"Cannot read workflow results: {error}", className="error"), "", ""

    design_form_outputs = [
        Output("stage-count", "value"), Output("shaft-speed", "value"), Output("first-share", "value"),
        *[Output(f"s{index}-{key}", "value") for index in (1, 2) for key in STAGE_FORM_KEYS],
    ]

    @app.callback(
        *design_form_outputs,
        Output("submit-message", "children", allow_duplicate=True),
        Input({"type": "use-candidate", "run": ALL, "point": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def use_candidate_inputs(clicks: list[int]) -> list[Any]:
        if not isinstance(ctx.triggered_id, dict) or not ctx.triggered[0]["value"]:
            raise PreventUpdate
        run_id = ctx.triggered_id["run"]
        point_id = ctx.triggered_id["point"]
        try:
            form_values = candidate_form_values(run_id, point_id)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            message = html.Span(f"Cannot use candidate {point_id}: {error}", className="error")
            return [no_update] * len(design_form_outputs) + [message]
        message = html.Span(
            f"Loaded candidate {point_id} into the design inputs. Tick CFD if wanted, then run the design.",
            className="success",
        )
        return form_values + [message]

    @app.callback(Output("comparison", "children"), Input("compare-a", "value"), Input("compare-b", "value"))
    def update_comparison(first: str | None, second: str | None) -> Any:
        return compare_runs(first, second)

    return app


if __name__ == "__main__":
    jobs.recover_interrupted_runs()
    workflow.recover_interrupted_workflows()
    create_app().run(host="127.0.0.1", port=8051, debug=False)
