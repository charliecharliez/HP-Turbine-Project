
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from dash import MATCH, Dash, Input, Output, State, dcc, html, no_update

from Pipeline.Airfoil.airfoil import Airfoil, AirfoilSide, OffsetPoint, ProfileShape
from Pipeline.Airfoil.bezier import bezier_curvature, bezier_points
from Pipeline.Airfoil.camberline import Camberline

NORMALISED_AXIAL_CHORD = 1.0
SUCTION = "suction"
PRESSURE = "pressure"


@dataclass(frozen=True)
class SliderSpec:
    slider_id: str  # Camberline keyword, or "<side>-<AirfoilSide field>"
    label: str
    symbol: str
    subscript: str
    value: float
    minimum: float
    maximum: float
    step: float
    marks: tuple[float, ...]
    unit: str = ""


_METAL_ANGLE_MARKS = (-80, -40, 0, 40, 80)
_SIDE_ANGLE_MARKS = (-60, -30, 0, 30, 60)
_CHORD_RATIO_MARKS = (0.2, 0.5, 0.8)


def _side_sliders(side: str, subscript: str, defaults: AirfoilSide) -> tuple[SliderSpec, ...]:
    return (
        SliderSpec(f"{side}-alpha", "LE angle", "α", subscript, defaults.alpha,
                   -60.0, 60.0, 0.5, _SIDE_ANGLE_MARKS, "°"),
        SliderSpec(f"{side}-alpha_chord_ratio", "α point", "x/c", "", defaults.alpha_chord_ratio,
                   0.01, 0.99, 0.01, _CHORD_RATIO_MARKS),
        SliderSpec(f"{side}-epsilon_chord_ratio", "ε point", "x/c", "",
                   defaults.epsilon_chord_ratio, 0.01, 0.99, 0.01, _CHORD_RATIO_MARKS),
        SliderSpec(f"{side}-line_start_chord_ratio", "Straight TE line start", "x/c", "",
                   defaults.line_start_chord_ratio, 0.01, 0.99, 0.01, _CHORD_RATIO_MARKS),
        SliderSpec(f"{side}-epsilon", "TE line angle", "ε", subscript, defaults.epsilon,
                   -60.0, 60.0, 0.5, _SIDE_ANGLE_MARKS, "°"),
    )


DEFAULT_SHAPE = ProfileShape()

EDGE_SLIDERS = (
    SliderSpec("le_radius", "LE points", "d", "LE", DEFAULT_SHAPE.le_radius, 0.0, 0.3, 0.0025,
               (0.0, 0.05, 0.1, 0.15)),
    SliderSpec("te_diam", "TE circle diameter", "D", "TE", DEFAULT_SHAPE.te_diam, 0.0, 0.1, 0.001,
               (0.0, 0.05, 0.1)),
)

CAMBERLINE_SLIDERS = (
    SliderSpec("inlet_metal_angle", "Inlet metal angle", "β", "1", 0.0, -85.0, 85.0, 0.5,
               _METAL_ANGLE_MARKS, "°"),
    SliderSpec("exit_metal_angle", "Exit metal angle", "β", "2", 72.0, -85.0, 85.0, 0.5,
               _METAL_ANGLE_MARKS, "°"),
    SliderSpec("stagger", "Stagger angle", "γ", "", 50.0, -85.0, 85.0, 0.5,
               _METAL_ANGLE_MARKS, "°"),
)
SUCTION_SIDE_SLIDERS = _side_sliders(SUCTION, "ss", DEFAULT_SHAPE.suction)
PRESSURE_SIDE_SLIDERS = _side_sliders(PRESSURE, "ps", DEFAULT_SHAPE.pressure)
_ALL_SLIDERS = CAMBERLINE_SLIDERS + EDGE_SLIDERS + SUCTION_SIDE_SLIDERS + PRESSURE_SIDE_SLIDERS

# Style
_SUCTION_COLOR = "#2a78d6"
_PRESSURE_COLOR = "#eb6834"
_INK = "#2b2a27"
_MUTED_INK = "#6b6a65"
_HAIRLINE = "#c3c2b7"
_GRID = "#ecebe6"
_SURFACE = "#ffffff"
_BODY_FILL = "rgba(43, 42, 39, 0.06)"
_FONT_FAMILY = "Segoe UI, Inter, Helvetica, Arial, sans-serif"
_REFERENCE_LENGTH = 0.45  # axial references and exit tangent extension, in axial chords
_METAL_ARC_RADIUS = 0.18  # in axial chords
_STAGGER_ARC_RADIUS = 0.32  # in axial chords
_ARC_LABEL_GAP = 0.07  # between an arc and its symbol, in axial chords
_CURVATURE_SAMPLES = 200  # per side
_CURVATURE_VIEW_START = 0.15  # x/c from which the curvature axis range is set, leaving the LE peak off scale

_PAGE_STYLE = {"display": "flex", "flexWrap": "wrap", "gap": "24px", "padding": "16px",
               "fontFamily": _FONT_FAMILY, "color": _INK, "backgroundColor": _SURFACE}
_CONTROLS_STYLE = {"flex": "0 1 720px", "minWidth": "280px", "maxHeight": "88vh",
                   "overflowY": "auto", "paddingRight": "8px"}
_SIDE_COLUMNS_STYLE = {"display": "grid", "gap": "0 24px",
                       "gridTemplateColumns": "repeat(auto-fit, minmax(320px, 1fr))"}
_GRAPH_STYLE = {"flex": "1 1 600px", "minWidth": "320px"}
_HEADING_STYLE = {"fontSize": "20px", "fontWeight": 600, "margin": "0 0 4px"}
_SECTION_STYLE = {"fontSize": "13px", "fontWeight": 600, "color": _MUTED_INK,
                  "textTransform": "uppercase", "letterSpacing": "0.04em", "margin": "8px 0 12px"}
_NOTE_STYLE = {"fontSize": "13px", "color": _MUTED_INK, "margin": "0 0 16px", "lineHeight": 1.45}
_LABEL_STYLE = {"fontSize": "14px", "fontWeight": 600, "display": "block", "marginBottom": "6px"}
_READOUT_ROW_STYLE = {"display": "flex", "justifyContent": "space-between", "gap": "12px",
                      "fontSize": "14px", "padding": "6px 0", "borderTop": f"1px solid {_GRID}"}
_READOUT_VALUE_STYLE = {"fontVariantNumeric": "tabular-nums", "fontWeight": 600}
_ERROR_STYLE = {"fontSize": "13px", "color": _INK, "lineHeight": 1.45, "margin": "0 0 8px"}


# ===================================================================== layout
def build_app(embedded: bool = False) -> Dash:
    app = Dash(__name__, title="Airfoil construction")
    app.layout = editor_layout(embedded=embedded)
    register_callbacks(app)
    return app


def editor_layout(embedded: bool = False, row_id: str | None = None,
                  values: dict[str, float] | None = None,
                  interior_points: dict[str, list[dict[str, float]]] | None = None) -> html.Div:
    if row_id is not None and (not row_id or values is None or interior_points is None):
        raise ValueError("A row editor needs a row ID, profile values, and interior points")
    description = ("Each side is a Bezier curve from the camber LE to a junction, then a straight "
                   "line that leaves the camber TE tangent at ε and touches a circle of diameter "
                   "D_TE through the camber TE. The ε point, two evenly spaced points and the junction "
                   "all sit on that line, so the curvature and its slope both fall to zero where the "
                   "line starts. The LE and α "
                   "points sit on camber normals; α sets the first leg against the camber tangent. "
                   "Angles in degrees; lengths in axial chords.")
    side_columns = html.Div([
        _slider_section("Suction side", SUCTION_SIDE_SLIDERS, row_id, values),
        _slider_section("Pressure side", PRESSURE_SIDE_SLIDERS, row_id, values),
    ], style=_SIDE_COLUMNS_STYLE)
    controls_style = _CONTROLS_STYLE
    graph_style = _GRAPH_STYLE
    page_style = _PAGE_STYLE
    if embedded:
        controls_style = {**_CONTROLS_STYLE, "flex": "0 0 400px", "minWidth": "400px"}
        graph_style = {**_GRAPH_STYLE, "flex": "1 0 500px", "minWidth": "500px"}
        page_style = {**_PAGE_STYLE, "flexWrap": "nowrap", "overflowX": "auto"}
    controls = html.Div([
        html.H2("Airfoil", style=_HEADING_STYLE),
        html.P(description, style=_NOTE_STYLE),
        _slider_section("Camberline", CAMBERLINE_SLIDERS, row_id, values),
        _slider_section("Leading and trailing edges, shared by both sides", EDGE_SLIDERS, row_id, values),
        side_columns,
        html.Div(id=editor_id("airfoil-readout", row_id)),
    ], style=controls_style)
    responsive = True if embedded else "auto"
    airfoil_graph = dcc.Graph(id=editor_id("airfoil-figure", row_id), style={"height": "60vh"},
                              config={"displaylogo": False}, responsive=responsive)
    curvature_graph = dcc.Graph(id=editor_id("curvature-figure", row_id), style={"height": "28vh"},
                                config={"displaylogo": False}, responsive=responsive)
    children = [controls, html.Div([airfoil_graph, curvature_graph], style=graph_style)]
    if row_id is not None:
        children.append(dcc.Store(id=editor_id("airfoil-interior-points", row_id), data=interior_points))
    return html.Div(children, className="airfoil-editor", style=page_style)


def editor_id(name: str, row_id: str | None) -> str | dict[str, str]:
    return name if row_id is None else {"type": name, "row": row_id}


def _slider_section(title: str, specs: tuple[SliderSpec, ...], row_id: str | None = None,
                    values: dict[str, float] | None = None) -> html.Div:
    return html.Div([html.H3(title, style=_SECTION_STYLE), *[_slider(spec, row_id, values) for spec in specs]])


def _slider(spec: SliderSpec, row_id: str | None = None, values: dict[str, float] | None = None) -> html.Div:
    marks = {mark: f"{mark:g}{spec.unit}" for mark in spec.marks}
    value = spec.value if values is None else values[spec.slider_id]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{spec.slider_id} must be a finite number")
    persistence = {"persistence": row_id, "persistence_type": "session"} if row_id is not None else {}
    slider = dcc.Slider(id=editor_id(spec.slider_id, row_id), min=min(spec.minimum, value),
                        max=max(spec.maximum, value), step=spec.step,
                        value=value, marks=marks, updatemode="drag", allow_direct_input=True, **persistence)
    label = html.Label([f"{spec.label}  ", spec.symbol, html.Sub(spec.subscript)],
                       style=_LABEL_STYLE)
    return html.Div([label, slider], style={"marginBottom": "20px"})


# ================================================================== callbacks
def update_airfoil(*slider_values: float | None) -> tuple[go.Figure, go.Figure, list[html.Div | html.P]]:
    return render_airfoil(slider_values, {})


def update_row_airfoil(
    *args: float | dict[str, list[dict[str, float]]] | None,
) -> tuple[go.Figure, go.Figure, list[html.Div | html.P]]:
    interior_points = args[-1]
    if not isinstance(interior_points, dict):
        raise ValueError("Airfoil interior points must be a mapping")
    if set(interior_points) != {SUCTION, PRESSURE}:
        raise ValueError("Airfoil interior points must include both sides")
    slider_values: list[float | None] = []
    for value in args[:-1]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("Airfoil slider values must be numbers")
        slider_values.append(value)
    return render_airfoil(slider_values, interior_points)


def register_callbacks(app: Dash, include_standalone: bool = True) -> None:
    if include_standalone:
        app.callback(
            Output("airfoil-figure", "figure"),
            Output("curvature-figure", "figure"),
            Output("airfoil-readout", "children"),
            *[Input(spec.slider_id, "value") for spec in _ALL_SLIDERS],
        )(update_airfoil)
    app.callback(
        Output({"type": "airfoil-figure", "row": MATCH}, "figure"),
        Output({"type": "curvature-figure", "row": MATCH}, "figure"),
        Output({"type": "airfoil-readout", "row": MATCH}, "children"),
        *[Input({"type": spec.slider_id, "row": MATCH}, "value") for spec in _ALL_SLIDERS],
        State({"type": "airfoil-interior-points", "row": MATCH}, "data"),
    )(update_row_airfoil)


def render_airfoil(slider_values: tuple[float | None, ...] | list[float | None],
                   interior_points: dict[str, list[dict[str, float]]]) -> tuple[go.Figure, go.Figure, list[html.Div | html.P]]:
    values: dict[str, float] = {}
    for spec, value in zip(_ALL_SLIDERS, slider_values):
        if value is None:
            return no_update, no_update, no_update
        values[spec.slider_id] = value
    camberline_parameters = {spec.slider_id: values[spec.slider_id] for spec in CAMBERLINE_SLIDERS}
    stagger_range = _stagger_range_row(camberline_parameters["inlet_metal_angle"],
                                       camberline_parameters["exit_metal_angle"])
    try:
        camberline = Camberline(NORMALISED_AXIAL_CHORD, **camberline_parameters)
        airfoil = Airfoil(camberline, values["le_radius"], values["te_diam"],
                          _airfoil_side(values, SUCTION, interior_points),
                          _airfoil_side(values, PRESSURE, interior_points))
    except ValueError as error:
        message = "No airfoil for these parameters; see the note beside the sliders."
        readout = [html.P(str(error), style=_ERROR_STYLE), stagger_range]
        return _message_figure(message), _message_figure(""), readout
    readout = _readout(airfoil.camberline) + [stagger_range]
    return _airfoil_figure(airfoil), _curvature_figure(airfoil), readout


def _airfoil_side(values: dict[str, float], side: str,
                  interior_points: dict[str, list[dict[str, float]]]) -> AirfoilSide:
    def value(name: str) -> float:
        return values[f"{side}-{name}"]

    return AirfoilSide(alpha=value("alpha"), epsilon=value("epsilon"),
                       alpha_chord_ratio=value("alpha_chord_ratio"),
                       epsilon_chord_ratio=value("epsilon_chord_ratio"),
                       line_start_chord_ratio=value("line_start_chord_ratio"),
                       interior_points=tuple(
                           OffsetPoint(point["chord_ratio"], point["offset_axial_chords"])
                           for point in interior_points.get(side, [])
                       ))


# ==================================================================== readout
def _readout(camberline: Camberline) -> list[html.Div]:
    intersection = camberline.tangent_intersection
    trailing_edge = camberline.trailing_edge
    return [
        _readout_row("Chord", f"{camberline.chord:.3f}"),
        _readout_row("Camber angle", f"{camberline.camber_angle:.1f}°"),
        _readout_row("Camber P₁", f"({intersection[0]:.3f}, {intersection[1]:.3f})"),
        _readout_row("Camber P₂ (TE)", f"({trailing_edge[0]:.3f}, {trailing_edge[1]:.3f})"),
    ]


def _stagger_range_row(inlet_metal_angle: float, exit_metal_angle: float) -> html.Div:
    lower_bound = min(inlet_metal_angle, exit_metal_angle)
    upper_bound = max(inlet_metal_angle, exit_metal_angle)
    return _readout_row("Feasible stagger", f"{lower_bound:.1f}° < γ < {upper_bound:.1f}°")


def _readout_row(label: str, value: str) -> html.Div:
    return html.Div([html.Span(label), html.Span(value, style=_READOUT_VALUE_STYLE)],
                    style=_READOUT_ROW_STYLE)


# ===================================================================== figure
def _airfoil_figure(airfoil: Airfoil) -> go.Figure:
    camberline = airfoil.camberline
    figure = go.Figure()
    _add_airfoil_body(figure, airfoil)
    _add_reference_lines(figure, camberline)
    _add_angle_arcs(figure, camberline)
    _add_chord(figure, camberline)
    _add_camber_control_polygon(figure, camberline)
    _add_camberline(figure, camberline)
    _add_side_control_polygons(figure, airfoil)
    _add_trailing_edge_wedge(figure, airfoil)
    _add_sides(figure, airfoil)
    _apply_layout(figure)
    return figure


def _add_airfoil_body(figure: go.Figure, airfoil: Airfoil) -> None:
    outline = airfoil.coordinates()
    figure.add_trace(go.Scatter(x=outline[:, 0], y=outline[:, 1], mode="lines", fill="toself",
                                fillcolor=_BODY_FILL, line={"width": 0},
                                hoverinfo="skip", showlegend=False))


def _add_reference_lines(figure: go.Figure, camberline: Camberline) -> None:
    length = _REFERENCE_LENGTH * camberline.axial_chord
    axial = _unit_vector(0.0)
    exit_direction = _unit_vector(camberline.exit_metal_angle)
    leading_edge, trailing_edge = camberline.leading_edge, camberline.trailing_edge

    axial_references = _polyline_with_gaps([
        (leading_edge, leading_edge + length * axial),
        (trailing_edge, trailing_edge + length * axial),
    ])
    figure.add_trace(go.Scatter(x=axial_references[0], y=axial_references[1], mode="lines",
                                line={"color": _HAIRLINE, "width": 1, "dash": "dot"},
                                hoverinfo="skip", showlegend=False))

    exit_extension = np.vstack((trailing_edge, trailing_edge + length * exit_direction))
    figure.add_trace(go.Scatter(x=exit_extension[:, 0], y=exit_extension[:, 1], mode="lines",
                                line={"color": _MUTED_INK, "width": 1, "dash": "dash"},
                                hoverinfo="skip", showlegend=False))


def _add_angle_arcs(figure: go.Figure, camberline: Camberline) -> None:
    arcs = (
        (camberline.leading_edge, camberline.inlet_metal_angle, _METAL_ARC_RADIUS, "β₁"),
        (camberline.leading_edge, camberline.stagger, _STAGGER_ARC_RADIUS, "γ"),
        (camberline.trailing_edge, camberline.exit_metal_angle, _METAL_ARC_RADIUS, "β₂"),
    )
    for center, angle, radius, symbol in arcs:
        arc_radius = radius * camberline.axial_chord
        sweep = np.radians(np.linspace(0.0, angle, 48))
        figure.add_trace(go.Scatter(x=center[0] + arc_radius * np.cos(sweep),
                                    y=center[1] + arc_radius * np.sin(sweep), mode="lines",
                                    line={"color": _MUTED_INK, "width": 1.2},
                                    hoverinfo="skip", showlegend=False))

        label_radius = arc_radius + _ARC_LABEL_GAP * camberline.axial_chord
        label_position = center + label_radius * _unit_vector(angle / 2)
        figure.add_annotation(x=label_position[0], y=label_position[1], text=symbol,
                              showarrow=False, font={"color": _INK, "size": 15})


def _add_chord(figure: go.Figure, camberline: Camberline) -> None:
    chord = np.vstack((camberline.leading_edge, camberline.trailing_edge))
    figure.add_trace(go.Scatter(x=chord[:, 0], y=chord[:, 1], mode="lines", name="Chord",
                                line={"color": _HAIRLINE, "width": 1.5},
                                hovertemplate=f"Chord = {camberline.chord:.3f}<extra></extra>"))


def _add_camber_control_polygon(figure: go.Figure, camberline: Camberline) -> None:
    points = camberline.control_points
    label_positions = ["middle left", _intersection_label_side(camberline),
                       "bottom right" if camberline.exit_metal_angle >= 0 else "top right"]
    figure.add_trace(go.Scatter(
        x=points[:, 0], y=points[:, 1], mode="lines+markers+text",
        name="Camber control polygon",
        line={"color": _MUTED_INK, "width": 1, "dash": "dot"},
        marker={"size": 9, "color": _MUTED_INK, "line": {"color": _SURFACE, "width": 2}},
        text=["P₀", "P₁", "P₂"], textposition=label_positions,
        textfont={"color": _INK, "size": 14},
        hovertemplate="%{text} = (%{x:.3f}, %{y:.3f})<extra></extra>",
    ))


def _intersection_label_side(camberline: Camberline) -> str:
    intersection = camberline.tangent_intersection
    chord_height_at_intersection = intersection[0] * math.tan(math.radians(camberline.stagger))
    return "bottom center" if intersection[1] < chord_height_at_intersection else "top center"


def _add_camberline(figure: go.Figure, camberline: Camberline) -> None:
    coordinates = camberline.coordinates()
    figure.add_trace(go.Scatter(
        x=coordinates[:, 0], y=coordinates[:, 1], mode="lines", name="Camberline",
        line={"color": _INK, "width": 1.5, "dash": "dash"},
        hovertemplate="(%{x:.3f}, %{y:.3f})<extra>Camberline</extra>",
    ))


def _add_side_control_polygons(figure: go.Figure, airfoil: Airfoil) -> None:
    polygons = (
        ("SS control polygon", airfoil.suction_control_points, _SUCTION_COLOR, "circle"),
        ("PS control polygon", airfoil.pressure_control_points, _PRESSURE_COLOR, "square"),
    )
    for name, points, color, symbol in polygons:
        interior_count = len(points) - 7
        point_names = ["camber LE", "LE point", "α point",
                       *[f"interior point {index + 1}" for index in range(interior_count)],
                       "ε point", "line point 1", "line point 2", "junction"]
        marker_sizes = [0] + [9] * (len(points) - 1)
        figure.add_trace(go.Scatter(
            x=points[:, 0], y=points[:, 1], mode="lines+markers", name=name,
            line={"color": color, "width": 1, "dash": "dash"},
            marker={"size": marker_sizes, "symbol": symbol, "color": color,
                    "line": {"color": _SURFACE, "width": 1.5}},
            customdata=point_names,
            hovertemplate=f"%{{customdata}} = (%{{x:.3f}}, %{{y:.3f}})<extra>{name}</extra>",
        ))


def _add_trailing_edge_wedge(figure: go.Figure, airfoil: Airfoil) -> None:
    """Both straight TE lines carried past the circle to where they meet, if they meet downstream."""
    suction_te, pressure_te = airfoil.suction_te_point, airfoil.pressure_te_point
    suction_direction = suction_te - airfoil.suction_control_points[-1]
    pressure_direction = pressure_te - airfoil.pressure_control_points[-1]
    directions = np.column_stack((suction_direction, -pressure_direction))
    if abs(np.linalg.det(directions)) < 1e-12:
        return
    suction_reach, pressure_reach = np.linalg.solve(directions, pressure_te - suction_te)
    if suction_reach <= 0 or pressure_reach <= 0:
        return

    apex = suction_te + suction_reach * suction_direction
    wedge = np.vstack((suction_te, apex, pressure_te))
    figure.add_trace(go.Scatter(x=wedge[:, 0], y=wedge[:, 1], mode="lines",
                                name="Sharp TE before rounding",
                                line={"color": _MUTED_INK, "width": 1, "dash": "dot"},
                                hoverinfo="skip"))


def _add_sides(figure: go.Figure, airfoil: Airfoil) -> None:
    sides = (
        ("Suction side", airfoil.suction_side(), _SUCTION_COLOR),
        ("Pressure side", airfoil.pressure_side(), _PRESSURE_COLOR),
        ("Trailing-edge arc", airfoil.trailing_edge_arc(), _INK),
    )
    for name, coordinates, color in sides:
        figure.add_trace(go.Scatter(
            x=coordinates[:, 0], y=coordinates[:, 1], mode="lines", name=name,
            line={"color": color, "width": 2.5},
            hovertemplate=f"(%{{x:.3f}}, %{{y:.3f}})<extra>{name}</extra>",
        ))


def _apply_layout(figure: go.Figure) -> None:
    axis_style = {"gridcolor": _GRID, "zeroline": False, "showline": True, "linecolor": _HAIRLINE,
                  "ticks": "outside", "tickcolor": _HAIRLINE, "tickfont": {"color": _MUTED_INK}}
    figure.update_xaxes(title="x / C<sub>ax</sub>  (axial)", **axis_style)
    figure.update_yaxes(title="y / C<sub>ax</sub>  (tangential)", scaleanchor="x", scaleratio=1,
                        **axis_style)
    figure.update_layout(
        plot_bgcolor=_SURFACE, paper_bgcolor=_SURFACE, hovermode="closest",
        font={"family": _FONT_FAMILY, "color": _INK, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 64, "r": 16, "t": 64, "b": 56},
    )


# ============================================================ curvature figure
def _curvature_figure(airfoil: Airfoil) -> go.Figure:
    """Curvature times chord against x/c along both sides, positive where a side turns with the flow."""
    camberline = airfoil.camberline
    turning_direction = math.copysign(1.0, camberline.exit_metal_angle - camberline.inlet_metal_angle)
    parameters = np.linspace(0.0, 1.0, _CURVATURE_SAMPLES)
    sides = (
        ("Suction side", airfoil.suction_control_points, airfoil.suction_te_point, _SUCTION_COLOR),
        ("Pressure side", airfoil.pressure_control_points, airfoil.pressure_te_point, _PRESSURE_COLOR),
    )
    traces = []
    rear_curvatures = []
    junction_ratios = []
    for name, control_points, te_point, color in sides:
        bezier_curvatures = turning_direction * airfoil.chord_length * bezier_curvature(control_points, parameters)
        side_points = np.vstack((bezier_points(control_points, parameters), te_point))
        chord_ratios = _chord_ratios(camberline, side_points)
        curvatures = np.append(bezier_curvatures, 0.0)
        rear_curvatures.append(curvatures[chord_ratios >= _CURVATURE_VIEW_START])
        junction_ratios.append(chord_ratios[-2])
        traces.append(go.Scatter(
            x=chord_ratios, y=curvatures, mode="lines", name=name, line={"color": color, "width": 2},
            hovertemplate=f"x/c %{{x:.3f}}, κ·c %{{y:.3f}}<extra>{name}</extra>",
        ))
    traces.append(go.Scatter(
        x=junction_ratios, y=[0.0, 0.0], mode="markers", name="Junctions", showlegend=False,
        marker={"size": 9, "color": [color for *_, color in sides], "symbol": "diamond",
                "line": {"color": _SURFACE, "width": 1.5}},
        hovertemplate="Junction at x/c %{x:.3f}<extra></extra>",
    ))
    rear_curvatures = np.concatenate(rear_curvatures)
    lowest, highest = rear_curvatures.min(), rear_curvatures.max()
    padding = 0.1 * max(highest - lowest, 1.0)
    axis_style = {"gridcolor": _GRID, "showline": True, "linecolor": _HAIRLINE, "ticks": "outside",
                  "tickcolor": _HAIRLINE, "tickfont": {"color": _MUTED_INK}}
    layout = {
        "xaxis": {"title": "x / c", "range": [0.0, 1.0], "zeroline": False, **axis_style},
        "yaxis": {"title": "κ·c  (+ turning with the flow)", "range": [lowest - padding, highest + padding],
                  "zeroline": True, "zerolinecolor": _HAIRLINE, **axis_style},
        "plot_bgcolor": _SURFACE, "paper_bgcolor": _SURFACE, "hovermode": "closest",
        "font": {"family": _FONT_FAMILY, "color": _INK, "size": 13},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        "margin": {"l": 64, "r": 16, "t": 32, "b": 48},
    }
    return go.Figure(data=traces, layout=layout)


def _chord_ratios(camberline: Camberline, points: np.ndarray) -> np.ndarray:
    chord_direction = camberline.trailing_edge / camberline.chord
    return points @ chord_direction / camberline.chord


def _message_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                          showarrow=False, font={"color": _MUTED_INK, "size": 15})
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(plot_bgcolor=_SURFACE, paper_bgcolor=_SURFACE,
                         font={"family": _FONT_FAMILY})
    return figure


def _polyline_with_gaps(segments: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list, list]:
    """Join separate segments into one x, y pair, with None breaking the line between them."""
    x_values: list[float | None] = []
    y_values: list[float | None] = []
    for start, end in segments:
        x_values += [start[0], end[0], None]
        y_values += [start[1], end[1], None]
    return x_values, y_values


def _unit_vector(angle: float) -> np.ndarray:  # angle in deg from axial
    radians = math.radians(angle)
    return np.array([math.cos(radians), math.sin(radians)])


if __name__ == "__main__":
    build_app().run(debug=True)
