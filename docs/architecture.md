# Architecture

The solver is organized into five layers: **Config**, **Solver**, **Models**, **Geometry**, and **Reporting**. Each layer handles distinct concerns and communicates through well-defined data contracts.

## Layers

```
┌─────────────────────────────────────────────────────────────┐
│ INPUT LAYER: Config parsing, validation, CLI               │
├─────────────────────────────────────────────────────────────┤
│ SOLVER LAYER: Stage solving, pressure/temperature/Mach     │
├─────────────────────────────────────────────────────────────┤
│ MODELS LAYER: Loss correlations, radial equilibrium,        │
│               velocity triangles, blade speed constraints   │
├─────────────────────────────────────────────────────────────┤
│ GEOMETRY LAYER: Airfoil profiles, throat, section meshes    │
├─────────────────────────────────────────────────────────────┤
│ REPORTING LAYER: Results aggregation, JSON/CSV export       │
└─────────────────────────────────────────────────────────────┘
```

**Key invariant:** Each layer depends only on layers below it. Solver depends on Models; Geometry depends on Solver output; Reporting consumes Solver + Geometry results.

## Component Map

| Component | Layer | Responsibility | Public Exports | Notes |
|-----------|-------|-----------------|-----------------|-------|
| **config_loader** | Input | Parse JSON design file, validate field presence/types, construct `TurbineDesign` model. | `load_config()`, `TurbineDesign`, `StageDesign` | Rejects unknown keys, invalid counts, inconsistent splits/angles. |
| **turbine_solver** | Solver | Main entry point; stage loop, pressure/work assignment, calls stage-solve functions. | `solve_turbine()`, `TurbineResult` | Returns converged/failed status and feasibility; runs hardware checks. |
| **stage_solver** | Solver | Single-stage meanline: annulus, velocity triangles, Mach from mass-flow continuity. | `StageSolver`, `solve_stage()` | Assumes inlet conditions, computes exit flow from work/reaction. |
| **loss_calcs** | Models | Kacker-Okapuu profile/secondary/transonic/shock/tip-clearance losses for stators/rotors. | `KackerOkapuu`, loss functions | Logs warnings when extrapolating beyond chart bounds. |
| **radial_equilibrium** | Models | Hub/midspan/tip spanwise states from meanline swirl and pressure using selected vortex law. | `radial_equilibrium()`, `select_vortex_law()` | Supports free-vortex, exponential, first-power; feasibility checks hub reaction. |
| **velocity_triangles** | Models | Absolute and rotor-relative velocity diagrams; closure checks, Mach calculations. | `build_triangle()`, triangle validation | Tangential components positive in rotation direction. |
| **blade_constraints** | Models | Hardware limits: mean blade speed ≤ 500 m/s, tip clearance = 1% height, metal ≤ 1250 K, AN² ≤ 3.2e7. | `check_constraints()`, `ConstraintResult` | Returns passed/failed + per-constraint detail. |
| **geometry** | Geometry | Profile parameterization, Bezier curves, throat width, stagger, camber. | `BezierProfile`, `SectionGeometry` | Supplies section outline for validation. |
| **geometry_validation** | Geometry | Outline closure, nonzero area, self-intersection, pitch separation, edge tangency, exported CSV format. | `validate_section()`, `ValidationReport` | Tolerances: 1e-8 (position), 1e-9 (pitch), 1e-5 (tangent), 1e-16 (area). |
| **turbine_reporting** | Reporting | Console output, JSON/CSV export, plots (triangles, Mach, efficiency, geometry). | `generate_report()`, `export_json()`, `plot_*()` | JSON keys use stage-qualified station IDs like `"(1, 2)"`. |
| **runner** (`main.py`, `run_meanline.py`) | Input | CLI argument parsing, file I/O orchestration, error handling, output directory structure. | `main()`, `run_meanline()` | Non-interactive batch mode; vortex law must be specified in JSON. |

## Interaction Diagram

```mermaid
flowchart LR
    A["JSON Config"] --> B["config_loader"]
    B --> C["TurbineDesign<br/>(StageDesign list)"]
    C --> D["turbine_solver"]
    D --> E["solve_turbine<br/>(stage loop)"]
    
    E --> F["StageSolver<br/>(meanline)"]
    F --> G["loss_calcs<br/>(Kacker-Okapuu)"]
    G --> H["radial_equilibrium<br/>(vortex law)"]
    H --> I["StageResult<br/>(hub/mid/tip)"]
    
    I --> J["velocity_triangles"]
    J --> K["blade_constraints<br/>(hardware checks)"]
    
    I --> L["geometry<br/>(Bezier, throat)"]
    L --> M["geometry_validation<br/>(outline checks)"]
    
    I --> N["turbine_reporting"]
    M --> N
    N --> O["JSON / CSV / Plots"]
```

## Critical-Path Sequence

```mermaid
sequenceDiagram
    participant CLI as CLI/Runner
    participant Config as Config Loader
    participant Solver as Turbine Solver
    participant Meanline as Stage Meanline
    participant Loss as Loss / Radial Eq.
    participant Hardware as Constraints
    participant Report as Reporting

    CLI->>Config: load_config(JSON)
    Config-->>CLI: TurbineDesign

    CLI->>Solver: solve_turbine(design)
    
    loop for each stage
        Solver->>Meanline: solve_stage(inlet, work, flow coeff)
        Meanline->>Loss: Kacker-Okapuu losses
        Loss->>Loss: radial_equilibrium(vortex law)
        Loss-->>Meanline: (hub, mid, tip) states
        Meanline-->>Solver: StageResult (Mach, temp, pressure)
    end
    
    Solver->>Hardware: check_constraints(result)
    Hardware-->>Solver: passed/failed + detail
    Solver-->>CLI: TurbineResult(feasible, error_msg)
    
    CLI->>Report: generate_report(result)
    Report-->>CLI: JSON + CSV + Plots
```

## Construction Modes

The solver supports two usage patterns:

| Mode | Entry Point | Construction | When to Use |
|------|-------------|--------------|------------|
| **CLI batch** | `runner.main()` | Load JSON → `solve_turbine()` → export files | Iterating design variants, running parameter sweeps, non-interactive batch jobs. |
| **Module import** | Import `StageSolver`, `radial_equilibrium`, loss functions directly | Construct `StageDesign` → call solver functions → use results in custom analysis | Research, Jupyter notebooks, custom analysis pipelines, testing. |

## Data Contracts

### Config Input (JSON)

```json
{
  "num_stages": 1,
  "shaft_speed_rpm": 12790,
  "inlet_total_pressure_pa": 2000000,
  "inlet_total_temperature_k": 1850,
  "outlet_static_pressure_pa": 487800,
  "main_flow_mass_kg_s": 30,
  "stage_work_splits": [1.0],
  "flow_coefficients": [0.8],
  "reaction_values": [0.27],
  "exit_flow_angles_deg": [70],
  "vortex_law": "exponential",
  "coolant_total_temperature_k": 750,
  "coolant_total_pressure_pa": 2100000
}
```

**Unit conventions:** Pressures in Pa, temperatures in K, angles in degrees, speeds in rpm (converted to rad/s internally). Field names include unit suffixes where not self-evident.

### Stage Result (Internal)

```python
StageResult(
    stage_index=1,
    inlet_state=State(total_pressure, total_temperature, static_pressure, ...),
    exit_state=State(...),
    hub_state=State(...),
    midspan_state=State(...),
    tip_state=State(...),
    stator_geometry=SectionGeometry(...),
    rotor_geometry=SectionGeometry(...),
    losses=LossDetail(...),
    efficiency_tt=0.88,
    feasible=True,
    constraint_checks={"tip_speed_m_s": {"passed": True, "value": 450}}
)
```

### Report Output (JSON)

Top-level keys:
- `"input"` — echoed config
- `"num_stages"` — stage count
- `"stages"` — array of per-stage results
  - Each stage contains keys like `"(1,1)"`, `"(1,2)"`, `"(1,3)"` for station IDs
  - Keys under each station: `"total_pressure_pa"`, `"mach"`, etc.
- `"efficiency_tt"`, `"efficiency_ts"` — turbine-wide totals
- `"feasible"` — boolean
- `"error_message"` — if failed
- `"constraint_checks"` — per-constraint pass/fail and values

Station ID format: `"(<stage_index>, <local_station>)"`, where:
- Local station 1: stator inlet (stage inlet)
- Local station 2: stator exit / rotor inlet
- Local station 3: rotor exit (stage exit)

---

**See also:** [workflows.md](./workflows.md) for step-by-step examples; [modules.md](./modules.md) for detailed module responsibilities.
