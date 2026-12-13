# Modules

A quick reference to each module's purpose, responsibilities, and public exports.

## Core Solver

### `turbine_solver.py`

**Purpose:** Main entry point; orchestrates multi-stage solve, applies pressure/work distribution, checks feasibility.

**Responsibilities:**
- Load `TurbineDesign` model
- Assign outlet pressure targets from overall pressure ratio
- Loop through stages in sequence, calling `solve_stage()` for each
- Apply inter-stage mass/energy balances and coolant mixing
- Run hardware constraint checks on all stages
- Aggregate results into `TurbineResult`

**Public exports:**
- `solve_turbine(config_dict) -> TurbineResult` — main entry point
- `TurbineResult` — data class: stages solved, feasible (bool), efficiency, constraint checks, error messages

**Key invariants:**
- All stages must have contiguous indices starting at 1
- Outlet of stage N feeds inlet of stage N+1
- Feasibility requires all stages feasible and all constraints pass

---

### `stage_solver.py`

**Purpose:** Single-stage meanline flow solver.

**Responsibilities:**
- Accept inlet state, work fraction, flow coefficient, reaction, exit flow angle
- Compute annulus geometry (area, radii)
- Apply mass-flow continuity to find axial velocity and Mach
- Apply energy equation to find outlet temperature and pressure
- Compute velocity triangles (absolute and rotor-relative)
- Return meanline state at outlet

**Public exports:**
- `StageSolver` class — holds design parameters and state
- `solve_stage(inlet_state, work_fraction, flow_coeff, reaction, exit_angle) -> StageResult`

**Key invariants:**
- Inlet state must be fully defined (P_tot, T_tot, mdot)
- Continuity: `mdot = ρ × C_x × A` determines outlet Mach
- Reaction definition: `reaction = work_rotor / work_total`

---

## Models and Physics

### `loss_calcs.py`

**Purpose:** Kacker-Okapuu loss correlation and application.

**Responsibilities:**
- Estimate loss coefficients for profile, secondary, tip-clearance, trailing-edge, and transonic/shock losses
- Apply losses to flow path; reduce isentropic efficiency
- Log applicability warnings when extrapolating beyond chart bounds
- Support both stator and rotor (rotor includes tip-clearance loss; stator does not)

**Public exports:**
- `KackerOkapuu` class — holds correlation data and methods
- `profile_loss(inlet_angle, exit_angle, mach, re, throat_chord_ratio) -> float`
- `secondary_loss(aspect_ratio, inlet_mach, re) -> float`
- `tipclearance_loss(clearance_chord, exit_mach) -> float` (rotor only)
- `trailing_edge_loss(te_thickness_chord, exit_mach) -> float`
- `transonic_shock_loss(exit_mach) -> float` (if Mach > 1.0)

**Key invariants:**
- All loss coefficients are dimensionless and additive
- Mach correction is applied above 0.9; extrapolation warning logged above 1.3
- Warnings are logged but do not stop solver; designer must review model limitations

---

### `Pipeline/Cooling/cooling_demand.py`

**Purpose:** Size each blade row's coolant for the 1250 K metal limit and model its mixing loss (roadmap C03–C05).

**Responsibilities:**
- Gas temperatures: vane OTDF zones over the middle two-thirds of the span; rotor-relative total temperature plus RTDF.
- Coolant demand from the m* method with film cooling, flat-plate `h_g` and Bezier wetted area (or a pitch-to-chord estimate for optimizer screening).
- Heat pickup, rotor coolant temperature after pre-swirl, jet speed, Hartsel mixing loss per ejection site, and rotor jet swirl.

**Public exports:**
- `CoolingAssumptions`, `EjectionSite` — every stated cooling input; defaults are the agreed baseline
- `stator_cooling_demand`, `rotor_cooling_demand`, `sized_stator_cooling_demand`, `sized_rotor_cooling_demand` -> `RowCoolingDemand`
- `stator_coolant_mixing`, `rotor_coolant_mixing` -> `CoolantMixing`
- `stage_coolant`, `rotor_heat_pickup`, `rotor_ejection_relative_swirl` — values the stage loop feeds back into `StageCoolant`

**Key invariants:**
- Coolant percentages use the original 30 kg/s main flow
- Zero coolant leaves the meanline unchanged; mixing is added to a row loss once

### `Helpers/cooling_penalty.py`

**Purpose:** Compare a solved cooled turbine with the same design solved uncooled (roadmap C06).

**Public exports:**
- `cooling_penalty(cooled, uncooled=None) -> CoolingPenalty` — work, power, efficiency and coolant deltas
- `coolant_ledger`, `print_cooling_penalty`, `cooling_penalty_snapshot`, `row_coolant_snapshot`

---

### `radial_equilibrium.py`

**Purpose:** Solve for hub-to-tip spanwise flow states using selected vortex law.

**Responsibilities:**
- Accept meanline state (pressure, swirl, mass flow, temperature)
- Apply vortex law to generate swirl distribution across span
- Solve radial momentum equation to find spanwise pressure distribution
- Compute spanwise Mach, temperature, reaction, work
- Check hub reaction feasibility (≥ 0)
- Select best vortex law if not specified (minimize max Mach)

**Public exports:**
- `radial_equilibrium(meanline_state, design_radius, vortex_law, num_points=3) -> SpanResult`
- `select_vortex_law(meanline_state, design_radius) -> str` — returns name of best law
- `SpanResult` — data class: hub/midspan/tip states, hub reaction, max Mach, selected law

**Key invariants:**
- Vortex law enforces swirl profile: free-vortex (C_theta × r = const), exponential (intermediate), first-power (linear)
- Radial equilibrium equation: `dP/dr = ρ × C_theta × (dC_theta/dr)`
- Hub reaction must be ≥ 0 for feasibility; if any law violates this, design is infeasible
- Three-point sampling (hub, mid, tip) is approximate; true extrema may occur between spans

---

### `velocity_triangles.py`

**Purpose:** Build and validate velocity triangles; ensure closure and correct frame definitions.

**Responsibilities:**
- Construct absolute velocity vector (C_x, C_theta) and rotor-relative velocity (W_x, W_theta)
- Apply blade-speed subtraction: W_theta = C_theta - U
- Compute flow angle: `alpha = atan2(C_theta, C_x)` (absolute), `beta = atan2(W_theta, C_x)` (relative)
- Verify triangle closure: tangential and axial components consistent
- Compute resulting Mach from velocity magnitude

**Public exports:**
- `build_triangle(C_x, C_theta, U, density, gamma) -> Triangle`
- `Triangle` — data class: C, W, U magnitudes, angles alpha/beta, Mach, resolved components

**Key invariants:**
- Positive tangential direction is shaft rotation direction
- Stationary stator has U = 0
- Mach from triangle: `M = |C| / (γ × R × T)^0.5`
- All calculations in rotor-relative frame for rotor, absolute frame for stator

---

### `blade_constraints.py`

**Purpose:** Check hardware limits and design constraints.

**Responsibilities:**
- Verify tip speed ≤ 500 m/s
- Verify AN² ≤ 3.2 × 10⁷ m² · rpm² (for each rotor)
- Verify hub reaction ≥ 0 (from radial equilibrium)
- Verify annulus geometry is physically consistent

**Public exports:**
- `check_constraints(stage_result, design_speed_rpm, annulus_radii) -> ConstraintResult`
- `ConstraintResult` — data class: dict of constraint names to pass/fail + value/limit

**Key invariants:**
- If any constraint fails, the entire design is infeasible
- Solver does not apply relaxations or heuristics; it reports exactly what failed
- Constraints are project-mandated (R03 in PROJECT_REQUIREMENTS.md)

---

## Geometry

### `geometry.py`

**Purpose:** Parametrize blade sections using Bezier curves; generate sampled outlines.

**Responsibilities:**
- Accept blade design parameters: stagger, camber, thickness, axial chord, inlet/exit metal angles
- Generate Bezier control points for upper/lower surfaces
- Sample outline at regular intervals (100 per side, 30 TE arc)
- Scale to physical dimensions

**Public exports:**
- `BezierProfile` — data class: control points and sampling methods
- `SectionGeometry` — data class: sampled outline, throat width, stagger, metal angles
- `generate_section(chord, stagger, camber, ...) -> SectionGeometry`

**Key invariants:**
- Bezier curve is smooth; no sharp corners except at trailing edge (if sharp is intended)
- Scaling is by axial chord in meters; physical dimensions are consistent with annulus radii
- Outline must be closed: last point ≈ first point

---

### `geometry_validation.py`

**Purpose:** Validate generated section outlines against geometric rules.

**Responsibilities:**
- Check closure: trailing edge reconnects
- Check area: outline has nonzero area and correct winding sense
- Check self-intersection: polygon does not cross itself
- Check pitch separation: one-pitch-translated copies do not overlap or touch
- Check rounded-edge tangency: rounded trailing edge smoothly joins profile

**Public exports:**
- `validate_section(outline_points, chord, pitch, section_name) -> ValidationReport`
- `ValidationReport` — data class: passed (bool), failures (list of reasons)

**Key invariants:**
- Tolerances: 1e-8 (position), 1e-9 (pitch), 1e-5 (tangent), 1e-16 (area)
- Checks apply to sampled points, not continuous curves; intermediate sharp features could be missed
- If validation fails, CSV export is blocked; plots reveal problem areas

---

## Configuration and Running

### `config_loader.py`

**Purpose:** Parse JSON config file and construct design models.

**Responsibilities:**
- Load JSON file
- Validate field presence, types, and ranges
- Check array consistency (stage count, work splits, angle counts)
- Instantiate `TurbineDesign` and `StageDesign` model objects
- Raise exceptions for invalid inputs

**Public exports:**
- `load_config(json_path) -> TurbineDesign`
- `TurbineDesign` — data class: list of stages, inlet/outlet specs, coolant params
- `StageDesign` — data class: stage index, work share, flow coeff, reaction, exit angle, geometry specs

---

### `runner.py` (main.py, run_meanline.py)

**Purpose:** CLI entry point; orchestrate file I/O and batch execution.

**Responsibilities:**
- Parse command-line arguments (`--config`, `--output`, `--vortex-law`)
- Load JSON config
- Call `solve_turbine()`
- Create output directory structure
- Export JSON/CSV/plots
- Handle errors and log failures

**Public exports:**
- `main(argv)` — entry point for `python src/Runner/main.py`
- `run_meanline(config_path, output_path)` — entry point for single-stage meanline workflow

**Key invariants:**
- Output directory is created if missing
- Vortex law must be specified in JSON; no interactive prompts in batch mode
- Both success and failure results are saved to `report.json`

---

## Reporting and Visualization

### `turbine_reporting.py`

**Purpose:** Aggregate results and export to JSON, CSV, plots.

**Responsibilities:**
- Format stage results into JSON structure with station-qualified keys `"(stage, station)"`
- Compute turbine-level efficiency and feasibility
- Write JSON report
- Export midspan profiles as CSV (if validation passed)
- Generate plots: velocity triangles, Mach distribution, blade geometry

**Public exports:**
- `generate_report(turbine_result, output_dir) -> None` (writes files)
- `export_json(turbine_result, json_path) -> None`
- `plot_triangles(span_result, output_path) -> None`
- `plot_mach_distribution(turbine_result, output_path) -> None`

**Key invariants:**
- JSON keys strictly follow `"(<stage>, <station>)"` format per DESIGN_CONVENTIONS.md
- CSV export requires geometry validation to pass
- Plots use unit labels (Pa, K, m/s, degrees) and are dimensionally consistent

---

## Utilities and Helpers

### `thermodynamic_properties.py`

**Purpose:** Query air properties (density, cp, gamma) at given P and T.

**Dependencies:** CoolProp library.

**Public exports:**
- `get_properties(P_pa, T_k) -> dict` — returns density, cp, gamma, Pr, etc.

---

## Dependency Graph

```
runner (main.py)
  → config_loader (TurbineDesign)
    → turbine_solver (solve_turbine)
      → stage_solver (solve_stage)
        → loss_calcs (KackerOkapuu)
        → velocity_triangles (build_triangle)
        → radial_equilibrium
          → geometry (SectionGeometry)
      → blade_constraints (check_constraints)
      → geometry_validation (validate_section)
      → turbine_reporting
        → export_json, plot_*()
```

Each module depends only on those below it; no circular dependencies.

---

**See also:** [architecture.md](./architecture.md) for high-level layer view; [data-flow.md](./data-flow.md) for data transformations.
