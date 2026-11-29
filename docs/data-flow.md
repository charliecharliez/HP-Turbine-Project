# Data Flow

This document traces how data moves through the solver from input configuration to final report output, showing each transformation and validation step.

## Overview

```
JSON Config Input
  ↓
[Config Validation]
  ↓
TurbineDesign (Python model)
  ↓
[Turbine Solver Loop]
  ├─→ For each stage:
  │   ├─→ [Inlet State from previous stage or turbine inlet]
  │   ├─→ [Assign stage work from work_split]
  │   ├─→ [Stage Solver: Meanline flow calc]
  │   │   └─→ StageResult (meanline Mach, temperature, pressure)
  │   ├─→ [Loss Calculation: Kacker-Okapuu]
  │   │   └─→ Loss coefficients (profile, secondary, tip, transonic)
  │   ├─→ [Radial Equilibrium: hub/mid/tip states]
  │   │   └─→ SpanResult (hub/mid/tip Mach, temperature, reaction)
  │   ├─→ [Geometry Sizing: blade angles, throat, Bezier profile]
  │   │   └─→ GeometryResult (Bezier params, section outline)
  │   ├─→ [Geometry Validation: outline checks, pitch separation]
  │   │   └─→ ValidationReport (passed/failed + detail)
  │   ├─→ [Hardware Constraints: speed, AN², hub reaction]
  │   │   └─→ ConstraintResult (passed/failed per constraint)
  │   └─→ StageResult (complete, with feasibility status)
  ├─→ [Inter-stage mixing: coolant accounting, state continuity]
  │   └─→ updated inlet state for next stage
  └─→ TurbineResult (all stages, overall feasibility, efficiency)
  
  ↓
[Reporting: JSON/CSV export, Plots]
  ↓
Output Files (./results/stage_1/report.json, .csv, .png, etc.)
```

---

## Configuration Parsing and Validation

**Input:** JSON file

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

**Processing:**

| Stage | Validation | Transformation | Output |
|-------|-----------|-----------------|--------|
| 1. Field presence | All required keys present? | Store in dict. | dict (raw JSON) |
| 2. Type check | Fields match expected types (int, float, str, array)? | Cast/coerce if possible. | dict with typed values |
| 3. Array integrity | `len(stage_work_splits) == num_stages`? `sum(stage_work_splits) ≈ 1.0`? | Normalize sum to 1.0 if needed; throw if length mismatch. | Validated arrays |
| 4. Range check | `0 < flow_coeff < 1.5`? `0 <= reaction <= 1`? `0 < exit_angle < 90`? | Reject if out of range. | Validated scalars |
| 5. Enum check | `vortex_law` in {"free-vortex", "exponential", "first-power"}? | Store string. | Valid enum |
| 6. Model construction | Instantiate `TurbineDesign(stages=[StageDesign(...), ...], ...)` | Each `StageDesign` stores its stage index, work_split, angles, etc. | TurbineDesign Python object |

**Output:** `TurbineDesign` model object (or exception if validation fails).

---

## Thermodynamic State Calculations

**At each stage inlet and outlet, a State object holds:**

```python
State(
    static_pressure_pa,
    total_pressure_pa,
    static_temperature_k,
    total_temperature_k,
    mach,
    absolute_velocity_c_x,  # Axial component
    absolute_velocity_c_theta,  # Tangential component
    density_kg_m3
)
```

**Transformations:**

| Input | Calculation | Output | Notes |
|-------|-----------|--------|-------|
| Total pressure, total temperature (inlet) | CoolProp query for air at P, T → density, cp, gamma, Pr, Cv | Thermodynamic properties table | Properties change with temperature; affects efficiency calculation. |
| Mass flow, annulus area, density | Continuity: `C_x = mdot / (rho × A)` | Axial velocity `C_x` | From this, Mach is derived. |
| Work per stage, inlet state | Rothalpy/energy: `h_1 + u^2/2 = h_2 + u^2/2 + losses` | Outlet total temperature (and hence total enthalpy) | Losses reduce isentropic output; actual outlet is hotter. |
| Reaction, mean blade speed | Work split: `work_rotor = reaction × work_total` | Outlet tangential velocity `C_theta` | From `C_theta` and `C_x`, flow angle is `alpha = atan2(C_theta, C_x)`. |
| Outlet flow angle, `C_x`, `C_theta` | Continuity + energy in rothalpy frame | Outlet static pressure, Mach | Mach ≥ 1 triggers transonic loss model. |

---

## Loss Calculation and Efficiency

**At each blade row (stator and rotor), losses are computed:**

| Loss Type | Input | Computation | Output |
|-----------|-------|-----------|--------|
| **Profile loss** | Inlet/exit metal angles, Mach, Re, throat/chord | Kacker-Okapuu chart interpolation + Mach correction | Loss coefficient `C_p` |
| **Secondary loss** | Inlet momentum thickness, blade aspect ratio, inlet Mach | Empirical correlation: `C_s ∝ (δ*/c) × (h/c)` | Loss coefficient `C_s` |
| **Tip-clearance loss** (rotor only) | Clearance/height (1%), exit Mach | Empirical: `C_tc ∝ (gap/c) × M²` | Loss coefficient `C_tc` |
| **Trailing-edge loss** | Trailing-edge thickness, throat width, exit Mach | Empirical: `C_te ∝ (t_TE / o) × M²` | Loss coefficient `C_te` |
| **Transonic shock loss** (if Mach > 1.0) | Exit Mach, inlet conditions | Shock-expansion theory: empirical fit for 1.0 < M < 1.3 | Loss coefficient `C_shock` |

**Aggregation:**

```python
total_loss_coeff = C_p + C_s + C_tc + C_te + C_shock

loss_enthalpy = total_loss_coeff × (1/2) × rho × (C²)

isentropic_exit_enthalpy = h_inlet + (work / efficiency_reference)
actual_exit_enthalpy = isentropic_exit_enthalpy - loss_enthalpy
```

**Output:** Actual exit state (temperature, Mach, efficiency); loss details logged to `report.json`.

---

## Radial Equilibrium and Spanwise States

**Input to radial equilibrium:**
- Meanline state: total pressure, swirl (C_theta), flow angle, Mach
- Design radius (hub, mean, tip), blade speed U
- Vortex law specification: "free-vortex", "exponential", or "first-power"

**Solving radial equilibrium equation at hub, midspan, and tip:**

| Step | Equation / Rule | Transformation |
|------|-----------------|---|
| 1. Apply vortex law | C_theta(r) = f(C_theta_mean, r, r_mean, law) | Swirl distribution across span |
| 2. Solve radial momentum | `dP/dr = rho × C_theta × d(C_theta)/dr` | Pressure distribution across span |
| 3. Compute local Mach | From `P`, `T`, and `C`, use continuity and thermodynamics | Mach at hub, mid, tip |
| 4. Check hub reaction | `reaction_hub = (W_total_hub - W_total_tip) / 2 / W_total_mean` | Feasibility check: must be ≥ 0 |
| 5. Compute max Mach | `max_mach = max(mach_hub, mach_mid, mach_tip)` | Selector for automatic vortex-law choice |

**Output:** `SpanResult` with hub/midspan/tip states and feasibility flags.

---

## Geometry Parameterization and Validation

**Input to geometry module:**
- Blade speed, annulus dimensions (radius, height)
- Inlet/exit metal angles, flow angles
- Degree of reaction (affects blade loading)
- Throat width target

**Generation:**

| Step | Input | Transformation | Output |
|------|-------|---|---|
| 1. Bezier parameterization | Metal angles, camber, thickness | Generate 100 points per side + 30 TE arc points | Sampled outline (x, y) in axial chords |
| 2. Scale to physical | Axial chord in meters | Multiply by chord to get (x, y) in meters | Outline at true scale |

**Validation at sampled points:**

| Check | Tolerance | Failure Mode | Recovery |
|-------|-----------|---|---|
| Closure | 1e-8 axial chords | Trailing edge doesn't reconnect; outline is open. | Reject; flag bad Bezier params. |
| Area | 1e-16 (squared chords) | Outline has zero or negative area; degenerate. | Reject. |
| Self-intersection | Polygon winding algorithm | Profile crosses itself; physically impossible. | Reject; visualize outline plot to debug. |
| Pitch separation | 1e-9 relative pitch | Blades collide when pitch-translated; not enough clearance. | Reject; reduce blade count or increase radius. |
| Edge tangency (rounded TE only) | 1e-5 radians | Rounded trailing-edge arc doesn't smoothly join profile. | Reject. |

**Output:**
- ✅ **Passed:** `ValidationReport(passed=True)` → CSV export is generated.
- ❌ **Failed:** `ValidationReport(passed=False, failures=[...])` → CSV export is blocked; plots show problem areas.

---

## Hardware Constraint Checking

**Applied after stage solving is complete:**

| Constraint | Computation | Limit | Failure Logic |
|------------|-----------|-------|---|
| **Tip speed** | U = ω × r_tip | ≤ 500 m/s | If `U > 500`, design is infeasible. |
| **Annulus** | Clearance = 1% × height | Fixed | Not tuned; assumed from radius assignment. |
| **AN² limit** | A × N² where A = annulus area at rotor exit, N = rpm | ≤ 3.2 × 10⁷ m² · rpm² | If violated, design is infeasible. |
| **Hub reaction** (from radial equilibrium) | Computed at hub span | ≥ 0 | If negative, rotor underloaded at hub; infeasible. |

**Output:** `ConstraintResult` dict: `{"<constraint>": {"passed": bool, "value": float, "limit": float}}`.

**Feasibility aggregation:** If **any** constraint fails, `TurbineResult.feasible = False`.

---

## Reporting and Export

**Input:** `TurbineResult` object (all stages, states, geometry, constraints, feasibility).

**Processing:**

| Output | Content | Format | Location |
|--------|---------|--------|---|
| **report.txt** | Console-friendly summary: inlet, stage results, efficiency, constraint check results. | Plain text, human-readable. | `./results/stage_<N>/report.txt` |
| **report.json** | Complete structured results: input config, all states (all stations and spans), losses, efficiency, constraints, geometry params. Station keys are `"(stage, local_station)"`. | JSON (UTF-8). | `./results/stage_<N>/report.json` |
| **\*_midspan.csv** | Airfoil coordinates (x/c, y/c) for stator and rotor midspan sections. Only generated if validation passed. | Two columns (comma-separated). | `./results/stage_<N>/stator_midspan.csv`, `./results/stage_<N>/rotor_midspan.csv` |
| **flow_triangles.png** | Velocity diagrams: absolute velocity C, rotor-relative velocity W, blade speed U at hub, midspan, tip. | PNG raster. | `./results/stage_<N>/flow_triangles.png` |
| **mach_distribution.png** | Mach at all stations (1, 2, 3) and spans (hub, mid, tip) as a table or heatmap. | PNG raster. | `./results/stage_<N>/mach_distribution.png` |
| **blade_geometry.png** | Outline plot showing sampled points, one-pitch neighbor (shaded), and camberline at hub/mid/tip. | PNG raster. | `./results/stage_<N>/blade_geometry.png` |

**JSON Structure Example:**

```json
{
  "input": { ... config echoed ... },
  "num_stages": 1,
  "feasible": true,
  "efficiency_tt": 0.885,
  "efficiency_ts": 0.901,
  "stages": [
    {
      "stage_index": 1,
      "(1, 1)": { "total_pressure_pa": 2000000, "total_temperature_k": 1850, ... },
      "(1, 2)": { "total_pressure_pa": 1800000, "total_temperature_k": 1700, ... },
      "(1, 3)": { "total_pressure_pa": 1600000, "total_temperature_k": 1550, ... },
      "hub_states": { "(1, 1)": {...}, "(1, 2)": {...}, "(1, 3)": {...} },
      "midspan_states": { ... },
      "tip_states": { ... },
      "losses": { "stator": {...}, "rotor": {...} },
      "geometry": { "stator": {...}, "rotor": {...} },
      "constraint_checks": { "tip_speed_m_s": {"passed": true, "value": 450, "limit": 500}, ... }
    }
  ],
  "error_message": null
}
```

---

**See also:** [architecture.md](./architecture.md) for layer details; [business-logic.md](./business-logic.md) for decision rules.
