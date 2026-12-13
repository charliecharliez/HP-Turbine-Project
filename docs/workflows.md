# Workflows

This guide walks through the main design and analysis workflows step-by-step, showing what happens at each stage and why it matters.

## Workflow 1: Single-Stage Meanline Solve

**When:** Initial concept exploration; sizing a baseline design.

**What happens:** You provide target pressure ratio and flow conditions; the solver finds the stage work, speed, and flow angles that meet hardware constraints and produce a feasible design.

| Step | Action | What Happens | Why It Matters |
|------|--------|--------------|---|
| 1 | Write JSON config with `num_stages=1`, `shaft_speed_rpm`, inlet pressure/temperature, outlet static pressure, `flow_coefficients=[0.8]`, `reaction_values=[0.27]`, `exit_flow_angles_deg=[70]`, and `vortex_law="exponential"`. | Config is validated: field presence, type checks, arrays sum/count checks. | Invalid config fails fast before solver runs. |
| 2 | Call `python src/Runner/main.py --config config.json --output ./results` | Runner loads config → `solve_turbine()` starts the solver loop. | Entry point; sets up output directory. |
| 3 | `solve_turbine()` computes inlet/outlet pressure targets from overall pressure ratio. | Total pressure and static pressure are assigned to inlet and outlet stations. | Defines the thermodynamic "envelope" for all stages. |
| 4 | For the single stage, `StageSolver` calls `solve_stage(inlet_state, work_fraction=1.0, flow_coeff=0.8, reaction=0.27, exit_angle=70)`. | Annulus area is computed; Mach from continuity; pressure rise from work; static pressure from rotational kinetic energy. | Meanline flow is determined: supersonic or subsonic at each section. |
| 5 | `radial_equilibrium()` with `vortex_law="exponential"` computes hub/midspan/tip states. | Spanwise pressure and tangential velocity are matched to meanline swirl using radial-equilibrium equation. | Verifies that hub reaction ≥ 0 and reveals loading distribution across the span. |
| 6 | `KackerOkapuu` loss model estimates profile, secondary, transonic, tip-clearance, and trailing-edge losses for stator and rotor. | Each loss source returns a loss coefficient; total loss is weighted by mass flow and reflected in efficiency. | Efficiency drops below ideal due to real fluid physics; loss applicability warnings flag extrapolation. |
| 7 | Stagger and metal angles are set by blade-geometry module using Kacker-Okapuu recommendations; throat width is solved to close the flow. | Section outlines are generated and validated: closed outline, nonzero area, no self-intersection, pitch separation OK. | Bad geometry blocks CSV export; valid sections are written as `stator_midspan.csv`, `rotor_midspan.csv`. |
| 8 | `blade_constraints` checks: tip speed ≤ 500 m/s, clearance = 1% height, rotor exit AN² ≤ 3.2e7. | Returns pass/fail + constraint values for each rotor. | Feasible designs pass all constraints; infeasible designs return reason and are logged. |
| 9 | `turbine_reporting()` writes results to `./results/stage_1/`: `report.txt` (console summary), `report.json` (full data), CSV profiles, and PNG plots. | JSON file contains all state properties at all stations and spans; plots show triangles and Mach distribution. | Designer can review converged design before iterating. |

**Common outcomes:**
- ✅ **Feasible:** Design is converged, passes all constraints, geometry exports successfully → ready to review plots and reports.
- ❌ **Infeasible (constraints fail):** Solver converged but speed, loading, or geometry violates hardware limits → adjust speed, reaction, or flow coefficient.
- ❌ **Solver fails:** Nonconvergence or physics inconsistency → check inlet/outlet pressures, flow coefficient range.

---

## Workflow 2: Two-Stage Design with Work Split

**When:** Single stage would be too loaded (target ~2.0 coefficient); need to split work across two rotor stages, reducing per-stage loading.

**What happens:** You specify `num_stages=2`, `stage_work_splits=[0.6, 0.4]` (or similar), and the solver sizes each stage independently, applying losses and radial equilibrium to both.

| Step | Action | What Happens | Why It Matters |
|------|--------|--------------|---|
| 1 | In JSON config, set `num_stages=2`, `stage_work_splits=[0.6, 0.4]`, `flow_coefficients=[0.8, 0.8]`, `reaction_values=[0.27, 0.27]`, `exit_flow_angles_deg=[70, 70]`, and `vortex_law="exponential"`. | Solver will solve two stages in sequence, each receiving `work_split * total_work`. | Work is partitioned by specified fractions; each stage gets proportional pressure rise. |
| 2 | `solve_turbine()` enters a loop: for `stage_index = 1, 2`. | Inlet condition for stage 1 is the turbine inlet; inlet for stage 2 is the outlet of stage 1 (after mixing any coolant). | Preserves state continuity across stages. |
| 3 | **Stage 1:** `StageSolver` computes flow with `work_fraction=0.6`. Outlet pressure is lower than single-stage because work is split. | Pressure ratio per stage is gentler; Mach distribution is easier to manage—may avoid supersonic rotor exit. | Lower per-stage pressure ratio reduces loading coefficient and shock intensity. |
| 4 | Stage 1 exit temperature/pressure become stage 2 inlet (plus any coolant mixing and mass-flow account for added coolant). | Continuity is enforced: `mdot_in = mdot_out + coolant_in`. | Multi-stage thermodynamic path is tracked correctly. |
| 5 | **Stage 2:** `StageSolver` computes flow with `work_fraction=0.4`, starting from the state left by stage 1. Radial equilibrium selects vortex law. | Hub/midspan/tip Mach, temperature, reaction are determined. | Second-stage design is coupled to first-stage exit, not independent. |
| 6 | Both stages undergo loss calculation, geometry validation, and hardware checks. Total turbine efficiency is a mass-weighted average of stage efficiencies. | Each stage reports feasibility; turbine-level feasibility is `True` only if **all stages are feasible**. | A two-stage design is infeasible if either stage violates constraints. |
| 7 | Outputs are written to `./results/stage_1/` and `./results/stage_2/` subdirectories, and a combined summary is written to `./results/report.json`. | Designer can compare stage-by-stage results and tune work split, speed, or angles independently. | Two-stage designs allow systematic trade-off: more rows/cooling/weight, but lower per-stage loading and improved efficiency. |

**Work-split iteration:**
- Start with `[0.5, 0.5]` (equal work) and adjust to balance constraints, efficiency, and cooling.
- Example: If stage 2 rotor hits the AN² limit, increase `stage_work_splits[0]` to offload stage 2.

---

## Workflow 3: Vortex-Law Selection and Radial Equilibrium

**When:** After meanline is sized, you need to verify that hub-to-tip span is feasible and choose the best swirl distribution.

**What happens:** The solver tries all vortex laws (free-vortex, exponential, first-power) and selects the one with the lowest maximum spanwise Mach, then checks hub reaction.

| Step | Action | What Happens | Why It Matters |
|------|--------|--------------|---|
| 1 | `radial_equilibrium()` is called with the meanline state (pressure, swirl, mass flow) and the design specification `vortex_law="exponential"`. | Solver solves the radial equilibrium equation at hub, midspan, and tip, using the specified law to enforce swirl distribution. | Tangential velocity and pressure vary radially; local Mach at hub and tip are computed. |
| 2 | Hub reaction is checked: `reaction_hub = (W_total_hub - W_total_tip) / 2 / W_total_meanline`. | If `reaction_hub < 0`, the rotor is undershooting its work at the hub—a negative-reaction design that is discouraged. | Negative hub reaction suggests an infeasible design; solver flags this as a feasibility fail. |
| 3 | Maximum spanwise Mach is recorded: `max_mach = max(mach_hub, mach_mid, mach_tip)`. | If any span exceeds `Mach ≈ 1.3`, supersonic flow is present and shock losses apply. | High-Mach designs are real but require shock-loss modeling; Kacker-Okapuu extrapolation warnings alert the designer. |
| 4 | If `vortex_law` is not specified, `select_vortex_law()` tries free-vortex, exponential, and first-power; selects the law with lowest maximum Mach. | Each law produces a different hub-to-tip Mach distribution. Free-vortex typically has the flattest Mach; exponential is a compromise; first-power has the steepest gradient. | Automatic selection reduces peak Mach and helps avoid shock; designer can override by specifying `vortex_law` in JSON. |
| 5 | Plots show hub/mid/tip Mach at all stations and reveal where the flow is transonic (0.9–1.0) or supersonic (>1.0). | Designer can see the radial variation and understand why a particular vortex law was chosen. | Transparency aids validation and informs decisions to increase speed, reduce flow coefficient, or select a different reaction. |

**Example outputs:**
- ✅ **Free-vortex selected:** Maximum Mach = 1.15, hub reaction = 0.30 → feasible and conservative.
- ⚠️ **Exponential selected:** Maximum Mach = 1.27, hub reaction = 0.05 → feasible but high-Mach, monitor shock losses.
- ❌ **All laws infeasible:** No law keeps hub reaction ≥ 0 for the specified design → flow coefficient or reaction must be increased/decreased.

---

## Workflow 4: Geometry Validation and Export

**When:** Solver reports feasible design; you need airfoil coordinates for CFD meshing or manufacturing drawings.

**What happens:** Each section (stator/rotor at hub/midspan/tip) is checked for geometric validity, then passing midspan sections are exported as CSV.

| Step | Action | What Happens | Why It Matters |
|------|--------|--------------|---|
| 1 | `geometry.py` constructs Bezier profile parameterization from stagger, camber, thickness, and axial chord. | 100 sample points per side + 30 trailing-edge arc samples are generated and scaled to physical dimensions. | Smooth outline with no sharp corners (except allowed sharp trailing edges). |
| 2 | `geometry_validation.validate_section()` checks all sampled outline points. | Verifies: closure (trailing edge reconnects), nonzero area, no self-intersection (polygon winding), finite values, and trailing-edge tangency for rounded edges. | A malformed outline fails validation; CSV export is blocked. |
| 3 | Pitch separation check: section outline is translated by one pitch (radial / blade_count), and the two outlines are tested for overlap or touching. | Returns pass/fail + minimum separation. Tolerance is 1e-9 relative to pitch. | Verifies blade count and spacing are compatible with section geometry. |
| 4 | If all checks pass, midspan section is exported to `stator_midspan.csv` and `rotor_midspan.csv`. | CSV format: two columns, `x/c` and `y/c`, using axial chord as the length unit. Physical scale and axial chord in meters are recorded in `report.json`. | CFD meshes can directly read the CSV; physical scale is in `report.json` for reconstruction. |
| 5 | Stator and rotor plots (PNG) show sampled outline, one-pitch-translated neighbor section, and camberline at hub/midspan/tip. | Designer can visually check that sections look realistic, throat is well-formed, and neighboring blades do not collide. | Visual inspection catches geometry errors before expensive CFD run. |

**Common failures:**
- **Self-intersection:** Section profile crosses itself → stagger or camber is unrealistic.
- **Pitch overlap:** Blades would collide → reduce blade count or increase annulus radius.
- **Nonzero-area check:** Profile is degenerate or completely malformed → Bezier parameters are invalid.

---

## Workflow 5: Feasibility and Hardware Constraints

**When:** Solver finishes; you need to decide if the design is acceptable or must be revised.

**What happens:** The solver explicitly checks all project constraints and reports pass/fail + quantitative values for each.

| Step | Action | What Happens | Why It Matters |
|------|--------|--------------|---|
| 1 | For each rotor, `blade_constraints.check_constraints()` is called. | Checks: mean blade speed ≤ 500 m/s, tip clearance = 1% height, rotor exit AN² ≤ 3.2e7 m²·rpm² (for each rotor in a multi-stage design). | These are hard limits from project requirements R03; exceeding them makes the design unacceptable. |
| 2 | Metal temperature must be ≤ 1250 K. Cooled stages size each row's coolant to hold the metal at that limit and check that the coolant supply pressure reaches the row-inlet total pressure. | The report lists each row's coolant flow, % of 30 kg/s, peak m* and supply pressure ratio. | Thermal feasibility is part of the cooled design; uncooled stages report cooling as not checked. |
| 3 | A `ConstraintResult` object is populated with per-constraint fields: `{"passed": bool, "value": float, "limit": float, "message": str}`. | Designer can see how close a design is to the limit: e.g., `{"passed": True, "value": 450, "limit": 500, "message": "Mean blade speed: 450 m/s <= 500 m/s"}`. | Clear pass/fail + margin helps guide iteration. |
| 4 | The `TurbineResult` object aggregates all constraint checks in a dict: `result.constraint_checks`. | If **any constraint fails**, `result.feasible = False` and an error message is set. | The solver does not guess or relax constraints; failing a constraint explicitly marks the design infeasible. |
| 5 | Runner outputs a summary to console and JSON: "✓ All constraints passed" or "✗ Constraint <name> failed: <reason>". | Designer knows immediately whether to review plots or adjust inputs. | Transparency prevents silent over-specification. |

**Example constraint-checking flow:**
```
Stage 1 rotor: mean speed = 450 m/s (< 500 ✓), AN² = 2.1e7 (< 3.2e7 ✓)
Stage 1 stator: n/a (stationary)
Stage 2 rotor: mean speed = 410 m/s (< 500 ✓), AN² = 2.9e7 (< 3.2e7 ✓)
Result: feasible = True ✓
```

---

## Common Iteration Patterns

| Goal | Adjust | Expected Effect |
|------|--------|-----------------|
| Reduce peak Mach (avoid shock) | Increase shaft speed, or decrease flow coefficient | Lower relative Mach; may hit AN² or tip-speed limit instead. |
| Reduce loading coefficient | Add a second stage and split work, or increase speed | Lower per-stage work; gentler pressure rise and lower loss. |
| Raise hub reaction (avoid negative hub reaction) | Decrease flow coefficient, or increase degree of reaction | More work at hub; spreads loading across span. |
| Fit within tip-speed limit | Decrease shaft speed, or use annulus with smaller tip radius | Trade-off: lower speed requires higher flow coefficient or more stages. |

---

**See also:** [business-logic.md](./business-logic.md) for decision rules; [data-flow.md](./data-flow.md) for internal data transformations.
