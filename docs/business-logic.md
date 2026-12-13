# Business Logic

This document explains the design decision rules, feasibility criteria, and constraints that govern turbine design evaluation.

## TL;DR Rules

| ID | Rule | Code Location |
|----|----|---|
| BL-01 | Degree of reaction determines work split between stator and rotor: `work_rotor / work_total = reaction`. | `stage_solver.py`, `solve_stage()` |
| BL-02 | Flow coefficient `phi = C_x / U` must be in range 0.6–1.0; outside this range, the design is physically unrealistic. | `config_loader.py`, validation; `stage_solver.py`, continuity. |
| BL-03 | Mach number is computed from mass-flow continuity: `mdot = rho * C_x * A`. | `stage_solver.py`, `compute_mach_from_continuity()` |
| BL-04 | Radial equilibrium equation `dP/dr = rho * C_theta * d(C_theta)/dr` is solved at hub, midspan, tip. | `radial_equilibrium.py`, `solve_radial_equilibrium()` |
| BL-05 | Hub reaction must be non-negative: `reaction_hub >= 0`. Negative hub reaction indicates the rotor is not generating enough work at the hub. | `radial_equilibrium.py`, `check_hub_reaction()` |
| BL-06 | Vortex law (free-vortex, exponential, first-power) enforces how swirl C_theta varies with radius r. | `radial_equilibrium.py`, `apply_vortex_law()` |
| BL-07 | Kacker-Okapuu profile loss coefficient depends on inlet/exit metal angles, Mach (subsonic/transonic/supersonic regime), and Re. | `loss_calcs.py`, `KackerOkapuu.profile_loss()` |
| BL-08 | Secondary loss coefficient depends on blade aspect ratio and inlet conditions (Mach, Re). | `loss_calcs.py`, `KackerOkapuu.secondary_loss()` |
| BL-09 | Tip-clearance loss applies only to rotors and is proportional to clearance/chord and exit Mach. | `loss_calcs.py`, `KackerOkapuu.tipclearance_loss()` |
| BL-10 | Trailing-edge loss applies to stators and rotors based on throat geometry and exit Mach; supersonic flow increases loss. | `loss_calcs.py`, `KackerOkapuu.trailingedge_loss()` |
| BL-11 | Transonic shock loss is empirical: when exit Mach > 1.0, shock at trailing edge is estimated via shock-expansion theory. | `loss_calcs.py`, `KackerOkapuu.transonic_shock_loss()` |
| BL-12 | Feasibility requires: **all hardware constraints pass** (tip speed ≤ 500 m/s, AN² ≤ 3.2e7, hub reaction ≥ 0, geometry valid). | `blade_constraints.py`, `check_constraints()` |
| BL-13 | Solver convergence means all stages solve without raising exceptions and all state properties are real and finite. | `turbine_solver.py`, `solve_turbine()` exception handling. |
| BL-14 | Efficiency is total-to-total: `eta_tt = (h_01 - h_03) / (h_01 - h_03s)` with isentropic reference at actual exit pressure. | `stage_solver.py`, efficiency calculation. |
| BL-15 | Coolant accounting: total mass flow = main flow + sum(row coolants); coolant percentages reference original 30 kg/s. | `solve_meanline.py` (`StageCoolant`, `m_dot_2`, `m_dot_3`); `Pipeline/Cooling/cooling_demand.py`. |
| BL-16 | A cooled row's coolant holds its bulk metal at 1250 K (m* method with film cooling); its supply total pressure must reach the row-inlet total pressure the jets leave at. | `cooling_demand.py`; `stage_solver.py`, `cooling_constraints()`. |
| BL-17 | Cooled efficiency charges each coolant stream its own ideal expansion from the 750 K, 21 bar supply; the penalty compares the same design solved without coolant. | `solve_meanline.py`, `turbine_solver.py`; `Helpers/cooling_penalty.py`. |

---

## Feasibility and Constraint Hierarchy

A turbine design is **feasible** if and only if **all of the following are true:**

1. **Config is valid:** All required fields are present and types are correct. Arrays (`stage_work_splits`, etc.) sum/count correctly. Stage indices are contiguous starting at 1.

2. **Solver converges:** All stages solve without raising exceptions. All returned state properties are real and finite (no NaN, inf, negative pressures).

3. **Hardware constraints pass:**
   - **Tip speed:** Mean blade speed U = ω × r_mean ≤ 500 m/s for every rotor.
   - **Annular rotor:** Tip clearance = 1% of blade height; not independently tuned in this phase.
   - **AN² limit:** A × N² ≤ 3.2 × 10⁷ m² · rpm² for every rotor, where A = annulus area at rotor exit, N = shaft speed rpm.
   - **Hub reaction:** reaction_hub ≥ 0 for every rotor (computed via radial equilibrium).

   - **Coolant supply (cooled stages):** each row's coolant supply total pressure ≥ the row-inlet total pressure its jets leave at, in the row frame. Metal temperature is held at 1250 K by coolant sizing, and an m* above 2.8 is flagged, not rejected.

4. **Geometry is valid:** All sampled outlines pass closure, area, self-intersection, pitch separation, and tangency checks. Tolerances are strictly enforced.

5. **Properties are physical:** No negative pressures, no temperatures exceeding the vapor point, no imaginary Mach numbers.

**If any single criterion fails**, the entire design is marked infeasible and an error message is set. The solver does not apply relaxations or heuristic fixes; it reports exactly what failed so the designer can iterate.

---

## Loss Correlations and Applicability

Kacker-Okapuu (1982) loss model is applied to each blade row. The model splits losses into five components:

### Profile Loss (Incidence-Free)

**Formula:** `loss = C_p_base × (1 + delta_inc + delta_Ma)`

- **Base coefficient** depends on inlet/exit metal angles and throat/chord ratio, read from charts at Mach 0.2 (reference).
- **Incidence penalty** adds loss if inlet flow angle ≠ inlet metal angle. Zero incidence assumed in current design.
- **Mach number correction** raises loss for transonic (0.9–1.0) and supersonic (>1.0) exit Mach.

**Applicability warnings:**
- Chart valid for Mach 0.2–1.3. Extrapolation beyond this range logs a warning.
- Chart valid for Re > 100,000. Lower Re extrapolates with caution.
- Transonic/supersonic regime uses empirical Mach corrections; shock structure is not fully captured.

### Secondary Loss

**Formula:** `loss = C_s × (inlet_momentum_thickness / axial_chord) × (blade_height / axial_chord)`

- Depends on inlet boundary-layer thickness and blade aspect ratio.
- Higher aspect ratio reduces secondary loss (more geometric stiffness).

**Applicability:** Most reliable for 2D cascades; 3D effects not modeled. Span-averaged values may mask localized corner vortex intensities.

### Tip-Clearance Loss (Rotors Only)

**Formula:** `loss = C_tc × (clearance / chord) × (exit_mach)^2`

- Proportional to clearance and exit Mach squared; higher Mach amplifies tip-leakage vortex strength.
- Assumed 1% clearance/height; not independently tuned.

**Applicability:** Empirical fit; actual tip-clearance flow is 3D and unsteady. This is a time-averaged loss coefficient.

### Trailing-Edge Loss

**Formula:** `loss = C_te × (trailing_edge_thickness / throat) × (exit_mach)^2`

- Depends on trailing-edge geometry and exit Mach; similar to boundary-layer separation loss.

**Applicability:** Valid for sharp trailing edges; rounded edges interpolate. Supersonic trailing-edge shock loss is modeled separately (see below).

### Transonic/Supersonic Shock Loss

**When exit Mach > 1.0:**
- Shock is assumed at the trailing edge (or immediately downstream in a diverging rear passage).
- Shock loss is estimated via shock-expansion theory and empirical data: `loss_shock ≈ a × (M_exit - 1)^b` for typical geometries.

**Applicability warnings:**
- Chart valid for 1.0 < Mach < 1.3. Beyond 1.3, model is highly empirical and uncertain.
- Shock position (location on trailing edge, extent into rear passage) is not resolved; this is a spatially-averaged penalty.
- Three-dimensional shock-vortex interactions, boundary-layer separation, and unsteadiness are not captured by a single coefficient.

---

## Design Space, Outputs, and Constraints

The optimizer's default ranges are search settings, not physical feasibility limits: shaft speed 8,000–20,000 rpm, blade speed 350–500 m/s, stage radius ratio 1.0–1.15, degree of reaction 0–0.6, stator-exit angle 52–78°, rotor-exit angle −78 to −52°, and two-stage expansion share 0.3–0.7. They are configurable through `VariableBounds`.

- **Mean blade speed:** `U = ω × r`; the project hardware ceiling is 500 m/s. Rotor-exit `A N²` must also be ≤3.2×10⁷ m²·rpm² for each rotor.
- **Flow coefficient:** `φ = C_x / U` is calculated from the solved meanline and reported per stage. No hard φ range is imposed.
- **Loading coefficient:** `ψ = work_euler / U_mean²` is calculated and reported per stage. The project brief's loading coefficient around 2 is a reference for a highly loaded single stage, not a feasibility ceiling.
- **Reaction:** The optimizer searches its configured reaction range; feasibility separately requires nonnegative hub reaction.
- **Radii:** The optimizer derives mean radii from shaft speed, blade speed, and each stage's radius ratio; it does not apply independent absolute-radius limits.
- **Two-stage allocation:** `expansion_shares` allocate the overall isentropic enthalpy drop. Actual `work_shares` are calculated from solved stage work and may differ.
- **Exit flow:** Mach and swirl are reported. Optional absolute exit Mach and swirl ceilings are disabled by default; no universal thresholds are assumed.
- **Other checks:** Kacker–Okapuu chart extrapolation and the first-rotor AMBRA rig hub-to-tip range (0.70–0.94) are evaluated separately from optimizer search bounds. The AMBRA range is a rig-matching criterion, not a universal turbine hardware limit. Cooled stages add a coolant supply-pressure check for each row; metal temperature is held at 1250 K by coolant sizing.

### Mach Regimes

| Regime | Mach | Behavior | Design Consequence |
|--------|------|----------|---|
| Subsonic | < 0.9 | Attached flow, stable. | Straightforward loss model; no shock. |
| Transonic | 0.9–1.0 | Weak shock, possibly attached. | Losses rise sharply; shock model applies. |
| Supersonic | > 1.0 | Attached shock or separated flow. | High loss; Kacker-Okapuu extrapolates with warnings. |

---

## Radial Equilibrium and Vortex Laws

**Free-vortex law** (`n = -1`): Tangential velocity × radius = constant. Swirl from hub to tip is steepest.
- **Advantage:** Zero work spread hub-to-tip; simple, well-understood.
- **Disadvantage:** Hub and tip Mach can differ significantly; tip may be underloaded.

**Exponential law** (`n = 0`): Used as a compromise between free-vortex and constant-flow-angle.
- **Advantage:** Moderate hub-to-tip Mach spread; common in modern designs.
- **Disadvantage:** Requires numerical solve; slightly more complex.

**First-power law** (`n = 1`): Tangential velocity increases linearly with radius. Swirl gradient is gentler than free-vortex.
- **Advantage:** May reduce tip Mach compared to free-vortex.
- **Disadvantage:** Hub work is reduced; possible negative hub reaction.

**Selection criterion:** Solver automatically picks the law that minimizes maximum spanwise Mach, then checks hub reaction feasibility. Designer can override by specifying `vortex_law` in JSON.

---

## Dangerous Misuse Patterns

| Pitfall | Why It's Dangerous | How to Avoid |
|---------|-----------------|---|
| **Accepting converged design without checking `feasible` flag** | Solver may converge but violate hardware constraints. Feasibility is explicit; never assume convergence = acceptable design. | Always check `result.feasible` and inspect `result.constraint_checks`. Review plots and loss model warnings. |
| **Leaving vortex-law selection implicit** | Interactive mode (default law selection) does not work in non-interactive/batch runs. Design silently falls back to free-vortex or raises an error. | Explicitly specify `vortex_law` in JSON config. Run with `--verbose` to see which law was chosen. |
| **Ignoring geometry validation failures** | Bad geometry still produces a JSON report with numbers, but CSV export is blocked. Designer might attempt CFD meshing on a malformed outline. | Check that `report.json` lists "geometry_validation: passed"; ensure midspan CSV files exist. Run validation plots to visually inspect. |
| **Over-extrapolating loss charts** | Kacker-Okapuu is empirical. Applying it far outside its test envelope (e.g., Mach > 1.3, Re < 50k) gives unreliable losses and inflated efficiency claims. | Watch for extrapolation warnings in `report.txt`. Compare to experimental data or CFD for designs in transonic/supersonic regimes. Document model limitations in final report. |
| **Misinterpreting stage-qualified station IDs** | JSON keys like `"(1, 2)"` and `"(2, 1)"` can be confused. Station (1, 2) is stage 1 stator exit / stage 1 rotor inlet; station (2, 1) is stage 2 inlet, not stage 1. | Reference [DESIGN_CONVENTIONS.md](../DESIGN_CONVENTIONS.md) station numbering. Print JSON and verify outlet of stage 1 connects to inlet of stage 2. |
| **Modifying legacy solver variables without updating adapters** | Existing meanline solver uses `v` for absolute velocity and pressures in bar. New solver uses `C`, `W` and Pa. Mixing them without explicit conversion causes silent errors. | Use converter functions at module boundaries. Add explicit unit checks in tests. Never mix legacy and new naming in the same calculation. |

---

**See also:** [workflows.md](./workflows.md) for decision workflow; [data-flow.md](./data-flow.md) for data transformations.
