# FAQ

Answers to common questions and troubleshooting guide.

---

## Design and Configuration

### Q: What does "degree of reaction" mean, and what values should I use?

**Short answer:** Degree of reaction is the fraction of work done by the rotor (vs. stator). Values 0.2–0.4 are typical; higher values (rotor-dominant) reduce stator exit Mach and shock risk.

**Detail:**
- **Reaction = 0** (impulse): all work in stator; rotor is a simple deflector. Stator exit Mach is very high (risk of shock loss). Rarely used in modern designs.
- **Reaction = 0.5** (Parsons): equal work split between stator and rotor. Mid-range loading.
- **Reaction = 0.27** (project default): rotor does slightly more work. Balances stator shock risk and rotor loading.

**Example:** For a 1800 J/kg stage:
- Reaction 0.27 → stator work = 1314 J/kg, rotor work = 486 J/kg → rotor outlet pressure is lower than stator outlet, reducing rotor inlet Mach.

**How to adjust:** If rotor inlet Mach (station 2) is too high, increase reaction (more work in rotor); if stator exit Mach is too high, decrease reaction (shift work to rotor).

---

### Q: What is "flow coefficient" and what range is realistic?

**Short answer:** Flow coefficient φ = C_x / U (axial velocity / blade speed). Typical range 0.6–0.9. Below 0.6 → annulus becomes huge; above 0.9 → compressibility and choking effects.

**Detail:**
From continuity: `mdot = rho × C_x × A`. Given mdot and rho, higher C_x means smaller annulus area, which requires lower blade speed U. So:
- **Higher φ (e.g., 0.9):** Compact machine, but Mach approaches 1.0 at stator exit (choking risk).
- **Lower φ (e.g., 0.6):** Large annulus, subsonic flow, but heavier and longer.
- **Typical:** 0.75–0.85 for high-speed turbines.

**How to adjust:** If Mach is too high, **reduce** φ (slower blade speed, larger annulus). If annulus is too large, **increase** φ.

---

### Q: How do I specify the turbine inlet and outlet conditions?

**Configuration fields:**
```json
{
  "inlet_total_pressure_pa": 2000000,          // 20 bar in Pa
  "inlet_total_temperature_k": 1850,           // K (absolute)
  "outlet_static_pressure_pa": 487800,         // 4.878 bar; defines pressure ratio
  "main_flow_mass_kg_s": 30                    // kg/s
}
```

**Interpretation:**
- Turbine inlet = station (1, 1): P_01 = 2000000 Pa, T_01 = 1850 K.
- Turbine outlet = station (num_stages, 3): P_3 (static) = 487800 Pa.
- Pressure ratio = P_01 / P_3 = 2000000 / 487800 ≈ 4.1 (project requirement).
- Outlet pressure is **static** (not total); why? Because work extraction stops at the exit plane, and kinetic energy in the exit jet is not recovered (unless there's a diffuser downstream).

**Unit conversion reminders:**
- 1 bar = 100,000 Pa
- Temperatures must be in Kelvin (K = °C + 273.15)
- Pressures in solver use Pa internally; convert from bar at input

---

## Feasibility and Constraints

### Q: My design is infeasible because "hub reaction < 0". What does that mean?

**Short answer:** The rotor is not generating enough work at the hub to satisfy the degree of reaction you specified. Increase flow coefficient or decrease reaction.

**Detail:**
Hub reaction is computed from radial equilibrium. If the rotor's hub section ends up with less work than expected (or negative work, i.e., the rotor is acting like a compressor at the hub), hub reaction becomes negative. This is physically problematic:
- Negative reaction = hub boundary layer separated or reversed.
- Modern turbine designs avoid this.

**Fix options (in order of ease):**
1. **Increase flow coefficient:** From 0.8 to 0.85. Increases axial velocity, loading spreads radially more evenly.
2. **Decrease degree of reaction:** From 0.27 to 0.20. Shifts more work to the stator, reducing rotor hub load.
3. **Add a second stage:** Split work; each stage gets lower loading and may avoid hub issues.
4. **Reduce speed:** Lower blade speed U can reduce rotor loading.

---

### Q: "Tip speed > 500 m/s" — why is this a limit, and what can I do?

**Short answer:** 500 m/s is a structural/material limit from project requirement R03. Faster tips → higher centrifugal stress and risk of blade failure. Reduce speed or increase annulus radius.

**Detail:**
Tip speed U_tip = ω × r_tip. If your design hits this limit:
- **Material/structural:** Faster blades experience higher centrifugal forces (∝ ω² × r²). At 500 m/s, stress is near the limit for high-temperature alloys.
- **Vibrational:** Faster rotors have higher natural frequencies; risk of resonance with passing-vane wakes.

**Fix options:**
1. **Reduce speed:** From 12790 rpm to 11000 rpm (e.g.). Increases annulus radius needed but lowers centrifugal loads.
2. **Increase annulus radius (or hub-to-tip ratio):** Larger machine, but can maintain speed within limits.
3. **Reduce flow coefficient:** Smaller annulus, but this may force higher speed for the same work.

---

### Q: "AN² > 3.2e7 m² · rpm²" — what is this and why does it matter?

**Short answer:** AN² is a surge/flutter limit. High AN² → higher Mach at the rotor exit and risk of sonic choking or flutter. Reduce speed, increase annulus area, or reduce work per stage.

**Detail:**
Choking occurs when local sonic conditions are reached at the exit. The AN² parameter correlates with rotor-exit Mach; empirically, AN² > 3.2e7 pushes exit Mach beyond safe limits (risk of shock-cell instability, flutter).

**Fix options:**
1. **Reduce speed:** More direct fix.
2. **Increase annulus area:** Larger machine, lower exit velocity.
3. **Split into two stages:** Each stage has lower exit Mach; more blade rows but smaller AN² per rotor.

---

## Geometry and Validation

### Q: Geometry validation failed — what do I check?

**Common failures and fixes:**

| Failure | Cause | Fix |
|---------|-------|-----|
| **Self-intersection** | Blade profile crosses itself | Stagger or camber unrealistic; adjust inlet/exit metal angles. Try smaller camber. |
| **Pitch overlap** | Blades collide at pitch separation | Reduce blade count (fewer blades per stage) or increase annulus radius. |
| **Non-closure** | Trailing edge doesn't connect | Throat width is degenerate; check that exit metal angle makes sense. |
| **Zero area** | Outline is degenerate or flat | Chord is too short or thickness too small; check Bezier params. |

**Debugging steps:**
1. Open `./results/stage_N/blade_geometry.png` and visually inspect. If the outline looks wrong (sharp kink, twisted, etc.), the problem is likely in stagger or metal angles.
2. Open `./results/stage_N/report.json` and find `"geometry_validation"` → `"failures"` array. It lists exactly which check(s) failed and at which span (hub, mid, tip).
3. Try plotting with higher resolution (ask for 200 samples per side instead of 100) to catch subtle issues.
4. If metal angles are the problem, adjust `inlet_metal_angle` or `exit_metal_angle` and re-run.

---

## Mach, Efficiency, and Loss

### Q: My design has exit Mach > 1.0. Is that bad?

**Short answer:** No. Transonic designs (0.9 < Mach < 1.3) are common and can be very efficient if losses are managed. Watch for shock loss warnings.

**Detail:**
- **Subsonic (Mach < 0.9):** Attached flow, low loss, but bulky machine (large annulus).
- **Transonic (0.9 < Mach < 1.0):** Weak shock at blade surface; loss rises sharply, but Mach-critical blade design. Project expects transonic designs.
- **Supersonic (Mach > 1.0):** Attached shock at trailing edge or in rear passage; high loss, but compact machine.

**Kacker-Okapuu application:** When Mach > 1.0, transonic/shock loss model applies. Solver logs a warning: *"Shock loss model extrapolating beyond chart; use with caution."* This is expected for transonic designs; just ensure your report documents the model limitations.

**Best practice:** Design with 0.9 < Mach < 1.2 (design for transonic, avoid supersonic). Then validate with CFD.

---

### Q: Why is my efficiency lower than I expected?

**Common reasons:**

| Reason | Evidence | Fix |
|--------|----------|-----|
| **High loss in one component** | Check loss breakdown in `report.json`; e.g., profile loss >> secondary | Reduce stagger or change metal angles to reduce incidence. |
| **Transonic shock loss** | Mach > 1.0 and shock loss is non-negligible | Reduce blade speed or increase flow coefficient (lower exit Mach). |
| **High secondary loss** | Secondary loss is large | Reduce blade aspect ratio (more height, less chord) or reduce Mach. |
| **Tip-clearance loss** | Rotor tip-clearance loss is significant | At 1% clearance, this is unavoidable; verify rotor design is high-speed. |
| **Model extrapolation** | Kacker-Okapuu extrapolation warnings in `report.txt` | Loss model is uncertain; compare to CFD or experimental data. |

**To investigate:** Parse `report.json`, extract loss breakdown for stator and rotor, and identify the largest coefficient. Then adjust design to target that specific loss.

---

### Q: What's the difference between total-to-total and total-to-static efficiency?

**Short answer:**
- **Total-to-total (η_TT):** Actual work output / isentropic work (measured at same exit pressure). Accounts for all losses.
- **Total-to-static (η_TS):** Actual work / isentropic work at exit **static** pressure. Assumes kinetic energy in exit jet is wasted.

**Formula:**
- η_TT = (h_01 - h_03) / (h_01 - h_03s), where h_03s is isentropic at P_03 (static).
- η_TS = (h_01 - h_03) / (h_01 - h_3s), where h_3s is isentropic at P_3 (static).

**In practice:**
- **Report both.** η_TT is higher (doesn't penalize kinetic energy). η_TS is more conservative (assumes no diffuser recovery).
- **For design:** Use η_TS if the turbine feeds a compressor or has no diffuser. Use η_TT if there's a diffuser downstream that recovers kinetic energy.

---

## Solver Behavior and Errors

### Q: Solver fails with "NaN" or "Inf" in state properties. What went wrong?

**Common causes:**

| Cause | Symptom | Fix |
|-------|---------|-----|
| **Pressure too low** | Outlet pressure is negative or below atmospheric | Increase outlet static pressure (less pressure drop). Check that pressure ratio is realistic. |
| **Temperature too low** | Computed outlet temperature < 273 K | Work is too large for the mass flow; design is over-constrained. Reduce work share or increase mass flow. |
| **Mach > 1.5** | Computed Mach far exceeds physical limits | Flow coefficient is too high or pressure drop is too severe. Reduce flow coefficient. |
| **CoolProp query fails** | Properties at given P, T cannot be computed | P or T is outside air's valid range. Check units (Pa, not bar; K, not C). |

**Debug steps:**
1. Add `--verbose` flag to runner: `python src/Runner/main.py --config config.json --verbose`.
2. Solver will print intermediate state values as it solves each stage.
3. Identify at which stage/station the value becomes NaN or Inf.
4. Review config: are inlet pressure, flow, and speed reasonable?

---

### Q: Solver runs but reports "converged but infeasible". What's the difference?

**Short answer:** Solver completed math successfully, but the design violates a constraint (speed, AN², hub reaction, geometry). Check `result.error_message` for details.

**Detail:**
- **Converged:** All stages solved numerically without raising exceptions.
- **Feasible:** Converged AND all hardware constraints pass AND geometry is valid.

A design can be converged but infeasible if any constraint fails. This is intentional: solver reports exactly what failed, so you can iterate intelligently.

**Example:** Solver converges with tip speed = 510 m/s (> 500 m/s limit). Result is converged but infeasible. Error: "Constraint tip_speed_m_s failed: 510.5 > 500".

---

## Vortex Laws and Radial Equilibrium

### Q: When should I use "exponential" vs. "free-vortex" vs. "first-power"?

**Short answer:** Let the solver choose (`vortex_law` unspecified or `"auto"`). If forced to choose:
- **Free-vortex:** Simplest; zero work spread hub-to-tip. Use for conservative designs.
- **Exponential:** Best compromise; moderate Mach spread, commonly used. **Default choice.**
- **First-power:** Aggressive; minimal tip Mach, but may push hub negative. Avoid unless hub is well-designed.

**Decision logic (from solver):**
Solver tries all three and selects the one with the **lowest maximum spanwise Mach**. This avoids shock losses. Hub reaction must be ≥ 0 for all candidates; if any law violates this, design is infeasible.

---

### Q: "Radial equilibrium failed to converge." What does that mean?

**Short answer:** Solver tried to find spanwise pressure distribution but equations didn't converge numerically. Usually indicates a poorly-specified design (unrealistic Mach, negative pressures, etc.).

**Fix:**
1. Check that meanline result is realistic (positive pressures, Mach < 1.5).
2. Try a different vortex law manually (or let solver auto-select).
3. Adjust flow coefficient or reaction to bring Mach into normal range (0.3–1.2).

---

## Miscellaneous

### Q: Can I extend the solver with my own loss model or radial-equilibrium method?

**Short answer:** Yes, but requires code changes. The solver is modular; you can:
1. Create a new loss correlation class (inherit from or mimic `KackerOkapuu`).
2. Add a new vortex-law option in `radial_equilibrium.py`.
3. Inject your custom module into the solver call.

**Example:**
```python
from src.Helpers.turbine_solver import solve_turbine

# Monkey-patch or inject custom loss model
import my_loss_model
# ... (configure and call solver with custom loss logic)
```

For robust integration, propose a PR with tests and documentation.

---

### Q: How do I run a batch of designs overnight without monitoring?

**Approach:**

```bash
# Create a JSON file with many designs (array)
# designs.json:
[
  { "num_stages": 1, "shaft_speed_rpm": 10000, ... },
  { "num_stages": 1, "shaft_speed_rpm": 12790, ... },
  ...
]

# Write a Python loop script (batch.py)
import json
from src.Helpers.turbine_solver import solve_turbine

with open("designs.json") as f:
    designs = json.load(f)

results = []
for i, config in enumerate(designs):
    print(f"Running design {i+1}/{len(designs)}...")
    result = solve_turbine(config)
    results.append({
        "config_index": i,
        "feasible": result.feasible,
        "efficiency_tt": result.efficiency_tt if result.feasible else None,
        "error": result.error_message
    })

# Save results
import pandas as pd
pd.DataFrame(results).to_csv("batch_results.csv")
print("Batch complete!")
```

Then run in background:
```bash
nohup python batch.py > batch.log 2>&1 &
```

---

**Still have questions?** Check [workflows.md](./workflows.md) for step-by-step examples, or [business-logic.md](./business-logic.md) for design rules.
