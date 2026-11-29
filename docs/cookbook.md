# Cookbook

**Three-tier guide to using the solver, organized by persona and task.**

---

## Tier 1: Quick Start (One-Liner per Persona)

### For Turbine Designers

```bash
# Design a single-stage turbine at target speed and pressure ratio
python src/Runner/main.py --config my_design.json --output ./results
```

Your `my_design.json`:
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
  "vortex_law": "exponential"
}
```

Then open `./results/stage_1/report.txt` to see the design summary.

### For Researchers

```python
from src.Helpers.turbine_solver import solve_turbine

result = solve_turbine({
    "num_stages": 1,
    "shaft_speed_rpm": 12790,
    # ... all config fields ...
})

if result.feasible:
    print(f"Feasible! Efficiency: {result.efficiency_tt:.3f}")
    for stage in result.stages:
        print(f"Stage {stage.stage_index}: Mach at exit = {stage.outlet_mach:.2f}")
```

### For Analysts

```
1. Open ./results/stage_1/report.json in a text editor or JSON viewer
2. Check "feasible": true
3. Look at "efficiency_tt" (total-to-total) and "efficiency_ts" (total-to-static)
4. Under "stages", find "(1, 2)" (stator exit/rotor inlet) and check rotor inlet Mach
5. Find "(1, 3)" (rotor exit) and check if Mach > 1.0 (transonic design)
6. Under "constraint_checks", verify all constraints show "passed": true
7. Open ./results/stage_1/flow_triangles.png to visualize velocity diagrams
```

---

## Tier 2: Common Tasks

### Task: Explore Single-Stage Designs with Different Speeds

**Goal:** See how tip speed, loading, and efficiency change with speed.

```python
import json
from src.Helpers.turbine_solver import solve_turbine

speeds_rpm = [10000, 12790, 15000]
results_summary = []

for speed in speeds_rpm:
    config = {
        "num_stages": 1,
        "shaft_speed_rpm": speed,
        "inlet_total_pressure_pa": 2000000,
        "inlet_total_temperature_k": 1850,
        "outlet_static_pressure_pa": 487800,
        "main_flow_mass_kg_s": 30,
        "stage_work_splits": [1.0],
        "flow_coefficients": [0.8],
        "reaction_values": [0.27],
        "exit_flow_angles_deg": [70],
        "vortex_law": "exponential"
    }
    
    result = solve_turbine(config)
    
    if result.feasible:
        stage = result.stages[0]
        results_summary.append({
            "speed_rpm": speed,
            "efficiency": f"{result.efficiency_tt:.4f}",
            "exit_mach": f"{stage.outlet_mach:.2f}",
            "tip_speed_m_s": f"{stage.tip_speed_m_s:.1f}",
            "feasible": "✓"
        })
    else:
        results_summary.append({
            "speed_rpm": speed,
            "feasible": f"✗ {result.error_message}"
        })

# Print summary table
for row in results_summary:
    print(row)
```

**Expected outcome:** Feasible designs at all speeds (up to tip-speed limit ~500 m/s). Efficiency may improve slightly with speed (lower relative losses) until transonic effects dominate.

**Pitfall:** If design becomes infeasible at higher speed, check the error message: likely a constraint (tip speed, AN², or hub reaction). Adjust flow coefficient or reaction to relieve the constraint.

---

### Task: Compare One-Stage vs. Two-Stage Designs

**Goal:** Decide whether to split work into two stages.

```python
from src.Helpers.turbine_solver import solve_turbine
import json

# Single-stage baseline
config_1stage = {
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
    "vortex_law": "exponential"
}

# Two-stage with 60/40 work split
config_2stage = config_1stage.copy()
config_2stage.update({
    "num_stages": 2,
    "stage_work_splits": [0.6, 0.4],
    "flow_coefficients": [0.8, 0.8],
    "reaction_values": [0.27, 0.27],
    "exit_flow_angles_deg": [70, 70]
})

result_1 = solve_turbine(config_1stage)
result_2 = solve_turbine(config_2stage)

print("=== SINGLE-STAGE ===")
print(f"Feasible: {result_1.feasible}")
print(f"Efficiency (TT): {result_1.efficiency_tt:.4f}")
if result_1.stages:
    stage = result_1.stages[0]
    print(f"Exit Mach: {stage.outlet_mach:.2f}")
    print(f"Tip speed: {stage.tip_speed_m_s:.1f} m/s")
    print(f"Loading coefficient: {stage.loading_coefficient:.2f}")

print("\n=== TWO-STAGE ===")
print(f"Feasible: {result_2.feasible}")
print(f"Efficiency (TT): {result_2.efficiency_tt:.4f}")
if result_2.stages:
    for stage in result_2.stages:
        print(f"Stage {stage.stage_index}: Mach={stage.outlet_mach:.2f}, Tip speed={stage.tip_speed_m_s:.1f}")
```

**Expected outcome:** 
- Single-stage: Higher efficiency, but higher Mach (possible transonic shock) and higher loading coefficient.
- Two-stage: Slightly lower efficiency (more blade rows, more loss sources), but lower per-stage Mach and loading; better for durability.

**Comparison approach:** Compare the recorded Mach, loading, efficiency, power, and applicable constraints for actual one- and two-stage candidates. No fixed Mach or loading threshold determines stage count; consider the additional rows, cooling, weight, and length as trade-offs.

---

### Task: Check Geometry Validity Before CFD

**Goal:** Ensure exported airfoil coordinates are valid before spending CPU on meshing.

```bash
# After running solver
ls -la ./results/stage_1/

# Should see:
# - report.json (full results)
# - stator_midspan.csv (if geometry passed validation)
# - rotor_midspan.csv (if geometry passed validation)
# - blade_geometry.png (outline plot)
# - flow_triangles.png (velocity diagrams)
# - mach_distribution.png (Mach at all stations/spans)
```

**Visual inspection:**
1. Open `blade_geometry.png` and verify the outline looks realistic (smooth, no sharp corners except TE).
2. Check that one-pitch neighbor (shaded) does not collide with blade.
3. If CSV files are **missing**, geometry failed validation. Open `report.json` and search for `"geometry_validation"` to see why.

**Common failures:**
- **Self-intersection:** Outline crosses itself; indicates unrealistic stagger or camber.
  - *Fix:* Adjust inlet/exit metal angles in design; ask for Bezier parameter review.
- **Pitch overlap:** Blades would collide.
  - *Fix:* Reduce blade count or increase annulus radius.
- **Non-closure:** Trailing edge doesn't close.
  - *Fix:* Check throat width and stagger.

---

### Task: Interpret Feasibility Messages

**Goal:** Understand why a design is feasible or infeasible.

```python
from src.Helpers.turbine_solver import solve_turbine

result = solve_turbine(config)

if result.feasible:
    print("✓ Design is feasible!")
    print(f"  Efficiency: {result.efficiency_tt:.4f}")
    print("  Constraint checks:")
    for stage_idx, stage in enumerate(result.stages, 1):
        print(f"    Stage {stage_idx}:")
        for constraint_name, detail in stage.constraint_checks.items():
            status = "✓" if detail["passed"] else "✗"
            print(f"      {status} {constraint_name}: {detail['value']:.1f} / {detail['limit']:.1f}")
else:
    print(f"✗ Design is INFEASIBLE")
    print(f"  Reason: {result.error_message}")
    print("  Review and adjust:")
    print("    - Shaft speed (if tip-speed or AN² limit hit)")
    print("    - Flow coefficient (if hub reaction is negative)")
    print("    - Degree of reaction (if Mach is too high or loading unbalanced)")
    print("    - Number of stages (if single stage is too loaded)")
```

**Common infeasibility reasons:**
- **Tip speed > 500 m/s:** Too fast. Reduce speed or increase annulus radius.
- **AN² > 3.2e7:** Exit area too small or speed too high. Increase flow coefficient or reduce speed.
- **Hub reaction < 0:** Rotor underloaded at hub. Increase flow coefficient or decrease reaction.
- **Geometry validation failed:** Check outline plot and blade_geometry.png.

---

## Tier 3: Advanced Patterns

### Pattern: Parametric Study (Sweep Design Space)

**Goal:** Run many designs to build a lookup table (efficiency vs. speed, reaction, etc.).

```python
import json
import pandas as pd
from src.Helpers.turbine_solver import solve_turbine

# Define design space
speeds = [10000, 12000, 12790, 14000]
reactions = [0.20, 0.27, 0.35]
flow_coeffs = [0.70, 0.80, 0.90]

results = []

for speed in speeds:
    for reaction in reactions:
        for flow_coeff in flow_coeffs:
            config = {
                "num_stages": 1,
                "shaft_speed_rpm": speed,
                "inlet_total_pressure_pa": 2000000,
                "inlet_total_temperature_k": 1850,
                "outlet_static_pressure_pa": 487800,
                "main_flow_mass_kg_s": 30,
                "stage_work_splits": [1.0],
                "flow_coefficients": [flow_coeff],
                "reaction_values": [reaction],
                "exit_flow_angles_deg": [70],
                "vortex_law": "exponential"
            }
            
            try:
                result = solve_turbine(config)
                results.append({
                    "speed_rpm": speed,
                    "reaction": reaction,
                    "flow_coeff": flow_coeff,
                    "feasible": result.feasible,
                    "efficiency_tt": result.efficiency_tt if result.feasible else None,
                    "exit_mach": result.stages[0].outlet_mach if result.stages else None,
                    "error": result.error_message if not result.feasible else None
                })
            except Exception as e:
                results.append({
                    "speed_rpm": speed,
                    "reaction": reaction,
                    "flow_coeff": flow_coeff,
                    "feasible": False,
                    "error": str(e)
                })

# Convert to DataFrame for analysis
df = pd.DataFrame(results)
df_feasible = df[df["feasible"]]

print(f"\nFeasible designs: {len(df_feasible)} / {len(df)}")
print("\nTop 5 by efficiency:")
print(df_feasible.nlargest(5, "efficiency_tt")[["speed_rpm", "reaction", "flow_coeff", "efficiency_tt"]])

# Save for later review
df.to_csv("design_space_sweep.csv", index=False)
```

**Output:** CSV file with all candidate designs, their feasibility, and performance metrics. Useful for final design selection and trade-off analysis.

---

### Pattern: Custom Loss Analysis (Post-Processing)

**Goal:** Examine loss breakdown for a converged design.

```python
from src.Helpers.turbine_solver import solve_turbine
import json

result = solve_turbine(config)

# Load JSON report
with open("./results/stage_1/report.json") as f:
    report = json.load(f)

stage = report["stages"][0]

print("=== LOSS BREAKDOWN ===")
print(f"Stator:")
stator_losses = stage["losses"]["stator"]
for loss_type, loss_coeff in stator_losses.items():
    print(f"  {loss_type}: {loss_coeff:.5f}")

print(f"\nRotor:")
rotor_losses = stage["losses"]["rotor"]
for loss_type, loss_coeff in rotor_losses.items():
    print(f"  {loss_type}: {loss_coeff:.5f}")

print(f"\nTotal-to-total efficiency: {report['efficiency_tt']:.4f}")
print(f"Total-to-static efficiency: {report['efficiency_ts']:.4f}")

# Identify dominant loss source
all_losses = {**stator_losses, **rotor_losses}
dominant = max(all_losses.items(), key=lambda x: x[1])
print(f"\nDominant loss: {dominant[0]} ({dominant[1]:.5f})")
```

**Use case:** If efficiency is lower than expected, identify which loss component dominates (e.g., profile loss in transonic region, tip-clearance loss in rotor). Then adjust design to reduce that specific loss.

---

### Pattern: Vortex-Law Comparison (Advanced Radial Equilibrium)

**Goal:** Manually compare all three vortex laws to understand radial loading distribution.

```python
# (This requires direct import and would be used in advanced analysis notebooks)
from src.Pipeline.Radial.radial_equilibrium import radial_equilibrium, select_vortex_law

# After solving a stage, extract meanline state
meanline_state = result.stages[0].meanline_state  # (P, T, swirl, Mach)
design_radius = result.stages[0].design_radius   # (hub, tip)

# Try all three laws
for law_name in ["free-vortex", "exponential", "first-power"]:
    span_result = radial_equilibrium(meanline_state, design_radius, law_name)
    
    print(f"\n{law_name}:")
    print(f"  Hub Mach: {span_result.hub_mach:.2f}")
    print(f"  Mid Mach: {span_result.mid_mach:.2f}")
    print(f"  Tip Mach: {span_result.tip_mach:.2f}")
    print(f"  Hub reaction: {span_result.hub_reaction:.3f}")
    print(f"  Max Mach: {span_result.max_mach:.2f}")
```

**Analysis:** Compare Mach spreads and hub reaction across laws. Free-vortex may have zero work spread but high tip Mach; exponential is a compromise; first-power reduces tip loading at the cost of hub reaction.

---

**See also:** [workflows.md](./workflows.md) for step-by-step design workflows; [business-logic.md](./business-logic.md) for decision rules.
