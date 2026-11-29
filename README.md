# HP Turbine Project

**Modular, transonic axial-turbine design and analysis.** This tool evaluates one- or two-stage turbine designs from meanline aerodynamics through blade geometry, loss prediction, radial equilibrium, and performance metrics—validating against hardware constraints, exporting geometry coordinates, and generating design reports.

```
INPUT: Design parameters (speed, work split, cooling, flow angles)
  ↓
MEANLINE SOLVE: Stage-by-stage fluid mechanics, pressure rise, Mach
  ↓
RADIAL EQUILIBRIUM: Hub-to-tip spanwise states and blade-row geometry
  ↓
BLADE GEOMETRY: Profile sections, throat, stagger, Kacker-Okapuu losses
  ↓
CONSTRAINTS: Hardware feasibility (tip speed, metal temperature, AN²)
  ↓
OUTPUT: Performance report, flow triangles, geometry plots, CSV profiles
```

## Who Uses This

| Persona | Use Pattern | Example |
|---------|-------------|---------|
| **Turbine designer** | Load JSON config → run CLI → review reports and plots to iterate on speed, work split, reaction, cooling. | `python src/Runner/main.py --config my_design.json` to explore a one-stage baseline. |
| **Researcher** | Import solver modules (`turbine_solver`, `loss_calcs`, `radial_equilibrium`) into analysis scripts or Jupyter notebooks. | Use `StageSolver` to compare vortex laws or test a new loss correlation. |
| **Analyst** | Review generated JSON/CSV results and plots to validate aerodynamic choices and understand Mach, efficiency, and geometric constraints. | Examine meanline Mach distribution and check that hub reaction is non-negative. |

## Get Started

### Install

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.8+. Main dependencies: NumPy, SciPy, CoolProp (air properties), Matplotlib.

### Quick Start

1. **Write a design config** (JSON):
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

2. **Run the solver:**
   ```bash
   python src/Runner/main.py --config my_design.json --output ./results
   ```

3. **Inspect outputs:**
   - `./results/stage_1/report.txt` — text summary of meanline, geometry, losses
   - `./results/stage_1/report.json` — full structured results
   - `./results/stage_1/stator_midspan.csv` — airfoil coordinates (x/c, y/c)
   - `./results/stage_1/flow_triangles.png` — velocity diagrams

## Public Solver API

| Symbol | Purpose |
|--------|---------|
| [`solve_turbine(config)`](./docs/modules.md#solve_turbine) | Main entry point: validates config, solves stages in sequence, applies hardware checks, returns `TurbineResult` with feasibility and results. |
| [`StageDesign`](./docs/modules.md#stagedesign) | Input model: stage index, speed, work, flow/reaction/metal angles, annulus geometry. Use to build design before solving. |
| [`TurbineDesign`](./docs/modules.md#turbinedesign) | Multi-stage container: list of `StageDesign`, inlet/outlet pressures, main flow, coolant setup. |
| [`TurbineResult`](./docs/modules.md#turbineresult) | Solver output: stages solved, feasibility flag, constraint checks, error messages if failed. |
| [`radial_equilibrium(...)`](./docs/modules.md#radial_equilibrium) | Compute hub/midspan/tip spanwise states from meanline swirl and pressure using selected vortex law. |
| [`KackerOkapuu`](./docs/modules.md#kackerokapuu) | Loss model: profile, secondary, trailing-edge, tip-clearance, transonic/shock losses for stators and rotors. |

For detailed API signatures and examples, see [modules.md](./docs/modules.md) and [cookbook.md](./docs/cookbook.md).

## Configuration & Environment

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `num_stages` | Yes | — | Integer 1 or 2. |
| `shaft_speed_rpm` | Yes | — | Rotor speed in rpm. Converted internally to rad/s. |
| `inlet_total_pressure_pa` | Yes | — | Turbine inlet total pressure in Pa. Convert 20 bar = 2,000,000 Pa. |
| `inlet_total_temperature_k` | Yes | — | Turbine inlet total temperature in K. |
| `outlet_static_pressure_pa` | Yes | — | Turbine outlet static pressure (Pa). Defines pressure ratio with inlet. |
| `main_flow_mass_kg_s` | Yes | — | Main-flow mass rate in kg/s. Coolant percentages reference this base value. |
| `stage_work_splits` | Yes | — | Array of floats summing to 1.0 (e.g., `[1.0]` for single stage, `[0.6, 0.4]` for two stages). |
| `flow_coefficients` | Yes | — | Dimensionless flow coefficient per stage (axial velocity / blade speed). Typical range 0.6–0.9. |
| `reaction_values` | Yes | — | Degree of reaction per stage (0–1). Determines work split between stator and rotor. |
| `exit_flow_angles_deg` | Yes | — | Stator exit (rotor inlet) flow angle in degrees for each stage. Typical 60–80 for transonic designs. |
| `vortex_law` | Yes | — | String: `"free-vortex"`, `"exponential"`, or `"first-power"`. Must be specified; no interactive mode in batch runs. |
| `coolant_total_temperature_k` | No | 750 | Compressor-delivery coolant temperature. |
| `coolant_total_pressure_pa` | No | 2100000 | Coolant inlet pressure (21 bar). |
| `hub_to_tip_ratio` | No | Computed | Hub-to-tip radius ratio. If omitted, solver derives it from annulus constraints. |
| `MPLBACKEND` | No | — | Environment variable. Set to `Agg` for headless (non-display) plot generation on servers. |

## Documentation

| File | Topic |
|------|-------|
| [architecture.md](./docs/architecture.md) | Solver layers, component map, pipeline flowchart, sequence diagrams. |
| [workflows.md](./docs/workflows.md) | Step-by-step critical workflows: single-stage solve, two-stage design, radial-equilibrium branch selection. |
| [business-logic.md](./docs/business-logic.md) | Decision rules: feasibility criteria, hardware constraints, loss applicability. |
| [data-flow.md](./docs/data-flow.md) | Data flow: config parsing → stage solving → loss calc → report generation. |
| [modules.md](./docs/modules.md) | Module-by-module breakdown: responsibilities, key exports, dependencies. |
| [cookbook.md](./docs/cookbook.md) | Usage recipes: quick-start by persona, common tasks, advanced patterns. |
| [faq.md](./docs/faq.md) | Common questions and troubleshooting: geometry validation, convergence, feasibility. |

## Development

### Setup

```bash
# Clone and install
git clone https://github.com/charliecharliez/HP-Turbine-Project.git
cd HP-Turbine-Project
python -m pip install -r requirements.txt
```

### Test

```bash
python -m unittest discover -s tests -v
```

Runs all test modules in `/tests/`. Current coverage: model validation, solver physics, loss correlations, radial equilibrium, hardware checks, runner/config behavior, reporting, and geometry export validation.

### Run Examples

**Single-stage meanline:**
```bash
python src/Runner/run_meanline.py --config examples/single_stage.json --output ./results
```

**Two-stage with radial equilibrium:**
```bash
python src/Runner/main.py --config examples/two_stage.json --output ./results
```

**Solver as a module:**
```python
from src.Helpers.turbine_solver import solve_turbine

config = {
    "num_stages": 1,
    "shaft_speed_rpm": 12790,
    # ... other fields
}
result = solve_turbine(config)
if result.feasible:
    print("Design is feasible!")
else:
    print(f"Failed: {result.error_message}")
```

### Code Style

- **Type annotations** required for all function arguments and returns.
- **No explanatory comments** on logic; well-written code should read like natural language.
- Comments acceptable only for: dimensions/units, section dividers, or clarification of variable intent when naming alone is insufficient.
- Docstrings should be 1–2 lines maximum.

For full conventions, see [DESIGN_CONVENTIONS.md](./DESIGN_CONVENTIONS.md).

## Authoritative References

- **Project instructions:** [Project Instructions Email.pdf](./Project%20Instructions%20Email.pdf) — engineering requirements, boundary conditions, design constraints.
- **Turbine-design conventions:** [docs/design-conventions.md](./docs/design-conventions.md) — station numbering, unit suffixes, frame definitions, blade-row assumptions.
- **Requirements traceability:** [docs/project-requirements.md](./docs/project-requirements.md) — requirement IDs, verification evidence, roadmap tasks.
- **Operational notes:** [docs/running.md](./docs/running.md) — CLI usage, schema version, plot features, troubleshooting.
- **Verification checklist:** [docs/verification.md](./docs/verification.md) — validation procedures and acceptance criteria.
- **Project roadmap:** [docs/project-roadmap.md](./docs/project-roadmap.md) — planned work, milestones, and task breakdown.

---

**Questions?** See [faq.md](./docs/faq.md) or check the [workflows](./docs/workflows.md) for detailed examples.
