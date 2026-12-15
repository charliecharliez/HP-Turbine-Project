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
CONSTRAINTS: Current stage and first-rotor hub-to-tip checks
  ↓
OUTPUT: Run record, performance reports, flow triangles, geometry exports
```

The selected single-stage design is cooled: each row's coolant is sized to hold the metal at 1250 K (m* method with film cooling), its mixing loss and heat pickup feed back into the meanline, and each run reports the cooled-against-uncooled penalty.

## Who Uses This

| Persona | Use Pattern | Example |
|---------|-------------|---------|
| **Turbine designer** | Load JSON config → run CLI → review reports and plots to iterate on speed, work split, reaction, cooling. | `python src/Runner/main.py --config my_design.json` to explore a one-stage baseline. |
| **Browser-based designer** | Edit one- or two-stage inputs in the Dash UI, run calculations in the background, and review saved reports and geometry plots. | Start the UI at `http://127.0.0.1:8051`, then select **Run design**. |
| **Researcher** | Import solver modules (`turbine_solver`, `loss_calcs`, `radial_equilibrium`) into analysis scripts or Jupyter notebooks. | Use `StageSolver` to compare vortex laws or test a new loss correlation. |
| **Analyst** | Review generated JSON/CSV results and plots to validate aerodynamic choices and understand Mach, efficiency, and geometric constraints. | Examine meanline Mach distribution and check that hub reaction is non-negative. |

## Get Started

### Install

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.8+. Main dependencies: NumPy, SciPy, CoolProp (air properties), Matplotlib, Dash, and Plotly.

### Quick Start

1. **Write a design config** (JSON):
   ```json
   {
     "stage_count": 1,
     "stages": [
       {
         "degree_of_reaction": 0.27,
         "shaft_speed_rpm": 12790,
         "radius_2_m": 0.3732,
         "radius_3_m": 0.3733,
         "stator_exit_angle_deg": 70,
         "rotor_exit_metal_angle_deg": -70,
         "vortex_law": "exponential"
       }
     ]
   }
   ```

2. **Run the solver:**
   ```bash
   python src/Runner/main.py --config my_design.json --output-directory ./results
   ```

3. **Inspect outputs:**
   - `./results/turbine_run_record.json` — effective inputs, assumptions, warnings, convergence, feasibility, and report paths
   - `./results/turbine_report.json` — detailed stage and station results
   - `./results/turbine_report.csv` — stage-qualified station profiles
   - `./results/stage_1_stator_midspan.csv` — exported airfoil coordinates

### Launch the Browser UI

```bash
python src/UI/app.py
```

Open `http://127.0.0.1:8051` in a browser. The UI provides:

- One- or two-stage design inputs with a separate vortex law for each stage.
- Background design runs with statuses, progress, warnings, checked constraints, and downloadable JSON/CSV/PNG artifacts.
- Saved-run selection and side-by-side comparison of design reports.
- Optional single-stage parameter sweeps and total-to-static efficiency, total-to-total efficiency, power, or total-to-static efficiency–power Pareto optimization.
- Linked midspan airfoil editors for the selected design or optimization candidate, followed by an edited-design rerun and CFD.

The UI stores each run under `runs/ui/<run-id>/`. For input fields and result behavior, see [Running and recording the prototype](./docs/running.md).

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

The full turbine runner accepts `stage_count`, per-stage inputs in `stages`, and optional `expansion_shares`. Each stage needs an explicit `vortex_law` in noninteractive runs; supported values are `free_vortex`, `exponential`, and `first_power`. See [Running and recording the prototype](./docs/running.md) for the complete schema, defaults, and output/status semantics. For headless plot generation, set `MPLBACKEND=Agg`.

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

Runs all test modules in `/tests/`, including the browser-interface tests in `tests/test_ui.py`. Current coverage: model validation, solver physics, loss correlations, radial equilibrium, hardware checks, runner/config behavior, reporting, geometry export validation, and the UI job and workflow handling.

### Run Examples

**Browser interface:**
```bash
python src/UI/app.py
```

Then open `http://127.0.0.1:8051`.

**Focused UI tests:**
```bash
python -m unittest discover -s tests -p test_ui.py -v
```

**Single-stage meanline:**
```bash
python src/Runner/run_meanline.py --config examples/single_stage.json --output ./results/single_stage_meanline.json
```

**Two-stage with radial equilibrium:**
```bash
python src/Runner/main.py --config examples/two_stage.json --output-directory ./results
```

**Solver as a module:**
```python
import sys
sys.path.insert(0, "src")

from Helpers.stage_solver import StageDesign
from Helpers.turbine_solver import TurbineDesign, solve_turbine
from Pipeline.RadialEquilibrium.radial_equilibrium_solver import EXPONENTIAL

design = TurbineDesign(stages=(StageDesign(vortex_exponent=EXPONENTIAL),))
solution = solve_turbine(design)
if solution.feasible:
    print("Design passes the implemented checks.")
else:
    print("Design is infeasible or did not converge.")
```

### Code Style

- **Type annotations** required for all function arguments and returns.
- **No explanatory comments** on logic; well-written code should read like natural language.
- Comments acceptable only for: dimensions/units, section dividers, or clarification of variable intent when naming alone is insufficient.
- Docstrings should be 1–2 lines maximum.

For full conventions, see [DESIGN_CONVENTIONS.md](./docs/design-conventions.md).

## Authoritative References

- **Project instructions:** [Project Instructions Email.pdf](./Project%20Instructions%20Email.pdf) — engineering requirements, boundary conditions, design constraints.
- **Turbine-design conventions:** [docs/design-conventions.md](./docs/design-conventions.md) — station numbering, unit suffixes, frame definitions, blade-row assumptions.
- **Requirements traceability:** [docs/project-requirements.md](./docs/project-requirements.md) — requirement IDs, verification evidence, roadmap tasks.
- **Operational notes:** [docs/running.md](./docs/running.md) — CLI usage, schema version, plot features, troubleshooting.
- **Verification checklist:** [docs/verification.md](./docs/verification.md) — validation procedures and acceptance criteria.
- **Project roadmap:** [docs/project-roadmap.md](./docs/project-roadmap.md) — planned work, milestones, and task breakdown.

---

**Questions?** See [faq.md](./docs/faq.md) or check the [workflows](./docs/workflows.md) for detailed examples.
