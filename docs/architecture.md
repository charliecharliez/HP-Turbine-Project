# Architecture

The program evaluates one- and two-stage transonic turbine designs: boundary conditions and design inputs go in, a coupled meanline/loss/cooling/geometry solution comes out, and results are reported, optionally checked with 2D CFD, and searched by an optimizer. Code lives under `src/` in five folders; each folder depends on the ones listed before it.

## Folders

| Folder | Role | Main modules |
|--------|------|--------------|
| `Constraints/` | Project boundary conditions, hardware limits and AMBRA facility data. | `boundary_conditions.py`, `hardware_limits.py`, `ambra_facility.py` |
| `Pipeline/` | Physics and geometry models, one folder per topic. | `Meanline/` (`gas_props.py`, `solve_meanline.py`), `RadialEquilibrium/`, `Losses/` (Kacker-Okapuu), `Airfoil/` (Bezier sections, throat, validation), `Cooling/` (m* demand and mixing), `CFD/` (ADS Code Leo cases and results), `Empirical/StaggerKO/`, `Empirical/SmithChart/` (Smith 1965 η_tt contours) |
| `Helpers/` | Solvers that combine the models, plus shared data models. | `design_models.py`, `design_config.py`, `stage_solver.py`, `turbine_solver.py`, `cooling_penalty.py`, `design_space.py`, `design_optimizer.py`, `design_sweep.py`, `turbine_reporting.py` |
| `Runner/` | Command-line entry points and output writers. | `main.py`, `run_meanline.py`, `run_cfd.py`, `turbine_reports.py`, `turbine_run_records.py`, `geometry_outputs.py`, `cfd_outputs.py`, `run_records.py` |
| `UI/` | Dash browser interface that runs jobs in worker processes. | `app.py`, `jobs.py`, `workflow.py`, `geometry.py` |

`src/parametric_study.py` is a standalone study script built on the optimizer.

## Flow of a design run

```mermaid
flowchart LR
    A["JSON config or SELECTED_DESIGN<br/>(Helpers/design_config.py)"] --> B["TurbineDesign"]
    B --> C["solve_turbine<br/>(Helpers/turbine_solver.py)"]
    C --> D["solve_stage loop<br/>(Helpers/stage_solver.py)"]
    D --> E["meanline"]
    D --> F["radial equilibrium"]
    D --> G["blade rows and airfoil geometry"]
    D --> H["Kacker-Okapuu losses"]
    D --> I["cooling demand and mixing"]
    E & F & G & H & I --> D
    C --> J["TurbineSolution"]
    J --> K["reports and run record<br/>(Runner/)"]
    J --> L["midspan CFD<br/>(Pipeline/CFD, optional)"]
```

`solve_turbine` solves each stage from the previous stage's exit. `solve_stage` iterates the meanline, spanwise flow, blade geometry, losses and coolant demand until the loss coefficients, mass flow, energy and coolant flow are mutually consistent, and reports non-convergence explicitly rather than returning a plausible result.

## Entry points

| Entry point | Uses |
|-------------|------|
| `python src/Runner/main.py` | Loads a design with `Helpers/design_config.py`, solves it, writes the reports and run record, optionally runs CFD. |
| `python src/Runner/run_meanline.py` | Single-stage meanline with the hardware checks, written as a run record. |
| `python src/Runner/run_cfd.py` | Midspan CFD of a design. |
| `python src/UI/app.py` | Browser interface; each job is a separate process storing its files under `runs/ui/<run-id>/`. |
| Optimizer and sweep (`Helpers/design_optimizer.py`, `design_sweep.py`) | Screen candidates with estimated geometry, then verify the best with the full loop. |

## Conventions

- Configuration parsing and the selected reference design are in `Helpers/design_config.py`, so model code and the UI never import `Runner/main.py`.
- Shared data models and run-record shapes are in `Helpers/design_models.py`; see [design-conventions.md](./design-conventions.md) for units, signs and coolant bookkeeping.
- Run outputs are written under `runs/`, which is not tracked by git.

**See also:** [workflows.md](./workflows.md), [modules.md](./modules.md), [running.md](./running.md).
