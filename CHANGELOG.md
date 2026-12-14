# Changelog

All notable changes to this project are documented here following the [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) format.

The format is: **Added** (new features), **Changed** (modifications), **Fixed** (bug fixes), **Deprecated**, **Removed**, **Security**.

---

## [Unreleased]

### Added
- Smith chart for optimization results: feasible candidates are plotted on flow coefficient against loading coefficient (stage-averaged) over Smith's (1965) total-to-total efficiency contours, with a dashed iso-efficiency line at each candidate's total-to-total efficiency (`Pipeline/Empirical/SmithChart/`). This replaces the efficiency-against-power plot; candidate records in `exploration.json` gain `flow_coefficient`, `loading_coefficient` and `total_to_total_efficiency`, so earlier optimization runs must be run again to be plotted.
- CFD airfoil optimization for suction-side separation (roadmap P02): an "Optimize airfoil with CFD" button in the UI's CFD section searches the stage 1 rotor's profile shape, stagger, exit metal angle and Zweifel on the coarse mesh for a converged, feasible design, with its own progress bar, an all-CPU-cores option and an "Airfoil search ranges" dropdown (`Pipeline/Airfoil/airfoil_space.py`, `Pipeline/CFD/airfoil_optimizer.py`). The best geometry is loaded into the editor and verified on both meshes.
- Skin friction is read from the Code Leo surface file; the CFD report and surface CSV give the suction-side separated share, separation start and peak Mach (`Pipeline/CFD/separation.py`).
- Row cooling for the single-stage design (roadmap C02–C06), in `Pipeline/Cooling/cooling_demand.py`:
  - **Demand:** the m* method with film cooling sizes each row's coolant for a 1250 K bulk metal temperature. The vane uses OTDF 0.4 over the middle two-thirds of the span; the rotor uses its rotor-relative temperature plus RTDF 0.2. Gas-side heat transfer is a flat plate on the Bezier wetted area.
  - **Meanline:** vane coolant mixes at vane exit and rotor coolant at rotor exit, with blade heat pickup drawn from the mainstream and rotor pre-swirl and pumping work included.
  - **Mixing loss:** Hartsel loss per ejection site at the row exit Mach, added as the `coolant_mixing` row-loss component.
- Cooling penalty (`Helpers/cooling_penalty.py`): each cooled design is solved again uncooled and compared on work per kg of main flow, power, η_tt and η_ts, with a per-row coolant table. The runner prints it and writes it to the run record.
- Coolant supply-pressure feasibility check for each cooled row, and a `cooling` block for each stage in the turbine report JSON.
- Optimizer screening sizes coolant from an estimated wetted area, and candidate records include coolant percentage of 30 kg/s.
- Browser UI cooling options:
  - A box to cool every row and to compare with the uncooled design.
  - A cooling table for each stage, a cooling-penalty section, and total coolant in run comparisons.
  - The project-conditions panel shows the metal and coolant conditions.
- Editable optimizer search ranges and independent stator and rotor aspect-ratio and Zweifel searches for single-stage designs.
- Midspan 2D blade-to-blade CFD with ADS CFD Code Leo as the final pipeline step (`main.py --cfd`, `run_cfd.py`): vane and rotor-relative cascades built from the solved design, coarse and fine Code Wand meshes, mesh/Mach-field/isentropic-Mach/y+/convergence plots, and `cfd_report.json` comparing CFD with meanline and Kacker-Okapuu predictions.
- Browser UI option to finish a design run with the midspan CFD, with its status, comparison table and plots in the results.
- `tests/run_parallel.py` runs the test suite across CPU cores and lists the slowest tests.
- Midspan stream-tube blade-to-blade CFD that follows the meanline blade height, so each row runs at its meanline inlet condition: `--model 2d` (default, two span planes, the cost of a 2D cascade) and `--model quasi_3d` (five span planes, for loss values).
- 3D row geometry: stage flow path, centroid-stacked hub/midspan/tip sections and Code Wand 3D input files; full-span vane and rotor can be meshed and solved on their own (`Pipeline/CFD/stage_3d.py`).
- CFD outputs: kinetic loss coefficient, inlet Mach and angle, node counts, edge mesh close-ups, numerical schlieren, surface CSVs and off-design warnings.
- Dash browser interface for configuring and running one- or two-stage turbine designs.
- Saved UI run artifacts, status polling, run comparison, velocity-triangle plots, and airfoil geometry plots.
- Single-stage design sweeps, efficiency/power/Pareto optimization, and an independent Bezier airfoil editor.
- Modular turbine design solver with single-stage and two-stage support.
- Meanline aerodynamic solver: annulus sizing, mass-flow continuity, velocity triangles.
- Radial equilibrium solver with three vortex laws (free-vortex, exponential, first-power).
- Kacker-Okapuu loss correlation: profile, secondary, tip-clearance, trailing-edge, transonic/shock losses.
- Hardware constraint checking: tip speed ≤ 500 m/s, AN² ≤ 3.2e7 m²·rpm², hub reaction ≥ 0.
- Blade geometry parameterization: Bezier profile, throat, stagger from inlet/exit metal angles.
- Geometry validation: closure, area, self-intersection, pitch separation, edge tangency checks.
- JSON configuration input and structured JSON/CSV output with stage-qualified station IDs.
- CLI runner (`main.py`) for single- and two-stage batch designs.
- Meanline-only runner (`run_meanline.py`) for centroidal-flow analysis.
- Comprehensive Python test suite (test_design_models.py, test_turbine_runner.py, test_geometry_outputs.py, etc.).
- Turbine reporting: text summary, full JSON results, airfoil coordinate export, velocity triangle and Mach distribution plots.
- Coolant accounting: mass flow per row, percentage tracking, mass/energy balance.
- Support for custom vortex law selection in batch mode.

### Changed
- The selected design and configuration parsing (`SELECTED_DESIGN`, `load_turbine_design`, `STAGE_INPUT_KEYS`, `VORTEX_LAWS`) moved from `Runner/main.py` to `Helpers/design_config.py`, so the cooling module and the browser interface no longer import the command-line runner; `geometry_exports_succeeded` moved to `Runner/turbine_run_records.py`.
- The browser-interface tests moved to `tests/test_ui.py` so `unittest discover -s tests` and `tests/run_parallel.py` run them. `runs/` is git-ignored and no longer tracked.
- Percentage-of-main-flow labels in the cooling tables and UI follow the boundary-condition mass flow instead of a fixed 30 kg/s.
- The runner's selected design and the optimizer's base stage are cooled by default; a stage configuration can set `"cooled": false`. Cooled efficiencies charge each coolant stream its own ideal expansion from the 750 K, 21 bar supply. Feasibility messages say "not checked" only for uncooled designs.
- Airfoil trailing edge: each side's Bezier now ends at a junction (`line_start_chord_ratio`), then a straight line at ε from the camber TE tangent runs to the trailing-edge circle. The ε point, two evenly spaced points and the junction lie on that line, so the curvature and its slope along the surface are both continuous and zero where the line starts. The circle sits one radius upstream of the camber TE, which replaces the TE-apex root solve. Default profiles drop the interior points, and geometry validation adds `line_junction_tangency` and `line_junction_curvature`. The airfoil editor plots κ·c against x/c.
- The constant-height 2D cascade model is replaced by the two-plane stream tube (`2d`), which runs the rotor at its design inlet Mach at the same cost; the quasi-3D model uses 5 span planes instead of 17.
- The CFD step (`main.py --cfd`, `run_cfd.py`, UI) now solves every stage of a two-stage design, not only the first; `run_cfd.py --stages` can still limit it.
- **Report schema version 3:** Station IDs now use `(stage_index, local_station)` format per DESIGN_CONVENTIONS.md. Breaking change from earlier schema.
- **Unit conventions:** All shared interfaces use SI units (Pa, K, m/s, rad/s, degrees). Legacy variable names and bar pressures retained internally for compatibility with existing meanline solver.

### Fixed
- Specifying the rotor exit by flow coefficient (`beta_3=None`) crashed the meanline; the solver now resolves the angle through `rotor_exit_angle`, and the reported `beta_3` equals the input exactly when given.
- CFD runs fail on a hung ADS tool (6 h limit per tool), no longer mistake stale `.REST` files for new output, stop queued solves after one fails, and reject a study with no cases.
- The browser interface marks runs and workflow calculations left running by a stopped app as failed and releases their lock at start-up; concurrent status writes no longer share one temporary file.
- Removed an unused spanwise velocity-triangle plot that referenced an undefined `VelocityTriangle`, and unused imports and variables.
- Solver now explicitly reports feasibility status; design convergence no longer implies acceptance.
- Geometry validation now catches self-intersecting outlines and pitch-separation errors before export.
- Coolant accounting now preserves 30 kg/s reference denominator for percentage calculations across multi-stage designs.

---

## Notes for Future Releases

### In Development
- Cooling sensitivity tables (OTDF, film effectiveness, metal-temperature margin) and leading-edge/turbulence augmentation of the gas-side heat-transfer coefficient.
- Three-dimensional radial-equilibrium refinements: unsteady vortex dynamics, boundary-layer coupling.
- Parametric optimization framework: design-space exploration, multi-objective balancing (efficiency vs. loading vs. speed).
- Extended loss models: Reed-Afjeh transonic shock, Mach-number-dependent secondary loss, tip-vortex tracking.

### Known Limitations
- Kacker-Okapuu loss model is empirical and best-validated for Mach 0.2–1.3 and Re > 100,000; extrapolation beyond these bounds is flagged with warnings.
- Radial-equilibrium solver samples only hub, midspan, and tip; intermediate extrema are not detected.
- Geometry model uses simplified Bezier parameterization; complex aerodynamic features (LE separation bubbles, supersonic detachment) are not captured.
- Solver does not account for unsteady vane-rotor interactions, secondary flows at blade-annulus interfaces, or 3D shock-vortex coupling.
- Cooling uses a flat-plate gas-side heat-transfer coefficient, a uniform film effectiveness and airfoil-only wetted area (no endwalls, leakage or disc purge), so coolant demand is likely low; two-stage designs apply the stage-1 cooling assumptions to both stages.
- No automatic blade-count selection; must be specified in design configuration.

---

**For detailed engineering discussion, refer to [PROJECT_REQUIREMENTS.md](../PROJECT_REQUIREMENTS.md) and [DESIGN_CONVENTIONS.md](../DESIGN_CONVENTIONS.md).**
