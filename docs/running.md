# Running and recording the prototype

Run the current single-stage meanline calculation without opening a plot:

```powershell
python src/Runner/run_meanline.py --output runs/baseline.json
```

The optional JSON configuration uses explicit unit-labelled keys; omitted keys retain the current meanline defaults.

```json
{
  "degree_of_reaction": 0.3,
  "shaft_speed_rpm": 13000,
  "radius_2_m": 0.5,
  "radius_3_m": 0.6,
  "stator_exit_angle_deg": 71,
  "rotor_exit_metal_angle_deg": 61,
  "stator_kinetic_loss_fraction": 0.027,
  "rotor_kinetic_loss_fraction": 0.054
}
```

Run a configuration and write a record:

```powershell
python src/Runner/run_meanline.py --config config/meanline.json --output runs/candidate.json
```

The JSON record stores a schema version, run ID, the full boundary-condition and meanline input snapshot, assumptions, warnings, convergence status, and unit-labelled results. `succeeded` means the meanline mass-flow residual is within `1e-6 kg/s`; the result also records this tolerance. `non_converged` contains the solver output, leaves `result.hardware_limits` null, and returns a nonzero process status. If the solver or hardware checks reject invalid values with `ValueError`, the runner writes a `failed` record and re-raises the error. Invalid JSON, unknown fields, and malformed values are rejected before solving.

For converged runs, `result.hardware_limits` reports the stage, measured value, limit, unit, and pass/fail for rotor inlet and exit mean blade speeds and rotor-exit AN². The AN² calculation uses exit annulus area in m² and shaft speed in rpm; values equal to the limits pass. If any check fails, the runner retains the result and `succeeded` solver status, prints `hardware_infeasible`, and returns a nonzero process status. The default configuration exceeds the mean blade-speed limit and is therefore hardware-infeasible.

These runner checks apply to the current single-stage prototype. Direct calls to `solve_meanline` do not enforce them. Passing the checks does not certify other constraints, cooling, or overall design feasibility; cooling is solved by the full turbine runner, not `run_meanline.py`. The full turbine runner keeps the current one-stage reference design as its no-argument default:

```powershell
python src/Runner/main.py
```

For a comparison, select the stage count at the start of each run in a JSON configuration. `stage_count` must be 1 or 2 and must match the number of entries in `stages`. Omitted stage inputs use the current one-stage reference inputs. Two-stage runs default to an even expansion split; set `expansion_shares` explicitly when comparing a different split.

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
      "stator_kinetic_loss_fraction": 0.08,
      "rotor_kinetic_loss_fraction": 0.10,
      "vortex_law": "free_vortex"
    }
  ]
}
```

Save this as `config/single-stage.json` (create the `config/` directory if needed). Create `config/two-stage.json` with `"stage_count": 2`, two stage-input objects, and an `expansion_shares` array such as `[0.5, 0.5]`. Each stage needs an explicit `vortex_law` for noninteractive runs; supported values are `free_vortex`, `exponential`, and `first_power`. These are starting inputs; check each report's `feasible` field before comparing performance. Run both:

```powershell
python src/Runner/main.py --config config/single-stage.json
python src/Runner/main.py --config config/two-stage.json
```

Optimization objective mode is an explicit run-start choice. Use
`efficiency` for maximum total-to-static efficiency, `efficiency_total_to_total`
for maximum total-to-total efficiency, `power` for maximum power output, or
`pareto` for the total-to-static efficiency–power Pareto frontier. The
selected mode and stage count are retained in the optimizer run record.

The default output directories are `runs/one-stage/` and `runs/two-stage/`, so the two designs can be inspected together without overwriting each other's files. Rerunning the same stage count replaces that folder's current reports. Pass `--output-directory` to choose another folder.

Each schema-version-3 `turbine_report.json` records overall power, work, efficiencies, stage loading, expansion/work shares, row geometry, convergence, and per-stage/rig constraint results along with station-level geometry and velocity triangles. `turbine_report.csv` has one row per stage-qualified station. The runner also writes `turbine_run_record.json`, schema version 1, with a run ID, the effective design inputs and boundary conditions, assumptions, warnings, convergence status, checked constraints, performance summary, geometry-export status, and paths to the detailed reports.

The run-record `status` describes solver execution: `succeeded` means the coupled solver converged, not that the design is feasible. Check `result.feasible` and each constraint's `passed` field; an infeasible design is retained in the reports and the CLI returns a nonzero status. `non_converged` records retain the computed result and also return nonzero. Solver failures and noninteractive runs without an explicit vortex-law selection write a `failed` record with an error and return nonzero. Invalid configuration is rejected before solving with a visible validation error. Failed geometry exports are recorded and return nonzero. Rerunning in the same output directory replaces that directory's current reports and run record; use a different `--output-directory` to preserve separate runs.

Compare designs using the same inlet conditions and review each run's feasibility before comparing performance. More stages add stator and rotor rows and may affect mass and flow-path length, but the model does not calculate total mass or axial length. The program does not choose between the runs. Stages are cooled by default: the console and `turbine_run_record.json` (`result.cooling_penalty`) compare the cooled design with the same design solved uncooled, which adds one uncooled solve to each run. Set `"cooled": false` in a stage's configuration to run it uncooled; the run then reports cooling and metal temperature as not checked. Two-stage runs apply the stage-1 cooling assumptions to both stages. The limited first-rotor hub-to-tip checks do not constitute the deferred AMBRA test proposal.

The full runner writes `stage_<n>_<stator|rotor>_geometry.png` for every row, showing hub, midspan, and tip sections and their periodic neighbors. It also displays the plots when an interactive Matplotlib backend is available. For headless runs, set `MPLBACKEND=Agg`; PNGs and reports are still saved.

Each passing midspan section is exported to `stage_<n>_<stator|rotor>_midspan.csv`, with two columns `x/c,y/c` in axial-chord units. Multiply either coordinate by the section's `axial_chord_m` in the JSON report to recover meters. The JSON includes sampling, coordinate frame, pitch, blade count, per-section checks, export status and filenames; the console lists failures. A failing midspan section is not exported, its previous G05 CSV is removed on rerun, and the runner returns a nonzero status. Geometry checks do not change the solver's feasibility flag or certify CFD readiness.

For each stage, the console and JSON include hub/midspan/tip reaction, rotor
specific work, gas static temperatures and absolute/rotor-relative Mach at
stations 2 and 3. JSON also includes Mach classifications and the existing
hub-reaction check. Radial consistency is reported separately from feasibility;
Mach classifications are descriptive and gas temperature is not metal temperature.
CSV span Mach and static-temperature columns correspond to the row's station;
previously the Mach columns always contained rotor-exit values, including on
station-2 rows. Reaction and work describe the span position across the rotor and
are repeated on both rows. Added JSON/CSV fields retain schema version 3.

## Midspan blade-to-blade CFD (ADS CFD Code Leo)

The last pipeline step runs a blade-to-blade calculation of every stage's vane and rotor at midspan, at the design conditions of the solved design. It needs ADS CFD installed; the runner looks for `LEO.exe` in `C:\Program Files\ADS\bin`, or in the folder named by the `ADS_CFD_BIN` environment variable.

```powershell
python src/Runner/main.py --config config/single-stage.json --cfd
```

`--cfd` runs after the design reports are written and only when the midspan geometry passed validation. To rerun only the CFD of a design, with other options:

```powershell
python src/Runner/run_cfd.py --config config/single-stage.json --iterations 12000 --meshes coarse fine --stages 1 --model 2d
```

`--stages` limits the CFD to the first stages of the design; without it every stage is solved. All solves (two per stage per mesh) run at once by default; the license has run eight at once.

Both write into `<output directory>/cfd/`:

- `<case>/<mesh>/`: the Code Wand and Code Leo inputs (`.AGF`, `.WAND`, `.LEO`), solver logs and every ADS output file; cases are named `S<stage>Stator` and `S<stage>Rotor`.
- `plots/<case>_{mesh,mesh_detail,mach_field,schlieren,isentropic_mach,y_plus,convergence}.png`: both meshes and their leading- and trailing-edge close-ups, the finest-mesh Mach field with the sonic line and its numerical schlieren (log of the density gradient) showing the trailing-edge shock system, surface isentropic Mach against the meanline inlet and isentropic exit Mach, wall y+, and RMS residual and loss histories.
- `data/<case>_<mesh>_surface.csv`: suction- and pressure-side `x/axial chord`, isentropic Mach, static pressure, y+ and skin friction, for re-plotting in the report.
- `cfd_report.json`: the case inputs traced to the design, meanline predictions, per-mesh results (node count, inlet Mach and angle, mixed-out loss Y and kinetic loss xi, exit angle, exit Mach, y+, residuals, mass-flow imbalance, convergence flag), the coarse-to-fine mesh sensitivity, finest-mesh CFD minus meanline differences, per-row warnings, and the modelling assumptions.

Both models solve the midspan section in a thin stream tube, 45 % to 55 % of the local meanline blade height, between inviscid walls. The tube height blends smoothly from the row-inlet to the row-exit meanline blade height across the blade and is constant upstream and downstream, so continuity, and with it the inlet Mach, follows the meanline. They differ in the number of span planes (`--model`, or the UI's model selector):

- `2d` (default): two span planes, the tube walls, which is the 2D blade-to-blade mesh and costs the same as a 2D cascade (about 2 minutes per stage at 12,000 iterations on coarse and fine meshes). Its inlet Mach, exit angle, exit Mach and surface Mach distribution match the five-plane model, but its loss coefficients read 0.01 to 0.03 higher (9 % to 16 % on the transonic one-stage reference design, 40 % to 70 % on a subsonic two-stage design), so take loss values from `quasi_3d`.
- `quasi_3d`: five span planes, with results from the middle plane, for loss values (about 5 minutes per stage). Seventeen planes gave the same results with losses within 4 %.

Code Wand builds 2, 5 or 7 span planes; other plane counts are rounded. A constant-height 2D cascade cannot follow a blade-height change (the reference rotor, height ratio 1.80, ran at an inlet Mach of 0.32 against 0.646), and Code Wand distorts the section when its 2D height-ratio input is not 1, so the 2D model uses the two-plane stream tube instead.

A row whose CFD inlet Mach differs from the meanline by more than 0.05 gets a warning that it is not at its design inlet condition.

## CFD airfoil optimization

The UI's CFD section has an "Optimize airfoil with CFD" button for a converged, feasible design or a verified optimizer candidate; it never runs inside the meanline optimizer or sweep. It searches the stage 1 rotor at midspan, starting from the loaded airfoil and solving it the way Run CFD does (the design's flow conditions, with the edited midspan section in place of the generated one). The variables are the stagger and exit metal angle (as offsets), the target Zweifel coefficient (which sets the pitch and blade count at the design's axial chord), the leading-edge radius, the trailing-edge diameter, the suction-side `alpha`, `epsilon` and chord ratios, and the pressure-side `alpha` and `epsilon`; interior control points are kept.

- Search ranges: the "Airfoil search ranges" dropdown holds a minimum and maximum for each variable, validated by `AirfoilSearchBounds` (Zweifel within 0.8 to 1.2).
- CPU cores: "Evaluate airfoils on all CPU cores" (ticked by default) runs one solve per core; unticked, "Simultaneous CFD solves" sets the count.
- Search: differential evolution on the coarse mesh with a 24-airfoil population (the loaded airfoil plus a Latin hypercube), solving `24 x (generations + 1)` airfoils plus the loaded one; each generation's solves run in parallel.
- Objective: mixed-out Y, plus 1.0 per unit share of the suction side with skin friction `Cf <= 0` (downstream of `x/c = 0.05`), plus 0.05 per unit of suction-side peak Mach above the isentropic exit Mach, plus 0.02 per degree of exit-angle error beyond 1 degree, plus 0.5 if the solve did not settle. Invalid geometry and failed or diverged solves score 10.
- Result: when an airfoil beats the loaded one, its geometry is loaded into the editor sliders and both meshes are solved for it, so the CFD results shown are for the optimized airfoil; otherwise nothing changes. The editor's note gives the rotor Zweifel and blade count the airfoil was solved with. Run CFD applies that Zweifel while the sliders still hold exactly that geometry; to adopt it in the design, enter it as the rotor Zweifel input and rerun. `airfoil_search.json` in the version directory records every evaluation, and `airfoil_search/evaluationNNNN/` keeps each solve.
- Progress: its own progress bar counts the search solves, then the two-mesh verification.

The geometry is not rerun through the design because a rerun requires every throat to close to 1e-6 degrees, which edited geometry does not meet.
The CFD report and surface CSV now carry skin friction, `suction_side_separated_fraction`, the separation start, and the suction-side peak Mach with its position.

The vane runs in the absolute frame from the stage inlet total conditions. The rotor runs as a stationary cascade with the midspan relative total pressure, relative total temperature and relative flow angle, which omits rotation effects; each row is solved on its own. The loss coefficient is the mixed-out `Y = (P01 - P02) / (P02 - P2)` between the domain boundaries; it is compared with the Kacker-Okapuu Y without its secondary-loss part, since a 2D calculation has no endwalls. The inlet turbulence is 5 % intensity with a 0.1 mm length scale; with a 1 mm length scale the fine-mesh rotor of the reference design diverged at its trailing edge. A run whose loss history or exit values turn non-finite is flagged `diverged` in the report (its values written as null) and leaves out its Mach-field plot; the other runs keep their results. A case counts as converged when Y varies by less than 0.001 over the last quarter of the run and the inlet and exit mass flows agree within 0.5 %. At the default 12000 iterations a cascade solve takes roughly 40 s to 2 min and a stream-tube solve roughly 10 to 30 min, each on one CPU core; all solves run at once by default, up to the number of cores (`--workers` lowers it).

Run the verification suite with `python -m unittest discover -s tests -v`, or spread it across every CPU core:

```powershell
python tests/run_parallel.py                  # one process per test, slowest tests listed at the end
python tests/run_parallel.py --by-class       # one process per test class, so each setUpClass runs once
python tests/run_parallel.py cfd runner       # only tests whose id contains "cfd" or "runner"
```

`--workers N` limits the number of processes. The runner returns a nonzero status when any test fails and prints each failure's output. The project dependencies are listed in [requirements.txt](./requirements.txt).

## Local browser interface

Install the project dependencies, then start the Dash interface from the repository root:

```powershell
python src\UI\app.py
```

Open `http://127.0.0.1:8051` in a browser. In **Design Inputs**, enter the inputs and select **Run design** or **Run optimization**. Select a saved design, or click an optimization graph point and select its candidate. Results include checked constraints, warnings, numerical values, each rotor's hub, midspan and tip degrees of reaction, spanwise velocity triangles, airfoil plots and links to available output files. Each stage's combined annulus channel graph shows both rows and their modeled gap on a shared scale; older reports without the required geometry retain their separate channel plots. The vortex law is selected explicitly for each stage; the angle labelled as the rotor-exit relative flow angle is the runner's `rotor_exit_metal_angle_deg` field.

In **Airfoil Geometry**, each blade row has a midspan editor. Hub and tip sections are regenerated on a design rerun. Stator-exit and rotor-inlet angles are linked through the velocity triangle; the stator exit initially uses zero deviation from the flow angle. This initialization or later edits can fail meanline throat closure or geometry validation, which is reported rather than silently corrected. After changing interface angles, select **Rerun design with edited geometry** before CFD. A failed rerun retains the prior active results.

In **CFD**, select the model, iteration count and parallel solves, then choose **Run CFD** to use the current edited midspan sections. CFD requires ADS CFD and rejects invalid geometry or changed interface angles that have not been rerun. The selected design supplies boundary conditions and meanline comparisons; CFD may predict a different flow for an edited profile, including one that does not satisfy meanline throat closure. CFD results correspond to the submitted geometry; editing it makes those results stale.

The cooling box above the CFD option has two ticks, both on by default:
- **Cool every row** sizes each row's coolant for the 1250 K metal limit. Each stage's results then add a cooling table: coolant flow, % of 30 kg/s, gas and coolant temperatures, peak m*, h_g, Stanton number, wetted area, supply pressure ratio, mixing loss, jet speed, heat pickup and rotor pumping work. The constraints table includes the coolant supply checks.
- **Compare with the same design solved uncooled** adds a cooling-penalty section: uncooled against cooled work, power and both efficiencies, total coolant and compressor delivery. It costs one extra solve.

Clearing **Cool every row** runs the design uncooled, and the results then report cooling as not checked. The run comparison includes total coolant.

Optimization is directly below **Run design**. Choose total-to-static efficiency (the default), total-to-total efficiency, power, or the total-to-static efficiency–power Pareto objective. Candidate search data retains `efficiency` as total-to-static and records total-to-total separately as `total_to_total_efficiency`. Open **Optimizer search ranges** to edit the inclusive minimum and maximum for each search variable. The single-stage search has ten variables: shaft speed, blade speed, radius ratio, reaction, the two exit angles, and separate stator and rotor midspan aspect ratios and Zweifel targets. Aspect ratio is blade height divided by true chord, with a default range of 0.6–1.6 for each row. Both Zweifel ranges default to 0.8–1.2 and can be narrowed within those model limits. The aspect-ratio bounds are exploratory, not validated structural or manufacturing limits.

For two stages, the existing eleven-variable search remains unchanged: the stage 1 row geometry and vortex law are the baseline for both stages, and row aspect ratios and Zweifel targets are not varied. The expansion-share range applies only to two stages. The new row-geometry ranges apply only to one stage. Search ranges must be finite and ordered; invalid ranges are reported when starting optimization. Existing practical rounding of shaft speed, reaction, flow angles and expansion share is retained within the configured ranges. Each new optimization run saves its effective bounds in the search information.

The Smith chart (flow coefficient φ against loading coefficient ψ) shows only feasible, full-loop-verified, converged candidates. Candidates plot at their stage-averaged φ and ψ. The grey contours are Smith's (1965) total-to-total efficiency chart, digitized in `Pipeline/Empirical/SmithChart/`, and each dashed red line is the iso-efficiency line at a candidate's total-to-total efficiency, blended between the two published contours that bracket it; candidates outside 0.86–0.94 get no line. Smith's chart is for about 50% reaction and zero tip leakage, so a marker need not lie on its own line. Click a labeled point to view its design results and blade geometry; candidates at exactly the same point are labeled together and their reports are shown together. Pareto labels include the search objective, and the population count is the combined final population, with per-search counts shown separately. The **Candidate details and search information** disclosure retains the complete search data. New optimization runs save candidate reports, geometry and Smith chart coordinates; older runs do not have these and must be run again to be plotted. Optimization does not run CFD and uses the design's cooling choice; candidate reports include each stage's cooling table but no uncooled comparison. CFD validation remains unassessed.

The optional tools include the existing single-stage grid sweep. Sweep fields accept comma-separated candidate values; blank fields use the current design value, and the grid evaluates every combination. Screened candidates are not necessarily full-loop verified.

Each UI job runs in a separate process and stores its inputs, status and outputs in a unique folder beneath `runs\ui`. Edited design and CFD results become the active results for that run or selected candidate; prior versions remain on disk. Saved jobs can be selected after restarting the app; two design reports can be compared. A worker log is available with each run. These local files are not automatically deleted.

The selected active run shows progress for its current calculation phase. Counts cover completed design stages, sweep candidates, or optimization generations and candidates; an indeterminate bar indicates work with no known count. Optimization generations are shown against the configured maximum and may finish early. These phase counts are not an overall percentage or a time estimate. Optional CFD retains its separate status message and has no progress bar.

Run the focused interface tests with `python -m unittest discover -s tests -p test_ui.py -v`. Starting the app marks any run or workflow calculation left queued or running by a previous session as failed and releases its lock, so an interrupted calculation never blocks a design.
