# Turbine design conventions

These conventions apply to shared inputs, results, tests, and module boundaries. Existing solver variables may retain legacy names internally during migration, but adapters must translate them to these definitions explicitly.

## Stations and rows

Each stage uses local station numbers qualified by the stage index:

| Label | Location |
|---|---|
| `(stage, 1)` | Stage inlet and stator inlet |
| `(stage, 2)` | Stator exit and rotor inlet |
| `(stage, 3)` | Rotor exit and stage exit |

The first-stage turbine inlet total state is `01`, corresponding to `(1, 1)`. For a two-stage design, `(2, 1)` is the state entering the second-stage stator after any interstage coolant mixing. Thus the current single-stage stations 2 and 3 remain recognizable while stage-qualified keys avoid ambiguous numbering in a two-stage result.

## Frames, velocities, and angles

- `C` denotes absolute velocity; `W` denotes rotor-relative velocity; `U = omega * r` denotes blade speed.
- The axial component is positive downstream. The tangential component is positive in the direction of shaft rotation.
- `C_x` is the axial/meridional component, `C_theta` the absolute tangential component, and `W_theta = C_theta - U`. A stationary stator has `U = 0`.
- `alpha = atan2(C_theta, C_x)` is the signed absolute flow angle. `beta = atan2(W_theta, C_x)` is the signed rotor-relative flow angle. Both are in degrees from the positive axial direction; positive angles point in the direction of rotation.
- Keep absolute and rotor-relative total quantities distinct. Use a frame label when a state contains velocity, Mach number, or total properties that depend on the frame.

## Blade-row metal-angle assumptions

- The current design assumes zero inlet incidence: inlet metal angle equals the local inlet flow angle. Incidence is reported as inlet metal angle minus signed inlet flow angle.
- Exit metal angle is solved to match the local exit flow angle through the measured throat. Deviation is reported as signed exit metal angle minus signed exit flow angle.
- Stagger is obtained from the Kacker-Okapuu chart using the section's signed inlet and exit metal angles. Report these definitions for stator and rotor sections at hub, midspan, and tip.
- These assumptions and internal consistency checks do not constitute independent aerodynamic validation.

## G03 throat and trailing-edge geometry

- Report measured throat width `o`, throat/pitch ratio `o/s`, trailing-edge thickness `t_TE`, and trailing-edge/throat ratio `t_TE/o` at hub, midspan, and tip for each stator and rotor section.
- Subsonic throat closure uses `o/s = cos(alpha)` and supersonic closure uses `o/s = cos(alpha)/(A/A*)`; this closure must match the signed exit flow angle through the existing section tolerance.
- The profile's existing `te_diam` parameter supplies trailing-edge thickness. G03 leaves manufacturing limits open and reports Kacker-Okapuu Fig. 14 applicability warnings when `t_TE/o` is outside 0-0.4.

## G04 profile coordinates

- Each stator and rotor hub/midspan/tip section reports its Bezier profile parameters and ordered outline coordinates in the JSON report.
- Coordinates use the leading edge as origin, axial as `x`, tangential as `y` (positive with shaft rotation), and axial chords as the length unit. The section's `axial_chord_m` supplies the physical scale.
- The report records camberline angles, leading- and trailing-edge dimensions, both side parameter sets, and coordinate sampling (100 points per side and 30 trailing-edge arc samples).

## G05 geometry validation and export

- Check each sampled outline for closure, finite coordinates, nonzero area, self-intersection, edge joins and rounded-edge tangency. Sharp edges are exempt from the corresponding tangency check.
- Check section pitch against `2*pi*radius/blade_count` and evaluate separation from the outline translated by one pitch in the positive tangential direction. Touching and overlap fail; no manufacturing clearance is assumed.
- Position and sampled clearance use a tolerance of `1e-8` axial chords; the relative pitch tolerance is `1e-9` and the rounded-edge tangent mismatch tolerance is `1e-5`. The area tolerance is `1e-16` squared axial chords.
- Export only passing midspan sections as two-column `x/c,y/c` CSVs, with coordinates in axial chords and physical scale retained in the JSON report. Save plots for all three spans of each row, including a pitch-translated neighbor.
- Polygon checks apply to sampled coordinates, not the exact continuous curves or unsampled span. They do not establish aerodynamic, manufacturing, CFD, or three-dimensional validity.

## Units

Shared models and cross-module interfaces use SI units:

| Quantity | Unit |
|---|---|
| Static/total pressure | Pa |
| Static/total temperature | K |
| Length/radius | m |
| Area | m² |
| Mass flow | kg/s |
| Velocity and blade speed | m/s |
| Angular speed | rad/s |
| Shaft speed input and the AN² constraint | rpm and m²·rpm², respectively |
| Flow/metal angles | degrees |
| Mach number, reaction, flow/loading coefficients, and loss coefficients | dimensionless |

Convert project pressure inputs in bar at the input boundary (`1 bar = 100,000 Pa`). Convert shaft speed from rpm to rad/s before calculating `U`. Names at shared interfaces include unit suffixes where the unit is not self-evident, for example `total_pressure_pa`, `temperature_k`, and `mass_flow_kg_s`. Reports may use a different display unit only when it is labelled and conversion is explicit.

## D01 design-space semantics

`VariableBounds` defines inclusive optimizer search ranges, not universal physical feasibility limits. Its defaults are shaft speed 8,000–20,000 rpm, blade speed 350–500 m/s, radius ratio `r_3/r_2` 1.0–1.15, reaction 0–0.6, stator-exit angle 52–78°, rotor-exit angle −78 to −52°, and two-stage expansion share 0.3–0.7. These values can be replaced when constructing the design space. A one-stage turbine has an expansion share of 1.0 and no split variable.

The optimizer supports one or two stages. Shaft speed and blade speed are shared by the turbine; radius ratio, reaction, and the two exit angles are stage-specific. The first rotor-exit mean radius is derived from blade speed and shaft speed, and the remaining mean radii follow from the stage radius ratios and shared annulus connection. Absolute radii are not independently bounded.

For two stages, the optimizer encodes one expansion share and derives the other as its complement. `expansion_shares` allocate the overall isentropic enthalpy drop; reported `work_shares` are calculated from each stage's solved specific work and are not assumed to match the expansion shares. Per-stage flow coefficient `φ` and loading coefficient `ψ` are also derived from the solved meanline and reported, not independent optimizer variables or hard-capped criteria.

Physical feasibility checks are separate from search bounds. The project hardware limits are mean blade speed ≤500 m/s and rotor-exit `A N²` ≤3.2×10⁷ m²·rpm² for each rotor. The model also checks nonnegative hub reaction and Kacker–Okapuu chart coverage. The first rotor is additionally screened against the AMBRA rig hub-to-tip range of 0.70–0.94; this is a rig-matching criterion, not a universal turbine hardware limit. Optional rotor-exit absolute Mach and swirl ceilings are disabled unless explicitly supplied; these outputs are otherwise reported without a pass/fail threshold. A cooled stage sizes each row's coolant to hold the bulk metal at exactly 1250 K, so metal temperature is met by construction; the added hard check is that each row's coolant supply total pressure reaches the total pressure its jets are assumed to leave at (`P_c / P_0 >= 1`, row frame). An `m*` above 2.8 is flagged but not capped. Uncooled stages report "cooling and metal temperature not checked".

## Coolant bookkeeping

Store coolant mass flow in kg/s for each row and retain the original 30 kg/s main-flow value as the percentage reference. Report each row's coolant percentage as `100 * row_coolant_mass_flow_kg_s / 30`; downstream mixed-stream mass flow includes injected coolant, but the percentage denominator does not change. Track coolant temperature and pressure at injection and mixed-state mass/energy balances explicitly.

The single-stage model ([cooling_demand.py](../src/Pipeline/Cooling/cooling_demand.py), `StageCoolant` in the meanline) uses these conventions:

| Item | Convention |
|---|---|
| Supply | Compressor delivery at 750 K and 21 bar, bypassing the combustor. |
| Vane gas temperature | OTDF = 0.4 over the middle two-thirds of the span (`T_g = T_01 + OTDF (T_01 - T_compressor)`), mean `T_01` on the outer thirds. |
| Rotor gas temperature | Rotor-relative inlet total temperature plus RTDF = 0.2 of the combustor rise. |
| Rotor coolant temperature | Rotor-frame total temperature from rothalpy after a pre-swirl nozzle matched to the disc speed at the blade root. |
| Demand | `m* = [eps - eta_f (1 - eta_c (1 - eps))] / [eta_c (1 - eps)]` with `eta_c = 0.6`, `eta_f = 0.4`, no TBC; `mdot_c = m* h_g A_g / cp_c`. |
| Gas-side heat transfer | Turbulent flat plate `Nu = 0.037 Re^0.8 Pr^(1/3)` on chord at row-exit conditions; Stanton number reported against 0.002–0.004. |
| Wetted area | Bezier section perimeter × blade height × blade count; airfoils only, endwalls excluded. Optimizer screening estimates it from the pitch-to-chord ratio with perimeter-to-chord 2.23 (vane) and 2.91 (rotor), measured on the reference design. |
| Heat pickup | `mdot_c (h(T_c,out) - h(T_c,in))`, with `T_c,out = T_c,in + eta_c (T_m - T_c,in)`, is taken from the mainstream inside the row (vane before its expansion, rotor from the through-flow at rotor inlet). |
| Injection | Vane coolant mixes at vane exit, rotor coolant at rotor exit, at mainstream velocity, conserving mass and energy; `m_dot_2` and `m_dot_3` are the mixed flows. |
| Rotor pumping work | `u_3 (u_3 + w_c,theta) - u_s v_theta,s` per kg of rotor coolant, where `w_c,theta` is the jets' streamwise relative swirl. |
| Mixing loss | Hartsel (Dailey Fig. 16) at each row's exit Mach, applying only the momentum part beyond the aligned, mainstream-speed jet the meanline already mixes in; added to the row as the `coolant_mixing` pressure-loss component. |
| Ejection | Jet total pressure equals the row-inlet total pressure in the row frame (Dailey Fig. 17). Vane: one site at 30°. Rotor: trailing edge 30 % at 0°, films 45 % at 90°, tip 25 % at 90°. |
| Coupling | The stage loop converges loss coefficients, row coolant flows, rotor jet swirl and rotor heat pickup together. |

The ME533 highlights' historical ranges (9–12 % of core flow for an HP vane, 3–4 % for an HP blade) are reported as context, not acceptance targets.

## Efficiency definitions

Use turbine work as positive extracted work. For a stage or complete turbine:

- For an uncooled flow, `eta_tt = (h_01 - h_03) / (h_01 - h_03s)`, with the isentropic exit total state at the actual exit total pressure.
- For an uncooled flow, `eta_ts = (h_01 - h_03) / (h_01 - h_3s)`, with the isentropic exit static state at the actual exit static pressure.
- For a cooled flow, calculate shaft power from the stage energy balance including every coolant stream, `W_dot = mdot_main h_01 + mdot_c h_0c - mdot_3 h_03`, and normalize it by the original main-flow mass: `w_actual = W_dot / mdot_main`. Charge each stream its own ideal work: `eta_tt,cooled = W_dot / [mdot_main (h_01 - h_03s) + mdot_c (h_0c - h_03s,c)]`, and likewise for `eta_ts` at the exit static pressure, where each coolant stream expands isentropically from its 750 K, 21 bar supply state. This charges the coolant's expansion potential to the turbine, so coolant is never free work. The cooling penalty is reported by solving the same design without coolant. Do not mix a main-flow work basis with a mixed-flow enthalpy basis.
- The specified turbine pressure ratio is `P_01 / P_3`: inlet total pressure divided by exit static pressure.

## Compatibility with current modules

The meanline prototype calls its absolute speed `v`, relative speed `w`, stores pressures in bar, and labels the current stations 2 and 3. The velocity-triangle module uses `C` and `W`, with positive tangential direction along blade rotation. Migrations must preserve those results while adapting names, signs, and units at well-defined boundaries; do not silently reinterpret an unsigned legacy angle as a signed angle.

## Loss row inputs

The Kacker-Okapuu loss boundary uses `RowLossInputs` to identify the stage,
stator or rotor, absolute or rotor-relative frame, and span location. The
current adapters supply validated midspan geometry and flow inputs; hub and tip
loss packages can be added later without changing the row identity contract.

## Transonic evidence

Reporting labels Mach below 0.9 as subsonic, Mach from 0.9 through 1.0 as
transonic, and Mach above 1.0 as supersonic. The preliminary span-loss proxy
uses midspan geometry with radial-equilibrium span states and is not fed back
into the meanline. It is empirical Kacker-Okapuu evidence, not a resolved
trailing-edge shock geometry.

## Vortex-law comparison

The radial-equilibrium solver supports free-vortex (`n = -1`), exponential
(`n = 0`), and first-power (`n = 1`) swirl laws. All three are anchored to the
same meanline swirl and pressure at their mean radii and retain the existing
meanline-density continuity calibration.

F01 candidate selection prefers a feasible law with the lowest maximum
absolute/relative hub-to-tip Mach, then the smallest hub-to-tip work spread,
reaction spread, and free-vortex tie preference. `selected_law` is null when no
law satisfies the implemented stage constraints. This comparison establishes
which meanline/radial-equilibrium profiles are internally consistent; it does
not validate shock structure or experimental behavior, and coolant is sized only for the solved law.

For the representative selected stage (`0.27` degree of reaction, `12790` rpm,
`0.3732/0.3733 m` radii, `70` degree stator exit, `-70` degree rotor exit),
free-vortex, exponential, and first-power laws are all feasible under the
implemented constraints. Exponential swirl is selected because it has the
lowest maximum spanwise absolute/relative Mach (`1.272763`) and remains
radially consistent. Free vortex has zero modeled work spread but a slightly
higher maximum Mach; first power has a slightly higher maximum Mach and larger
work spread. These are meanline/radial comparisons, not final blade-loss or CFD
validation.

## Spanwise assessment

F03 reports reaction and rotor specific work at hub, midspan, and tip, and
gas static temperature and absolute/rotor-relative Mach at stations 2 and 3.
The existing hub-reaction feasibility criterion is reaction greater than or
equal to zero; this is a project code criterion, not a threshold specified in
the project instructions. Mach regimes are descriptive, and no new limits
are imposed on Mach, work, or gas temperature. Radial-consistency failures are
reported separately and do not change stage or turbine feasibility. The 1250 K
limit applies to metal, not gas; coolant is sized per row, not per span. Results at
three span positions do not establish the absence of intermediate-span extrema.

F04 builds absolute and relative triangles from the same hub, midspan, and tip
radial states reported by F03. Station 2 is stator exit/rotor inlet and station
3 is rotor exit. The numerical table and JSON/CSV fields use signed tangential
components, positive in the shaft-rotation direction, and the plots use `C`,
`W`, and `U` with these same values.
