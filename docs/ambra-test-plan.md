# AMBRA rotor test plan

Each blade row is tested separately in the AMBRA/BRASTA annular cascade. BRASTA reproduces three-dimensional flow through the annular row; the gauze sets the row-inlet profiles. The rig cannot supply the engine's 30 kg/s or 1595 K, so it runs air at a different state and mass flow. For a stator, rig absolute flow corresponds to engine absolute flow; for a rotor, rig absolute flow corresponds to engine rotor-relative flow. A two-stage turbine therefore requires four separate row test campaigns.

Engine values come from design run `264398d3` through [TestConditions.py](../src/Testing/TestConditions.py). Facility limits come from Ruan et al., Measurement 272 (2026) 121017, as encoded in [ambra_facility.py](../src/Constraints/ambra_facility.py).

## 1. Geometry: one scale factor

Every length is multiplied by one factor $s = L_{rig}/L_{eng}$. Hub/tip ratio, aspect ratio, pitch/chord, stagger, throat/pitch and blade count are all kept, so every geometric ratio is matched by construction.

| Geometry | Engine | Rig at $s$ |
|---|---|---|
| Rotor inlet tip diameter | 0.773 m | $0.773\,s$ |
| Rotor inlet span | 23.9 mm | $23.9\,s$ mm |
| Midspan true chord | 35.3 mm | $35.3\,s$ mm |
| Inlet / exit hub-to-tip ratio | 0.938 / 0.893 | same (rig accepts 0.70–0.94) |

The inlet hub/tip of 0.938 sits just inside AMBRA's 0.94 limit.

## 2. Which parameters are matched

The primary aerodynamic targets are the converged meanline exit Mach number in the row frame and the exit chord Reynolds number. For the rotor these are the relative exit Mach number and relative exit Reynolds number:

$$
Y = f\left(M_{3,r},\ Re_{3,r,c},\ \gamma,\ \text{inlet profiles},\ Tu,\ \text{geometry ratios}\right)
$$

The exit Reynolds number is evaluated using the row-frame exit velocity, exit density and viscosity, and the true chord:

$$
Re_{3,r,c} = \frac{\rho_3 W_{3,r} c}{\mu_3}
$$

The engine meanline inlet relative Mach is also reported, but is not a matching target. Since the rig and engine $\gamma$ differ, matching the exit Mach and exit Reynolds number does not in general also match inlet Mach. The pressure ratio is adjusted to match exit Mach; the absolute pressure level, temperature and scale factor are adjusted to match exit Reynolds number and fit the facility. Corrected mass flow is reported as a diagnostic only.

| Parameter | Disposition | Method or reason |
|---|---|---|
| Exit Mach in row frame | Match | Rotor-relative for a rotor and absolute for a stator; set by row pressure ratio. |
| Exit chord Reynolds number | Match | $Re_{exit,c}=\rho_{exit}V_{exit}c/\mu_{exit}$ using exit-frame velocity, density, viscosity and true chord. |
| Geometry ratios and spanwise shape | Match | One scale factor preserves annulus, aspect ratio, pitch/chord, stagger, throat/pitch and blade count. |
| Inlet flow-angle and total-pressure profiles | Reproduce | Set with a row-specific gauze. |
| Inlet Mach number | Report only | Not generally matchable simultaneously with exit Mach when $\gamma$ differs. |
| $\gamma$ | Not matched | Set by rig gas and temperature. |
| Corrected mass flow | Diagnostic | Follows from the selected state, geometry and Mach. |
| Rotation, upstream-row wakes, coolant injection | Not reproduced | Rows are tested separately in a stationary facility. |

The station priority is deliberate: match the exit Mach and Reynolds number where the boundary-layer state and loss are assessed, then report the inlet Mach shift caused by the different $\gamma$.

## 3. Engine targets (rotor frame)

| Target | Hub | Midspan | Tip | `TestConditions.py` |
|---|---|---|---|---|
| Exit relative Mach $M_{3,r}$ | $\tbd$ | $\tbd$ | $\tbd$ | `ROTOR_EXIT_RELATIVE_MACH` |
| Exit Reynolds $Re_{3,r,c}$ | $\tbd$ | $\tbd$ | $\tbd$ | `ROTOR_EXIT_REYNOLDS` |
| Inlet relative Mach $M_{2,r}$ (report only) | $\tbd$ | $\tbd$ | $\tbd$ | `ROTOR_INLET_RELATIVE_MACH` |
| Inlet relative flow angle $\beta_2$ | $\tbd$ | $\tbd$ | $\tbd$ | report column `span_*_relative_flow_angle_deg` |
| Exit relative speed, density, viscosity | $\tbd$ | $\tbd$ | $\tbd$ | `turbine_report.csv` rotor-exit row |
| True chord $c$ | | $\tbd$ | | `rotor_midspan_chord()` |
| Corrected mass flow $\Phi$ (diagnostic) | | $\tbd$ | | `CORRECTED_MASS_FLOW` |
| Engine $\gamma$ | | $\tbd$ | | not matchable |

## 4. Rig knobs

| Knob | Sets | Hardware |
|---|---|---|
| Row pressure ratio | Exit Mach in the row frame | Sonic valve or vacuum tank on the exhaust |
| Gauze | Row-inlet flow-angle and total-pressure profiles | Designed for each row |
| Absolute pressure level | Exit Reynolds number | Storage tank or heated-line pressure |
| $T_0$ | $\gamma$, mass-flow cost of exit Reynolds target | Hot/cold line mixing, 300–1090 K |
| $s$ | $\dot m$, the $P_0$ required, and blade size for probes | Fixed at manufacture |

## 5. Sizing equations

At the rotor exit, with $\rho_3$ and $\mu_3$ evaluated at the exit static state and $W_{3,r}$ the relative exit velocity:

$$
Re_{3,r,c} = \frac{\rho_3 W_{3,r} c}{\mu_3}, \qquad c_{rig}=s\,c_{eng}
$$

$$
\dot m = \rho_3 W_{3,r}\cos\beta_3\,A_3
$$

With exit Mach and exit Reynolds number matched, pressure level and scale set the required dimensional flow. The exit static-to-total pressure ratio provides an initial estimate using rig $\gamma$:

$$
\frac{P_{03,r}}{p_3} \simeq \left(1+\frac{\gamma_{rig}-1}{2}M_{3,r}^2\right)^{\frac{\gamma_{rig}}{\gamma_{rig}-1}}
$$

where $P_{03,r}$ is the rotor-relative exit total pressure. Row losses must be included in the actual inlet-to-exit pressure-ratio setting, and the operating point is trimmed against measured exit values. Inlet relative Mach is measured and reported, but a difference from the engine value is expected because $\gamma$ differs.

The hot-line share of the flow follows from an enthalpy balance between the 300 K and 1090 K lines:

$$
x_{hot} = \frac{h(T_0) - h(300\,\text{K})}{h(1090\,\text{K}) - h(300\,\text{K})}, \qquad x_{hot}\,\dot m \le 4\ \text{kg/s}
$$

## 6. Operating point

The operating-point candidates are evaluated against the exit Mach and exit Reynolds targets. The inlet relative Mach and corrected-flow offsets are reported as consequences of the different $\gamma$, not used as rejection criteria.

| $T_0$ [K] | $\gamma$ | $s$ | Span [mm] | $P_{02}$ [bar] | $p_3$ [kPa] | $\dot m$ [kg/s] | Hot line [kg/s] | $M_{2,r}$ offset | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ |
| $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ |
| $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ | $\tbd$ |

Use these hard limits to choose a point:

1. Hot-line flow $x_{hot}\dot m \le 4$ kg/s.
2. $p_3 \gtrsim 1.9$ bar, so the exhaust sonic valve chokes against atmosphere (critical ratio 0.528). This decouples the test section from downstream conditions and avoids short vacuum-tank runs.
3. Total $\dot m$ within the supply. The demonstrated range is 6.7–8.2 kg/s.

Select the baseline only after calculating the candidate exit Reynolds numbers from the converged design and checking the stated facility limits. If the engine exit Reynolds number is too low for the intended blade scale, explain the scale choice and estimate the resulting loss change. Very low engine Reynolds number generally indicates very small true chords and correspondingly high blade counts.

## 7. Implementation in `TestConditions.py` (Test Setup Parameters)

1. Inputs: $T_0$ and $s$.
2. Estimate rig $\gamma$ at the exit state with CoolProp, iterating the state as needed.
3. Set row pressure ratio and adjust until measured exit Mach matches the meanline exit Mach.
4. Set $P_{02}$ and scale $s$ to match $Re_{3,r,c}=\rho_3W_{3,r}c/\mu_3$ at the row exit, with $c=s\,c_{eng}$.
5. Record the resulting inlet relative Mach, corrected mass flow, $\gamma$, and hot-line demand; inlet Mach is not forced to match.
6. Compute $\dot m$ from the continuity equation using the exit annulus and then $x_{hot}\dot m$.
7. Gauze target profiles from hub to tip, normalised by midspan: inlet flow angle and total pressure. Record the inlet Mach profile as a non-matched diagnostic.
8. Supply pressure at the gauze inlet (plane P1) equal to $P_{02}$ plus the gauze loss $Y_g$.

## 8. Verification on the rig

| Measured | Plane | Check |
|---|---|---|
| $\dot m$ (critical venturi), $P_0$, $T_0$ | Supply, P1 | Facility-flow bookkeeping; corrected flow is diagnostic |
| Kiel and five-hole traverses | P2 (20 mm upstream of the leading edge) | Record inlet Mach; check gauze-set flow angle and total-pressure profiles |
| Five-hole traverse and static taps | P3 (0.5 axial chord downstream) | Match exit Mach and calculate exit $\rho_3$, $\mu_3$, $W_{3,r}$ and $Re_{3,r,c}$ |
| Five-hole traverse | P3 | Mixed-out loss $Y = (P_{02}-P_{03})/(P_{03}-p_3)$ at matched exit Mach and Reynolds number |

An inlet relative Mach difference is expected from the $\gamma$ mismatch. A mismatch in exit Mach or exit Reynolds number instead requires adjusting the pressure ratio or pressure level and checking throat and chord.

## 9. Not reproduced

- $\gamma$: the rig value differs from the engine. Exit Mach and exit Reynolds number are the matched targets; the inlet relative Mach difference is recorded and explained.
- Rotation: the stationary cascade does not reproduce rotational effects, including Coriolis and centrifugal forces or rotor rothalpy change.
- Upstream-row wakes: each row is tested separately, so periodic wakes and shocks from the preceding row are absent.
- Coolant injection: film and trailing-edge coolant flows and their wake mixing are absent.
- Tip-clearance leakage and the engine wall-to-gas temperature ratio are not represented, so heat transfer is not representative.

If facility limits require reducing exit Reynolds number below the engine target, report $Re_{rig}/Re_{engine}$ and the predicted effect on loss. The KO Reynolds correction is
$$
K_{Re} =
\begin{cases}
(Re/(2\times10^5))^{-0.4}, & Re \le 2\times10^5,\\
1, & 2\times10^5 < Re < 10^6,\\
(Re/10^6)^{-0.2}, & Re \ge 10^6.
\end{cases}
$$
Use the change in this factor as a first estimate of the profile-loss cost, then compare with the measured cascade result. A very low engine exit Reynolds number generally indicates very small true chords and therefore high blade counts.
