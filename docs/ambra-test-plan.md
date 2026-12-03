# AMBRA rotor test plan

AMBRA tests the stage 1 rotor as a stationary annular cascade. A flow-conditioning gauze upstream of the cascade reproduces the inflow the rotor sees in its own rotating frame. The rig cannot supply the engine's 30 kg/s or 1595 K, so it runs air at a different state and a different mass flow. It must still hold the engine's non-dimensional parameters. In this plan, "rig absolute" equals "engine relative" for every flow quantity.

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

## 2. Which parameters are independent

For a geometrically similar blade row, the loss depends only on:

$$
Y = f\left(M_{2,r},\ \frac{P_{02,r}}{p_3},\ Re_c,\ \gamma,\ \text{inlet profiles},\ Tu\right)
$$

The corrected flow is not in this list, because it is already a function of Mach number and $\gamma$:

$$
\Phi \equiv \frac{\dot m\sqrt{R\,T_{02,r}}}{P_{02,r}\,D_{tip}^2}
= \frac{A\cos\beta_2}{D_{tip}^2}\;\sqrt{\gamma}\,M_{2,r}\left(1+\frac{\gamma-1}{2}M_{2,r}^2\right)^{-\frac{\gamma+1}{2(\gamma-1)}}
$$

Since every length scales with $s$, $A\cos\beta_2/D_{tip}^2$ is fixed by the shape, and so $\Phi = \Phi(M_{2,r},\gamma)$. Scaling changes only the dimensional mass flow:

$$
\dot m = \Phi\,\frac{P_{02,r}\,(s\,D_{tip})^2}{\sqrt{R\,T_{02,r}}}
$$

The blade row also sets $M_{2,r}$ itself. At $M_{3,is} = 1.056$ the passage throats are choked, so the inlet corrected flow is fixed by the throat area:

$$
\Phi = \frac{A^*}{D_{tip}^2}\,\sqrt{\gamma}\left(\frac{2}{\gamma+1}\right)^{\frac{\gamma+1}{2(\gamma-1)}}\frac{P_0^*}{P_{02,r}}
$$

That leaves two quantities to set on the rig: the **pressure ratio**, which sets the Mach numbers (and through them $\Phi$), and the **pressure level**, which sets the Reynolds number. Temperature and $s$ are free choices, used to fit the facility limits.

## 3. Engine targets (rotor frame)

| Target | Hub | Midspan | Tip | `TestConditions.py` |
|---|---|---|---|---|
| Inlet relative Mach $M_{2,r}$ | 0.712 | 0.660 | 0.613 | `ROTOR_INLET_RELATIVE_MACH` |
| Exit relative Mach $M_{3,r}$ | 0.964 | 0.987 | 1.011 | `ROTOR_EXIT_RELATIVE_MACH` |
| Inlet relative flow angle $\beta_2$ | 53.5° | 50.4° | 47.0° | report column `span_*_relative_flow_angle_deg` |
| $T_{02,r}$, $P_{02,r}$ | | 1595 K, 9.58 bar | | `ROTOR_INLET_RELATIVE_TOTAL_STATE` |
| $P_{02,r}/p_3$, giving $M_{3,is}$ | | 1.964, giving 1.056 | | |
| $Re_c$ (inlet, true chord) | | $5.26\times10^5$ | | `ROTOR_INLET_REYNOLDS` |
| $\Phi$ (tip diameter) | | 0.0355 | | `CORRECTED_MASS_FLOW` |
| $\gamma$ | | 1.31 | | not matchable |

## 4. Rig knobs

| Knob | Sets | Hardware |
|---|---|---|
| $P_{02}/p_3$ | $M_3$, then $M_2$ and $\Phi$ through the choked throat | Sonic valve or vacuum tank on the exhaust |
| Gauze | Spanwise $\beta_2(r)$, $P_{02,r}(r)$, $M_{2,r}(r)$ | Designed once for this rotor |
| $P_{02}$ | $Re_c$ | Storage tank or heated-line pressure |
| $T_0$ | $\gamma$, and the mass flow that a given $Re_c$ costs | Hot/cold line mixing, 300–1090 K |
| $s$ | $\dot m$, the $P_0$ required, and blade size for probes | Fixed at manufacture |

## 5. Sizing equations

At the inlet static state, with $\rho = p/RT$ and $W = M\sqrt{\gamma RT}$:

$$
Re_c = \frac{\rho W c}{\mu} = \frac{p_2\,M_2\sqrt{\gamma}\;s\,c_{eng}}{\mu(T_2)\sqrt{R\,T_2}}
$$

$$
\dot m = \rho_2 W_2 \cos\beta_2\,A = Re_c\;\mu(T_2)\cos\beta_2\,\frac{A_{eng}}{c_{eng}}\;s
$$

So with $M$ and $Re_c$ matched:

$$
\dot m \propto Re_c\,\mu(T)\,s \qquad\qquad P_{02} \propto \frac{Re_c\,\mu(T)\sqrt{T_0}}{s}
$$

The exit static pressure comes from the engine's isentropic exit Mach, using the rig's own $\gamma$:

$$
\frac{P_{02}}{p_3} = \left(1+\frac{\gamma_{rig}-1}{2}M_{3,is}^2\right)^{\frac{\gamma_{rig}}{\gamma_{rig}-1}}
$$

The hot-line share of the flow follows from an enthalpy balance between the 300 K and 1090 K lines:

$$
x_{hot} = \frac{h(T_0) - h(300\,\text{K})}{h(1090\,\text{K}) - h(300\,\text{K})}, \qquad x_{hot}\,\dot m \le 4\ \text{kg/s}
$$

## 6. Operating point

All rows match $Re_c = 5.26\times10^5$ and the Mach targets. The $\Phi$ error column comes only from the $\gamma$ mismatch.

| $T_0$ [K] | $\gamma$ | $s$ | Span [mm] | $P_{02}$ [bar] | $p_3$ [kPa] | $\dot m$ [kg/s] | Hot line [kg/s] | $\Phi$ error | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 300 | 1.41 | 0.50 | 12.0 | 2.48 | 122 | 4.63 | 0 | +2.9 % | Exhaust valve unchoked |
| 300 | 1.41 | 0.75 | 17.9 | 1.66 | 82 | 6.94 | 0 | +2.9 % | Vacuum tank, ~15 s run |
| 450 | 1.40 | 0.50 | 12.0 | 4.18 | 206 | 6.32 | 1.17 | +2.6 % | Feasible |
| **600** | **1.38** | **0.50** | **12.0** | **5.97** | **297** | **7.77** | **2.86** | **+2.1 %** | **Baseline** |
| 600 | 1.38 | 0.60 | 14.3 | 4.97 | 247 | 9.33 | 3.43 | +2.1 % | Larger blade, above commissioned flow |
| 600 | 1.38 | 0.75 | 17.9 | 3.97 | 197 | 11.66 | 4.29 | +2.1 % | Hot line exceeded |

Use these hard limits to choose a point:

1. Hot-line flow $x_{hot}\dot m \le 4$ kg/s.
2. $p_3 \gtrsim 1.9$ bar, so the exhaust sonic valve chokes against atmosphere (critical ratio 0.528). This decouples the test section from downstream conditions and avoids short vacuum-tank runs.
3. Total $\dot m$ within the supply. The demonstrated range is 6.7–8.2 kg/s.

**Baseline: $T_0 = 600$ K, $s = 0.5$.** It meets all three limits and gives the smallest $\gamma$ error available. Move to $s = 0.6$ only if a 12 mm span is too short for the five-hole probes; that point still meets the hard limits but runs above the demonstrated flow.

## 7. Implementation in `TestConditions.py` (Test Setup Parameters)

1. Inputs: $T_0$ and $s$.
2. Rig $\gamma$ at the inlet static temperature $T_2 = T_0/(1+\frac{\gamma-1}{2}M_{2,r}^2)$, iterated with CoolProp.
3. $P_{02}$ by solving $Re_c(P_{02}) = $ `ROTOR_INLET_REYNOLDS` at midspan, with chord $s\,c_{eng}$.
4. $p_3$ from $M_{3,is}$ and $\gamma_{rig}$.
5. $\dot m$ from $\rho_2 W_2\cos\beta_2\,s^2 A_{eng}$, then $x_{hot}\dot m$.
6. Rig $\Phi$ compared against `CORRECTED_MASS_FLOW`, as a check only.
7. Gauze target profiles from hub to tip, normalised by midspan: $\beta_2(r)$, $M_{2,r}(r)$ and $P_{02,r}(r)/P_{02,r,mid}$.
8. Supply pressure at the gauze inlet (plane P1) equal to $P_{02}$ plus the gauze loss $Y_g$.

## 8. Verification on the rig

| Measured | Plane | Check |
|---|---|---|
| $\dot m$ (critical venturi), $P_0$, $T_0$ | Supply, P1 | $\Phi_{rig}$ within the $\gamma$ offset (+2.1 %) of 0.0355 |
| Kiel and five-hole traverses | P2 (20 mm upstream of the leading edge) | $M_{2,r}(r)$, $\beta_2(r)$, $P_{02}(r)$ against the gauze targets |
| Hub and shroud static taps | P3 (0.5 axial chord downstream) | $P_{02}/p_3$ gives $M_{3,is} = 1.056$ |
| Five-hole traverse | P3 | Loss $Y = (P_{02}-P_{03})/(P_{03}-p_3)$, mixed out |

A $\Phi$ error well beyond the $\gamma$ offset points to incidence or throat area (manufacturing or stagger), not to the operating point.

## 9. Not reproduced

- $\gamma$: 1.38 in the rig against 1.31 in the engine. Mach is matched because it controls the shock system and loss, so $\Phi$ reads about 2 % high.
- Rotation: no Coriolis or centrifugal terms in radial equilibrium, and no rothalpy change through the row.
- Tip-clearance flow, coolant ejection, unsteady vane wakes, and the engine wall-to-gas temperature ratio, so heat transfer is not representative.
