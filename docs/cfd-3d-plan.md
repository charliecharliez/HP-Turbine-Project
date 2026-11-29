# 3D CFD plan (ADS CFD Code Leo)

The project instructions make 2D midspan CFD required and a 3D full-stage calculation optional bonus work (p. 4). This plan adds a steady 3D stage calculation of the stage 1 vane and rotor with a mixing plane, plus a quasi-3D midspan stream-tube calculation that closes the one gap left in the required 2D deliverable.

## Status (2026-11-29)

| Phase | State |
|---|---|
| 1. 3D row geometry writer and single-row smoke test | Done: `Pipeline/CFD/row_geometry_3d.py` (flow path, centroid-stacked sections, 3D .AGF and .WAND writers) and `Pipeline/CFD/stage_3d.py` (full-span vane and rotor solved on their own). Both full-span rows mesh (about 180,000 to 200,000 nodes on 33 span planes, with the rotor tip-clearance mesh) and run; `tests/test_cfd_3d.py` runs them for a few iterations when ADS is installed. |
| 2. Quasi-3D midspan stream tube | Done. The midspan CFD step uses it on two span planes as its 2D model (`--model 2d`, default) and on five as its quasi-3D model (`--model quasi_3d`). The reference rotor runs at an inlet relative Mach of 0.622 to 0.645 against the meanline 0.646 (0.32 in the old constant-height 2D cascade). |
| 3 to 6 | Not started. |

Finding for phase 3: the full-span rotor solved on its own, with the uniform vane-exit state (absolute Mach 1.23) as its inlet condition, did not settle; after 4,000 iterations its inlet and exit mass flows still differed by 25 %. A supersonic absolute inflow is a poor boundary condition for a rotor, so phase 3 should feed the rotor through the mixing plane from the vane rather than run it alone.

## Why

| Need | 2D blade-to-blade now | 3D stage |
|---|---|---|
| Rotor at its design inlet condition | No: CFD inlet Mach 0.32 against 0.646 in the meanline. Code Wand cannot apply the 1.80 blade-height ratio in a 2D cascade. | Yes: the real endwalls carry the flare |
| Secondary and tip-clearance losses | Not modelled; compared against Kacker-Okapuu without secondary loss | Modelled; checks the full Kacker-Okapuu breakdown and the tip-clearance debit |
| Hub, midspan and tip Mach numbers (transonic designs, p. 3) | Midspan only | All spans, against radial equilibrium |
| Stage efficiency | Not available | Total-to-total and total-to-static from the mixed-out stage |
| AMBRA rotor-inlet target profiles (p. 3) | Not available | Relative total pressure, flow angle and Mach from hub to tip at the rotor inlet |

## Feasibility (checked 2026-11-29)

- ADS ships a working 3-row steady sample, `C:\Program Files\ADS\3D Multi Runs\3RowSteadyParallel` (vane, rotor, vane), driven from the command line: `wand.exe < case.WAND`, then `mpiexec -np 1 leo.exe Row1.LEO : -np 1 leo.exe Row2.LEO : ...`, one MPI process per row with mixing planes between rows.
- MS-MPI is installed at `C:\Program Files\Microsoft MPI\Bin` (not on PATH; the runner must add it).
- The sample meshes in 12 s with 541,476 nodes per row and runs at about 28,000 iterations per hour, so its 6,000 iterations take about 13 minutes on this machine with three processes. Its stage efficiency settles (80.4 %) by about 1,500 iterations, with inlet and exit mass flow within 0.2 %.
- `leo_omp.exe` takes a thread count per row (`mpiexec -np 1 leo_omp Row1.LEO 8 : -np 1 leo_omp Row2.LEO 8`), which lets a two-row stage use all 16 cores.
- The license expires around 2026-12-31.

## 3D row input (.AGF, `ITY=5`) and where each value comes from

| .AGF input | Meaning | Source in this code |
|---|---|---|
| `NBLADE` | Blades in the row | `BladeRow.blade_count` |
| `NSPAN`, `*SECTION` loops of `x, r*theta, r` | Airfoil sections from hub to tip | `BladeRow` hub, midspan and tip `BladeSection` outlines times the axial chord, wrapped onto each section radius; extra sections slightly beyond hub and tip so the endwalls cut through the blade |
| `*ENDWALL` `XL RL XU RU` | Hub and casing lines | Meanline annulus: `D_hub_2/D_tip_2` through the vane and gap (the meanline sizes the vane inlet with the station 2 annulus) and a smooth flare to `D_hub_3/D_tip_3` across the rotor |
| `XHUP ... RTDW` | Inlet and exit planes of the row | Row axial extent plus the inter-row gap |
| `RPMS` | Shaft speed, positive counter-clockwise looking downstream | `Inputs.N_shaft`, signed to match the code's "positive along rotation" tangential coordinate |
| `TCLS`, `TLECL/TMCCL/TTECL` | Rotor tip clearance | 1 % of the rotor blade height (`boundary_conditions.rotor_tip_clearance_ratio`) |
| `PSPAN MACHIN PTIN TTIN ALPIN PHIIN` (`NPROF` rows) | Vane inlet profile | Uniform stage inlet: 20 bar, 1850 K, axial, meanline `M_1`; hub and tip boundary layers through `HBL/TBL` |
| `PSOT` | Row exit static pressure at midspan | Vane: `P_s2` (initial guess for the mixing plane). Rotor: midspan `P_s3`, the stage back pressure |
| `GA`, `MOLWT`, `IGAMMA=1` | Gas model | As in the 2D cases: Leo's Cp(T) air |

## Phases

1. **3D row geometry writer and single-row smoke test.** Write `Pipeline/CFD/row_geometry_3d.py` to produce the 3D .AGF of one row from a `StageSolution`, with unit tests on the written file. Mesh and run the rotor alone (uniform relative inlet) to shake out section stacking, endwall cuts and the tip-clearance mesh. Expect Code Wand trouble similar to the 2D height-ratio failure; start from the sample's settings (`OUTYPE=8`, `ICLS=2`, `MBLD=-5`, `KSPAN=41`).
2. **Quasi-3D midspan stream tube (closes the 2D gap).** Use the same writer for a thin stream tube around midspan, 45 % to 55 % of the row's local meanline blade height, with inviscid endwalls (`EWALTYPE=3`) on 5 span planes (17 planes gave the same surface Mach, exit angle and exit Mach and losses within 4 %, at a third of the cost). The tube height blends from the row-inlet to the row-exit meanline height across the blade, so continuity and the rotor inlet Mach follow the design. Each row's tube uses its own height law rather than the stage flow path: a tube taken from the stage flow path puts the isolated vane's exit plane in the rotor's flare, which raised the vane exit angle by 5°.
3. **Stage with a mixing plane.** Generate the two-row case (`ITYPE=-3`, `NFILES=2`, one .LEO per row, `PRUN=1`) and the `mpiexec` command. Parse `-MPI-.OVERALL` (stage inlet to exit), each row's `.MIXEDAVG` radial profiles at upstream, leading-edge, trailing-edge and downstream stations, and `.LOAD` at hub, midspan and tip span planes.
4. **Comparison and outputs.** In `cfd_3d_report.json` and plots:
   - stage total-to-total and total-to-static efficiency and specific work against the meanline;
   - spanwise exit angle, absolute and relative Mach, and degree of reaction against radial equilibrium at hub, midspan and tip;
   - row losses against the full Kacker-Okapuu breakdown, and the rotor tip-clearance effect;
   - isentropic Mach at hub, midspan and tip;
   - rotor-inlet relative total pressure, angle and Mach from hub to tip, the AMBRA gauze targets;
   - Mach contours on span planes and a meridional view, convergence history, and y+.
5. **Pipeline and UI.** `main.py --cfd-3d`, `run_cfd_3d.py`, and a UI checkbox, writing to `<run>/cfd3d/`, following the 2D step's structure (diverged-run flagging, null-safe JSON, parallel solves).
6. **Optional mesh check.** Repeat the stage on two Code Wand presets (`MBLD=-4` and `-5`) if run time allows.

## Decisions taken

- **Axial gap between vane and rotor:** 0.3 vane midspan axial chords (`AXIAL_GAP_RATIO`), within the usual 0.2 to 0.5 for HP stages. The mixing plane sits mid-gap.
- **Stacking line:** each section's area centroid, aligned axially and in angle with the midspan centroid; the midspan leading edge sets the row's axial position.
- **Endwalls:** the station 2 annulus through the vane and gap, then a C1 smooth (smoothstep) flare from the rotor leading edge to its trailing edge. This keeps the meanline's station 2 at both the vane exit and the rotor inlet. The flare averages about 18° per endwall and peaks at about 26°, which is steep for an HP turbine and follows directly from the meanline's 1.80 blade-height ratio. A first version flared from the vane trailing edge instead; it diffused the vane exit flow and was dropped.
- **Run-time budget:** about 15 to 30 minutes per stage solution on this machine for sample-sized meshes.

## Timeline

- 2026-12-01 and 12-03 presentations: use the 2D results; the 3D stage will not be ready.
- Phases 1 and 2 are done; phase 2 completes the required 2D deliverable at design conditions.
- Phases 3 and 4 for the 2026-12-14 report as bonus work; phase 5 if time remains.
- All runs before the license expires around 2026-12-31.
