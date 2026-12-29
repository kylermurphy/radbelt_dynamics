# Physics, units and solver check (2026-12-29)

What was checked, against what, and what is still open. The tests named here are
in `tests/test_from_flux.py` unless stated.

## Equations

| Item | Checked against | Result |
|---|---|---|
| `f = j / (c p^2)` in (c/MeV/cm)^3 | Derived again in SI from `j = p^2 f`, CODATA constants | Correct, including `1/c` (within 1e-5) |
| `mu` and energy, 90 degrees | `p^2 / (2 m B)` in SI | Correct for the field used; see "dipole field" below |
| Brautigam & Albert (2000) `D_LL` | Formula printed in arXiv:1909.08615, Eq. 3 | Correct |
| Ozeke et al. (2014) `D_LL` | `rbamlib`; the paper's text gives the electric scale as 2.156e-8 per day | Agrees; typeset equations not viewed |
| Murphy et al. (2023) `D_LL` | Form, log10, normalisation and L* range in the paper | Form correct; **Table S2 numbers not checked** |
| Hiss lifetime, Orlova et al. (2016) | The paper's own text: 20 coefficients, limits, days, mean MLT 18.007 and Kp 2.683 | Magnitudes agree; minus signs are lost in the extracted text and agree with `rbamlib` |
| Chorus lifetime, Gu et al. (2012) | Kp scaling derived from the wave amplitude in arXiv:1909.08615, Table 1 | Scaling correct (`rbamlib` 26.2 is 57.6 times too short). **Fit coefficients not checked against the paper** |

## Solver

- Exact solution with Brautigam & Albert `D_LL`, loss and a moving boundary
  (Bessel functions, no source term): second order in L* and time, error 1.3e-4 of
  the peak with 145 points and 0.5 h steps.
- Steady state without loss: error 8e-5 of the boundary value.
- Smoothly varying Kp and boundary: second order in time. A sudden jump at the
  boundary reduces this to first order.

## Units stated by each product

| Product | Stated unit | Kind |
|---|---|---|
| MagEIS L3 `FEDU_CORR` | cm-2 s-1 sr-1 keV-1 | Differential particle flux |
| MagEIS L2 `FESA` | cm-2 s-1 sr-1 keV-1 | Differential particle flux |
| REPT L3 `FEDU`, L2 `FESA`, 1.8 to 12.3 MeV | cm-2 s-1 sr-1 MeV-1 | Differential particle flux |
| REPT 15.2 and 20 MeV | cm-2 s-1 sr-1 | **Integral** |
| GOES-16 to 19 MPS-HI, ten channels | cm-2 s-1 sr-1 keV-1 | Differential particle flux |
| GOES >2 MeV, archive | cm-2 s-1 sr-1 | Integral |

Read from the files themselves, except the REPT integral channels (Level-2 file
notes and the provider's caveats page). None is an energy flux. The real-time
NOAA feed could not be reached; its units are taken to match the archive.

## The synthetic test that starts from flux

A known PSD is turned into MagEIS, REPT and GOES files in their own units, read by
the real loaders, and run through the model. The result must match the exact
solution within 6% in absolute units. Each error below was planted in turn:

| Planted error | Flux test | PSD-only tests |
|---|---|---|
| `1/c` missing | fails | pass |
| keV read as MeV | fails | pass |
| Energy flux read as particle flux | fails | pass |
| Rest energy left out of gamma | fails | pass |
| Factor of 2 in `mu` | fails | pass |
| Surface field wrong | fails | pass |
| MagEIS channels above 3 MeV kept | fails | pass |
| `D_LL` halved | fails | fail |
| Wrong Jacobian in the solver | fails | fail |

## Known approximations, not changed

1. **Dipole in the loss model.** Spacecraft `mu` uses the measured field (below), but
   `EnergyDependentLoss` still finds the electron's energy with a 0.312 G dipole.
   That is about 4.5% above the 2017 dipole.
2. **Off the equator** a locally 90-degree electron does not have K = 0. K reaches
   about 0.1 G^0.5 Re on this orbit.
3. `load_rbsp` (FESA) and `GOESBoundary.from_swpc` work at one **energy**, not one
   `mu`. Use `fixed_mu` for science runs.
4. `loss_timescale` places the plasmapause with the current Kp. Carpenter & Anderson
   use the 24 h maximum, as `losses.plasmapause_L` does when given `Kp_max24`.
5. `map_to_solver_boundary` multiplies by 0.01 when the satellite is well inside the
   boundary. That is a choice, not a derived value.
6. OMNI hourly means are placed at the start of their hour, so drivers lead by half
   an hour.
7. The archived GOES L* is still the label 6.6, whatever the field does.

## Measured magnetic field

| | Van Allen Probe B | GOES-16 |
|---|---|---|
| Source | EMFISIS Level 3, 4 s | Magnetometer Level 2, 1 min averages |
| Unit in the file | nT | nT |
| Gaps, 30 Aug to 1 Oct 2017 | None longer than a minute; 174 of 712,798 samples flagged | 54 of 792 hourly averages dropped (gap, or no telescope within 20 degrees of 90) |
| Measured / dipole field, median | 0.79 to 0.81 at L* 4 to 6.5 | 0.97 at 6.6 |
| Measured / model field in the file, median | 0.97 to 0.98 | - |
| Quality | Science | **Unvalidated before 2018-08-29** |

The FEDU pitch angles are local, so the 90-degree bin goes with the local measured
field. For GOES the pitch angles are worked out from the field and the telescope
directions. The product's ReadMe gives their order; the flux agrees with it, being
highest in the telescope nearest 90 degrees and lowest in the one furthest away.

Median change in observed PSD, measured field over dipole, September 2017:

| `mu` (MeV/G) | L* 2.5-3.5 | 3.5-4.5 | 4.5-5.5 | 5.5-6.2 | GOES-16, 6.6 |
|---|---|---|---|---|---|
| 500 | 1.06 | 1.09 | 1.67 | 1.20 | 0.96 |
| 1000 | 1.06 | 1.50 | 1.30 | 1.01 | 1.01 |
| 2000 | 1.12 | 1.46 | 2.29 | 1.28 | 1.02 |
| 4000 | 1.28 | 2.03 | 2.10 | 1.38 | 1.14 |

Scores with the RBSP-B boundary go both ways. Scores with the GOES-16 boundary all
get worse: the observations inside rise while the boundary hardly moves, so runs that
were already too low fall further behind. GOES-16's fixed L* and the Kp-only
magnetopause limit are the likely places to look next.
