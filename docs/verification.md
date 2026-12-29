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

1. **Dipole field.** `mu` is computed with a dipole of 0.312 G. On six days of
   September 2017 the field model in the RBSP files gives an equatorial field of
   0.76 of that at L* 4.5 to 5.5 (0.92 at 2.5 to 3.5). Using the model field at the
   spacecraft raises observed PSD there by a median factor of 1.3 to 2.2, depending
   on `mu`. The 0.312 G value is also about 4.5% above the 2017 dipole; that alone
   changes PSD by 10 to 25%.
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
