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

1. **Dipole in the loss model.** Spacecraft `mu` uses the measured field, mapped to the equator (below), but
   `EnergyDependentLoss` still finds the electron's energy with a 0.312 G dipole.
   That is about 4.5% above the 2017 dipole.
2. **Off the equator** a locally 90-degree electron does not have K = 0. K reaches
   about 0.1 G^0.5 Re on this orbit. The field is mapped to the equator; the small
   pitch-angle correction to the flux is not made (below).
3. `load_rbsp` (FESA) and `GOESBoundary.from_swpc` work at one **energy**, not one
   `mu`. Use `fixed_mu` for science runs.
4. `loss_timescale` places the plasmapause with the current Kp. Carpenter & Anderson
   use the 24 h maximum, as `losses.plasmapause_L` does when given `Kp_max24`.
5. `map_to_solver_boundary` multiplies by 0.01 when the satellite is well inside the
   boundary. That is a choice, not a derived value.
6. OMNI hourly means are placed at the start of their hour, so drivers lead by half
   an hour.
7. The archived GOES L* is still the label 6.6 by default. `lstar="T01S"` with
   `moving_boundary` replaces it (see the last section).

## Measured magnetic field

| | Van Allen Probe B | GOES-16 |
|---|---|---|
| Source | EMFISIS Level 3, 4 s | Magnetometer Level 2, 1 min averages |
| Unit in the file | nT | nT |
| Gaps, 30 Aug to 1 Oct 2017 | None longer than a minute; 174 of 712,798 samples flagged | 54 of 792 hourly averages dropped (gap, or no telescope within 20 degrees of 90) |
| Measured / model field in the file, median | 0.97 to 0.98 | - |
| Mapped to the equator with | `B_Eq / B_Calc` in the MagEIS files (Olson-Pfitzer quiet, IGRF) | Dipole ratio at the satellite's magnetic latitude, 0.90 |
| Mapped / dipole field, median | 0.85 at L* 3-4, 0.77 at 4-5, 0.73 at 5-6.5 | 0.88 at 6.6 |
| Quality | Science | **Unvalidated before 2018-08-29** |

### Why the field is mapped to the equator

The model is for K = 0, electrons that mirror at the magnetic equator. By Liouville's
theorem a locally 90-degree electron has the same flux at the same energy all along
its field line, but its `mu` is set by the field where it mirrors. The probe is off
the equator most of the time: `B_Eq / B_Calc` has a median of 0.94 and a 5th
percentile of 0.68. With the unmapped field, PSD at one L* jumps from pass to pass
as the latitude changes. Typical change of ln(PSD) between neighbouring 3 h
bins, 11 to 25 September 2017 (dipole / measured at the probe / mapped):

| `mu` (MeV/G) | L* 3.5 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|
| 500 | 0.05 / 0.21 / 0.05 | 0.08 / 0.21 / 0.09 | 0.09 / 0.16 / 0.10 | 0.09 / 0.24 / 0.10 |
| 1000 | 0.06 / 0.32 / 0.06 | 0.08 / 0.40 / 0.09 | 0.09 / 0.33 / 0.11 | 0.08 / 0.20 / 0.11 |
| 2000 | 0.08 / 0.47 / 0.09 | 0.11 / 0.25 / 0.10 | 0.11 / 0.40 / 0.12 | 0.10 / 0.37 / 0.11 |
| 4000 | 0.12 / 0.72 / 0.13 | 0.17 / 0.68 / 0.19 | 0.16 / 0.48 / 0.16 | 0.13 / 0.30 / 0.12 |

The synthetic test flies the probe off the equator too, and fails if the mapping is
left out or turned upside down.

### What the mapping leaves out

- The 90-degree flux at the probe belongs to an equatorial pitch angle below 90
  degrees, so it is slightly lower than the K = 0 flux. Judged from the measured
  pitch-angle shape near 600 keV, the median is 1% (13% at L* 5.5) and the 95th
  percentile 13 to 28%.
- L* in the files is for locally 90-degree electrons, not K = 0.
- The GOES ratio is a dipole's. IGRF gives 0.88. Olson-Pfitzer quiet gives 0.77 to
  0.89, lowest near midnight. T89 with storm-level Kp falls to 0.2 to 0.4 on the
  night side, so GOES is least certain there.
- GOES pitch angles are worked out from the field and the telescope directions. The
  product's ReadMe gives their order; the flux agrees with it, being highest in the
  telescope nearest 90 degrees and lowest in the one furthest away.

### Effect on September 2017

Median change in observed PSD, mapped field over dipole:

| `mu` (MeV/G) | L* 2.5-3.5 | 3.5-4.5 | 4.5-5.5 | 5.5-6.2 | GOES-16, 6.6 |
|---|---|---|---|---|---|
| 500 | 1.29 | 1.31 | 1.92 | 1.96 | 1.44 |
| 1000 | 1.28 | 1.85 | 1.46 | 1.66 | 1.55 |
| 2000 | 1.64 | 1.86 | 2.75 | 2.43 | 1.57 |
| 4000 | 2.09 | 2.80 | 2.63 | 3.04 | 1.76 |

With the RBSP-B boundary, 19 of 24 runs have a lower error than with the dipole, and
the correlation is higher in all 24. With the GOES-16 boundary, 23 of 24 have a
higher error: the observations inside rise more than the boundary does, so runs that
were already too low fall further behind. GOES-16's fixed L* and the Kp-only
magnetopause limit were the suspects. The next section tests both.

## Last closed drift shell and GOES L*

`radbelt1d.drift_shell` finds, hour by hour, the largest L* whose drift path closes.
It starts at midnight, traces to the field minimum, asks IRBEM (through SpacePy) for
the L* of 90-degree electrons, and bisects in radius. Staples et al. (2022, JGR Space
Physics) use the same definition, library and field model (T01S).

### Checks

| Check | Result |
|---|---|
| Search on made-up drift shells with a known edge, including L* that falls with radius | Finds the largest closed L* within the tolerance |
| More disturbed inputs, T89 and T01S | Shell moves inward |
| Moving boundary held at one L* | Same answer as a grid that ends there |
| Time step 0.5 h against 0.1 h, `mu` 1000, T01S L* | Error 187% / 181% with the shell; 105% / 105% with no limit |
| Coarse against fine field-line steps, GOES-16, 1 month | L* within 0.06 |

### September 2017

- The shell in T01S runs from 4.5 to 10.2, median 7.8. It is inside L* 6.6 for 3.8
  days of the month. T89, which knows only Kp, gives 3.3 days.
- GOES-16's L* in T01S runs from 4.2 to 7.9, median 5.9.
- **The fixed L* of 6.6 does add to the GOES error.** At `mu` 1000, moving the
  boundary alone takes the error from 481% to 136%.
- **The shell alone does not help.** With GOES at 6.6 the error rises from 481% to
  558%, because the shell is inside 6.6 for longer than the Kp limit is.
- With both, 185%. With the moving boundary and no limit, 104%.
- Which hours are used matters as well. With no limit and GOES still labelled 6.6,
  keeping only the hours when its quiet-model L* was 6.0 to 6.2 cut the error from 263%
  to 163%, partly by skipping the 8 September dropout.

### Are the observations in the same L*?

No. The Van Allen Probe files give L* in the static Olson-Pfitzer quiet model, while
the shell and the moving boundary are in T01S. T01S puts the same electrons
at a lower L*, by 0.2 in the median and more than 0.6 in 5% of the records. We
recomputed probe B's L* in T01S as a test and scored again (`mu` 1000, error in
percent):

| GOES L* | Limit | Probe L* from the files | Probe L* in T01S |
|---|---|---|---|
| 6.6 | Kp | 481 | 576 |
| 6.6 | last closed shell | 558 | 652 |
| 6.6 | none | 263 | 334 |
| T01S | Kp | 136 | 199 |
| T01S | last closed shell | 185 | 258 |
| T01S | none | 104 | 143 |

Every error is higher and the order does not change, so the conclusions above do not
come from mixing two kinds of L*. It does mean the scores with the files' L*
look better than a consistent comparison would. The recomputed L* is not in the
package.

### Limits

- **One storm.** "No limit scores best" should not be read as a general result.
- **A sharp edge.** Everything beyond the shell is lost within one time step, and
  the observations do not reach zero that way.
- **Hourly inputs.** Magnetopause crossings that last minutes are missed.
- **Gaps.** OMNI has no solar wind for parts of 10 and 22-23 September. Limits and
  boundaries are drawn straight across.
- **K = 0 only.** The shell for other pitch angles differs.
- **Still too low.** Every run has a negative bias. The model has chorus loss but no
  chorus acceleration.
