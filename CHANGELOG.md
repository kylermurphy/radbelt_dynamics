# Changelog

What changed, why, and how it was checked. Newest first.

## 2.3.0 (unreleased)

Runs that do not ask for the new options give the same results as 2.2.0, except
for Van Allen Probe and GOES files loaded from disk (see Fixed).

### Added

- **Last closed drift shell** (`radbelt1d.drift_shell`). The largest L* whose drift
  path closes in a magnetic field model, T01S or T89, from hourly OMNI data. Give it
  to a run as the `"LCDS"` driver and it replaces the Kp-only magnetopause limit.
  Plots draw it.
- **Moving outer boundary.** `moving_boundary()` places a GOES measurement at the L*
  where it was made, and `solve(..., L_outer_func=)` or
  `run_mu_sweep(..., moving=True)` applies it.
- **GOES L* in T01S**: `download_goes_range(..., lstar="T01S", omni=omni)`.
- `examples/goes_drift_shell.py`, which makes the table and figures in the README.
- Sections 7 and 8 of `notebooks/05_goes_boundary.ipynb`.
- `notebooks/07_compare_model_choices.ipynb`: 27 combinations of losses, magnetopause
  limit and `D_LL` model at four `mu`, with three outer boundaries (324 runs). For
  September 2017 the loss model changes the error most. The best `D_LL` model depends
  on the losses and the boundary. Runs with no losses score well for the wrong reason:
  they probably hide the missing chorus acceleration.
- An `lstar` install extra, for SpacePy.

### Why, and what it showed

GOES-boundary runs of September 2017 came out far too low. Two causes were suspected.

- **GOES held at L* 6.6: confirmed, and the larger one.** Moving the boundary cuts the
  typical error at `mu` 1000 from 481% to 136%.
- **The Kp-only limit: not fixed by a better limit.** The last closed drift shell
  raises the error to 558% with GOES at 6.6. With a moving boundary it gives 185%, the
  Kp limit 136% and no limit 104%. That is why the Kp limit stays the default.

This is one storm. `docs/verification.md` has the limits of the method.

### Fixed

- **Van Allen Probe and GOES files loaded from disk use the measured magnetic field.**
  `load_rbsp_fedu` and `load_goes_mps` used a dipole unless they were given
  `field_files`, while the download functions used the measured field, so the same
  data gave different PSD. They now download the matching field files (about 1 MB per
  day). `field_files=None` gives the dipole.
- **Going without the measured field always gives a `MissingFieldWarning`**: when you
  choose the dipole, when the field can't be downloaded, and when there are no files.
  A failed field download no longer stops the download functions.
- README: the install steps clone this repository, and list the `lstar` extra.
- `CITATION.cff` has the same version as the package.

### How it was checked

- 14 new tests: the search on shells with a known edge, storm against quiet, the
  moving boundary against a shorter grid, gaps, caching and the sweep.
- A shorter time step gives the same scores within a few percent.
- Van Allen Probe L* recomputed in T01S, so that model and data use the same field:
  the errors rise, the order of the six cases does not change.

## 2.2.0 (unreleased)

**Results change with this version.** Every absolute PSD value is 2.998e10 times
smaller (a units fix), and runs that start from Van Allen Probes data change
because of the MagEIS fix below. Colour limits and thresholds written for
earlier versions need updating.

### Added

- **Plotting** (`radbelt1d.viz`). About 20 functions: PSD maps with the
  magnetopause and plasmapause drawn on them, observations, model beside data
  with their ratio, profiles, time series, skill scores, drivers, boundaries,
  loss rate against `mu` and energy, loss and `D_LL` through a run, and whole
  sweeps. One-panel functions accept `ax=`.
- **Comparison and skill scores** (`radbelt1d.metrics`). `compare()` matches a run
  with spacecraft data in 3 h by 0.1 L* cells. Scores are median symmetric
  accuracy, signed bias, correlation, prediction efficiency and the fraction
  within a factor of 2, overall and by L*. `persistence()` gives a baseline.
- **Energy-dependent electron lifetimes** (`radbelt1d.losses`). Chorus from Gu et
  al. (2012) outside the plasmapause and hiss from Orlova et al. (2016) inside.
  Use `EnergyDependentLoss(mu)`, or `loss_model="energy"` in `run_mu_sweep`. The
  default is unchanged.
- **Common spacecraft format** (`radbelt1d.spacecraft.SpacecraftFlux`) with
  `combine()`. It is still a dict, so existing code works.
- **Van Allen Probe A**: `download_rbsp_fedu_range(..., probe="a" | "b" | "ab")`.
  The default is still probe B.
- **Archived GOES-16 to GOES-19** (`radbelt1d.data_loader.goes_archive`), and
  `run_mu_sweep(..., boundary_fedu=)` to take the boundary from it.
- `fixed_mu_boundary`, `sweep_result`, `magnetopause_limit`, `shue_standoff`. The
  solver's result now includes `"drivers"`.
- `examples/september_2017.py`: a real storm from data to scores and figures.
- Four tutorial notebooks, on real September 2017 data: scoring a storm (`03`),
  electron losses (`04`), the GOES boundary and the magnetopause (`05`), and adding
  a spacecraft (`06`). `06` converts THEMIS energy flux to particle flux and finds
  that only its channels below about 100 keV agree with Van Allen Probe B.

### Fixed

- **`mu` uses the magnetic field each spacecraft measured**, not a dipole: EMFISIS
  for the Van Allen Probes and the GOES magnetometer for archived GOES. It is mapped
  to the magnetic equator, where the modelled electrons mirror. Observed PSD at L*
  4.5 to 5.5 in September 2017 rises by a median factor of 1.5 to 2.8, depending on
  `mu`. All results change. `data.without_field()` gives the dipole.
- **GOES 90-degree flux** comes from the telescope nearest 90 degrees to the measured
  field. It was always telescope 4, which looked at about 64 degrees that month.
- **MagEIS channels near 3.5 and 4.0 MeV are no longer used.** They read several
  times below REPT, and the ECT team's merged product drops them (Boyd et al.,
  2019). Observed PSD at `mu` = 4000 MeV/G and L* 3.5 to 4.5 rises by a median
  factor of 1.7. Runs at `mu` = 2000 and 4000 change; 500 and 1000 barely do.
- **REPT channels at 15.2 and 20 MeV are no longer used.** They are integral, not
  differential. The 1.8 MeV channel is left out below L* 2.8, where it is not valid.
- **REPT zeros are kept.** They were replaced by values interpolated between the
  samples that had counts, which filled the slot region.
- **Real-time GOES >2 MeV flux** was divided by a width of 1 MeV. GOES-16 measures
  0.28 MeV (0.24 to 0.35), so PSD from `GOESBoundary.from_swpc` rises 3.6 times.
- **Units are read from each file** (`radbelt1d.units`). Energy flux is converted;
  integral and omnidirectional flux raise an error.
- **False dropouts in Van Allen Probes PSD.** The loader took the first record of
  each day as the MagEIS energy grid. Some days start with a record that lists
  only 7 or 14 of the 21 channels, and the rest were then dropped for the whole
  day. PSD was interpolated across the missing energies, up to about 60 times
  too low at `mu` = 1000 MeV/G. This hit 7 of the 33 days from 2017-08-30 to
  2017-10-01 (31 August; 2, 3, 5, 6, 12 and 29 September), including the day
  that supplies the initial condition in both notebooks.
- **PSD units.** `flux_to_psd` left out the factor `1/c`, so values were not in
  the (c/MeV/cm)^3 they were labelled with. Ratios and profile shapes were not
  affected.
- **Boundary smoothing** averaged a fixed number of samples, not hours, and halved
  the first and last values. It is now a window in time.
- **Sweep driver times.** `OMNIData.driver_arrays()` counts days from the start
  but `run_mu_sweep` needs day of year. Passing one to the other silently froze
  every driver at its last value. Use `driver_arrays(time_axis="doy")`; a driver
  that misses the run now raises an error.
- REPT flux is no longer interpolated across a missing day.
- Plots: PSD that is exactly zero is drawn grey and no longer stretches the colour
  scale to 1e-20.
- Downloads are retried after a dropped connection, and an empty directory listing
  is no longer cached. `OMNIData` can be pickled.

### Changed

- `fedu_psd_at_mu` is about 40 times faster, with the same values.
- `matplotlib>=3.7` is required. The `goes` extra now includes `h5py`.
- Both notebooks were rerun with the fixes and use the new plots.

### How it was checked

- Unit tests for every item above; none need the network.
- `tests/test_from_flux.py` starts from synthetic flux in each instrument's units
  and compares a full run with an exact solution. The full record of the physics,
  units and solver check is in [`docs/verification.md`](docs/verification.md).
- Lifetimes: hiss matches the `rbamlib` package. Chorus is 57.6 times longer than
  in `rbamlib` 26.2, whose Kp scaling appears to have a misplaced factor; ours
  matches the wave amplitudes printed in arXiv:1909.08615, Table 1.
- GOES-16 against Van Allen Probe B at neighbouring L* (6.0 and 5.5 to 5.7) in
  September 2017: median PSD within a factor of about 3 for `mu` 500 to 4000.
- Probes A and B on 2017-09-01: initial conditions within a factor of 1.5.
- September 2017 runs, scores in the README.

### Known limits

- With a boundary at L* 6.6, sharp zeros from magnetopause shadowing make the
  Crank-Nicolson scheme ring for a few hours at very high Kp. On 1-12 September
  it changed later PSD by about 4% or less at `dt_hours=0.5`, and up to 21% at
  1.0, compared with 0.01.
- The Kp-only shadowing limit looks too severe for this storm; see the README.
- Chorus lifetimes are held at their 2 MeV value above 2 MeV. EMIC waves and local
  acceleration are not modelled.
- GOES L* is set to 6.6 by default. Field models put it between 4.75 and 6.65
  during 6-8 September 2017.

## 2.1.0

Baseline for this changelog.
