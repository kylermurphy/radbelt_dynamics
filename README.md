# radbelt1d

A 1D Fokker-Planck radial diffusion model for Earth's radiation belts, with a
plug-and-play, driver-based `D_LL` interface.

[![tests](https://github.com/jonnyrae/radbelt_dynamics/actions/workflows/tests.yml/badge.svg)](https://github.com/jonnyrae/radbelt_dynamics/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<!-- Add the Zenodo DOI badge here after the first archived release, e.g.:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

## What this is

`radbelt1d` solves the 1D radial diffusion equation for electron phase space
density (PSD) at fixed first and second adiabatic invariants (mu, K):

```
df/dt = L^2 d/dL [ D_LL / L^2 . df/dL ] - f/tau + S(L, t)
```

using an unconditionally stable, second-order Crank-Nicolson scheme
(theta = 0.5) with Dirichlet boundary conditions. Radial diffusion is the
dominant transport process shaping the outer electron radiation belt on
timescales of hours to days (Schulz & Lanzerotti, 1974), and this package
gives you a fast, well-tested 1D solver for it plus the surrounding
machinery (initial/boundary conditions, loss, magnetopause shadowing,
satellite data ingestion) needed to actually drive it with real or
synthetic geomagnetic activity.

The radial diffusion coefficient `D_LL` is the extensibility point of the
package: it is *anything callable* as `D_LL(L, drivers) -> ndarray` (day⁻¹),
where `drivers` is a mapping of named environmental quantities (e.g. `Kp`,
`Sym_H`, `Bz`, `V`, `Pdyn`) at the current time. This lets a `D_LL`
formalism be parameterised by whatever combination of solar-wind or
geomagnetic features it needs, not just Kp — including the four-component,
solar-wind-driven form of Murphy et al. (2023).

## Installation

Requires Python ≥ 3.9.

```bash
git clone https://github.com/kylermurphy/radbelt_dynamics.git
cd radbelt_dynamics
pip install -e .
```

Core dependencies (`numpy`, `scipy`, `matplotlib`) are installed
automatically. A few modules use optional, separately installable
dependencies and degrade gracefully (with a clear error at the point of use)
if they're missing:

| Extra | Installs | Enables |
|-------|----------|---------|
| `.[rbsp]`  | `cdflib`   | Loading Van Allen Probes (RBSP) ECT-REPT / MagEIS CDF data (`radbelt1d.data_loader.rbsp_fesa`, `radbelt1d.data_loader.rbsp_fedu`) |
| `.[goes]`  | `requests`, `h5py` | Downloading real-time GOES electron flux / Kp from NOAA SWPC (`radbelt1d.data_loader.goes`), reading archived GOES-16 to GOES-19 files (`radbelt1d.data_loader.goes_archive`), and faster downloads generally (`radbelt1d.data_loader.omni`/`rbsp_fedu` fall back to `urllib` without it) |
| `.[sweep]` | `joblib`   | Parallel multi-core `mu` sweeps (`radbelt1d.sweep`); falls back to `concurrent.futures` if not installed |
| `.[lstar]` | `spacepy`  | L* and the last closed drift shell in a magnetic field model (`radbelt1d.drift_shell`, `radbelt1d.data_loader.goes`, `radbelt1d.data_loader.goes_archive`) |
| `.[dev]`   | `pytest`   | Running the test suite |

[SpacePy](https://spacepy.github.io/), in the `lstar` extra, has its own build
requirements, so it is the one most likely to need extra setup. Without it,
`radbelt1d.data_loader.goes` falls back to the L* = 6.6 dipole approximation.

Install everything else at once for development (add `lstar` for SpacePy):

```bash
pip install -e ".[dev,rbsp,goes,sweep]"
```

## Quick start

```python
from radbelt1d import RadialDiffusionSolver, initial_condition_gaussian

solver = RadialDiffusionSolver(N_L=121, dt_hours=0.5, dll_model="brautigam_albert")
f0 = initial_condition_gaussian(solver.L, f0=1e-4, L0=5.0, sigma=0.4)
result = solver.solve(t_total_days=10.0, f0=f0, Kp_func=2.0)

# result["t"]: time (days), result["L"]: L* grid, result["f"]: PSD (N_times x N_L)
```

Swap in a different, custom `D_LL` formalism by passing any callable:

```python
solver = RadialDiffusionSolver(
    dll_model=lambda L, drivers: 1e-9 * L**8 * (1 + drivers["Kp"]))
```

See [`examples/run_examples.py`](examples/run_examples.py) for complete,
runnable simulations (quiet time, a synthetic storm, a `D_LL` model
comparison, and solar-wind-feature-driven diffusion).

New in 2.2: plotting, skill scores, energy-dependent losses, Van Allen Probe A
and archived GOES boundaries. Absolute PSD values changed, because of a units
fix. See [`CHANGELOG.md`](CHANGELOG.md).

## Bundled D_LL formalisms

| Model | Registry alias | Drivers required | Reference |
|-------|-----------------|-------------------|-----------|
| Brautigam & Albert (2000) | `"brautigam_albert"` | `Kp` | Brautigam & Albert (2000), *JGR*, 105(A1), 291-309 |
| Ozeke et al. (2014) | `"ozeke"` | `Kp` | Ozeke et al. (2014), *JGR Space Physics*, 119, 1587-1605 |
| Murphy et al. (2023) | `"murphy_2023"` | `Sym_H`, `Bz`, `V`, `Pdyn` | Murphy et al. (2023), *Space Weather*, 21, e2023SW003440, doi:10.1029/2023SW003440 |

All three are `dataclass`-based implementations of the
`radbelt1d.diffusion.DiffusionCoefficient` protocol; each electric/magnetic
component of Ozeke and Murphy et al. can be toggled on or off independently.
`radbelt1d.diffusion.LogLinearDLL` also exposes the generic multi-linear
`log10(D_LL) = intercept + sum a_j * x_j` regression engine underlying the
Murphy et al. (2023) form, for fitting/plugging in your own coefficients.

## Boundary conditions

The outer boundary is anything callable as `bc(t_days) -> float`
(`radbelt1d.boundary.BoundaryCondition`). Built-in sources:

- **Synthetic** — a constant or a hand-written function of time (e.g.
  `radbelt1d.physics.kp_profile_storm` for a synthetic storm Kp profile).
- **Any satellite** — `radbelt1d.boundary.TimeSeries` wraps a time-tagged PSD
  array (with optional L* per sample) into a callable boundary; `build_boundary`
  applies running-mean smoothing and L*-aware mapping onto the solver's fixed
  outer boundary.
- **GOES** (`radbelt1d.data_loader.goes`) — downloads real-time GOES
  relativistic electron flux and Kp from NOAA SWPC and builds a ready-to-use
  `GOESBoundary` (requires the `goes` extra; optionally `spacepy` for IRBEM
  L*).
- **Archived GOES** (`radbelt1d.data_loader.goes_archive`) — the same idea for
  past events: `download_goes_range(t_start, t_end, satellite=16)` fetches
  5-minute MPS-HI electron flux (75 keV to 2.9 MeV, GOES-16 to GOES-19, from
  2017) from NOAA's archive, about 0.3 MB per day. L* is set to 6.6 unless you
  ask for a field model with `lstar="OPQUIET"`, `"T89"` or `"T01S"` (needs
  `spacepy`). See [Magnetopause and GOES L*](#magnetopause-and-goes-l) for why
  that matters.
- **RBSP** — builds initial conditions and boundary series from Van Allen
  Probes ECT-REPT FESA (fixed-energy, `radbelt1d.load_rbsp`) or merged
  MagEIS+REPT FEDU (fixed first-invariant `mu`, the physically correct
  quantity conserved by radial diffusion, `radbelt1d.fixed_mu`) CDF files.
  Loading the CDFs themselves is in `radbelt1d.data_loader.rbsp_fesa` /
  `radbelt1d.data_loader.rbsp_fedu` (requires the `rbsp` extra) — either
  from files already on disk, or, for FEDU,
  `radbelt1d.data_loader.rbsp_fedu.download_rbsp_fedu_range(t_start, t_end)`
  fetches and caches them directly from NASA SPDF (one CDF per day per
  instrument; capped at a month by default via `max_days=`, since files run
  ~30-50 MB each — pass a larger `max_days=` explicitly for longer ranges).
  `probe="a"`, `"b"` (default) or `"ab"` picks the spacecraft. Probe A has no
  MagEIS files for some days, including 3-25 September 2017.

### One format for every spacecraft

The FEDU and archived GOES loaders return a `SpacecraftFlux`: a dict of `doy`,
`L_star`, `energy`, `flux`, `source` and `year`. Everything that builds an initial
condition, a boundary or a comparison reads that, so spacecraft can be swapped or
merged, and a new mission only needs a loader:

```python
from radbelt1d import combine, fixed_mu_boundary, initial_condition_fixed_mu

both = combine(rbsp_a, rbsp_b)                          # no cross-calibration
f0 = initial_condition_fixed_mu(both, solver.L, mu, doy_start)
bc = fixed_mu_boundary(goes, L_bnd=6.6, mu=mu, t0_doy=doy_start)
```

Flux must be **differential particle flux**, electrons / (cm^2 s sr MeV). Some
missions publish energy flux, integral flux or flux per keV instead. Pass the
file's own unit text to `radbelt1d.units.to_differential_flux`, which converts
what can be converted and refuses the rest. The units of every product used here,
and how the physics was checked, are in
[`docs/verification.md`](docs/verification.md).

### Magnetic field

`mu` depends on the magnetic field, so the loaders also fetch the field each
spacecraft measured: EMFISIS on the Van Allen Probes and the magnetometer on GOES-16
to GOES-19. The model is for electrons that mirror at the magnetic equator, and the
spacecraft is usually a few degrees off it, so the measurement is mapped there. The
Van Allen Probes use the model field ratio in the MagEIS files, GOES a dipole ratio.
The result is `data["B"]` (gauss), used by every fixed-`mu` function.
Records without a measured field are left out, not filled from the dipole. For GOES
it also picks the telescope that looks closest to 90 degrees from the field.

- `measured_field=False` in the download functions, or `data.without_field()`, goes
  back to the dipole.
- `load_rbsp_fedu` and `load_goes_mps`, for files already on disk, download the
  matching field files too (about 1 MB per day). Pass your own as `field_files=[...]`,
  or `field_files=None` for the dipole without any download.
- Whenever a run goes ahead with the dipole, by choice or because the field could not be
  loaded, there is a `MissingFieldWarning`. If only some days have no field, their
  records are left out and the days are named.
- NOAA calls the GOES-16 field before 29 August 2018, which includes the September
  2017 example, unvalidated. Contact the instrument team before publishing with it.
- The model's own `mu` to energy step for losses still uses the dipole.

## Electron losses

| Model | Depends on | Use |
|-------|------------|-----|
| `radbelt1d.loss_timescale` (default) | L*, Kp | One lifetime for all energies |
| `radbelt1d.EnergyDependentLoss(mu)` | L*, Kp, energy | Chorus (Gu et al., 2012) outside the plasmapause, hiss (Orlova et al., 2016) inside |

```python
solver = RadialDiffusionSolver(loss_model=EnergyDependentLoss(mu=1000.0))
```

In a sweep, pass `loss_model="energy"`. Give the run `Kp_max24` as well
(`omni.drivers(include_kp_max24=True)`) so the plasmapause uses the highest Kp of
the last 24 hours. The limits of the fits are listed in `radbelt1d.losses`.

![Loss rate against mu at each L*](docs/figures/loss_vs_mu.png)

## Magnetopause and GOES L*

Electrons on drift paths that cross the magnetopause are lost. The solver empties
every L* beyond a limit. By default that is `max(11 - 0.8 Kp, 6)`, from Kp alone.
Give the run an `"LCDS"` driver and it uses the **last closed drift shell** instead:
the largest L* whose drift path still closes in a magnetic field model driven by the
measured solar wind.

GOES has the same problem. Its L* is not 6.6: in the storm-time model T01S it ranged
from 4.2 to 7.9 in September 2017. `moving_boundary` puts the GOES measurement at
the L* where it was made, instead of at the edge of the grid.

```python
from radbelt1d import moving_boundary
from radbelt1d.drift_shell import last_closed_drift_shell

omni  = OMNIData.from_range(t_start, t_end)
goes  = download_goes_range(t_start, t_end, 16, lstar="T01S", omni=omni)
shell = last_closed_drift_shell(omni)                   # field="T01S" or "T89"

f_outer, L_outer = moving_boundary(goes, mu, doy_start)
drivers = {**omni.drivers(include_kp_max24=True), "LCDS": shell.driver()}
result = solver.solve(30.0, f0, drivers=drivers,
                      f_outer_func=f_outer, L_outer_func=L_outer)
```

In a sweep, pass `moving=True` and put `shell.driver_array()` in `driver_data`. Both
need `spacepy` (`pip install -e ".[lstar]"`). On 4 cores a month takes about 20
minutes for the shell and 3 for GOES in T01S, once; the results are cached.
If `omni` starts before the run, pass `shell.driver(offset_days)`.

![Kp limit, last closed drift shell and GOES-16 L*](docs/figures/goes_lstar.png)

**Use the two together.** In September 2017 the last closed drift shell made runs
worse while GOES was still held at 6.6, and the moving boundary was the larger
improvement (Brautigam & Albert, energy-dependent loss, error in percent against Van
Allen Probe B):

| GOES L* | Limit | `mu` 500 | 1000 | 2000 | 4000 |
|---------|-------|------|------|------|------|
| 6.6 | Kp (default) | 252 | 481 | 596 | 530 |
| 6.6 | last closed shell | 305 | 558 | 707 | 634 |
| 6.6 | none | 120 | 263 | 359 | 341 |
| T01S | Kp | 71 | 136 | 191 | 207 |
| T01S | last closed shell | 80 | 185 | 244 | 240 |
| T01S | none | 61 | 104 | 161 | 195 |

No limit at all scores best here. GOES measures the dropouts itself, so with a
moving boundary they enter the run anyway, and a sharp limit removes more on top. This
is one storm, and all these runs are still too low. The caveats are in
[`docs/verification.md`](docs/verification.md#last-closed-drift-shell-and-goes-l).

![PSD at L* 4 and 5 for three of these runs](docs/figures/goes_lstar_runs.png)

## Plotting, comparison and skill scores

```python
from radbelt1d import compare, plot_comparison, plot_psd_map, plot_skill

c = compare(result, fedu, mu=1000.0, t0_doy=doy_start)
c.scores()                                       # error, bias, r, PE, within2
plot_comparison(result, c, epoch=t_start)
plot_skill([c, another_comparison])
plot_psd_map(result, magnetopause=True, plasmapause=True, epoch=t_start)
```

| To see | Use |
|--------|-----|
| One run at a glance | `plot_results` |
| PSD map, with magnetopause and plasmapause | `plot_psd_map` |
| Observed PSD, orbits | `plot_observations`, `plot_orbits` |
| PSD against L* or time, with data | `plot_profiles`, `plot_time_series` |
| Model beside data, with ratio | `plot_comparison` |
| Skill | `plot_scatter`, `plot_skill` |
| Drivers, magnetopause, boundary | `plot_drivers`, `plot_magnetopause`, `plot_boundary` |
| Loss against `mu` or energy | `plot_loss_vs_mu`, `plot_loss_vs_energy` |
| Loss and `D_LL` over time and L* | `plot_loss_map`, `plot_dll_map` |
| `D_LL` against L* | `plot_dll`, `plot_dll_comparison` |
| A whole sweep | `plot_sweep` |

One-panel functions take `ax=` and return it. The scores are defined in
`radbelt1d.metrics`, with advice on what they do not tell you.

![Magnetopause limit on a PSD map](docs/figures/sep2017_magnetopause.png)

The black line is the limit the model applies; grey is outside the run or emptied
by shadowing. The dashed line is a distance in Earth radii, for comparison only.

## Example: the September 2017 storm

[`examples/september_2017.py`](examples/september_2017.py) runs 1-30 September
2017 for four `mu` values and compares each run with Van Allen Probe B.

![Observed and modelled PSD](docs/figures/sep2017_comparison.png)

Typical error (median symmetric accuracy, percent; 100 means half the points are
within a factor of 2), as the range over `mu` = 500, 1000, 2000 and 4000 MeV/G:

| Boundary | Loss model | Brautigam & Albert | Ozeke | Murphy 2023 |
|----------|------------|-----------|-------|-------------|
| RBSP-B, L* 5.5 | Kp only | 112-314 | 222-526 | 429-949 |
| RBSP-B, L* 5.5 | energy-dependent | 54-140 | 54-146 | 65-140 |
| GOES-16, L* 6.6 | Kp only | 666-2695 | 1774-6691 | 1522-8855 |
| GOES-16, L* 6.6 | energy-dependent | 252-596 | 657-969 | 509-1041 |

- Energy-dependent losses have the lower error in all 24 pairs of runs.
- The RBSP-B rows are not an independent test, because the boundary comes from the
  same spacecraft as the observations. In the GOES-16 rows RBSP-B supplies only the
  initial condition.
- The GOES-16 runs come out too low, mostly because GOES is held at L* 6.6 and
  because of the Kp-only shadowing limit. Letting the boundary move with GOES's L*
  cuts the error by more than half; see
  [Magnetopause and GOES L*](#magnetopause-and-goes-l).
- This is one storm. It does not rank the `D_LL` models in general.

## Real space-weather drivers: `radbelt1d.data_loader.omni`

`radbelt1d.data_loader.omni` downloads and parses NASA's OMNI2
low-resolution (hourly) dataset — Kp, Dst, IMF `Bz` (GSM), solar wind
speed, flow pressure, and dozens of other space-weather quantities — for
any date range, ready to drive the `D_LL` formalisms and loss/magnetopause
models with real history instead of a synthetic profile.

```python
from datetime import datetime, timezone
from radbelt1d.data_loader.omni import OMNIData

omni = OMNIData.from_range(
    datetime(2017, 9, 1, tzinfo=timezone.utc),
    datetime(2017, 10, 1, tzinfo=timezone.utc))

result = solver.solve(t_total_days=omni.t_days[-1], f0=f0, drivers=omni.drivers())
```

- **Every field is parsed**, not just the five the solver needs (`.kp`,
  `.dst`, `.bz_gsm`, `.plasma_speed`, `.flow_pressure`, `.ae`, `.al_index`,
  `.f10_7`, ... — see `_OMNI2_FIELDS` in `radbelt1d/data_loader/omni.py`),
  so the loader doubles as a general space-weather visualisation tool, not
  just a Kp source.
- **`.drivers()`** returns `{"Kp", "Bz", "V", "Pdyn", "Sym_H"}` as callables
  ready for `solver.solve(drivers=...)`; **`.driver_arrays()`** returns the
  raw-array form for `run_mu_sweep`'s `driver_data=`. Data gaps (fill/
  sentinel values in the source file) are dropped before interpolating, so
  a missing hour can't silently corrupt a run. Use
  `driver_arrays(time_axis="doy")` for a sweep, which needs day of year.
- **`Sym_H` caveat**: the low-resolution OMNI2 file has no true Sym-H index
  (that only exists in NASA's separate high-resolution 1-min/5-min OMNI
  dataset, a different format). `.drivers()` supplies hourly **Dst** under
  the key `"Sym_H"` as an approximation by default — physically the same
  quantity (ring current disturbance) at a coarser cadence, but it
  understates rapid storm-onset excursions relative to the true index
  Murphy et al. (2023) was fit against. Pass `use_dst_as_sym_h=False` to
  omit it.
- **Caching**: downloaded `omni2_{year}.dat` files are cached in a
  predictable, package-anchored `data_cache/omni_cache/` directory (resolved
  from the installed package's own location, not the caller's current
  working directory) — the same cache is reused whether this is called from
  the repo root, `notebooks/`, or anywhere else. Every loader in
  `radbelt1d.data_loader` shares this same predictable-cache-directory
  helper and a common HTTP-fetch-with-cache implementation
  (`radbelt1d.data_loader._cache`, `._http`), so all downloaded data lives
  under one `data_cache/` directory, in its own named subdirectory per
  source: `data_cache/goes_cache/`, `data_cache/goes_archive_cache/`, `data_cache/omni_cache/`,
  `data_cache/rbsp_fedu_cache/`.
- Not re-exported from the top-level `radbelt1d` namespace (it does network
  I/O, like every submodule of `radbelt1d.data_loader`) — import it
  explicitly via `from radbelt1d.data_loader.omni import OMNIData`. No
  extra dependency is required: `requests` (from the `goes` extra) is used
  if present for faster downloads, otherwise it falls back to the standard
  library's `urllib`.

## Parallel mu sweeps

`radbelt1d.sweep.run_mu_sweep` runs the fixed-mu (90°) model for a list of
first-invariant (`mu`) values across a list of `D_LL` formalisms, dispatching
every `(mu, model)` solve to a separate worker **process** (via
[joblib](https://joblib.readthedocs.io/) if installed, else
`concurrent.futures.ProcessPoolExecutor`) rather than a thread — the solver
is NumPy/SciPy-bound, so threads would just serialize on the GIL.

Because Windows' `spawn` multiprocessing start method can't pickle closures,
lambdas, or live model instances across the process boundary, each task is
built from plain picklable data: driver histories travel as raw
`(doy_array, value_array)` pairs (the interpolating callables are rebuilt
*inside* the worker), and `D_LL` models travel as string keys
(`"brautigam_albert"`, `"ozeke"`, `"murphy_2023"`) instantiated fresh in the
worker, rather than as pickled model objects. Results come back as
`{mu: [(model_key, doy, L, psd2d), ...]}`;
`sweep_result(by_mu, mu, model, driver_data)` turns one entry into the dict that
`solve()` returns, for plotting and scoring.

```python
from radbelt1d import run_mu_sweep

by_mu = run_mu_sweep(
    fedu, mu_list=[200.0, 800.0], driver_data={"Kp": (kp_doy, kp_vals)},
    models=["brautigam_albert", "ozeke"],
    solver_kw=dict(L_min=2.0, L_max=6.6, N_L=61, dt_hours=2.0),
    boundary_L=6.6, t_total=4.0, doy_start=12.0, epoch=epoch,
    loss_model="energy",   # or "kp", the default
    boundary_fedu=goes,    # optional: boundary from another spacecraft
    n_jobs=-1,   # -1 = all cores
)
```

`fedu` is a merged 90° FEDU spectrum from
`radbelt1d.data_loader.rbsp_fedu.load_rbsp_fedu` (local CDFs) or
`download_rbsp_fedu_range` (fetched from NASA SPDF on demand) — real RBSP
data either way.
[`examples/run_parallel_sweep.py`](examples/run_parallel_sweep.py)
is a fully self-contained, runnable version of the above that fabricates a
synthetic FEDU-like "orbit" in place of real RBSP data, so it needs no
`cdflib`/downloaded CDFs to try out the parallel dispatch mechanics:

```bash
python examples/run_parallel_sweep.py
```

As with `sweep.py` itself, the caller must guard execution under
`if __name__ == "__main__":`, and on Windows must be run from a terminal
(not an interactive Spyder/IPython console) or worker processes fail to
start.

## Package layout

Every module that downloads or parses an external file lives under
`radbelt1d.data_loader` and does nothing else; the physics/analysis
functions that consume the data it returns (initial conditions, boundary
series, dipole relations) stay in their own top-level modules and remain
directly importable from `radbelt1d` as before. None of `data_loader`'s
submodules are re-exported at the top level — import them explicitly.

| Module | Purpose |
|--------|---------|
| `radbelt1d.solver` | The Crank-Nicolson `RadialDiffusionSolver` |
| `radbelt1d.diffusion` | `D_LL` formalisms and the plug-in protocol/registry |
| `radbelt1d.physics` | Kp-only loss timescale, magnetopause shadowing, initial conditions, synthetic Kp storm profile |
| `radbelt1d.boundary` | Boundary-condition protocol, flux↔PSD conversion, satellite-agnostic `TimeSeries`/`build_boundary` |
| `radbelt1d.losses` | Energy-dependent chorus and hiss lifetimes, plasmapause |
| `radbelt1d.drift_shell` | L* and the last closed drift shell in a magnetic field model (needs SpacePy) |
| `radbelt1d.spacecraft` | `SpacecraftFlux`, the common format for flux data, and `combine` |
| `radbelt1d.units` | Converts a stated flux unit to differential flux per MeV |
| `radbelt1d.metrics` | `compare` a run with data, skill scores, persistence baseline |
| `radbelt1d.viz` | Plotting (see the table above) |
| `radbelt1d.load_rbsp` | RBSP FESA physics: initial condition / boundary series from an already-loaded FESA dict |
| `radbelt1d.fixed_mu` | Fixed-mu (90°) physics: dipole `mu`↔energy relations, initial condition / boundary series from an already-loaded FEDU dict |
| `radbelt1d.sweep` | Parallel `mu` sweeps across models/drivers |
| `radbelt1d.data_loader.goes` | Real-time GOES (NOAA SWPC) data-driven boundary |
| `radbelt1d.data_loader.goes_archive` | Archived GOES-16 to GOES-19 electron flux for past events (NOAA NCEI) |
| `radbelt1d.data_loader.omni` | OMNI2 hourly space-weather loader (Kp, Dst, Bz, solar wind, ...) for `D_LL`/loss drivers |
| `radbelt1d.data_loader.rbsp_fesa` | RBSP ECT-REPT FESA (fixed-energy) CDF loading, from local files |
| `radbelt1d.data_loader.rbsp_fedu` | RBSP ECT MagEIS+REPT FEDU (fixed-mu/90°) CDF loading — from local files, or downloaded on demand from NASA SPDF |
| `radbelt1d.data_loader._cache`, `._http` | Shared predictable-cache-directory and HTTP-fetch-with-cache helpers used by every submodule above |

## Notebooks

For a guided, heavily-annotated walkthrough (rather than a plain script),
see [`notebooks/`](notebooks/):

- [`01_single_simulation.ipynb`](notebooks/01_single_simulation.ipynb) —
  every step of a normal run, driven by **real** solar-wind/geomagnetic
  history for the severe September 2017 storm (2017-09-01 to 2017-09-30):
  the physics being solved, building the solver, choosing a `D_LL`
  formalism, the initial condition, downloading and visualising real OMNI2
  drivers (`radbelt1d.data_loader.omni`, its own dedicated section), running `solve()`,
  visualizing results, loss/magnetopause physics, comparing formalisms, and
  feature-driven (Murphy et al. 2023) diffusion on the same real event.
- [`02_parallel_mu_sweep.ipynb`](notebooks/02_parallel_mu_sweep.ipynb) — the
  same depth of explanation for `run_mu_sweep`, on the *same* real RBSP +
  OMNI2 September 2017 data as the companion notebook: the fixed-mu
  physics, why parallel dispatch uses processes (not threads) and
  picklable task data, and a measured serial-vs-parallel timing comparison
  sweeping four GEO-referenced `mu` populations across all three bundled
  `D_LL` formalisms.

- [`03_score_a_storm.ipynb`](notebooks/03_score_a_storm.ipynb) — how good is
  a run? Matching a model with data, each skill score worked by hand, the
  persistence baseline, scores by `L*` and by storm phase, and what a score
  cannot tell you.
- [`04_electron_losses.ipynb`](notebooks/04_electron_losses.ipynb) — how
  `mu`, energy and Kp set electron lifetimes, a check against exact decay,
  and what three loss choices do to the September 2017 storm.
- [`05_goes_boundary.ipynb`](notebooks/05_goes_boundary.ipynb) — an outer
  boundary from archived GOES-16 data, where GOES really is in `L*`, why
  magnetopause shadowing makes those runs come out low, and what a moving boundary
  and a last closed drift shell change.
- [`06_add_a_spacecraft.ipynb`](notebooks/06_add_a_spacecraft.ipynb) — write
  a loader for a new mission (THEMIS-D): a table for converting energy flux
  and other units to particle flux, computing `L*`, checking against the Van
  Allen Probes, and combining the two.
- [`07_compare_model_choices.ipynb`](notebooks/07_compare_model_choices.ipynb) —
  every combination of three loss settings, three magnetopause limits and three
  `D_LL` models, with the errors side by side: which choice matters most, how the
  choices interact, and why the lowest error can be right for the wrong reason.

All notebooks use real data for September 2017 and need network access on the
first run. They share one cache, `data_cache/` (described above), so the
roughly 3 GB of Van Allen Probes files are downloaded once. They need the
`rbsp` extra. `05` also needs `goes`, and `06` needs SpacePy. Sections 7 and 8 of `05` use
SpacePy too, and take about 25 minutes the first time. `07` needs `goes`, `sweep`
and `lstar`, and shares that calculation with `05`.
For a fully self-contained,
no-network version of the parallel-sweep mechanics (synthetic FEDU/drivers),
see [`examples/run_parallel_sweep.py`](examples/run_parallel_sweep.py) below.

## Examples and tests

```bash
# Runnable example simulations -> figures in examples/figures/
python examples/run_examples.py

# Parallel mu-sweep example (synthetic data; see "Parallel mu sweeps" above)
python examples/run_parallel_sweep.py

# September 2017 with real data (downloads about 3 GB the first time)
python examples/september_2017.py

# The same storm with GOES at its real L* and a last closed drift shell
# (needs SpacePy; about 25 minutes the first time)
python examples/goes_drift_shell.py

# Test suite (unit tests, a Method-of-Manufactured-Solutions convergence
# check against the production solver, and plotting smoke tests)
pip install -e ".[dev]"
pytest
```

## Citing

If you use `radbelt1d` in published work, please cite this software (see
[`CITATION.cff`](CITATION.cff); once archived on Zenodo, cite the specific
version DOI shown there) alongside the relevant physics references:

- Schulz, M., & Lanzerotti, L. J. (1974). *Particle Diffusion in the
  Radiation Belts*. Springer.
- Brautigam, D. H., & Albert, J. M. (2000). Radial diffusion analysis of
  outer radiation belt electrons during the October 9, 1990, magnetic storm.
  *JGR*, 105(A1), 291-309.
- Ozeke, L. G., Mann, I. R., Murphy, K. R., Rae, I. J., & Milling, D. K.
  (2014). Analytic expressions for ULF wave radiation belt radial diffusion
  coefficients. *JGR Space Physics*, 119, 1587-1605.
- Murphy, K. R., Sandhu, J., Rae, I. J., et al. (2023). A new four-component
  L*-dependent model for radial diffusion based on solar wind and
  magnetospheric drivers of ULF waves. *Space Weather*, 21, e2023SW003440.
  doi:10.1029/2023SW003440.

- Gu, X., Shprits, Y. Y., & Ni, B. (2012). Parameterized lifetime of radiation
  belt electrons interacting with lower-band and upper-band oblique chorus
  waves. *GRL*, 39, L15102. doi:10.1029/2012GL052519.
- Orlova, K., Shprits, Y., & Spasojevic, M. (2016). New global loss model of
  energetic and relativistic electrons based on Van Allen Probes measurements.
  *JGR Space Physics*, 121, 1308-1314. doi:10.1002/2015JA021878.
- Morley, S. K., Brito, T. V., & Welling, D. T. (2018). Measures of model
  performance based on the log accuracy ratio. *Space Weather*, 16, 69-88.
  doi:10.1002/2017SW001669.

## Authors

I. Jonathan Rae, Kyle Murphy, Dylan Weston.

## License

MIT — see [LICENSE](LICENSE).
