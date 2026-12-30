"""
RBSP ECT MagEIS+REPT FEDU (pitch-angle-resolved, Level-3) loader.
====================================================================

Two ways to get a merged, 90-degree FEDU spectrum (see :func:`load_rbsp_fedu`
for the returned shape):

* **Local files already on disk** -- :func:`load_rbsp_fedu`, given glob patterns
  for each instrument. The magnetometer files for the same days (about 1 MB each)
  are downloaded unless you pass your own, so that both ways give the same result.
* **Download on demand** -- :func:`download_rbsp_fedu_range`, which fetches
  (and locally caches) the needed daily CDFs directly from NASA SPDF, then
  calls the same merge logic.

Data source
-----------
One file per day, per instrument, filename versions vary unpredictably day
to day (confirmed against the real 2017 directory listings -- REPT alone
has 3 different version strings across just one year, MagEIS has 10), so
this module discovers the exact filename per day from the (cached)
directory listing rather than guessing a fixed pattern::

    https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbspb/l3/ect/rept/sectors/rel03/{year}/
    https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbspb/l3/ect/mageis/sectors/rel03/{year}/

Van Allen Probe A is under ``rbspa`` with the same layout and format; choose
with ``probe="a"``, ``"b"`` (default) or ``"ab"``. Probe A MagEIS files do not
exist for every day. In 2017 they are missing for 3-25 September, among others.

Format, confirmed directly (not just from documentation) against real
``rbspb_rel03_ect-rept-sci-l3_20170101_v5.2.0.cdf`` and
``rbspb_rel03_ect-mageis-l3_20170101_v7.0.0.cdf`` samples::

    FEDU shape (time, alpha, energy); both have an exact 90-deg alpha bin.
    MagEIS: FEDU_CORR, energy in keV, flux per keV  -> converted to MeV here.
    REPT  : FEDU,      energy in MeV, flux per MeV.
    Both are differential particle flux, 1 / (cm^2 s sr energy). The units are
    read from each file (see :mod:`radbelt1d.units`), not assumed.

Magnetic field
--------------
The field strength is read from the EMFISIS magnetometer (Level 3, 4 s, |B| in
nT), without the samples flagged as invalid, filled or taken during calibration.

The model is for electrons that mirror at the magnetic equator (K = 0), so their
``mu`` needs the field *there*, not at the probe, which is up to about 20 degrees
off the equator. The measurement is mapped along the field line with the ratio
``B_Eq / B_Calc`` that the MagEIS files give (Olson-Pfitzer quiet and IGRF, the
same model as their L*). Using the unmapped field makes PSD at one L* jump from
pass to pass with the probe's latitude; see ``docs/verification.md``.

What is left out: the 90-degree bin holds electrons that mirror at the probe, so
off the equator it reads slightly below the flux of those mirroring at the
equator. In September 2017 that is about 1% at the median and 13-28% at the 95th
percentile, near 600 keV.

Channels that are left out
--------------------------
* **MagEIS above 3 MeV** (centroids near 3.5 and 4.0 MeV). Fewer than 20% of
  their samples have enough signal, and they read several times below REPT. The
  ECT team's merged product drops them too (Boyd et al., 2019).
* **REPT 15.2 and 20 MeV.** These are *integral* channels, in 1 / (cm^2 s sr),
  although the Level-3 file states one differential unit for all twelve.
* **REPT 1.8 MeV below L* = 2.8**, where the provider says it is not valid.

All electron channels below L of about 2.5 may be contaminated by inner-belt
protons. The provider advises only qualitative use there; nothing is removed.

Boyd, A. J., et al. (2019). RBSP-ECT combined spin-averaged electron flux data
product. JGR Space Physics, doi:10.1029/2019JA026733.
REPT caveats:
https://rbsp-ect.newmexicoconsortium.org/science/DataQualityCaveatsREPT.php

One real-data wrinkle this loader handles that a naive reading of the
format wouldn't catch: MagEIS's ``FEDU_Energy`` is **time-varying**
(shape ``(n_records, n_energy)``, not a fixed 1D array) -- channel energies
drift slightly with calibration/gain state. This loader uses one
representative energy grid per file (the first record listing every channel); the
existing cross-*file* regridding step (:func:`radbelt1d.spacecraft.regrid_energy`, for when
consecutive days' grids differ) then absorbs any residual drift the same
way it always has. REPT's energy grid is a fixed 1D array and needs no such
handling.

Download volume and the ``max_days`` guard
-------------------------------------------
Unlike :mod:`radbelt1d.data_loader.goes` (one rolling-window API call) or
:mod:`radbelt1d.data_loader.omni` (one file per *year*, ~1-2 MB), RBSP L3
files are one file per *day* per instrument, at ~30-50 MB each. A 6-month
range would be roughly 180 days x 2 instruments x ~40 MB =~ 14+ GB.
:func:`download_rbsp_fedu_range` refuses ranges longer than ``max_days``
(default 31, i.e. about a month) unless you explicitly raise it, so a typo'd
date range can't silently trigger a multi-GB download.
"""

from __future__ import annotations

import glob
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from ..spacecraft import (SpacecraftFlux, combine, fetch_field_days,
                          regrid_energy, warn_no_field)
from ..units import energy_to_MeV, to_differential_flux
from ._cache import default_cache_dir
from ._http import fetch_cached

#: REPT bins are left empty where REPT has no sample this close (days).
_MAX_GAP_DAYS = 0.5 / 24.0

#: MagEIS channels above this energy (MeV) are not used (Boyd et al., 2019).
_MAGEIS_MAX_MEV = 3.0
#: REPT channels from this energy (MeV) up are integral, not differential.
REPT_INTEGRAL_FROM_MEV = 15.0
#: REPT channels below this energy (MeV) are not valid inside L* = 2.8.
_REPT_LOWEST_MEV, _REPT_LOWEST_L = 2.0, 2.8

_FILL = -1e30          # CDF fill is ~-1e31; treat anything this negative as bad


# ---------------------------------------------------------------------------
# One file -> arrays
# ---------------------------------------------------------------------------

def _select_representative_energy(energy: np.ndarray) -> np.ndarray:
    """Collapse a (possibly per-record) energy grid to one 1D representative row.

    REPT's ``FEDU_Energy`` is a fixed 1D array (returned unchanged). The
    real MagEIS L3 ``FEDU_Energy`` is 2D, ``(n_records, n_energy)`` --
    channel energies drift slightly record to record with calibration/gain
    state, unused trailing channels are always fill, and the first records of
    a day often list only the lowest 7 or 14 of 21 channels. This picks the
    first record that lists the most channels; pure function, no I/O, so it's
    directly unit testable without a real CDF file.
    """
    energy = np.asarray(energy, dtype=float)
    if energy.ndim == 1:
        return energy
    listed = np.isfinite(energy) & (energy > 0)
    return energy[int(np.argmax(listed.sum(axis=1)))]


def _units(cdf, name, default):
    """Units text stored with a CDF variable, or *default* if it has none."""
    text = cdf.varattsget(name).get("UNITS", "")
    return text if str(text).strip() else default


def _load_fedu_file(path, fedu_var, energy_unit, year):
    """One L3 file -> dict(doy[N], L_star[N], energy[nE] MeV, flux[N,nE] at 90 deg)."""
    import cdflib
    cdf = cdflib.CDF(path)
    fedu = np.asarray(cdf.varget(fedu_var), float)          # (time, alpha, energy)
    all_energy = np.asarray(cdf.varget("FEDU_Energy"), float)
    energy = _select_representative_energy(all_energy)
    alpha = np.asarray(cdf.varget("FEDU_Alpha"), float)
    ai = int(np.argmin(np.abs(alpha - 90.0)))               # exact 90-deg bin
    spec = fedu[:, ai, :]                                   # (time, nE)
    if all_energy.ndim == 2:
        # A few records list their channels in another order.
        with np.errstate(invalid="ignore", divide="ignore"):
            spec = np.where(np.abs(all_energy / energy - 1.0) < 0.2, spec, np.nan)
    egood = np.isfinite(energy) & (energy > 0)
    energy, spec = energy[egood], spec[:, egood]
    spec = np.where(spec > _FILL, spec, np.nan)             # mask fill in flux
    # Trust the file's own units; *energy_unit* is for files that state none.
    energy = energy_to_MeV(energy, _units(cdf, "FEDU_Energy", energy_unit))
    spec = to_differential_flux(
        spec, energy, _units(cdf, fedu_var, f"1/(cm^2 s sr {energy_unit})"))
    t = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")),
                   dtype="datetime64[s]")
    ref = np.datetime64(f"{year:04d}-01-01T00:00:00")
    doy = (t - ref) / np.timedelta64(1, "D") + 1.0
    L_star = np.asarray(cdf.varget("L_star"), float)
    L_star = np.where(L_star > _FILL, L_star, np.nan)                      # mask fill in L
    return dict(doy=doy, L_star=L_star, energy=energy, flux=spec)


def _load_instrument(files_or_pattern, fedu_var, energy_unit, year):
    """All matching files -> one time-concatenated dict, sorted by time.

    *files_or_pattern* is either a glob pattern (str) or an explicit
    iterable of file paths -- the latter is what
    :func:`download_rbsp_fedu_range` uses, so merging only ever touches the
    files it just resolved for the requested date range, never whatever
    else happens to be sitting in the cache directory.
    """
    if isinstance(files_or_pattern, str):
        files = sorted(glob.glob(files_or_pattern, recursive=True))
    else:
        files = sorted(str(f) for f in files_or_pattern)
    if not files:
        raise FileNotFoundError(f"no FEDU files found for {files_or_pattern!r}")
    energy_ref = None
    doy_all, L_star_all, flux_all = [], [], []
    for f in files:
        d = _load_fedu_file(f, fedu_var, energy_unit, year)
        if energy_ref is None:
            energy_ref = d["energy"]
        elif d["energy"].shape != energy_ref.shape or not np.allclose(d["energy"], energy_ref):
            # energy grid should be stable within an instrument; interpolate if not
            d["flux"] = regrid_energy(d["energy"], d["flux"], energy_ref)
            
        doy_all.append(d["doy"]); L_star_all.append(d["L_star"]); flux_all.append(d["flux"])
    doy = np.concatenate(doy_all); L_star = np.concatenate(L_star_all)
    flux = np.concatenate(flux_all, axis=0)
    o = np.argsort(doy)
    return dict(doy=doy[o], L_star=L_star[o], energy=energy_ref, flux=flux[o])


def _drop_bad_top_bins(energy, flux, rel_floor=1e-3):
    """Drop top energy bins whose median flux collapses far below the bin beneath
    (MagEIS's highest channels can read ~zero/fill); trims the merge seam."""
    keep = np.ones(energy.size, bool)
    med = np.array([np.nanmedian(flux[:, j][flux[:, j] > 0]) if np.any(flux[:, j] > 0)
                    else np.nan for j in range(energy.size)])
    for j in range(energy.size - 1, 0, -1):
        if not np.isfinite(med[j]) or (np.isfinite(med[j - 1]) and med[j] < rel_floor * med[j - 1]):
            keep[j] = False
        else:
            break
    return energy[keep], flux[:, keep]


def _load_field(files, year):
    """EMFISIS Level-3 files -> (doy, |B| in gauss), flagged samples removed."""
    import cdflib
    doy, B = [], []
    for f in sorted(str(f) for f in files):
        cdf = cdflib.CDF(f)
        value = np.asarray(cdf.varget("Magnitude"), float)
        if _units(cdf, "Magnitude", "nT").strip().lower() != "nt":
            raise ValueError(f"{f}: the magnetic field is not in nT")
        good = value > 0
        for flag in ("magInvalid", "magFill", "calState"):
            good &= np.asarray(cdf.varget(flag)) == 0
        t = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")),
                       dtype="datetime64[ms]")
        ref = np.datetime64(f"{year:04d}-01-01T00:00:00")
        doy.append(((t - ref) / np.timedelta64(1, "D") + 1.0)[good])
        B.append(value[good] * 1e-5)                        # nT -> G
    doy, B = np.concatenate(doy), np.concatenate(B)
    order = np.argsort(doy)
    return doy[order], B[order]


def field_at(doy, field_doy, B, max_gap_days=60.0 / 86400.0):
    """Interpolate |B| to ``doy``; NaN with no sample within ``max_gap_days``."""
    doy = np.asarray(doy, float)
    if field_doy.size < 2:
        return np.full(doy.shape, np.nan)
    k = np.clip(np.searchsorted(field_doy, doy), 1, field_doy.size - 1)
    near = np.minimum(np.abs(doy - field_doy[k - 1]),
                      np.abs(doy - field_doy[k]))
    return np.where(near <= max_gap_days, np.interp(doy, field_doy, B), np.nan)


def _load_equator_ratio(files_or_pattern, year):
    """Model field at the magnetic equator / at the probe, as (doy, ratio).

    Read from the MagEIS files, one value per flux record. NaN where the model
    gives none.
    """
    import cdflib
    files = (glob.glob(files_or_pattern, recursive=True)
             if isinstance(files_or_pattern, str) else files_or_pattern)
    doy, ratio = [], []
    ref = np.datetime64(f"{year:04d}-01-01T00:00:00")
    for f in sorted(str(f) for f in files):
        cdf = cdflib.CDF(f)
        at_probe = np.asarray(cdf.varget("B_Calc"), float)
        at_equator = np.asarray(cdf.varget("B_Eq"), float)
        good = (at_probe > 0) & (at_equator > 0)
        ratio.append(np.where(good, at_equator / np.where(good, at_probe, 1.0),
                              np.nan))
        t = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget("Epoch")),
                       dtype="datetime64[s]")
        doy.append((t - ref) / np.timedelta64(1, "D") + 1.0)
    doy, ratio = np.concatenate(doy), np.concatenate(ratio)
    order = np.argsort(doy)                 # as in _load_instrument
    return doy[order], ratio[order]


def _fetch_field_files(mageis_files, source):
    """Download the EMFISIS files for the probe and days of some MagEIS files.

    Both are read from the standard file names, so these are the files that
    :func:`download_rbsp_fedu_range` would use, from the same cache. Without them
    the result is empty and there is a warning.
    """
    files = (sorted(glob.glob(mageis_files, recursive=True))
             if isinstance(mageis_files, str) else list(mageis_files))
    names = [_MAGEIS_NAME.match(Path(str(f)).name) for f in files]
    probes = {m["probe"] for m in names if m}
    if None in names or len(probes) != 1:
        warn_no_field(source, "the MagEIS file names do not give one probe and "
                              "the days; pass field_files=[...]", stacklevel=4)
        return []
    days = [datetime.strptime(d, "%Y%m%d") for d in sorted({m["date"]
                                                            for m in names})]
    return _fetch_emfisis(days, *probes, default_cache_dir("rbsp_fedu_cache"),
                          _CACHE_HOURS, source)


def _fetch_emfisis(days, probe, cache_dir, cache_hours, source):
    """EMFISIS files of one probe for ``days``; warns about missing ones."""
    return fetch_field_days(
        lambda day: _download_one_day("emfisis", day, cache_dir, cache_hours,
                                      probe), days, source)


def load_rbsp_fedu(mageis_glob, rept_glob, year, prefer="mageis",
                   source="RBSP", field_files="download"):
    """Merged 90-deg FEDU spectrum from MagEIS (FEDU_CORR) + REPT (FEDU).

    *mageis_glob*/*rept_glob* are each either a glob pattern (str) matching
    local CDFs, or an explicit iterable of file paths.

    Returns a :class:`radbelt1d.spacecraft.SpacecraftFlux` (a dict with doy[N],
    L_star[N], energy[nE] MeV ascending, flux[N,nE] per MeV) on MagEIS's time
    base, with REPT's high-energy bins interpolated onto it. Where REPT has no
    sample within half an hour its bins are NaN. *source* names the spacecraft.
    *field_files* are EMFISIS Level-3 magnetometer files (any coordinates) for
    the same days. With them the result holds ``B``, the measured field mapped to
    the magnetic equator, which is then used to turn ``mu`` into energy. The
    default, ``"download"``, fetches them (about 1 MB per day, cached), as
    :func:`download_rbsp_fedu_range` does, so the same data give the same PSD
    either way. It needs the standard MagEIS file names. ``None`` uses a dipole
    field instead and needs no network. Whenever the dipole is used, for this or
    any other reason, there is a :class:`~radbelt1d.spacecraft.MissingFieldWarning`.
    'prefer' sets which instrument wins the overlap ('mageis' -> crossover at
    MagEIS's top valid bin; 'rept' -> REPT from its bottom).
    """
    if isinstance(field_files, str):
        if field_files != "download":
            raise ValueError("field_files must be a list of files, 'download' "
                             "or None")
        field_files = _fetch_field_files(mageis_glob, source)
    elif not field_files:
        warn_no_field(source, "field_files is empty")
    return _merge_fedu(mageis_glob, rept_glob, year, prefer, source, field_files)


def _merge_fedu(mageis_glob, rept_glob, year, prefer, source, field_files):
    """:func:`load_rbsp_fedu` once the field files are known."""
    mag = _load_instrument(mageis_glob, "FEDU_CORR", "keV", year)
    rep = _load_instrument(rept_glob,   "FEDU",      "MeV", year)

    keep = mag["energy"] < _MAGEIS_MAX_MEV
    mag["energy"], mag["flux"] = mag["energy"][keep], mag["flux"][:, keep]
    keep = rep["energy"] < REPT_INTEGRAL_FROM_MEV
    rep["energy"], rep["flux"] = rep["energy"][keep], rep["flux"][:, keep]

    # trim MagEIS's unreliable top bins, then set the crossover energy
    mag["energy"], mag["flux"] = _drop_bad_top_bins(mag["energy"], mag["flux"])
    if prefer == "mageis":
        cross = mag["energy"].max()
        hi = rep["energy"] > cross
        lo_e, lo_f, base_doy, base_L_star = mag["energy"], mag["flux"], mag["doy"], mag["L_star"]
        add_e, add_src = rep["energy"][hi], (rep["doy"], rep["flux"][:, hi])
    else:
        cross = rep["energy"].min()
        lo = mag["energy"] < cross
        lo_e, lo_f, base_doy, base_L_star = mag["energy"][lo], mag["flux"][:, lo], mag["doy"], mag["L_star"]
        add_e, add_src = rep["energy"], (rep["doy"], rep["flux"])

    # interpolate the added instrument onto the base time grid, per energy channel
    add_doy, add_flux = add_src
    add_on_base = np.full((base_doy.size, add_e.size), np.nan)
    # Interpolating across a missing day would mix different L*.
    k = np.clip(np.searchsorted(add_doy, base_doy), 1, max(add_doy.size - 1, 1))
    k = np.minimum(k, add_doy.size - 1)
    far = np.minimum(np.abs(base_doy - add_doy[k - 1]),
                     np.abs(base_doy - add_doy[k])) > _MAX_GAP_DAYS
    for j in range(add_e.size):
        col = add_flux[:, j]
        # Zero means no counts. Leaving zeros out would fill the slot region
        # with values interpolated between the few samples that had counts.
        g = np.isfinite(col) & (col >= 0)
        if g.sum() >= 2:
            add_on_base[:, j] = np.interp(base_doy, add_doy[g], col[g],
                                          left=np.nan, right=np.nan)
    add_on_base[far] = np.nan
    add_on_base[np.ix_(base_L_star < _REPT_LOWEST_L,
                       add_e < _REPT_LOWEST_MEV)] = np.nan

    energy = np.concatenate([lo_e, add_e])
    flux = np.concatenate([lo_f, add_on_base], axis=1)
    B = None
    if field_files:
        B = (field_at(base_doy, *_load_field(field_files, year))
             * _load_equator_ratio(mageis_glob, year)[1])
        whole_days = np.floor(base_doy)
        empty = np.setdiff1d(whole_days, whole_days[np.isfinite(B)])
        if not np.isfinite(B).any():
            warn_no_field(source, "the field files hold no usable values at these "
                                  "times")
        elif empty.size:
            print(f"  {source}: no measured field on day of year "
                  f"{', '.join(f'{d:.0f}' for d in empty)}; fixed-mu results "
                  f"leave those records out")
    return SpacecraftFlux(base_doy, base_L_star, energy, flux, source=source,
                          year=year, B=B)


# ---------------------------------------------------------------------------
# Download on demand
# ---------------------------------------------------------------------------

_RBSP_BASE = "https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbsp{probe}/l3/ect"
_INSTRUMENT_DIR = {
    "rept": f"{_RBSP_BASE}/rept/sectors/rel03/{{year}}/",
    "mageis": f"{_RBSP_BASE}/mageis/sectors/rel03/{{year}}/",
    "emfisis": "https://spdf.gsfc.nasa.gov/pub/data/rbsp/rbsp{probe}/l3/emfisis/"
               "magnetometer/4sec/gse/{year}/",
}
_FILENAME_PATTERN = {
    "rept": r"rbsp{probe}_rel03_ect-rept-sci-l3_{date}_v[\d.]+\.cdf",
    "mageis": r"rbsp{probe}_rel03_ect-mageis-l3_{date}_v[\d.]+\.cdf",
    "emfisis": r"rbsp-{probe}_magnetometer_4sec-gse_emfisis-l3_{date}"
               r"_v[\d.]+\.cdf",
}
#: Standard MagEIS Level-3 file name, for reading the probe and the day.
_MAGEIS_NAME = re.compile(r"rbsp(?P<probe>[ab])_.*mageis.*_(?P<date>\d{8})_v")
#: Downloaded files are fetched again after this long.
_CACHE_HOURS = 24.0 * 30
_FEDU_VAR = {"rept": "FEDU", "mageis": "FEDU_CORR"}
_ENERGY_UNIT = {"rept": "MeV", "mageis": "keV"}
#: Rough per-day file size (MB), only used to size the max_days warning message.
_APPROX_MB_PER_DAY = {"rept": 50, "mageis": 40}


def _daterange(t_start: datetime, t_end: datetime):
    d = t_start.date()
    end = t_end.date()
    while d <= end:
        yield d
        d += timedelta(days=1)


def _discover_filename(instrument: str, day, cache_dir: Path,
                       cache_hours: float, probe: str = "b") -> Optional[str]:
    """Return the exact filename for *instrument* on *day*, or None if missing.

    Filenames carry a version suffix that varies unpredictably day to day
    (confirmed against the real SPDF directory listings), so this fetches
    (and caches) the year's directory-listing HTML and searches it, rather
    than guessing a fixed version string. A listing with no CDFs in it is a
    failed response, not a year without data, so it is fetched again rather
    than kept in the cache.
    """
    year = day.year
    dir_url = _INSTRUMENT_DIR[instrument].format(probe=probe, year=year)
    # Probe B keeps its original name, so existing caches stay valid.
    tag = instrument if probe == "b" else f"{instrument}_{probe}"
    index_path = cache_dir / f"_index_{tag}_{year}.html"
    for hours in (cache_hours, 0.0):
        index_text = fetch_cached(dir_url, index_path, hours, binary=False,
                                  label=f"RBSP-{probe.upper()} {instrument} "
                                        f"{year} index")
        if ".cdf" in index_text:
            break
    else:
        index_path.unlink()
        raise RuntimeError(f"no CDF files listed at {dir_url}; try again later")
    pattern = _FILENAME_PATTERN[instrument].format(
        probe=probe, date=day.strftime("%Y%m%d"))
    match = re.search(pattern, index_text)
    return match.group(0) if match else None


def _download_one_day(instrument: str, day, cache_dir: Path,
                      cache_hours: float, probe: str = "b") -> Optional[Path]:
    filename = _discover_filename(instrument, day, cache_dir, cache_hours,
                                  probe)
    if filename is None:
        return None
    dir_url = _INSTRUMENT_DIR[instrument].format(probe=probe, year=day.year)
    local_path = cache_dir / instrument / filename
    fetch_cached(dir_url + filename, local_path, cache_hours, binary=True,
                label=f"RBSP-{probe.upper()} {instrument} {day:%Y-%m-%d}")
    return local_path


def download_rbsp_fedu_range(t_start: datetime, t_end: datetime,
                             cache_dir: Optional[Union[str, Path]] = None,
                             cache_hours: float = _CACHE_HOURS,
                             max_days: int = 31,
                             prefer: str = "mageis",
                             probe: str = "b",
                             measured_field: bool = True) -> SpacecraftFlux:
    """Download (with caching), then merge, MagEIS+REPT FEDU for ``[t_start, t_end]``.

    One CDF per day per instrument is discovered (via the real, cached
    directory listing -- see the module docstring) and downloaded into a
    predictable, package-anchored ``data_cache/rbsp_fedu_cache/`` directory
    (unless *cache_dir* is given), then merged with the same logic as
    :func:`load_rbsp_fedu`. Missing days (instrument off, data gaps) are
    skipped, not treated as errors.

    *max_days* (default 31, about a month) guards against an oversized
    range firing off a very large download by accident -- RBSP L3 files are
    one-per-day per instrument at ~30-50 MB each. Pass a larger value
    explicitly if you really want a longer range.

    *probe* is ``"b"`` (default), ``"a"`` or ``"ab"``. ``"ab"`` downloads both
    and combines them, which doubles the volume. If only one probe has data
    the other is used alone and a line says so. Probe A has no MagEIS files
    for 3-25 September 2017.

    *measured_field* (default) also fetches the EMFISIS magnetometer data, about
    1 MB per day, so that ``mu`` uses the field the spacecraft measured, mapped
    to the magnetic equator (see the module docstring). Records with no field within a minute are left out of fixed-``mu`` results. With
    ``False``, or if the field can't be downloaded, the dipole at each record's
    L* is used and there is a warning.

    Returns the same :class:`~radbelt1d.spacecraft.SpacecraftFlux` as
    :func:`load_rbsp_fedu`, ready for
    :func:`radbelt1d.fixed_mu.initial_condition_fixed_mu`,
    :func:`radbelt1d.fixed_mu.fixed_mu_boundary_series`, or
    :func:`radbelt1d.sweep.run_mu_sweep`.
    """
    if t_end <= t_start:
        raise ValueError(f"t_end ({t_end}) must be after t_start ({t_start})")

    probe = probe.lower()
    if probe not in ("a", "b", "ab"):
        raise ValueError("probe must be 'a', 'b' or 'ab'")

    n_days = (t_end.date() - t_start.date()).days + 1
    if n_days > max_days:
        est_gb = (n_days * len(probe) * sum(_APPROX_MB_PER_DAY.values())
                  / 1000.0)
        raise ValueError(
            f"requested range spans {n_days} days (> max_days={max_days}). "
            f"RBSP L3 FEDU files are one file PER DAY per instrument "
            f"(~{_APPROX_MB_PER_DAY['mageis']}-{_APPROX_MB_PER_DAY['rept']} MB "
            f"each), so this would download roughly {est_gb:.1f} GB. Pass a "
            f"larger max_days= explicitly if you really want this range."
        )

    cache_dir = (Path(cache_dir) if cache_dir is not None
                 else default_cache_dir("rbsp_fedu_cache"))

    loaded = []
    for p in probe:
        files = {"mageis": [], "rept": []}
        for day in _daterange(t_start, t_end):
            for instrument, found in files.items():
                path = _download_one_day(instrument, day, cache_dir,
                                         cache_hours, p)
                if path is not None:
                    found.append(path)
        missing = [name for name, found in files.items() if not found]
        if missing:
            message = (f"no {' or '.join(missing)} FEDU files for "
                       f"RBSP-{p.upper()} in [{t_start}, {t_end}]")
            if len(probe) == 1:
                raise RuntimeError(message)
            print(f"  {message}; continuing without this probe")
            continue
        print(f"  RBSP-{p.upper()} FEDU: {len(files['mageis'])} MagEIS + "
              f"{len(files['rept'])} REPT days, "
              f"{t_start.date()} .. {t_end.date()}")
        source = f"RBSP-{p.upper()}"
        if measured_field:
            field_files = _fetch_emfisis(list(_daterange(t_start, t_end)), p,
                                         cache_dir, cache_hours, source)
        else:
            field_files = []
            warn_no_field(source, "measured_field=False")
        loaded.append(_merge_fedu(files["mageis"], files["rept"], t_start.year,
                                  prefer, source, field_files))
        if field_files:
            lost = np.isnan(loaded[-1]["B"]).mean()
            print(f"  {source} measured field: missing for {100 * lost:.1f}% of "
                  f"records")
    if not loaded:
        raise RuntimeError(f"no RBSP FEDU files found in [{t_start}, {t_end}]")
    return combine(*loaded)
