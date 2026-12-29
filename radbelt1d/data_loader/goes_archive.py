"""
Archived GOES-16 to GOES-19 electron flux, for boundaries of past events.
=========================================================================

:mod:`radbelt1d.data_loader.goes` reads the last seven days from NOAA's
real-time feed. This module reads the science-quality archive of the MPS-HI
instrument instead: ten differential electron channels from about 75 keV to
2.9 MeV, as 5-minute averages in one netCDF file (0.3 MB) per day. It returns
the package's common :class:`~radbelt1d.spacecraft.SpacecraftFlux`, so the
boundary can be built at fixed ``mu`` like one from the Van Allen Probes::

    from radbelt1d import fixed_mu_boundary
    from radbelt1d.data_loader.goes_archive import download_goes_range

    goes = download_goes_range(t_start, t_end, satellite=16)
    bc = fixed_mu_boundary(goes, L_bnd=6.6, mu=2000.0, t0_doy=244.0)

Source: ``https://archive.data.noaa.gov/satellite-spaceweather`` (NOAA NCEI).
Needs ``h5py`` (the ``goes`` extra).

Coverage (from the product's ReadMe)
------------------------------------
GOES-16: 2017-01-08 to 2025-04-07. GOES-17: 2018-04-26 to 2023-03-14.
GOES-18: from 2022-04-25. GOES-19: from 2024-11-28.

Choices and limits
------------------
* **Look direction.** The five telescopes look 0, +/-35 and +/-70 degrees from
  the equatorial plane. The files hold no pitch angles. Telescope 4 looks
  straight up, across a dipole field, so it is used as the 90-degree flux. When
  the field at GOES is stretched or tilted that is an approximation.
* **Averaging.** Above about 1 MeV the background-subtracted 5-minute fluxes
  scatter around zero. They are averaged (1 hour by default) with the negative
  values kept, and only then are non-positive averages dropped. Dropping the
  negatives first would bias the flux high.
* **Quality flags.** Samples flagged by the instrument are removed, but flags
  were not computed for the early months of each satellite (GOES-16: before
  2017-12-15).
* **L\\*.** The files hold no L*. The default is the dipole value, 6.6, which is
  only a label: on 6-8 September 2017 the T89 model puts GOES-16 anywhere from
  L* 4.75 to 6.65. ``lstar="OPQUIET"`` or ``"T89"`` computes L* with SpacePy.
  The Van Allen Probes files use the first of these (Olson-Pfitzer quiet).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from ..boundary import L_GEO
from ..spacecraft import SpacecraftFlux
from ..units import energy_to_MeV, to_differential_flux
from ._cache import default_cache_dir
from ._http import fetch_cached

_BUCKET = "https://archive.data.noaa.gov/satellite-spaceweather"
_PRODUCT = "GOES-R/GOES-{sat}/SEISS/mpsh-l2-avg5m_science/{year}/{month:02d}/"
_EPOCH = np.datetime64("2000-01-01T12:00:00")
_FILL = -9990.0                     # fills are -9999 (energy) and -1e31 (flux)

#: GOES-16 was tested at 89.5 W and reached 75.2 W in mid December 2017.
_GOES16_AT_EAST = datetime(2017, 12, 11)


def _units(nc, name, default):
    """Units text stored with a netCDF variable, or *default* if none."""
    text = nc[name].attrs.get("units", default)
    return text.decode() if isinstance(text, bytes) else str(text)


def read_goes_mps_file(path: Union[str, Path], telescope: int = 4) -> dict:
    """Read one daily file: ``dict(time, energy, flux, samples)``.

    ``energy`` is in MeV and ``flux`` per MeV. ``telescope`` is 1 to 5, as
    numbered in the product's documentation. Flagged samples are NaN and the
    negative fluxes left by background subtraction are kept.
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("reading archived GOES files needs h5py: "
                          "pip install -e '.[goes]'") from exc
    if telescope not in range(1, 6):
        raise ValueError("telescope must be 1 to 5")
    k = telescope - 1
    with h5py.File(path, "r") as nc:
        seconds = nc["time"][:]
        energy = energy_to_MeV(nc["DiffElectronEffectiveEnergy"][k],
                               _units(nc, "DiffElectronEffectiveEnergy", "keV"))
        units = _units(nc, "AvgDiffElectronFlux", "electrons/(cm^2 sr keV s)")
        flux = nc["AvgDiffElectronFlux"][:, k].astype(float)
        samples = nc["DiffElectronValidL1bSamplesInAvg"][:, k].astype(float)
        flagged = nc["DiffElectronDQFerrSum"][:, k] > 0
    flux[(flux < _FILL) | flagged | (samples <= 0)] = np.nan
    return dict(time=_EPOCH + np.round(seconds).astype("timedelta64[s]"),
                energy=energy,
                flux=to_differential_flux(flux, energy, units),     # per MeV
                samples=np.where(np.isfinite(flux), samples, 0.0))


def _average(doy, flux, samples, hours):
    """Average in fixed bins, weighted by the samples behind each value."""
    index = np.floor((doy - doy.min()) * 24.0 / hours + 1e-6).astype(int)
    n = index.max() + 1
    total, weight = np.zeros((n, flux.shape[1])), np.zeros((n, flux.shape[1]))
    np.add.at(total, index, np.where(samples > 0, flux, 0.0) * samples)
    np.add.at(weight, index, samples)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / weight
    return doy.min() + (np.arange(n) + 0.5) * hours / 24.0, mean


def load_goes_mps(files: Iterable[Union[str, Path]], satellite: int,
                  telescope: int = 4, average_hours: float = 1.0
                  ) -> SpacecraftFlux:
    """Read daily MPS-HI files into a :class:`SpacecraftFlux` at L* = 6.6."""
    days = [read_goes_mps_file(f, telescope) for f in sorted(map(str, files))]
    if not days:
        raise FileNotFoundError("no GOES files given")
    energy = days[0]["energy"]
    if any(not np.allclose(d["energy"], energy) for d in days):
        raise ValueError("channel energies differ between files")
    time = np.concatenate([d["time"] for d in days])
    year = int(str(time.min())[:4])
    doy = ((time - np.datetime64(f"{year:04d}-01-01T00:00:00"))
           / np.timedelta64(1, "s")) / 86400.0 + 1.0
    flux = np.concatenate([d["flux"] for d in days])
    if average_hours > 0:
        doy, flux = _average(doy, flux,
                             np.concatenate([d["samples"] for d in days]),
                             average_hours)
    flux = np.where(flux > 0, flux, np.nan)
    keep = np.isfinite(flux).any(axis=1)
    return SpacecraftFlux(doy[keep], np.full(keep.sum(), L_GEO), energy,
                          flux[keep], source=f"GOES-{satellite}", year=year)


def _list_month(satellite: int, year: int, month: int, cache_dir: Path) -> list:
    """Return the archive's file paths for one month (listing cached 24 h)."""
    prefix = _PRODUCT.format(sat=satellite, year=year, month=month)
    path = cache_dir / f"_index_g{satellite}_{year}{month:02d}.xml"
    text = fetch_cached(f"{_BUCKET}?list-type=2&prefix={prefix}", path, 24.0,
                        label=f"GOES-{satellite} {year}-{month:02d} index")
    keys = re.findall(r"<Key>([^<]+\.nc)</Key>", text)
    if not keys:
        path.unlink()               # do not remember an empty answer
    return keys


def goes_longitude(satellite: int, when: datetime) -> float:
    """Longitude (degrees east) of the satellite's usual station.

    GOES-16's 2017 test position is included. Other moves are not, so pass
    ``longitude=`` to :func:`download_goes_range` for a satellite in transit.
    """
    from .goes import GOES_LONGITUDES
    if satellite == 16 and when.replace(tzinfo=None) < _GOES16_AT_EAST:
        return -89.5
    return GOES_LONGITUDES[satellite]


def download_goes_range(t_start: datetime, t_end: datetime, satellite: int = 16,
                        *, telescope: int = 4, average_hours: float = 1.0,
                        lstar: str = "dipole", kp=None,
                        longitude: Optional[float] = None,
                        cache_dir: Optional[Union[str, Path]] = None,
                        cache_hours: float = 24.0 * 30) -> SpacecraftFlux:
    """Download (with caching) archived GOES electron flux for a date range.

    Parameters
    ----------
    t_start, t_end : datetime
        UTC range. Records outside it are dropped.
    satellite : int
        16, 17, 18 or 19.
    telescope, average_hours
        See the module docstring.
    lstar : {"dipole", "OPQUIET", "T89"}
        ``"dipole"`` sets L* = 6.6. The others are field models that SpacePy
        uses to compute it: ``"OPQUIET"`` is the one in the Van Allen Probes
        files, ``"T89"`` follows ``kp``. GOES then moves in L* with local time
        and activity, so choose a boundary L* it actually visits.
    kp : callable, optional
        ``kp(t_days)`` with ``t_days`` counted from ``t_start``, for example
        ``omni.drivers()["Kp"]``. Required for ``lstar="T89"``.
    longitude : float, optional
        Degrees east, if the satellite was not at its usual station.
    cache_dir, cache_hours
        Default ``data_cache/goes_archive_cache/``, kept for 30 days.
    """
    if satellite not in (16, 17, 18, 19):
        raise ValueError("the archive holds GOES-16 to GOES-19")
    if t_end <= t_start:
        raise ValueError(f"t_end ({t_end}) must be after t_start ({t_start})")
    if lstar not in ("dipole", "OPQUIET", "T89"):
        raise ValueError("lstar must be 'dipole', 'OPQUIET' or 'T89'")
    if lstar == "T89" and kp is None:
        raise ValueError("lstar='T89' needs kp, e.g. omni.drivers()['Kp']")
    cache_dir = (Path(cache_dir) if cache_dir is not None
                 else default_cache_dir("goes_archive_cache"))

    files, listing = [], {}
    day = t_start.date()
    while day <= t_end.date():
        month = (day.year, day.month)
        if month not in listing:
            listing[month] = _list_month(satellite, *month, cache_dir)
        for key in listing[month]:
            if f"_d{day:%Y%m%d}_" in key:
                path = cache_dir / key.rsplit("/", 1)[-1]
                fetch_cached(f"{_BUCKET}/{key}", path, cache_hours, binary=True,
                             label=f"GOES-{satellite} {day}")
                files.append(path)
                break
        day += timedelta(days=1)
    if not files:
        raise RuntimeError(f"no GOES-{satellite} files in [{t_start}, {t_end}]")

    data = load_goes_mps(files, satellite, telescope, average_hours)
    t0 = np.datetime64(t_start.replace(tzinfo=None))
    t1 = np.datetime64(t_end.replace(tzinfo=None))
    data = data.select((data.time >= t0) & (data.time <= t1))
    if lstar != "dipole":
        from .goes import HAS_IRBEM, compute_lstar_irbem
        if not HAS_IRBEM:
            raise ImportError(f"lstar={lstar!r} needs SpacePy: "
                              f"pip install spacepy")
        t_days = (data.time - t0) / np.timedelta64(1, "s") / 86400.0
        if longitude is None:
            longitude = goes_longitude(satellite, t_start)
        data["L_star"] = compute_lstar_irbem(
            data.time.astype(object), satellite, ext_mag=lstar,
            longitude=longitude, kp=(np.array([kp(t) for t in t_days])
                                     if lstar == "T89" else None))
    print(f"  GOES-{satellite}: {len(files)} days, {data['doy'].size} records, "
          f"L* {np.nanmin(data['L_star']):.2f}-{np.nanmax(data['L_star']):.2f}")
    return data
