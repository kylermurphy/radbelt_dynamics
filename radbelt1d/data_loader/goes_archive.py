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
* **Magnetic field and look direction.** The five telescopes look 0, +/-35 and
  +/-70 degrees from the equatorial plane, and the flux files hold no pitch
  angles. They are worked out here from the GOES magnetometer. In each averaging
  bin the telescope looking closest to 90 degrees from the field is used, and
  bins where none is within 20 degrees are dropped. The measured |B| is kept for
  converting ``mu`` to energy, after mapping it to the magnetic equator.
  In September 2017 GOES-16's field was tilted so far
  that telescope 4 (straight up) looked at about 64 degrees, and telescope 1 was
  usually the right one.
* **Mapping to the magnetic equator.** GOES is on the geographic equator, up to
  9.5 degrees from the magnetic one. The field is multiplied by the dipole's ratio
  for that latitude (:func:`equator_ratio`), 0.90 for GOES-16 in September 2017.
  At seven dates that month the IGRF gives 0.88 and Olson-Pfitzer quiet 0.77-0.89,
  lowest near midnight. T89 gives as little as 0.2 on the night side in the storm,
  so the true equatorial field can then be much weaker than the one used here.
* **Field quality.** NOAA's science-quality field files start on 2018-08-29.
  Before that only operational files exist. NOAA calls those unvalidated and asks
  users to contact the instrument team before publishing with them.
* **Without the magnetometer** (``measured_field=False``, or no field files)
  there is a warning, telescope 4 is taken as
  90 degrees and ``mu`` uses the dipole.
* **Averaging.** Above about 1 MeV the background-subtracted 5-minute fluxes
  scatter around zero. They are averaged (1 hour by default) with the negative
  values kept, and only then are non-positive averages dropped. Dropping the
  negatives first would bias the flux high.
* **Quality flags.** Samples flagged by the instrument are removed, but flags
  were not computed for the early months of each satellite (GOES-16: before
  2017-12-15).
* **L\\*.** The files hold no L*. The default is the dipole value, 6.6, which is
  only a label: on 6-8 September 2017 the T89 model puts GOES-16 anywhere from
  L* 4.75 to 6.65. ``lstar="OPQUIET"``, ``"T89"`` or ``"T01S"`` computes L* with
  SpacePy. The Van Allen Probes files use the first of these (Olson-Pfitzer
  quiet). In T01S, GOES-16 ran from 4.2 to 7.9 that month; use it with
  :func:`radbelt1d.moving_boundary`.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

from ..boundary import L_GEO
from ..spacecraft import (SpacecraftFlux, fetch_field_days, regrid_energy,
                          warn_no_field)
from ..units import energy_to_MeV, to_differential_flux
from ._cache import default_cache_dir
from ._http import fetch_cached

_BUCKET = "https://archive.data.noaa.gov/satellite-spaceweather"
_PRODUCT = "GOES-R/GOES-{sat}/SEISS/mpsh-l2-avg5m_science/{year}/{month:02d}/"
_FIELD_PRODUCTS = tuple(        # best first
    "GOES-R/GOES-{sat}/MAG/magn-l2-avg1m" + end + "/{year}/{month:02d}/"
    for end in ("_science", ""))
#: Degrees north of the equatorial plane that electron telescopes 1 to 5 look at,
#: spacecraft upright. The product's ReadMe gives the order 3, 1, 4, 2, 5 from
#: north to south.
TELESCOPE_ELEVATION = (35.0, -35.0, 70.0, 0.0, -70.0)
#: A telescope further than this (degrees) from 90 is not used as 90.
MAX_FROM_90 = 20.0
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


def read_goes_field_file(path: Union[str, Path]) -> dict:
    """Read one daily magnetometer file: ``dict(time, B)``, field in gauss.

    ``B`` has columns earthward, northward (along the orbit normal) and the
    third axis, which is their cross product.
    """
    import h5py
    with h5py.File(path, "r") as nc:
        B = nc["b_epn"][:].astype(float)
        if _units(nc, "b_epn", "nT").strip().lower() != "nt":
            raise ValueError(f"{path}: the magnetic field is not in nT")
        time = _EPOCH + np.round(nc["time"][:]).astype("timedelta64[s]")
    B[(np.abs(B) > 1024.0).any(axis=1)] = np.nan            # fills are -9999
    return dict(time=time, B=B * 1e-5)


def equator_ratio(longitude: float) -> float:
    """Dipole field at the magnetic equator / at a geostationary satellite.

    ``longitude`` is in degrees east. The dipole axis is the IGRF's for 2020
    (80.7 N, 72.7 W); it moves by about 0.05 degrees a year.
    """
    s = np.cos(np.radians(80.7)) * np.cos(np.radians(longitude + 72.7))
    return float((1.0 - s ** 2) ** 3 / np.sqrt(1.0 + 3.0 * s ** 2))


def telescope_pitch_angles(B, flipped=False):
    """Angle from the field (0 to 90 degrees) of each telescope, (n, 5).

    Telescopes look away from the Earth, tilted north or south. ``B`` is as from
    :func:`read_goes_field_file`; a flipped spacecraft swaps north and south.
    """
    B = np.asarray(B, float)
    tilt = np.radians(TELESCOPE_ELEVATION)[None, :]
    north = np.where(np.asarray(flipped, bool), -1.0, 1.0)
    along = (-B[:, :1] * np.cos(tilt)
             + (north * B[:, 1])[:, None] * np.sin(tilt))
    along = np.abs(along) / np.linalg.norm(B, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(along, 0.0, 1.0)))


def _average(doy, flux, samples, hours, start=None, n=None):
    """Average in fixed bins, weighted by the samples behind each value."""
    start = doy.min() if start is None else start
    index = np.floor((doy - start) * 24.0 / hours + 1e-6).astype(int)
    if n is None:
        n = index.max() + 1
    inside = (index >= 0) & (index < n)
    index, flux, samples = index[inside], flux[inside], samples[inside]
    total, weight = np.zeros((n, flux.shape[1])), np.zeros((n, flux.shape[1]))
    np.add.at(total, index, np.where(samples > 0, flux, 0.0) * samples)
    np.add.at(weight, index, samples)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / weight
    return start + (np.arange(n) + 0.5) * hours / 24.0, mean


def load_goes_mps(files: Iterable[Union[str, Path]], satellite: int,
                  telescope: Optional[int] = None, average_hours: float = 1.0,
                  field_files: Union[str, Iterable[Union[str, Path]],
                                     None] = "download",
                  longitude: Optional[float] = None) -> SpacecraftFlux:
    """Read daily MPS-HI files into a :class:`SpacecraftFlux` at L* = 6.6.

    With ``field_files`` (magnetometer files for the same days) the telescope
    nearest 90 degrees is used in every bin, unless ``telescope`` fixes one, and
    the result holds the measured field, mapped to the magnetic equator for a
    satellite at ``longitude`` (degrees east; default its usual station). The
    default, ``"download"``, fetches them (about 1 MB per day, cached), as
    :func:`download_goes_range` does, for the days in the standard file names.

    ``None`` needs no network and uses telescope 4 and a dipole field. Whenever
    that happens, for this or any other reason, there is a
    :class:`~radbelt1d.spacecraft.MissingFieldWarning`.
    """
    files = sorted(map(str, files))
    source = f"GOES-{satellite}"
    if isinstance(field_files, str):
        if field_files != "download":
            raise ValueError("field_files must be a list of files, 'download' "
                             "or None")
        found = [re.search(r"_d(\d{8})_", Path(f).name) for f in files]
        field_files = []
        if average_hours <= 0:
            warn_no_field(source, "it needs average_hours > 0")
        elif None in found:
            warn_no_field(source, "the file names do not give the days; pass "
                                  "field_files=[...]")
        elif files:
            days = [datetime.strptime(m[1], "%Y%m%d") for m in found]
            field_files = _fetch_field(satellite, sorted(set(days)),
                                       default_cache_dir("goes_archive_cache"),
                                       24.0 * 30)
    else:
        field_files = list(field_files or [])
        if not field_files:
            warn_no_field(source, "field_files is empty")
    return _load_goes(files, satellite, telescope, average_hours, field_files,
                      longitude)


def _load_goes(files, satellite, telescope, average_hours, field_files,
               longitude):
    """:func:`load_goes_mps` once the field files are known."""
    if field_files and average_hours > 0:
        return _load_with_field(files, sorted(map(str, field_files)),
                                satellite, telescope, average_hours, longitude)
    if field_files:
        raise ValueError("field_files needs average_hours > 0")
    telescope = 4 if telescope is None else telescope
    days = [read_goes_mps_file(f, telescope) for f in files]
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


def _doy(time, year):
    """Day of year (1.0 = 1 January 00:00) of ``datetime64`` values."""
    return ((time - np.datetime64(f"{year:04d}-01-01T00:00:00"))
            / np.timedelta64(1, "s")) / 86400.0 + 1.0


def _load_with_field(files, field_files, satellite, telescope, hours,
                     longitude):
    """:func:`load_goes_mps` with the measured field and pitch angles."""
    import h5py
    if not files:
        raise FileNotFoundError("no GOES files given")
    days = [[read_goes_mps_file(f, k) for f in files] for k in range(1, 6)]
    time = np.concatenate([d["time"] for d in days[0]])
    year = int(str(time.min())[:4])
    doy = _doy(time, year)
    flipped = []
    for f in files:
        with h5py.File(f, "r") as nc:
            n = nc["time"].shape[0]
            flipped.append(nc["yaw_flip_flag"][:] if "yaw_flip_flag" in nc
                           else np.zeros(n))
    flipped = np.concatenate(flipped)
    if not np.isin(flipped, (0, 1)).all() or np.ptp(flipped) > 0:
        # Turning over: which way is north is not known for part of the time.
        steady = flipped == 0
    else:
        steady = np.ones(doy.size, bool)

    # Field, in the same bins as the flux.
    field = [read_goes_field_file(f) for f in field_files]
    B = np.concatenate([d["B"] for d in field])
    field_doy = _doy(np.concatenate([d["time"] for d in field]), year)
    good = np.isfinite(B).all(axis=1)
    strength = np.linalg.norm(B, axis=1, keepdims=True)
    values = np.where(good[:, None], np.hstack([B, strength]), 0.0)
    start, bins = doy.min(), int(np.floor(np.ptp(doy) * 24.0 / hours + 1e-6)) + 1
    centre, mean = _average(field_doy, values,
                            np.repeat(good[:, None], 4, axis=1).astype(float),
                            hours, start, bins)
    angles = telescope_pitch_angles(mean[:, :3], bool(flipped[steady].any()))

    energy = days[3][0]["energy"]
    fluxes = []
    for per_day in days:
        flux = np.concatenate([d["flux"] for d in per_day])
        samples = np.concatenate([d["samples"] for d in per_day])
        samples[~steady] = 0.0
        flux = _average(doy, flux, samples, hours, start, bins)[1]
        flux = np.where(flux > 0, flux, np.nan)
        if not np.allclose(per_day[0]["energy"], energy):
            flux = regrid_energy(per_day[0]["energy"], flux, energy)
        fluxes.append(flux)
    known = np.isfinite(angles).all(axis=1)
    pick = (np.full(bins, telescope - 1) if telescope is not None
            else np.where(known, np.argmax(np.where(known[:, None], angles, 0.0),
                                           axis=1), 3))
    row = np.arange(bins)
    flux = np.stack(fluxes)[pick, row]
    near = known & (angles[row, pick] >= 90.0 - MAX_FROM_90)
    keep = near & np.isfinite(flux).any(axis=1)
    print(f"  GOES-{satellite} measured field: {bins - keep.sum()} of {bins} "
          f"averages dropped (no field, no flux, or no telescope within "
          f"{MAX_FROM_90:g} degrees of 90)")
    if longitude is None:
        longitude = goes_longitude(satellite, time.min().astype(datetime))
    return SpacecraftFlux(centre[keep], np.full(keep.sum(), L_GEO), energy,
                          flux[keep], source=f"GOES-{satellite}", year=year,
                          B=mean[keep, 3] * equator_ratio(longitude))


def _list_month(satellite: int, year: int, month: int, cache_dir: Path,
                product: str = _PRODUCT, tag: str = "") -> list:
    """Return the archive's file paths for one month (listing cached 24 h)."""
    prefix = product.format(sat=satellite, year=year, month=month)
    path = cache_dir / f"_index_{tag}g{satellite}_{year}{month:02d}.xml"
    text = fetch_cached(f"{_BUCKET}?list-type=2&prefix={prefix}", path, 24.0,
                        label=f"GOES-{satellite} {year}-{month:02d} index")
    keys = re.findall(r"<Key>([^<]+\.nc)</Key>", text)
    if not keys:
        path.unlink()               # do not remember an empty answer
    return keys


def _fetch_field(satellite, days, cache_dir, cache_hours) -> list:
    """Download the best magnetometer file of each day; warns about missing ones."""
    listing, unvalidated = {}, []

    def one_day(day):
        for product in _FIELD_PRODUCTS:
            tag = "sci_mag_" if "_science" in product else "mag_"
            key = (tag, day.year, day.month)
            if key not in listing:
                listing[key] = _list_month(satellite, day.year, day.month,
                                           cache_dir, product, tag)
            found = [k for k in listing[key] if f"_d{day:%Y%m%d}_" in k]
            if found:
                path = cache_dir / found[-1].rsplit("/", 1)[-1]
                fetch_cached(f"{_BUCKET}/{found[-1]}", path, cache_hours,
                             binary=True, label=f"GOES-{satellite} field {day:%Y-%m-%d}")
                if tag == "mag_":
                    unvalidated.append(day)
                return path
        return None

    files = fetch_field_days(one_day, days, f"GOES-{satellite}")
    if unvalidated:
        print(f"  GOES-{satellite}: {len(unvalidated)} of {len(files)} days of "
              f"magnetometer data are operational files, not science quality")
    return files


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
                        *, telescope: Optional[int] = None,
                        average_hours: float = 1.0, measured_field: bool = True,
                        lstar: str = "dipole", kp=None, omni=None,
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
    measured_field : bool
        Also fetch the GOES magnetometer data (about 1 MB per day), to choose the
        telescope nearest 90 degrees and to convert ``mu`` with the measured
        field, mapped to the magnetic equator. ``False`` uses telescope 4 and the dipole,
        with a warning, and so does a failed download.
    lstar : {"dipole", "OPQUIET", "T89", "T01S"}
        ``"dipole"`` sets L* = 6.6. The others are field models that SpacePy
        uses to compute it: ``"OPQUIET"`` is the one in the Van Allen Probes
        files, ``"T89"`` follows ``kp``, ``"T01S"`` follows the solar wind and
        Dst in ``omni``. GOES then moves in L* with local time and activity, so
        choose a boundary L* it actually visits, or let the boundary move
        (:func:`radbelt1d.fixed_mu.moving_boundary`). T01S takes a few minutes
        a month; L* is NaN where the drift shell is open.
    kp : callable, optional
        ``kp(t_days)`` with ``t_days`` counted from ``t_start``, for example
        ``omni.drivers()["Kp"]``. Required for ``lstar="T89"``.
    omni : OMNIData, optional
        Covering ``t_start`` to ``t_end``. Required for ``lstar="T01S"``.
    longitude : float, optional
        Degrees east, if the satellite was not at its usual station.
    cache_dir, cache_hours
        Default ``data_cache/goes_archive_cache/``, kept for 30 days.
    """
    if satellite not in (16, 17, 18, 19):
        raise ValueError("the archive holds GOES-16 to GOES-19")
    if t_end <= t_start:
        raise ValueError(f"t_end ({t_end}) must be after t_start ({t_start})")
    if lstar not in ("dipole", "OPQUIET", "T89", "T01S"):
        raise ValueError("lstar must be 'dipole', 'OPQUIET', 'T89' or 'T01S'")
    if lstar == "T01S" and omni is None:
        raise ValueError("lstar='T01S' needs omni, an OMNIData for these dates")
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

    field_files = []
    if not measured_field:
        warn_no_field(f"GOES-{satellite}", "measured_field=False")
    elif average_hours <= 0:
        warn_no_field(f"GOES-{satellite}", "it needs average_hours > 0")
    else:
        n_days = (t_end.date() - t_start.date()).days + 1
        field_files = _fetch_field(
            satellite, [t_start.date() + timedelta(days=i) for i in range(n_days)],
            cache_dir, cache_hours)
    data = _load_goes(files, satellite, telescope, average_hours, field_files,
                      longitude)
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
        if lstar == "T01S":
            from ..drift_shell import field_inputs, lstar as model_lstar
            from .goes import goes_position_geo
            place = goes_position_geo(satellite, longitude)
            data["L_star"] = model_lstar(
                data.time, np.tile(place, (data["doy"].size, 1)),
                field_inputs(omni), "T01S")
        else:
            data["L_star"] = compute_lstar_irbem(
                data.time.astype(object), satellite, ext_mag=lstar,
                longitude=longitude, kp=(np.array([kp(t) for t in t_days])
                                         if lstar == "T89" else None))
    print(f"  GOES-{satellite}: {len(files)} days, {data['doy'].size} records, "
          f"L* {np.nanmin(data['L_star']):.2f}-{np.nanmax(data['L_star']):.2f}")
    return data
