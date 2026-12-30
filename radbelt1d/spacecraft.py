"""
The common format for electron flux from any spacecraft.
========================================================

Every fixed-``mu`` function in the package (initial condition, boundary,
comparison data, sweeps) reads the same few arrays. :class:`SpacecraftFlux`
holds them. To support a new mission, write a loader that returns one; nothing
else needs to change.

It is a ``dict``, so ``data["L_star"]`` and code written for the plain
dictionaries of earlier versions both keep working.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from numpy.typing import NDArray

_PER_RECORD = ("doy", "L_star", "source", "B")


class MissingFieldWarning(UserWarning):
    """Particle data are used without the magnetic field measured with them."""


def warn_no_field(source, reason, stacklevel=3):
    """Warn that ``mu`` will be converted with a dipole field for ``source``."""
    warnings.warn(f"{source}: no measured magnetic field ({reason}), so mu uses "
                  f"a dipole field", MissingFieldWarning, stacklevel=stacklevel)


def fetch_field_days(one_day, days, source):
    """Fetch the field files of several days, with a warning for missing ones.

    ``one_day(day)`` returns a path, or None if the archive has no file. Returns
    the paths found. It stops trying after two failed downloads in a row.
    """
    files, missing, reason, failed = [], [], "no file in the archive", 0
    for day in days:
        path = None
        if failed < 2:
            try:
                path = one_day(day)
                failed = 0
            except (OSError, RuntimeError) as exc:
                failed += 1
                reason = f"download failed: {exc}"
        if path is None:
            missing.append(f"{day:%Y-%m-%d}")
        else:
            files.append(path)
    if not files:
        warn_no_field(source, reason, stacklevel=5)
    elif missing:
        warnings.warn(f"{source}: no measured magnetic field on "
                      f"{', '.join(missing)} ({reason}), so fixed-mu results "
                      f"leave those days out", MissingFieldWarning, stacklevel=4)
    return files


class SpacecraftFlux(dict):
    """90-degree electron flux along one or more spacecraft orbits.

    Keys
    ----
    doy : ndarray (n,)
        Day of year, 1.0 = 1 January 00:00 UTC of ``year``. May exceed 366
        when the data run into the next year.
    L_star : ndarray (n,)
        L* of each record (NaN where unknown).
    energy : ndarray (m,)
        Energies in MeV, ascending.
    flux : ndarray (n, m)
        Differential flux at 90 degrees, electrons / (cm^2 s sr MeV). NaN
        where missing.
    source : ndarray of str (n,)
        Which spacecraft each record came from.
    year : int or None
        Year that ``doy`` counts from.
    B : ndarray (n,)
        Magnetic field strength at the magnetic equator of the spacecraft's
        field line, in **gauss** (1 G = 1e5 nT): the measured field, mapped there
        by the loader. NaN where it was not measured. It sets the energy that belongs
        to a given ``mu``; see :func:`radbelt1d.fixed_mu.record_energy`.
    """

    def __init__(self, doy, L_star, energy, flux, source="unknown",
                 year: Optional[int] = None, B=None):
        doy = np.asarray(doy, dtype=float)
        L_star = np.asarray(L_star, dtype=float)
        energy = np.asarray(energy, dtype=float)
        flux = np.asarray(flux, dtype=float)
        if np.ndim(source) == 0:
            source = np.full(doy.size, str(source))
        source = np.asarray(source)
        if L_star.shape != doy.shape or source.shape != doy.shape:
            raise ValueError("doy, L_star and source must have the same length")
        B = (np.full(doy.size, np.nan) if B is None
             else np.asarray(B, dtype=float))
        if B.shape != doy.shape:
            raise ValueError("doy and B must have the same length")
        if flux.shape != (doy.size, energy.size):
            raise ValueError(f"flux has shape {flux.shape}, expected "
                             f"({doy.size}, {energy.size})")
        if np.any(np.diff(energy) <= 0):
            raise ValueError("energy must be ascending")
        super().__init__(doy=doy, L_star=L_star, energy=energy, flux=flux,
                         source=source, year=year, B=B)

    def __reduce__(self):
        return (SpacecraftFlux, (self["doy"], self["L_star"], self["energy"],
                                 self["flux"], self["source"], self["year"],
                                 self["B"]))

    @property
    def sources(self) -> list[str]:
        """Names of the spacecraft present, sorted."""
        return sorted(set(self["source"].tolist()))

    @property
    def time(self) -> NDArray:
        """UTC time of each record as ``datetime64[s]`` (needs ``year``)."""
        if self["year"] is None:
            raise ValueError("year is not set, so doy cannot become a date")
        start = np.datetime64(f"{self['year']:04d}-01-01T00:00:00")
        seconds = np.round((self["doy"] - 1.0) * 86400.0)
        return start + seconds.astype("timedelta64[s]")

    def select(self, mask) -> "SpacecraftFlux":
        """Return the records where ``mask`` is true."""
        mask = np.asarray(mask)
        return SpacecraftFlux(self["doy"][mask], self["L_star"][mask],
                              self["energy"], self["flux"][mask],
                              self["source"][mask], self["year"],
                              self["B"][mask])

    def without_field(self) -> "SpacecraftFlux":
        """Return a copy with no measured field, so ``mu`` uses the dipole.

        Gives a :class:`MissingFieldWarning`, like every other way to go without.
        """
        warn_no_field(", ".join(self.sources), "without_field() was called")
        return SpacecraftFlux(self["doy"], self["L_star"], self["energy"],
                              self["flux"], self["source"], self["year"])

    def only(self, source: str) -> "SpacecraftFlux":
        """Return the records of one spacecraft."""
        if source not in self.sources:
            raise KeyError(f"no data from {source!r}; have {self.sources}")
        return self.select(self["source"] == source)


def regrid_energy(energy, flux, new_energy) -> NDArray[np.floating]:
    """Interpolate spectra (records x energies) log-log onto ``new_energy``.

    Values outside the measured range of a record are NaN, never extrapolated.
    """
    energy, new_energy = np.asarray(energy, float), np.asarray(new_energy, float)
    out = np.full((flux.shape[0], new_energy.size), np.nan)
    log_e, log_new = np.log10(energy), np.log10(new_energy)
    for i, row in enumerate(flux):
        good = np.isfinite(row) & (row > 0)
        if good.sum() >= 2:
            out[i] = 10.0 ** np.interp(log_new, log_e[good], np.log10(row[good]),
                                       left=np.nan, right=np.nan)
    return out


def combine(*data: SpacecraftFlux) -> SpacecraftFlux:
    """Merge several spacecraft into one time-ordered :class:`SpacecraftFlux`.

    Fluxes are put on the first argument's energies. No cross-calibration is
    applied, so check that the spacecraft agree before mixing them.
    """
    if not data:
        raise ValueError("nothing to combine")
    if len({d["year"] for d in data}) > 1:
        raise ValueError("all data must count days from the same year")
    energy = data[0]["energy"]
    flux = [d["flux"] if (d["energy"].shape == energy.shape
                          and np.allclose(d["energy"], energy))
            else regrid_energy(d["energy"], d["flux"], energy) for d in data]
    merged = {k: np.concatenate([d[k] for d in data]) for k in _PER_RECORD}
    order = np.argsort(merged["doy"], kind="stable")
    return SpacecraftFlux(merged["doy"][order], merged["L_star"][order], energy,
                          np.concatenate(flux)[order], merged["source"][order],
                          data[0]["year"], merged["B"][order])
