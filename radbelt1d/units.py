"""
Flux units: turn whatever a data file states into one differential flux.
=========================================================================

Everything in this package that reads flux expects **differential particle
flux per steradian**, electrons / (cm^2 s sr MeV). Missions publish other
quantities, and mixing them up gives numbers that look plausible:

================================  =============================  ===========
Quantity                          Typical unit                   Here
================================  =============================  ===========
Differential particle flux        1 / (cm^2 s sr keV)            x 1000
Differential particle flux        1 / (cm^2 s sr MeV)            unchanged
Differential **energy** flux      eV / (cm^2 s sr eV)            divided by E
Integral flux (above a threshold) 1 / (cm^2 s sr)                refused
Omnidirectional (over 4 pi sr)    1 / (cm^2 s MeV)               refused
================================  =============================  ===========

The last two are refused because one number cannot be converted without assuming
an energy spectrum or a pitch-angle distribution. A loader should read the
file's own ``UNITS`` text and pass it to :func:`to_differential_flux`, so that a
product in other units is converted or rejected, never misread.
"""

from __future__ import annotations

import re

import numpy as np
from numpy.typing import ArrayLike, NDArray

_ENERGY_IN_MEV = {"ev": 1e-6, "kev": 1e-3, "mev": 1.0, "gev": 1e3}
_LENGTH_IN_CM = {"cm": 1.0, "m": 100.0, "km": 1e5}
_TIME = {"s", "sec", "second", "seconds"}
_ANGLE = {"sr", "ster", "steradian"}
_PARTICLE = {"electron", "electrons", "e", "particles", "n"}


def _parse(units: str) -> list:
    """Split a unit text into ``[(name, power), ...]``."""
    text = re.sub(r"![eu]([+-]?\d+)!n", r"^\1 ", units.strip().lower())  # IDL
    text = text.replace("**", "^")
    head, _, tail = text.partition("/")
    out = []
    for part, sign in ((head, 1), (tail, -1)):
        for name, power in re.findall(r"([a-z]+)\s*\^?\(?([+-]?\d+)?", part):
            out.append((name, sign * int(power or 1)))
    return out


def energy_to_MeV(energy: ArrayLike, units: str) -> NDArray[np.floating]:
    """Convert energies stated in eV, keV, MeV or GeV to MeV."""
    key = units.strip().lower()
    if key not in _ENERGY_IN_MEV:
        raise ValueError(f"unknown energy unit {units!r}")
    return np.asarray(energy, float) * _ENERGY_IN_MEV[key]


def to_differential_flux(flux: ArrayLike, energy_MeV: ArrayLike, units: str
                         ) -> NDArray[np.floating]:
    """Convert ``flux`` to electrons / (cm^2 s sr MeV).

    Parameters
    ----------
    flux : array_like
        Values in ``units``; the last axis is energy.
    energy_MeV : array_like
        Channel energies in MeV. Used only when ``units`` is an energy flux.
    units : str
        The text the file states, e.g. ``"cm!e-2!ns!e-1!nsr!e-1!nkeV!e-1!n"``,
        ``"electrons/(cm^2 sr keV s)"`` or ``"eV/(cm^2-sec-sr-eV)"``.

    Raises
    ------
    ValueError
        For an integral or omnidirectional flux, or a text that is not a flux.
    """
    factor, area, time, angle = 1.0, 0, 0, 0
    above, below = [], []               # energy units over and under the line
    for name, power in _parse(units):
        if name in _ENERGY_IN_MEV and abs(power) == 1:
            (above if power > 0 else below).append(_ENERGY_IN_MEV[name])
        elif name in _LENGTH_IN_CM:
            area += power
            factor *= _LENGTH_IN_CM[name] ** power
        elif name in _TIME:
            time += power
        elif name in _ANGLE:
            angle += power
        elif name not in _PARTICLE:
            raise ValueError(f"cannot read flux unit {units!r} ({name!r})")
    if (area, time) != (-2, -1) or len(above) > 1 or len(below) > 1:
        raise ValueError(f"{units!r} is not a flux")
    if not below:
        raise ValueError(f"{units!r} is an integral flux, not a differential "
                         f"one; it needs an assumed energy spectrum")
    if angle != -1:
        raise ValueError(f"{units!r} is not per steradian; it needs an assumed "
                         f"pitch-angle distribution")
    out = np.asarray(flux, float) * factor / below[0]
    if above:                           # energy flux = particle flux x energy
        out = out * above[0] / np.asarray(energy_MeV, float)
    return out
