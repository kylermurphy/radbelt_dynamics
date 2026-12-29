"""
Outer boundary condition protocol and satellite-agnostic building utilities.
=============================================================================

A boundary condition for the radial diffusion solver is anything callable as::

    bc(t_days: float) -> float          # PSD at the outer boundary

That minimal contract is captured by the :class:`BoundaryCondition` Protocol.
The solver already accepts this directly as ``f_outer_func=``.

This module provides the building blocks for constructing a
:class:`BoundaryCondition` from in-situ satellite observations:

  * :func:`flux_to_psd` / :func:`psd_to_flux` — relativistic flux ↔ PSD.
  * :class:`TimeSeries` — a time-tagged PSD array that is itself a callable
    boundary condition, with built-in running-mean smoothing.
  * :func:`map_to_solver_boundary` — projects a measurement made at a
    time-varying L* (e.g. GOES) onto the solver's fixed outer L* boundary,
    applying magnetopause shadowing when the satellite maps beyond it.
  * :func:`build_boundary` — the one-stop convenience function: takes a
    :class:`TimeSeries` plus optional L* array and returns a
    :class:`BoundaryCondition` callable ready to hand to the solver.

Adding a new satellite source only requires filling a :class:`TimeSeries`
and calling :func:`build_boundary` — the protocol and physics are shared.

Physical units
--------------
  Flux   : electrons / (cm² s sr MeV) [differential, at E_MeV]
           electrons / (cm² s sr)     [integral; needs delta_E_MeV]
           Energy flux must be divided by energy first: radbelt1d.units
  Energy : MeV
  PSD    : (c/MeV/cm)³  = (MeV/c)⁻² cm⁻³   [standard radiation belt units]
  L*     : dimensionless (Roederer)
  Time   : days from a reference epoch (simulation time)

References
----------
  Schulz & Lanzerotti (1974). Particle Diffusion in the Radiation Belts.
  Roederer, J. G. (1970). Dynamics of Geomagnetically Trapped Radiation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

#: Electron rest mass energy (MeV).
M_E_C2_MEV: float = 0.511

#: Speed of light (cm/s). Turns ``j / p^2`` into PSD in (c/MeV/cm)^3.
C_CM_S: float = 2.99792458e10

#: Dipole approximation L-shell for geosynchronous orbit.
L_GEO: float = 6.6


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class BoundaryCondition(Protocol):
    """Structural type for an outer boundary condition.

    Any callable ``bc(t_days: float) -> float`` satisfies this Protocol.
    ``t_days`` is simulation time measured in days from the run start.
    The return value is phase space density in (c/MeV/cm)³.

    Implementations may also expose a ``label`` attribute used by
    plotting helpers, but that is optional.
    """

    def __call__(self, t_days: float) -> float:
        ...


# ---------------------------------------------------------------------------
# Flux ↔ PSD conversion
# ---------------------------------------------------------------------------

def flux_to_psd(j: ArrayLike, E_MeV: float = 2.0,
                delta_E_MeV: float = 1.0) -> NDArray[np.floating]:
    """Convert electron flux to phase space density: ``f = j / (c p²)``.

    For a differential channel, ``delta_E_MeV`` should be 1 (default) as the
    flux is already differential. For an integral channel (e.g. GOES >2 MeV),
    ``delta_E_MeV`` approximates the effective spectral width contributing to
    the channel. The conversion is:

        ``f = j / (c × p² × ΔE)``

    with ``p`` in MeV/c and ``c`` in cm/s, which gives ``f`` in the standard
    (c/MeV/cm)³. (Before version 2.2 the factor ``1/c`` was missing, so values
    were 2.998e10 times larger than the stated unit.)

    Parameters
    ----------
    j : array_like
        Differential flux in electrons / (cm² s sr MeV), or integral flux in
        electrons / (cm² s sr). A flux per keV must be multiplied by 1000.
    E_MeV : float
        Representative energy (MeV) used for the momentum calculation.
    delta_E_MeV : float
        1 for differential flux. For an integral channel, the width that turns
        it into differential flux: about 0.28 MeV for GOES >2 MeV (measured;
        see :data:`radbelt1d.data_loader.goes.GT2MEV_WIDTH_MEV`).

    Returns
    -------
    f : ndarray
        Phase space density in (c/MeV/cm)³.
    """
    j = np.asarray(j, dtype=float)
    gamma = 1.0 + E_MeV / M_E_C2_MEV
    p_MeVc = M_E_C2_MEV * np.sqrt(gamma ** 2 - 1.0)   # MeV/c
    return j / (C_CM_S * p_MeVc ** 2 * delta_E_MeV)


def psd_to_flux(f: ArrayLike, E_MeV: float = 2.0,
                delta_E_MeV: float = 1.0) -> NDArray[np.floating]:
    """Inverse of :func:`flux_to_psd`."""
    f = np.asarray(f, dtype=float)
    gamma = 1.0 + E_MeV / M_E_C2_MEV
    p_MeVc = M_E_C2_MEV * np.sqrt(gamma ** 2 - 1.0)
    return f * C_CM_S * p_MeVc ** 2 * delta_E_MeV


# ---------------------------------------------------------------------------
# TimeSeries — the core data container and callable boundary
# ---------------------------------------------------------------------------

@dataclass
class TimeSeries:
    """A time-tagged PSD array that is itself a callable boundary condition.

    ``ts(t_days) -> float`` linearly interpolates the PSD at any simulation
    time. Values outside the range are clamped to the first/last sample.

    Attributes
    ----------
    t_days : ndarray
        Measurement times in days from ``epoch``.
    psd : ndarray
        Phase space density in (c/MeV/cm)³.
    epoch : datetime
        UTC time corresponding to ``t_days = 0``.
    lstar : ndarray or None
        L* at the satellite position at each measurement time (NaN where
        unknown). Used by :func:`map_to_solver_boundary`.
    E_MeV : float
        Representative energy at which the PSD was evaluated.
    label : str
        Human-readable label (used in plot legends).
    """

    t_days: NDArray[np.floating]
    psd: NDArray[np.floating]
    epoch: datetime
    lstar: Optional[NDArray[np.floating]] = field(default=None)
    E_MeV: float = 2.0
    label: str = "boundary"

    def smooth(self, window_hours: float = 1.0) -> "TimeSeries":
        """Return a new :class:`TimeSeries` with a running-mean smoothed PSD.

        Each sample becomes the mean of every finite sample within
        ``window_hours / 2`` either side of it in *time*. Unevenly spaced
        data (spacecraft crossings of one L*) therefore get the window that
        was asked for, and the ends average over the part of the window that
        holds data, so a constant series stays constant.
        """
        if window_hours <= 0 or len(self.psd) < 2:
            return self
        t = np.asarray(self.t_days, dtype=float)
        psd = np.asarray(self.psd, dtype=float)
        good = np.isfinite(psd)
        # The tolerance keeps samples on the window edge in on both sides.
        half = 0.5 * window_hours / 24.0 + 1e-9
        lo = np.searchsorted(t, t - half, side="left")
        hi = np.searchsorted(t, t + half, side="right")
        n = np.concatenate([[0], np.cumsum(good)])
        total = np.concatenate([[0.0], np.cumsum(np.where(good, psd, 0.0))])
        count = n[hi] - n[lo]
        smoothed = np.where(count > 0,
                            (total[hi] - total[lo]) / np.maximum(count, 1),
                            np.nan)
        return TimeSeries(self.t_days, smoothed, self.epoch,
                          self.lstar, self.E_MeV, self.label)

    def __call__(self, t_days: float) -> float:
        return float(np.interp(float(t_days), self.t_days, self.psd,
                               left=self.psd[0], right=self.psd[-1]))


# ---------------------------------------------------------------------------
# L*-aware mapping onto the solver boundary
# ---------------------------------------------------------------------------

def map_to_solver_boundary(ts: TimeSeries,
                           L_outer: float,
                           psd_gradient_n: float = 4.0) -> TimeSeries:
    """Project satellite PSD (at time-varying L*) onto a fixed boundary L*.

    When the satellite's L* differs from the solver's outer grid point,
    three cases arise:

    * **L* ≈ L_outer** (within ±0.5): use the measurement directly.
    * **L* > L_outer + 0.5**: the satellite is outside the domain; scale
      inward using a power-law gradient ``PSD ∝ L*^n``.
    * **L* < L_outer − 0.5**: the satellite has mapped well inside the
      boundary, indicating the magnetopause has compressed inward — the outer
      boundary is on open field lines. Severely attenuate (×0.01) to
      represent the dropout. The solver's own magnetopause shadowing then
      handles the zeroing at the correct L*.

    If ``ts.lstar`` is None or all entries are the dipole approximation
    (6.6), the PSD is returned unchanged (identity mapping).

    Parameters
    ----------
    ts : TimeSeries
        The satellite time series with L* populated.
    L_outer : float
        The solver's outer boundary L*.
    psd_gradient_n : float
        Power-law exponent for the outward extrapolation (default 4.0).

    Returns
    -------
    TimeSeries
        A new :class:`TimeSeries` with PSD mapped to the solver boundary.
    """
    if ts.lstar is None or np.all(ts.lstar == L_GEO):
        return ts  # no mapping needed

    mapped = np.zeros_like(ts.psd)
    for i, (Ls, f) in enumerate(zip(ts.lstar, ts.psd)):
        if not np.isfinite(Ls) or Ls < 1.0:
            mapped[i] = f                                   # invalid — pass through
        elif Ls < L_outer - 0.5:
            mapped[i] = f * 0.01                            # inside → dropout
        elif Ls > L_outer + 0.5:
            mapped[i] = f * (L_outer / Ls) ** psd_gradient_n  # outside → extrapolate
        else:
            mapped[i] = f                                   # near boundary → direct

    return TimeSeries(ts.t_days, mapped, ts.epoch, ts.lstar, ts.E_MeV, ts.label)


# ---------------------------------------------------------------------------
# One-stop builder
# ---------------------------------------------------------------------------

def build_boundary(ts: TimeSeries,
                   L_outer: Optional[float] = None,
                   smooth_hours: float = 1.0,
                   psd_gradient_n: float = 4.0) -> BoundaryCondition:
    """Build a :class:`BoundaryCondition` callable from a :class:`TimeSeries`.

    Applies smoothing and, if L* is populated, the L*-aware mapping onto the
    solver boundary. The returned callable is a :class:`TimeSeries` instance
    (which satisfies the :class:`BoundaryCondition` Protocol).

    Parameters
    ----------
    ts : TimeSeries
        Raw (flux-converted) time series from a satellite source.
    L_outer : float, optional
        Solver outer boundary L*. Required if ``ts.lstar`` is populated.
    smooth_hours : float
        Running-mean smoothing window in hours (0 to skip).
    psd_gradient_n : float
        Power-law exponent for outward L* extrapolation.

    Returns
    -------
    BoundaryCondition
        A callable ``bc(t_days) -> float``.
    """
    result = ts.smooth(smooth_hours)
    if L_outer is not None and ts.lstar is not None:
        result = map_to_solver_boundary(result, L_outer, psd_gradient_n)
    return result
