"""
L* and the last closed drift shell from storm-time magnetic field models.
=========================================================================

An electron whose drift path crosses the magnetopause is lost. The largest L*
whose drift path still closes is the *last closed drift shell* (LCDS). This
module finds it with SpacePy/IRBEM, hour by hour, from the solar wind and
geomagnetic indices in OMNI2::

    from radbelt1d.drift_shell import last_closed_drift_shell

    omni = OMNIData.from_range(t_start, t_end)
    shell = last_closed_drift_shell(omni)               # slow once, then cached
    drivers = {**omni.drivers(), "LCDS": shell.driver()}
    solver.solve(..., drivers=drivers)

With ``"LCDS"`` among the drivers, the solver uses it in place of the Kp formula
(:func:`radbelt1d.physics.magnetopause_limit`).

How it is found
---------------
At each time, test points are placed on the midnight meridian and traced to the
minimum of the field on their field line. An electron there with a 90 degree
pitch angle (K = 0, as in the model) is on a closed shell if IRBEM can compute
its L*. The outermost closed point is found by bisection in radial distance.

Field models
------------
``"T01S"`` (default)
    Tsyganenko, Singer & Kasper (2003), fitted to storms. Staples et al. (2022,
    JGR Space Physics) use it, with IRBEM, for the same purpose. Inputs: Dst, dynamic
    pressure, IMF By and Bz, and the ``G2`` and ``G3`` averages of the hour
    before.
``"T89"``
    Tsyganenko (1989). Input: Kp only. Quick, but its highest level is Kp 6 and
    up, so it does not tell a strong storm from a severe one.

T96 is not offered: IRBEM refuses inputs outside its fitted range (Dst below
-100 nT, Bz below -10 nT), which is where the answer matters. T05 needs inputs
that OMNI2 does not hold.

Limits
------
* The answer depends on the field model. Compare two before relying on one.
* OMNI2 is hourly, so a magnetopause crossing of a few minutes is missed.
* The limit is a sharp edge: everything beyond it is lost within one time step.
* L* itself depends on the field model. The Van Allen Probes files hold L* in
  Olson-Pfitzer quiet, which does not change in a storm. Near a storm's peak the
  same electrons have a lower L* in T01S.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from .data_loader._cache import default_cache_dir

#: Name here -> name in SpacePy.
FIELD_MODELS = {"T01S": "T01STORM", "T89": "T89", "OPQUIET": "OPQUIET"}
#: IRBEM options: compute L*, IGRF once a year, standard steps. Finer steps take
#: twice as long and moved the last closed drift shell by up to 0.07 in L*.
_OPTIONS = [1, 0, 0, 0, 0]
_NEEDS = {"T01S": ("Dst", "Pdyn", "ByIMF", "BzIMF", "G2", "G3"), "T89": ("Kp",),
          "OPQUIET": ()}
_KEYS = ("Kp", "Dst", "dens", "velo", "Pdyn", "ByIMF", "BzIMF", "G1", "G2", "G3",
         "W1", "W2", "W3", "W4", "W5", "W6")


def _spacepy():
    """Import SpacePy when it is needed, with a helpful message if missing."""
    try:
        import spacepy.coordinates as spc
        import spacepy.irbempy as ib
        import spacepy.time as spt
    except ImportError as exc:
        raise ImportError("L* needs SpacePy: pip install spacepy") from exc
    return spc, ib, spt


@contextmanager
def _one_process():
    """Stop SpacePy from starting its own pool inside our workers."""
    import spacepy
    before = spacepy.config["ncpus"]
    spacepy.config["ncpus"] = 1
    try:
        yield
    finally:
        spacepy.config["ncpus"] = before


def field_inputs(omni) -> dict:
    """Hourly inputs of the field models from an ``OMNIData``.

    Returns ``time`` (``datetime64``, the middle of each hour) and one array per
    input. ``G2`` and ``G3`` are defined as averages over the previous hour
    (Tsyganenko et al., 2003): ``0.005 V Bs`` and ``N V Bs / 2000``, where ``Bs``
    is the southward part of Bz. Here that is half of each neighbouring hourly
    value.
    """
    f = omni.fields
    V = np.asarray(f["plasma_speed"], float)
    N = np.asarray(f["proton_density"], float)
    Bz = np.asarray(f["bz_gsm"], float)
    Bs = np.maximum(-Bz, 0.0)

    def previous_hour(x):
        return 0.5 * (x + np.concatenate([x[:1], x[:-1]]))

    time = np.asarray(omni.time).astype("datetime64[s]") + np.timedelta64(30, "m")
    return dict(time=time, Kp=np.asarray(f["kp"], float),
                Dst=np.asarray(f["dst"], float),
                Pdyn=np.asarray(f["flow_pressure"], float),
                ByIMF=np.asarray(f["by_gsm"], float), BzIMF=Bz,
                G2=previous_hour(0.005 * V * Bs),
                G3=previous_hour(N * V * Bs / 2000.0))


def _at(inputs, times):
    """Field inputs interpolated to *times* (Kp as the value of its hour)."""
    seconds = (inputs["time"] - inputs["time"][0]) / np.timedelta64(1, "s")
    want = (times - inputs["time"][0]) / np.timedelta64(1, "s")
    out = {k: np.interp(want, seconds, v) for k, v in inputs.items()
           if k not in ("time", "Kp")}
    hour = np.clip(np.round(want / 3600.0).astype(int), 0, seconds.size - 1)
    out["Kp"] = inputs["Kp"][hour]
    return out


def _omnivals(inputs, field, n):
    """All inputs SpacePy expects; those the model does not use are zero."""
    return {k: (np.asarray(inputs[k], float) if k in _NEEDS[field]
                else np.zeros(n)) for k in _KEYS}


def _run(function, tasks, n_jobs):
    """Run the tasks, in processes if more than one job is asked for."""
    jobs = min(n_jobs or os.cpu_count() or 1, len(tasks))
    if jobs <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(function, tasks))


def _parts(index, n_jobs):
    """Split an index array so that slow storm hours are shared out."""
    n = 4 * (n_jobs or os.cpu_count() or 1)
    return [part for part in (index[k::n] for k in range(n)) if part.size]


def _cache_path(cache_dir, name, settings, arrays) -> Path:
    """File for a result that depends on these settings and arrays."""
    key = hashlib.sha256(repr(settings).encode())
    for v in arrays:
        key.update(np.asarray(v).tobytes())
    folder = Path(cache_dir) if cache_dir else default_cache_dir("lcds_cache")
    return folder / f"{name}_{key.hexdigest()[:16]}.npy"


def _save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, values)


def _lstar_chunk(task):
    """L* of 90 degree electrons for one set of times and places."""
    spc, ib, spt = _spacepy()
    times, xyz, values, field, system = task
    with warnings.catch_warnings(), _one_process():
        warnings.simplefilter("ignore")
        found = ib.get_Lstar(
            spt.Ticktock(times.astype(object).tolist(), "UTC"),
            spc.Coords(xyz, system, "car", use_irbem=True), [90.0],
            extMag=FIELD_MODELS[field], options=_OPTIONS,
            omnivals=values)["Lstar"][:, 0]
    return np.where(found > 0, found, np.nan)


def lstar(times, xyz, inputs: Optional[dict] = None, field: str = "T01S",
          system: str = "GEO", *, n_jobs: Optional[int] = None,
          cache_dir: Optional[Union[str, Path]] = None,
          use_cache: bool = True) -> NDArray:
    """L* of locally 90 degree electrons at *xyz* (Earth radii).

    ``times`` is ``datetime64`` (UTC), ``xyz`` has shape (n, 3) in the
    coordinate ``system`` ("GEO", "GSM", ...). ``inputs`` is from
    :func:`field_inputs` and is interpolated to ``times``. The result is NaN
    where the drift shell is open and where the inputs have a gap. About a second
    a point in T01S, so results are cached. ``n_jobs``, ``cache_dir`` and
    ``use_cache`` are as in :func:`last_closed_drift_shell`.
    """
    if field not in FIELD_MODELS:
        raise ValueError(f"field must be one of {sorted(FIELD_MODELS)}")
    if inputs is None and _NEEDS[field]:
        raise ValueError(f"{field} needs inputs, from field_inputs(omni)")
    times = np.asarray(times).astype("datetime64[s]")
    xyz = np.asarray(xyz, float)
    values = _omnivals(_at(inputs, times) if inputs is not None else {}, field,
                       times.size)
    path = _cache_path(cache_dir, f"lstar_{field}_{str(times[0])[:10]}",
                       (field, system, _OPTIONS),
                       (times.astype("int64"), xyz, *values.values()))
    if use_cache and path.exists():
        return np.load(path)
    out = np.full(times.size, np.nan)
    ok = np.flatnonzero(np.isfinite(xyz).all(axis=1) & np.all(
        [np.isfinite(v) for v in values.values()], axis=0))
    parts = _parts(ok, n_jobs)
    tasks = [(times[p], xyz[p], {k: v[p] for k, v in values.items()}, field,
              system) for p in parts]
    for p, found in zip(parts, _run(_lstar_chunk, tasks, n_jobs)):
        out[p] = found
    if use_cache:
        _save(path, out)
    return out


def _equatorial_lstar(times, radius, values, field):
    """L* of K = 0 electrons on the field lines through midnight at *radius*."""
    spc, ib, spt = _spacepy()
    zero = np.zeros(radius.size)
    ticks = spt.Ticktock(times.astype(object).tolist(), "UTC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eq = ib.find_magequator(
            ticks, spc.Coords(np.stack([-radius, zero, zero], axis=1), "GSM",
                              "car", use_irbem=True),
            extMag=FIELD_MODELS[field], options=_OPTIONS, omnivals=values)
    xyz = np.asarray(eq["loci"].data, float)
    ok = np.isfinite(np.asarray(eq["Bmin"], float)) & np.isfinite(xyz).all(axis=1)
    out = np.full(radius.size, np.nan)
    if ok.any():
        out[ok] = _lstar_chunk((times[ok], xyz[ok],
                                {k: v[ok] for k, v in values.items()}, field,
                                "GEO"))
    return out


def _outermost_closed(lstar_at: Callable, n: int, inner: float, outer: float,
                      tol: float) -> NDArray:
    """Bisect *n* problems at once: largest closed L* between two radii.

    ``lstar_at(radius)`` returns L*, or NaN where the shell is open. Problems
    that are open at ``inner`` give NaN. The largest L* met is kept, not the
    last: in a strong storm L* is nearly flat, or falls, over the last few radii.
    """
    lo, hi = np.full(n, float(inner)), np.full(n, float(outer))
    best = np.full(n, np.nan)
    while (hi - lo).max() > tol:
        mid = 0.5 * (lo + hi)
        L = lstar_at(mid)
        closed = np.isfinite(L)
        best = np.fmax(best, L)
        lo, hi = np.where(closed, mid, lo), np.where(closed, hi, mid)
    if np.isnan(best).any():                    # closed, if at all, only at inner
        best = np.where(np.isnan(best), lstar_at(np.full(n, float(inner))), best)
    return best


def _lcds_chunk(task):
    """Last closed drift shell for one set of times."""
    times, values, field, inner, outer, tol = task
    return _outermost_closed(
        lambda r: _equatorial_lstar(times, r, values, field), times.size,
        inner, outer, tol)


@dataclass
class DriftShell:
    """Last closed drift shell against time.

    ``t_days`` counts from the OMNI data's epoch. ``L`` is NaN where the inputs
    have a gap.
    """

    t_days: NDArray
    L: NDArray
    field: str
    epoch: Optional[datetime] = None
    doy_start: float = 1.0

    def driver(self, offset_days: float = 0.0) -> Callable[[float], float]:
        """``f(t_days)`` for ``solve(drivers={"LCDS": ...})``; gaps are bridged.

        ``offset_days`` is the start of the run, in days after the epoch.
        """
        good = np.isfinite(self.L)
        if not good.any():
            raise ValueError("no last closed drift shell was found")
        t, L = self.t_days[good], self.L[good]
        return lambda x: float(np.interp(x + offset_days, t, L))

    def driver_array(self):
        """``(day of year, L)`` for ``run_mu_sweep(driver_data={"LCDS": ...})``."""
        good = np.isfinite(self.L)
        return self.t_days[good] + self.doy_start, self.L[good]


def last_closed_drift_shell(omni, field: str = "T01S", *,
                            tol: float = 0.08, bracket=(3.0, 12.0),
                            n_jobs: Optional[int] = None,
                            cache_dir: Optional[Union[str, Path]] = None,
                            use_cache: bool = True) -> DriftShell:
    """Last closed drift shell for every hour of an ``OMNIData``.

    Parameters
    ----------
    omni : OMNIData
        Its hours are used, at their middle.
    field : {"T01S", "T89"}
        See the module docstring.
    tol : float
        Stop when the radial distance is known to this many Earth radii.
    bracket : tuple
        Radial distances to search between, at midnight.
    n_jobs : int, optional
        Processes. Default: all cores. With more than one, a script on Windows
        or macOS needs ``if __name__ == "__main__":``.
    cache_dir, use_cache
        A month takes about 20 minutes in T01S on 4 cores and 2 in T89. Results
        are kept in ``data_cache/lcds_cache/`` and reused when nothing that
        affects them has changed.
    """
    if field not in ("T01S", "T89"):
        raise ValueError("field must be 'T01S' or 'T89'")
    inputs = field_inputs(omni)
    times = inputs.pop("time")
    values = _omnivals(inputs, field, times.size)
    known = np.all([np.isfinite(v) for v in values.values()], axis=0)
    L = np.full(times.size, np.nan)

    path = _cache_path(cache_dir, f"lcds_{field}_{str(times[0])[:10]}",
                       (field, tol, tuple(bracket), _OPTIONS),
                       (times.astype("int64"), *values.values()))
    if use_cache and path.exists():
        L = np.load(path)
    elif known.any():
        _spacepy()
        parts = _parts(np.flatnonzero(known), n_jobs)
        tasks = [(times[p], {k: v[p] for k, v in values.items()}, field,
                  bracket[0], bracket[1], tol) for p in parts]
        for p, found in zip(parts, _run(_lcds_chunk, tasks, n_jobs)):
            L[p] = found
        if use_cache:
            _save(path, L)
    missing = int(np.isnan(L).sum())
    if missing:
        print(f"  LCDS ({field}): none for {missing} of {L.size} hours "
              f"(gaps in the inputs, or open at {bracket[0]:g} Earth radii)")
    t_days = np.asarray(omni.t_days, float) + 0.5 / 24.0
    return DriftShell(t_days, L, field, getattr(omni, "epoch", None),
                      float(omni.doy_start))
