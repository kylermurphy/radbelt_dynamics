"""
Compare a model run with observations and score it.
===================================================

::

    from radbelt1d import compare
    c = compare(result, fedu, mu=1000.0, t0_doy=244.0)
    c.scores()          # {"n": ..., "msa": ..., "sspb": ..., "r": ..., "pe": ...}
    c.scores_by_L()     # the same in L* bins

Observations are first averaged into cells of 3 hours by 0.1 in L*. A spacecraft
record every few seconds is not an independent sample, and averaging stops slow
parts of the orbit from dominating the score.

Scores
------
PSD spans orders of magnitude, so every score uses the ratio
``Q = model / observed`` or logarithms:

``msa``
    Median symmetric accuracy, ``100 (exp(median |ln Q|) - 1)`` percent. The
    typical error: 100 means half the points are within a factor of 2.
``sspb``
    Symmetric signed percentage bias. The typical over- (positive) or
    under-prediction (negative), on the same scale as ``msa``.
``r``
    Correlation of log10 PSD.
``pe``
    Prediction efficiency of log10 PSD. 1 is perfect, 0 is no better than
    always predicting the observed mean.
``within2``
    Fraction of points within a factor of 2.

What a score does not tell you
------------------------------
* If the boundary and initial condition come from the same spacecraft, those
  points are not a test. :func:`compare` leaves out the first half day and the
  0.2 L* next to the outer boundary by default.
* PSD varies steeply with L*, so ``r`` and ``pe`` over all L* are high for almost
  any model. Look at ``scores_by_L`` and score :func:`persistence` as a baseline.
* Points the model has set to zero (magnetopause shadowing) have no logarithm.
  They are left out of the scores and counted in ``n_zero``.

References
----------
Morley, S. K., Brito, T. V., & Welling, D. T. (2018). Measures of model
    performance based on the log accuracy ratio. Space Weather, 16, 69-88,
    doi:10.1002/2017SW001669.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .fixed_mu import fedu_psd_at_mu


def skill_scores(observed, model) -> dict:
    """Score matched PSD values; see the module docstring for the keys.

    Pairs where either value is not finite and positive are left out.
    ``n_zero`` counts good observations where the model is exactly zero.
    """
    observed = np.asarray(observed, float).ravel()
    model = np.asarray(model, float).ravel()
    if observed.shape != model.shape:
        raise ValueError("observed and model must have the same shape")
    seen = np.isfinite(observed) & (observed > 0)
    good = seen & np.isfinite(model) & (model > 0)
    out = dict(n=int(good.sum()), n_zero=int((seen & (model == 0)).sum()),
               msa=np.nan, sspb=np.nan, r=np.nan, pe=np.nan, within2=np.nan)
    if not out["n"]:
        return out
    lo, lm = np.log(observed[good]), np.log(model[good])
    lnq = lm - lo
    middle = np.median(lnq)
    out["msa"] = float(100.0 * np.expm1(np.median(np.abs(lnq))))
    out["sspb"] = float(100.0 * np.sign(middle) * np.expm1(abs(middle)))
    out["within2"] = float(np.mean(np.abs(lnq) <= np.log(2.0) + 1e-12))
    if out["n"] > 2 and np.ptp(lo) > 0:
        out["pe"] = float(1.0 - np.sum(lnq ** 2) / np.sum((lo - lo.mean()) ** 2))
        if np.ptp(lm) > 0:
            out["r"] = float(np.corrcoef(lo, lm)[0, 1])
    return out


def sample_model(result: dict, t_days, L_star) -> NDArray[np.floating]:
    """PSD of a run at the given times (days) and L*.

    Bilinear in log10 PSD. Zero where a neighbouring grid value is zero, NaN
    outside the run's time and L* range.
    """
    t, L, f = (np.asarray(result[k], float) for k in ("t", "L", "f"))
    x, y = np.broadcast_arrays(np.asarray(t_days, float),
                               np.asarray(L_star, float))
    inside = (x >= t[0]) & (x <= t[-1]) & (y >= L[0]) & (y <= L[-1])
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, t.size - 2)
    j = np.clip(np.searchsorted(L, y, side="right") - 1, 0, L.size - 2)
    u = (x - t[i]) / (t[i + 1] - t[i])
    v = (y - L[j]) / (L[j + 1] - L[j])
    log_f = np.log10(np.where(f > 0, f, 1.0))
    total, zero = np.zeros(x.shape), np.zeros(x.shape, bool)
    for di, dj, w in ((0, 0, (1 - u) * (1 - v)), (0, 1, (1 - u) * v),
                      (1, 0, u * (1 - v)), (1, 1, u * v)):
        total = total + w * log_f[i + di, j + dj]
        zero |= (w > 0) & ~(f[i + di, j + dj] > 0)
    return np.where(inside, np.where(zero, 0.0, 10.0 ** total), np.nan)


def bin_observations(t_days, L_star, psd, *, t_edges, L_edges
                     ) -> NDArray[np.floating]:
    """Median PSD in each (time, L*) cell; NaN where there is no data."""
    t_days, L_star, psd = (np.asarray(a, float) for a in (t_days, L_star, psd))
    nt, nL = len(t_edges) - 1, len(L_edges) - 1
    i = np.searchsorted(t_edges, t_days, side="right") - 1
    j = np.searchsorted(L_edges, L_star, side="right") - 1
    ok = ((i >= 0) & (i < nt) & (j >= 0) & (j < nL)
          & np.isfinite(psd) & (psd > 0))
    cell, values = i[ok] * nL + j[ok], psd[ok]
    order = np.argsort(cell, kind="stable")
    cell, values = cell[order], values[order]
    out = np.full(nt * nL, np.nan)
    cells, first = np.unique(cell, return_index=True)
    for c, group in zip(cells, np.split(values, first[1:])):
        out[c] = np.median(group)
    return out.reshape(nt, nL)


@dataclass
class Comparison:
    """Observed and modelled PSD on the same (time, L*) cells.

    ``observed`` and ``model`` are 2-D (time, L*), NaN where there is nothing
    to compare. ``scored`` marks the cells that count towards the scores.
    """

    t: NDArray
    L: NDArray
    observed: NDArray
    model: NDArray
    scored: NDArray
    mu: Optional[float] = None
    label: str = "model"

    def scores(self) -> dict:
        """Scores over every cell that counts."""
        return skill_scores(self.observed[self.scored], self.model[self.scored])

    def scores_by_L(self, width: float = 0.5) -> dict:
        """Scores in L* bins: ``{bin centre: scores}``, empty bins left out."""
        index = np.floor(self.L / width + 1e-9).astype(int)
        out = {}
        for k in np.unique(index):
            cells = self.scored & (index == k)[None, :]
            if cells.any():
                out[float((k + 0.5) * width)] = skill_scores(
                    self.observed[cells], self.model[cells])
        return out


def compare(result: dict, data, mu: float, t0_doy: float, *,
            hours: float = 3.0, dL: float = 0.1, skip_days: float = 0.5,
            skip_L: float = 0.2, label: str = "model") -> Comparison:
    """Match a fixed-``mu`` run with spacecraft data.

    Parameters
    ----------
    result : dict
        Output of ``solver.solve`` (or :func:`radbelt1d.sweep.sweep_result`).
    data : SpacecraftFlux
        Observed flux. To validate properly use a spacecraft that supplied
        neither the boundary nor the initial condition.
    mu : float
        First invariant of the run, MeV/G.
    t0_doy : float
        Day of year at which the run starts.
    hours, dL : float
        Cell size.
    skip_days, skip_L : float
        Leave cells out of the scores this soon after the start and this close
        to the outer boundary. They are still returned, and plotted.
    """
    doy, L_star, psd = fedu_psd_at_mu(data, mu)
    L0, L1, t_end = result["L"][0], result["L"][-1], result["t"][-1]
    nL = max(int(round((L1 - L0) / dL)), 1)
    L_edges = L0 + (L1 - L0) * np.arange(nL + 1) / nL
    nt = max(int(np.ceil(t_end * 24.0 / hours - 1e-9)), 1)
    t_edges = np.arange(nt + 1) * hours / 24.0
    observed = bin_observations(doy - t0_doy, L_star, psd,
                                t_edges=t_edges, L_edges=L_edges)
    t = np.minimum(0.5 * (t_edges[1:] + t_edges[:-1]), t_end)
    L = 0.5 * (L_edges[1:] + L_edges[:-1])
    model = sample_model(result, t[:, None], L[None, :])
    scored = (np.isfinite(observed) & np.isfinite(model)
              & (t[:, None] >= skip_days) & (L[None, :] <= L1 - skip_L))
    return Comparison(t, L, observed, np.where(np.isfinite(observed), model,
                                               np.nan), scored, mu, label)


def persistence(result: dict) -> dict:
    """Return the run with its initial PSD held constant, as a baseline."""
    f = np.repeat(np.asarray(result["f"])[:1], len(result["t"]), axis=0)
    return {**result, "f": f}
