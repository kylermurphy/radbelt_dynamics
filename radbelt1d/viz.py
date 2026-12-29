"""
Plotting for the 1D radial diffusion model.
===========================================

Every ``plot_*`` function that draws one panel takes ``ax=None`` and returns the
Axes, so panels can be combined freely. The ones that draw several panels return
the Figure. Nothing here calls ``plt.show`` or ``savefig``.

``result`` is what ``solver.solve`` returns (or
:func:`radbelt1d.sweep.sweep_result`), and ``comparison`` is what
:func:`radbelt1d.metrics.compare` returns.

================================  =============================================
What to look at                   Function
================================  =============================================
One run at a glance               :func:`plot_results`
PSD map, with magnetopause        :func:`plot_psd_map`
Observed PSD, spacecraft orbits   :func:`plot_observations`, :func:`plot_orbits`
PSD against L* at chosen times    :func:`plot_profiles`
PSD against time at chosen L*     :func:`plot_time_series`
Model beside data, with ratio     :func:`plot_comparison`
Skill scores                      :func:`plot_scatter`, :func:`plot_skill`
Drivers, magnetopause distance    :func:`plot_drivers`, :func:`plot_magnetopause`
Outer boundary                    :func:`plot_boundary`
Loss against mu or energy         :func:`plot_loss_vs_mu`,
                                  :func:`plot_loss_vs_energy`
Loss and D_LL through a run       :func:`plot_loss_map`, :func:`plot_dll_map`
D_LL against L*                   :func:`plot_dll`
A whole mu sweep                  :func:`plot_sweep`
Two D_LL formalisms               :func:`plot_dll_comparison`
================================  =============================================

Shared options: ``epoch`` (a datetime for t = 0) labels time axes with dates;
``clim=(low, high)`` fixes a colour range, for example to compare figures.
PSD that is exactly zero (beyond the magnetopause) is drawn grey, not as the
bottom of the colour scale.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Optional

import numpy as np
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from .diffusion import DiffusionCoefficient, get_dll_model, model_label
from .fixed_mu import fixed_mu_energy
from .losses import EnergyDependentLoss, plasmapause_L
from .metrics import Comparison, sample_model
from .physics import loss_timescale, magnetopause_limit, shue_standoff

#: Colours for separate series, in order. Checked for colour-blind readers.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_INK, _MUTED, _EMPTY = "#22262b", "#6b7280", "#d5d8dc"
_PSD_LABEL = r"PSD (c/MeV/cm)$^3$"


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
def _axes(ax, figsize=(9, 3.6)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return ax


def _style(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(True, color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
    return ax


def _when(t, epoch):
    """Convert days from the start to dates when ``epoch`` is given."""
    t = np.asarray(t, float)
    if epoch is None:
        return t
    return mdates.date2num(epoch.replace(tzinfo=None)) + t


def _time_axis(ax, epoch, maxticks=9):
    if epoch is None:
        ax.set_xlabel("Time (days)")
        return
    locator = mdates.AutoDateLocator(minticks=3, maxticks=maxticks)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlabel("Date (UTC)")


def psd_limits(*psd, decades: float = 6.0) -> tuple[float, float]:
    """Colour limits shared by several PSD arrays.

    Whole decades covering the 1st to 99.9th percentile of the positive values,
    at most ``decades`` deep. Zeros and NaN are ignored, so a shadowed region
    cannot stretch the scale.
    """
    values = np.concatenate([np.ravel(np.asarray(p, float)) for p in psd])
    values = values[np.isfinite(values) & (values > 0)]
    if not values.size:
        return 1e-10, 1e-5
    low, high = np.log10(np.percentile(values, [1.0, 99.9]))
    high = np.ceil(high)
    low = max(np.floor(low), high - decades)
    return 10.0 ** min(low, high - 1), 10.0 ** high


def _edges(centres):
    c = np.asarray(centres, float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])


def _map(ax, t, L, z, *, norm, cmap, label, epoch, colorbar=True, empty=_EMPTY):
    """Draw a (time, L*) map; masked cells show the ``empty`` colour."""
    ax.set_facecolor(empty)
    z = np.ma.masked_where(~np.isfinite(z) | (z <= 0 if isinstance(norm, LogNorm)
                                              else False), z)
    pcm = ax.pcolormesh(_when(_edges(t), epoch), _edges(L), z.T, norm=norm,
                        cmap=cmap, shading="flat", rasterized=True)
    ax.set_xlim(*_when([t[0], t[-1]], epoch))
    ax.set_ylim(L[0], L[-1])
    ax.set_ylabel("L*")
    _time_axis(ax, epoch)
    if colorbar:
        ax.figure.colorbar(pcm, ax=ax, label=label, pad=0.02, extend="both"
                           if isinstance(norm, LogNorm) else "neither")
    return pcm


def _states(result):
    """Yield the driver state at each stored time."""
    drivers = result.get("drivers") or {"Kp": result["Kp"]}
    for k in range(len(result["t"])):
        yield {name: float(v[k]) for name, v in drivers.items()}


def _series(result, name):
    drivers = result.get("drivers") or {}
    values = drivers.get(name, result.get("Kp") if name == "Kp" else None)
    if values is None or not np.isfinite(values).any():
        return None
    return np.asarray(values, float)


def _label_lines(ax, lines, x, pad=4):
    """Write each line's name at its right end, nudged apart if they collide."""
    fig = ax.figure
    fig.canvas.draw()
    ends = []
    for line in lines:
        y = np.asarray(line.get_ydata(), float)
        good = np.where(np.isfinite(y))[0]
        if good.size:
            ends.append([ax.transData.transform((x, y[good[-1]]))[1], line])
    ends.sort(key=lambda e: e[0])
    gap = 11.0 * fig.dpi / 72.0
    for a, b in zip(ends, ends[1:]):
        b[0] = max(b[0], a[0] + gap)
    y0, y1 = ax.transAxes.transform([(0, 0), (0, 1)])[:, 1]
    for y, line in ends:
        ax.annotate(line.get_label(), (1.0, (y - y0) / (y1 - y0)),
                    xycoords="axes fraction", xytext=(pad, 0),
                    textcoords="offset points", va="center", fontsize=9,
                    color=_INK, annotation_clip=False)


# ---------------------------------------------------------------------------
# PSD maps, magnetopause and plasmapause
# ---------------------------------------------------------------------------
def add_magnetopause(ax, result, *, shue: bool = True,
                     epoch: Optional[datetime] = None):
    """Draw the magnetopause on an L*-time axis.

    The solid line is the limit the model uses, beyond which PSD is set to zero
    (:func:`radbelt1d.physics.magnetopause_limit`): the last closed drift shell if
    the run was given one, else the limit from Kp. The dashed line is the
    subsolar distance of Shue et al. (1998) in Earth radii, drawn when the run
    has ``Pdyn`` and ``Bz``. The second is a distance, not an L*, so the two are
    not expected to coincide.
    """
    t = _when(result["t"], epoch)
    lines = []
    name = "LCDS" if _series(result, "LCDS") is not None else "Kp"
    values = _series(result, name)
    if values is not None:
        limit = [magnetopause_limit({name: v}) for v in values]
        lines += ax.plot(t, limit, color="#111111", lw=2.0, drawstyle="steps-mid",
                         label=("Last closed drift shell (L*)" if name == "LCDS"
                                else "Model shadowing limit (L*)"))
    Pdyn, Bz = _series(result, "Pdyn"), _series(result, "Bz")
    if shue and Pdyn is not None and Bz is not None:
        lines += ax.plot(t, shue_standoff(Pdyn, Bz), color="#257de0", lw=1.5,
                         ls="--", label=r"Shue 1998 subsolar distance (R$_E$)")
    if not lines:
        raise ValueError("the run has no Kp, or Pdyn and Bz, to place a "
                         "magnetopause")
    return lines


def add_plasmapause(ax, result, *, epoch: Optional[datetime] = None):
    """Draw the plasmapause used by the energy-dependent losses."""
    L_pp = [plasmapause_L(state) for state in _states(result)]
    return ax.plot(_when(result["t"], epoch), L_pp, color="#00b894", lw=1.8,
                   label="Plasmapause (L)")


def plot_psd_map(result: dict, ax=None, *, magnetopause: bool = False,
                 plasmapause: bool = False, L_top: Optional[float] = None,
                 clim=None, epoch: Optional[datetime] = None,
                 cmap: str = "inferno", colorbar: bool = True,
                 title: Optional[str] = None):
    """Map of modelled PSD over time and L*.

    ``magnetopause=True`` adds :func:`add_magnetopause` and extends the axis to
    show it (up to ``L_top``, default 11). ``plasmapause=True`` adds the
    plasmapause.
    """
    ax = _axes(ax, (10, 4))
    f = np.asarray(result["f"], float)
    vmin, vmax = clim or psd_limits(f)
    _map(ax, result["t"], result["L"], f, norm=LogNorm(vmin, vmax), cmap=cmap,
         label=_PSD_LABEL, epoch=epoch, colorbar=colorbar)
    lines = []
    if magnetopause:
        lines += add_magnetopause(ax, result, epoch=epoch)
        ax.axhline(result["L"][-1], color=_MUTED, lw=0.8)
        ax.set_ylim(result["L"][0], L_top or 11.0)
    elif L_top:
        ax.set_ylim(result["L"][0], L_top)
    if plasmapause:
        lines += add_plasmapause(ax, result, epoch=epoch)
    if lines:
        ax.legend(handles=lines, loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=len(lines), fontsize=9, frameon=False)
    if title:
        ax.set_title(title, pad=24 if lines else None)
    return ax


def plot_observations(t_days, L_star, psd, ax=None, *, hours: float = 3.0,
                      dL: float = 0.1, L_range=None, clim=None,
                      epoch: Optional[datetime] = None, cmap: str = "inferno",
                      colorbar: bool = True, title: Optional[str] = None):
    """Map of observed PSD, as the median in cells of ``hours`` by ``dL``.

    Takes the arrays :func:`radbelt1d.fixed_mu.fedu_psd_at_mu` returns, with
    the start day subtracted from its day of year.
    """
    from .metrics import bin_observations
    ax = _axes(ax, (10, 4))
    t_days, L_star = np.asarray(t_days, float), np.asarray(L_star, float)
    lo, hi = L_range or (np.floor(np.nanmin(L_star)), np.ceil(np.nanmax(L_star)))
    t0 = np.floor(t_days.min())
    t_edges = np.arange(t0, t_days.max() + hours / 24.0, hours / 24.0)
    L_edges = np.arange(lo, hi + 0.5 * dL, dL)
    grid = bin_observations(t_days, L_star, psd, t_edges=t_edges, L_edges=L_edges)
    vmin, vmax = clim or psd_limits(grid)
    _map(ax, 0.5 * (t_edges[1:] + t_edges[:-1]),
         0.5 * (L_edges[1:] + L_edges[:-1]), grid, norm=LogNorm(vmin, vmax),
         cmap=cmap, label=_PSD_LABEL, epoch=epoch, colorbar=colorbar,
         empty="white")
    if title:
        ax.set_title(title)
    return ax


def plot_orbits(data, ax=None, *, dates: bool = True):
    """L* of every record against time, coloured by spacecraft."""
    ax = _axes(ax)
    x = data.time if dates and data["year"] else data["doy"]
    for color, name in zip(COLORS, data.sources):
        sel = data["source"] == name
        ax.plot(x[sel], data["L_star"][sel], ".", ms=2, color=color, label=name)
    ax.set_ylabel("L*")
    if dates and data["year"]:
        _time_axis(ax, datetime(data["year"], 1, 1))
    else:
        ax.set_xlabel("Day of year")
    ax.legend(markerscale=5, fontsize=9, loc="upper left",
              bbox_to_anchor=(1.0, 1.0), frameon=False)
    return _style(ax)


# ---------------------------------------------------------------------------
# PSD lines
# ---------------------------------------------------------------------------
def plot_profiles(result: dict, times: Optional[Sequence[float]] = None, ax=None,
                  *, comparison: Optional[Comparison] = None):
    """PSD against L* at up to six times (days); darker is later.

    With ``comparison``, observations from the cell holding each time are drawn
    as points in the same colour.
    """
    ax = _axes(ax, (7, 4.5))
    t, L, f = result["t"], result["L"], np.asarray(result["f"])
    if times is None:
        times = np.linspace(t[0], t[-1], min(5, len(t)))
    shades = plt.cm.Blues(np.linspace(0.35, 1.0, len(times)))
    for color, when in zip(shades, times):
        k = int(np.argmin(np.abs(t - when)))
        ax.semilogy(L, np.where(f[k] > 0, f[k], np.nan), color=color, lw=2,
                    label=f"day {t[k]:.1f}")
        if comparison is not None:
            c = int(np.argmin(np.abs(comparison.t - when)))
            ax.semilogy(comparison.L, comparison.observed[c], "o", ms=6,
                        color=color, mec="white", mew=0.8)
    ax.set(xlabel="L*", ylabel=_PSD_LABEL, xlim=(L[0], L[-1]))
    ax.legend(fontsize=9, frameon=False,
              title="lines: model, points: data" if comparison else None)
    return _style(ax)


def plot_time_series(results, L_values=(4.0, 4.5, 5.0), *,
                     comparison: Optional[Comparison] = None,
                     epoch: Optional[datetime] = None):
    """PSD against time, one panel per L*. Returns the Figure.

    ``results`` is one run or ``{label: run}``; up to three are easy to tell
    apart. Observations from ``comparison`` are drawn as black points.
    """
    if "f" in results:
        results = {"model": results}
    fig, axes = plt.subplots(len(L_values), 1, sharex=True, squeeze=False,
                             figsize=(10, 1.0 + 2.1 * len(L_values)),
                             constrained_layout=True)
    for ax, L0 in zip(axes[:, 0], L_values):
        for color, (label, res) in zip(COLORS, results.items()):
            psd = sample_model(res, res["t"], L0)
            ax.semilogy(_when(res["t"], epoch), np.where(psd > 0, psd, np.nan),
                        color=color, lw=2, label=label)
        if comparison is not None:
            j = int(np.argmin(np.abs(comparison.L - L0)))
            ax.semilogy(_when(comparison.t, epoch), comparison.observed[:, j],
                        "o", ms=4, color=_INK, label="observed")
        ax.set_title(f"L* = {L0:g}", loc="left", fontsize=10)
        ax.set_ylabel(_PSD_LABEL)
        _style(ax)
    _time_axis(axes[-1, 0], epoch)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if len(labels) > 1:
        fig.legend(handles, labels, loc="outside upper right", ncol=len(labels),
                   fontsize=9, frameon=False)
    return fig


def plot_boundary(boundaries, t_total: Optional[float] = None, ax=None, *,
                  epoch: Optional[datetime] = None):
    """Outer-boundary PSD against time.

    ``boundaries`` is one :class:`~radbelt1d.boundary.TimeSeries` or several.
    ``t_total`` cuts the axis to the run.
    """
    ax = _axes(ax)
    boundaries = [boundaries] if hasattr(boundaries, "psd") else list(boundaries)
    for color, b in zip(COLORS, boundaries):
        ax.semilogy(_when(b.t_days, epoch), b.psd, color=color, lw=1.8,
                    label=b.label)
    if t_total is not None:
        ax.set_xlim(*_when([0.0, t_total], epoch))
    ax.set_ylabel(_PSD_LABEL)
    _time_axis(ax, epoch)
    if len(boundaries) > 1:
        ax.legend(fontsize=9, frameon=False)
    else:
        ax.set_title(boundaries[0].label, loc="left", fontsize=10)
    return _style(ax)


# ---------------------------------------------------------------------------
# Comparison with observations
# ---------------------------------------------------------------------------
def plot_comparison(result: dict, comparison: Comparison, *,
                    magnetopause: bool = False, clim=None,
                    epoch: Optional[datetime] = None,
                    title: Optional[str] = None):
    """Observed PSD, modelled PSD and their ratio. Returns the Figure.

    The two PSD maps share one colour scale. The ratio is model / observed on a
    log scale from 1/100 to 100: red where the model is too high.
    """
    clim = clim or psd_limits(result["f"], comparison.observed)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                             constrained_layout=True)
    c, L = comparison, result["L"]
    _map(axes[0], c.t, c.L, c.observed, norm=LogNorm(*clim), cmap="inferno",
         label=_PSD_LABEL, epoch=epoch, empty="white")
    axes[0].set_title("Observed", loc="left", fontsize=10)
    plot_psd_map(result, axes[1], magnetopause=magnetopause, clim=clim,
                 epoch=epoch)
    axes[1].set_title(f"Modelled ({c.label})", loc="left", fontsize=10)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log10(c.model / c.observed)
    pcm = _map(axes[2], c.t, c.L, ratio, norm=plt.Normalize(-2, 2),
               cmap="RdBu_r", label="", epoch=epoch, colorbar=False,
               empty="white")
    bar = fig.colorbar(pcm, ax=axes[2], pad=0.02, extend="both",
                       label="Model / observed", ticks=[-2, -1, 0, 1, 2])
    bar.ax.set_yticklabels(["1/100", "1/10", "1", "10", "100"])
    s = c.scores()
    axes[2].set_title(f"Ratio: median error {s['msa']:.0f}%, bias "
                      f"{s['sspb']:+.0f}%, n = {s['n']}", loc="left", fontsize=10)
    for ax in axes[:2]:
        ax.set_xlabel("")
    for ax in (axes[0], axes[2]):
        ax.set_ylim(L[0], L[-1])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(*_when([result["t"][0], result["t"][-1]], epoch))
    if title:
        fig.suptitle(title)
    return fig


def plot_scatter(comparison: Comparison, ax=None):
    """Modelled against observed PSD, coloured by L*, with factor-of-2 lines."""
    ax = _axes(ax, (5.6, 4.8))
    c = comparison
    use = c.scored & (c.model > 0)
    x, y = c.observed[use], c.model[use]
    L = np.broadcast_to(c.L, c.observed.shape)[use]
    dots = ax.scatter(x, y, c=L, s=14, cmap="Blues", vmin=c.L[0] - 1.0,
                      vmax=c.L[-1], edgecolors="none")
    if x.size:
        ends = np.array([min(x.min(), y.min()) / 2, max(x.max(), y.max()) * 2])
        ax.plot(ends, ends, color=_INK, lw=1.2)
        for factor in (0.5, 2.0):
            ax.plot(ends, factor * ends, color=_MUTED, lw=1.0, ls="--")
        ax.set(xlim=ends, ylim=ends)
    ax.set(xscale="log", yscale="log", xlabel="Observed " + _PSD_LABEL,
           ylabel="Modelled " + _PSD_LABEL)
    bar = ax.figure.colorbar(dots, ax=ax, label="L*")
    bar.ax.set_ylim(c.L[0], c.L[-1])
    s = c.scores()
    ax.set_title(f"{c.label}: {100 * s['within2']:.0f}% within a factor of 2, "
                 f"r = {s['r']:.2f}", loc="left", fontsize=10)
    return _style(ax)


def plot_skill(comparisons: Sequence[Comparison], *, width: float = 0.5):
    """Typical error and bias against L* for several runs. Returns the Figure.

    See :mod:`radbelt1d.metrics` for the scores. Include a comparison for
    :func:`radbelt1d.metrics.persistence` to see whether a run beats doing
    nothing.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    panels = (("msa", "Median symmetric accuracy (%)", "Typical error (lower is "
               "better)"), ("sspb", "Signed bias (%)", "Bias (zero is best)"))
    for ax, (key, ylabel, title) in zip(axes, panels):
        for color, c in zip(COLORS, comparisons):
            by_L = c.scores_by_L(width)
            ax.plot(list(by_L), [s[key] for s in by_L.values()], "o-", lw=2,
                    ms=7, color=color, mec="white", label=c.label)
        ax.set(xlabel="L*", ylabel=ylabel)
        ax.set_title(title, loc="left", fontsize=10)
        _style(ax)
    axes[0].set_yscale("log")
    axes[1].set_yscale("symlog", linthresh=100)
    axes[1].axhline(0, color=_INK, lw=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=min(len(comparisons), 4), fontsize=9, frameon=False)
    return fig


# ---------------------------------------------------------------------------
# Drivers and the magnetopause
# ---------------------------------------------------------------------------
_DRIVER_LABELS = {"Kp": "Kp", "Kp_max24": "Kp, 24 h max", "Sym_H": "Sym-H (nT)",
                  "Bz": "Bz (nT)", "V": "V (km/s)", "Pdyn": "Pdyn (nPa)"}


def plot_drivers(result: dict, names: Optional[Sequence[str]] = None, *,
                 epoch: Optional[datetime] = None):
    """The drivers a run used, one panel each. Returns the Figure."""
    if names is None:
        names = [n for n in (result.get("drivers") or {"Kp": None})
                 if _series(result, n) is not None]
    fig, axes = plt.subplots(len(names), 1, sharex=True, squeeze=False,
                             figsize=(10, 0.8 + 1.5 * len(names)),
                             constrained_layout=True)
    for ax, name in zip(axes[:, 0], names):
        values = _series(result, name)
        if values is None:
            raise ValueError(f"the run has no driver {name!r}")
        ax.plot(_when(result["t"], epoch), values, color=COLORS[0], lw=1.5,
                drawstyle="steps-mid" if name.startswith("Kp") else "default")
        if name in ("Bz", "Sym_H"):
            ax.axhline(0, color=_MUTED, lw=0.8)
        ax.set_ylabel(_DRIVER_LABELS.get(name, name))
        _style(ax)
    _time_axis(axes[-1, 0], epoch)
    return fig


def plot_magnetopause(result: dict, ax=None, *,
                      epoch: Optional[datetime] = None):
    """Model shadowing limit and Shue distance against time."""
    ax = _axes(ax)
    add_magnetopause(ax, result, epoch=epoch)
    ax.axhline(result["L"][-1], color=_MUTED, lw=1, ls=":",
               label="Outer boundary of the run (L*)")
    ax.set_ylabel("L* or distance (R$_E$)")
    _time_axis(ax, epoch)
    ax.legend(fontsize=9, frameon=False)
    return _style(ax)


# ---------------------------------------------------------------------------
# Loss and diffusion
# ---------------------------------------------------------------------------
def _loss_curves(ax, x, tau, labels, rate, xlabel):
    y = 1.0 / tau if rate else np.where(np.isfinite(tau), tau, np.nan)
    shades = plt.cm.Blues(np.linspace(0.4, 1.0, len(labels)))
    lines = [ax.loglog(x, np.where(row > 0, row, np.nan), color=c, lw=2,
                       label=label)[0]
             for c, row, label in zip(shades, y, labels)]
    ax.set(xlabel=xlabel, xlim=(x[0], x[-1]),
           ylabel="Loss rate (1/day)" if rate else "Lifetime (days)")
    if x[-1] / x[0] < 1e3:              # few decades: name some ticks between
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    _style(ax)
    _label_lines(ax, lines, x[-1])
    return ax


def plot_loss_vs_mu(mu=None, L_values=(3.0, 3.5, 4.0, 4.5, 5.0, 5.5),
                    Kp: float = 3.0, ax=None, *, rate: bool = True):
    """Electron loss rate (or lifetime, ``rate=False``) against ``mu``.

    One line per L* at one ``Kp``, from
    :class:`radbelt1d.losses.EnergyDependentLoss`. L* inside the plasmapause
    show hiss, the rest chorus. Chorus lines are flat where the energy is above
    2 MeV, the end of that fit, and have a small step at 0.4 MeV, where its two
    parts meet.
    """
    ax = _axes(ax, (7, 4.5))
    mu = np.geomspace(100.0, 5000.0, 200) if mu is None else np.asarray(mu, float)
    L = np.asarray(L_values, float)
    tau = np.array([EnergyDependentLoss(m)(L, {"Kp": Kp}) for m in mu]).T
    L_pp = plasmapause_L({"Kp": Kp})
    _loss_curves(ax, mu, tau, [f"L* {v:g}" for v in L], rate, "mu (MeV/G)")
    ax.set_title(f"Kp = {Kp:g}, plasmapause at L = {L_pp:.1f}", loc="left",
                 fontsize=10)
    return ax


def plot_loss_vs_energy(E_MeV=None, L_values=(3.0, 3.5, 4.0, 4.5, 5.0, 5.5),
                        Kp: float = 3.0, ax=None, *, rate: bool = True):
    """Electron loss rate (or lifetime) against energy, one line per L*."""
    from .losses import chorus_lifetime, hiss_lifetime
    ax = _axes(ax, (7, 4.5))
    E = np.geomspace(0.1, 8.0, 200) if E_MeV is None else np.asarray(E_MeV, float)
    L_pp = plasmapause_L({"Kp": Kp})
    tau = np.array([(hiss_lifetime if v < L_pp else chorus_lifetime)(v, E, Kp)
                    for v in L_values])
    _loss_curves(ax, E, tau, [f"L* {v:g}" for v in L_values], rate,
                 "Energy (MeV)")
    ax.set_title(f"Kp = {Kp:g}, plasmapause at L = {L_pp:.1f}", loc="left",
                 fontsize=10)
    return ax


def _through_run(result, function):
    return np.array([np.broadcast_to(function(result["L"], state),
                                     result["L"].shape)
                     for state in _states(result)], dtype=float)


def plot_loss_map(result: dict, loss_model=None, ax=None, *, rate: bool = True,
                  clim=None, epoch: Optional[datetime] = None,
                  title: Optional[str] = None):
    """Loss rate (or lifetime) over time and L*, for the run's drivers.

    ``loss_model`` is any ``tau(L, drivers)``. The default is the solver's
    default; pass the model the run used.
    """
    ax = _axes(ax, (10, 4))
    tau = _through_run(result, loss_model or loss_timescale)
    z = 1.0 / tau if rate else tau
    vmin, vmax = clim or _log_limits(z)
    _map(ax, result["t"], result["L"], z, norm=LogNorm(vmin, vmax), cmap="Blues",
         label="Loss rate (1/day)" if rate else "Lifetime (days)", epoch=epoch)
    ax.set_title(title or getattr(loss_model, "name", "Kp-only lifetimes"),
                 loc="left", fontsize=10)
    return ax


def plot_dll_map(result: dict, dll_model, ax=None, *, clim=None,
                 epoch: Optional[datetime] = None, title: Optional[str] = None):
    """D_LL over time and L*, for the run's drivers.

    ``dll_model`` is a registry name such as ``"ozeke"`` or any
    ``D_LL(L, drivers)``.
    """
    ax = _axes(ax, (10, 4))
    model = get_dll_model(dll_model)
    z = _through_run(result, model)
    vmin, vmax = clim or _log_limits(z)
    _map(ax, result["t"], result["L"], z, norm=LogNorm(vmin, vmax), cmap="Blues",
         label="D_LL (1/day)", epoch=epoch)
    ax.set_title(title or model_label(model), loc="left", fontsize=10)
    return ax


def _log_limits(z):
    z = z[np.isfinite(z) & (z > 0)]
    low, high = np.floor(np.log10(z.min())), np.ceil(np.log10(z.max()))
    return 10.0 ** max(low, high - 8), 10.0 ** max(high, low + 1)


def plot_dll(models, drivers: Mapping, L=None, ax=None):
    """D_LL against L* for several formalisms at one driver state."""
    ax = _axes(ax, (7, 4.5))
    L = np.linspace(3.0, 6.6, 100) if L is None else np.asarray(L, float)
    for color, model in zip(COLORS, models):
        model = get_dll_model(model)
        ax.semilogy(L, model(L, drivers), color=color, lw=2,
                    label=model_label(model))
    ax.set(xlabel="L*", ylabel="D_LL (1/day)", xlim=(L[0], L[-1]))
    ax.set_title(", ".join(f"{k} = {v:g}" for k, v in drivers.items()),
                 loc="left", fontsize=10)
    ax.legend(fontsize=9, frameon=False)
    return _style(ax)


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------
def plot_sweep(by_mu: Mapping, *, data=None, clim: Optional[Mapping] = None,
               epoch: Optional[datetime] = None):
    """PSD maps of a whole sweep: a row per ``mu``, a column per D_LL model.

    ``by_mu`` is what :func:`radbelt1d.sweep.run_mu_sweep` returns. ``data``
    (a :class:`~radbelt1d.spacecraft.SpacecraftFlux`) adds a column of
    observations. Each row has its own colour scale, shared along the row,
    because PSD falls by orders of magnitude from low to high ``mu``.
    ``clim={mu: (low, high)}`` overrides it. Returns the Figure.
    """
    from .fixed_mu import fedu_psd_at_mu
    from .metrics import bin_observations
    mus = list(by_mu)
    n_cols = len(by_mu[mus[0]]) + (data is not None)
    fig, axes = plt.subplots(len(mus), n_cols, sharex=True, sharey=True,
                             squeeze=False, constrained_layout=True,
                             figsize=(1.5 + 3.6 * n_cols, 0.8 + 2.2 * len(mus)))
    for row, mu in zip(axes, mus):
        doy, L = by_mu[mu][0][1], by_mu[mu][0][2]
        panels = [(key, d - d[0], l, f, _EMPTY) for key, d, l, f in by_mu[mu]]
        if data is not None:
            when, L_star, psd = fedu_psd_at_mu(data, mu)
            t_edges = np.arange(0.0, doy[-1] - doy[0] + 0.125, 0.125)
            L_edges = np.arange(L[0], L[-1] + 0.05, 0.1)
            seen = bin_observations(when - doy[0], L_star, psd, t_edges=t_edges,
                                    L_edges=L_edges)
            panels.insert(0, ("observed", t_edges[:-1] + 0.0625,
                              L_edges[:-1] + 0.05, seen, "white"))
        limits = (clim or {}).get(mu) or psd_limits(*(p[3] for p in panels))
        for ax, (key, t, l, f, empty) in zip(row, panels):
            pcm = _map(ax, t, l, f, norm=LogNorm(*limits), cmap="inferno",
                       label="", epoch=epoch, colorbar=False, empty=empty)
            ax.set(xlabel="", ylabel="", ylim=(L[0], L[-1]),
                   xlim=_when([0.0, doy[-1] - doy[0]], epoch))
            if ax in axes[0]:
                ax.set_title(key, fontsize=10)
        E = fixed_mu_energy(np.array([L[0], L[-1]]), mu)
        row[0].set_ylabel(f"mu = {mu:.4g} MeV/G\n{E[1]:.1f} to {E[0]:.1f} MeV\nL*")
        fig.colorbar(pcm, ax=list(row), label=_PSD_LABEL, pad=0.01, extend="both")
    for ax in axes[-1]:
        _time_axis(ax, epoch, maxticks=5)
    return fig


# ---------------------------------------------------------------------------
# Overviews
# ---------------------------------------------------------------------------
def plot_results(result: dict, title: str = "1D Radial Diffusion Simulation"):
    """Overview of one run: PSD map, radial profiles and Kp. Returns the Figure.

    The Kp panel is drawn only if Kp was tracked (finite values in the result).
    """
    has_kp = np.isfinite(result["Kp"]).any()
    ratios = [3, 2, 1] if has_kp else [3, 2]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(10, 4 * len(ratios)),
                             height_ratios=ratios, constrained_layout=True)
    plot_psd_map(result, axes[0], title=title)
    plot_profiles(result, ax=axes[1])
    if has_kp:
        axes[2].plot(result["t"], result["Kp"], color=COLORS[0], lw=2,
                     drawstyle="steps-mid")
        axes[2].set(xlabel="Time (days)", ylabel="Kp", ylim=(0, 9),
                    xlim=(result["t"][0], result["t"][-1]))
        _style(axes[2])
    return fig


def plot_dll_comparison(result_a: dict, result_b: dict,
                        model_a: DiffusionCoefficient,
                        model_b: DiffusionCoefficient,
                        snap_times: Optional[Sequence[float]] = None,
                        driver_states: Optional[Sequence[tuple[str, Mapping]]] = None):
    """Compare two simulations that differ only in their D_LL formalism.

    Parameters
    ----------
    result_a, result_b
        Solver outputs (same L* and time grids assumed).
    model_a, model_b
        The D_LL models used, for labels and coefficient curves.
    snap_times
        Times (days) for the overlaid radial PSD profiles. Defaults to four
        evenly spaced times.
    driver_states
        Sequence of ``(label, drivers_mapping)`` at which to evaluate and plot
        the coefficient curves D_LL(L*). Defaults to four Kp levels -- override
        this when comparing models parameterised by other drivers.

    Returns
    -------
    tuple of matplotlib.figure.Figure
        ``(psd_figure, coefficient_figure)``.
    """
    L, t = result_a["L"], result_a["t"]
    label_a, label_b = model_label(model_a), model_label(model_b)
    if snap_times is None:
        snap_times = np.linspace(t[0], t[-1], 4)
    if driver_states is None:
        driver_states = [(f"Kp={k}", {"Kp": k}) for k in (1, 3, 5, 7)]

    fig = plt.figure(figsize=(16, 14), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
    T, Lg = np.meshgrid(t, L, indexing="ij")

    # One colour scale for both maps.
    clim = psd_limits(result_a["f"], result_b["f"])
    for col, (res, lab) in enumerate([(result_a, label_a), (result_b, label_b)]):
        plot_psd_map(res, fig.add_subplot(gs[0, col]), clim=clim, title=lab)

    ax3 = fig.add_subplot(gs[1, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(result_a["f"] / result_b["f"])
    log_ratio[~np.isfinite(log_ratio)] = 0.0      # zero in both, or in one
    rlim = min(max(np.abs(log_ratio).max(), 1.0), 4.0)
    pcm = ax3.pcolormesh(T, Lg, log_ratio, vmin=-rlim, vmax=rlim,
                         cmap="RdBu_r", shading="auto")
    fig.colorbar(pcm, ax=ax3, label="log10(A / B)")
    ax3.set_xlabel("Time (days)")
    ax3.set_ylabel("L*")
    ax3.set_title("PSD ratio (red = A higher, blue = B higher)")

    ax4 = fig.add_subplot(gs[1, 1])
    abs_diff = result_a["f"] - result_b["f"]
    dlim = np.abs(abs_diff).max() or 1.0
    # Symmetric log: this is a signed PSD difference (can't use a plain log
    # scale), but PSD differences can still span many orders of magnitude,
    # so a purely linear scale would wash out everything but the single
    # largest excursion. linthresh keeps a small linear region around zero.
    pcm = ax4.pcolormesh(T, Lg, abs_diff,
                         norm=SymLogNorm(linthresh=dlim * 1e-3,
                                         vmin=-dlim, vmax=dlim),
                         cmap="RdBu_r", shading="auto")
    fig.colorbar(pcm, ax=ax4, label="delta f (A - B)")
    ax4.set_xlabel("Time (days)")
    ax4.set_ylabel("L*")
    ax4.set_title("Absolute difference (red = A higher)")

    ax5 = fig.add_subplot(gs[2, :])
    colors = COLORS
    for si, st in enumerate(snap_times):
        idx = int(np.argmin(np.abs(t - st)))
        c = colors[si % len(colors)]
        for res, ls, tag in [(result_a, "-", "A"), (result_b, "--", "B")]:
            prof = res["f"][idx]
            mask = prof > 0
            if mask.any():
                ax5.semilogy(L[mask], prof[mask], ls, color=c, lw=2.0,
                             label=f"{tag}  t={t[idx]:.1f}d")
    ax5.set_xlabel("L*")
    ax5.set_ylabel("PSD")
    ax5.set_title(f"PSD profiles: {label_a} (solid) vs {label_b} (dashed)")
    ax5.legend(fontsize=8, ncol=4, loc="upper left")
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(L[0], L[-1])

    # Coefficient curves across the supplied driver states.
    fig2, (axd1, axd2) = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    L_fine = np.linspace(L[0], L[-1], 200)
    linestyles = ["-", "--", "-.", ":"]
    for i, (state_label, state) in enumerate(driver_states):
        ls = linestyles[i % len(linestyles)]
        d_a = np.asarray(model_a(L_fine, state))
        d_b = np.asarray(model_b(L_fine, state))
        axd1.semilogy(L_fine, d_a, ls, color="C0", lw=1.5,
                      label=f"{label_a}" if i == 0 else "")
        axd1.semilogy(L_fine, d_b, ls, color="C1", lw=1.5,
                      label=f"{label_b}" if i == 0 else "")
        axd2.plot(L_fine, d_a / np.maximum(d_b, 1e-30), ls,
                  color="C3", lw=1.5, label=state_label)
    axd1.set_xlabel("L*")
    axd1.set_ylabel("D_LL (day^-1)")
    axd1.set_title(f"D_LL: {label_a} (blue) vs {label_b} (orange)\n"
                   f"line styles = driver states")
    axd1.legend(fontsize=9)
    axd1.grid(True, alpha=0.3)
    axd1.set_ylim(1e-15, 1e5)
    axd2.set_xlabel("L*")
    axd2.set_ylabel("D_LL(A) / D_LL(B)")
    axd2.set_title("Ratio of diffusion coefficients")
    axd2.axhline(1.0, color="k", ls="-", lw=0.8)
    axd2.set_yscale("log")
    axd2.legend(fontsize=9)
    axd2.grid(True, alpha=0.3)

    return fig, fig2
