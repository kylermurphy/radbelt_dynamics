"""Tests for the model-data comparison, the scores and the plots."""

from __future__ import annotations

from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
import pytest                                                      # noqa: E402
from matplotlib.collections import QuadMesh                        # noqa: E402

import radbelt1d as rb                                             # noqa: E402
from radbelt1d.metrics import (bin_observations, compare,          # noqa: E402
                               persistence, sample_model, skill_scores)

EPOCH = datetime(2017, 9, 1)
DRIVERS = {"Kp": lambda t: 8.0 if 1.0 < t < 1.5 else 2.0,
           "Bz": -3.0, "V": 450.0, "Pdyn": 2.0, "Sym_H": -20.0}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def run():
    """Three days to L* = 6.6 with a storm that shadows the outer boundary."""
    solver = rb.RadialDiffusionSolver(L_min=3.0, L_max=6.6, N_L=37, dt_hours=0.5,
                                      dll_model="brautigam_albert")
    f0 = rb.initial_condition_powerlaw(solver.L) * 1e-3
    return solver.solve(3.0, f0, drivers=DRIVERS, store_every=2)


@pytest.fixture(scope="module")
def data(run):
    """Flux along an orbit through the run, a factor of 2 above it."""
    doy = 244.0 + np.arange(0.0, 3.0, 1 / 480)
    L = 4.7 + 1.6 * np.sin(2 * np.pi * (doy - 244.0) / 0.375)
    energy = np.geomspace(0.05, 10.0, 60)
    psd = 2.0 * sample_model(run, doy - 244.0, L)
    # Flat in PSD across energy, so fixed-mu PSD is the same at any mu.
    flux = np.array([rb.psd_to_flux(p, E_MeV=energy) for p in psd])
    flux[~(flux > 0)] = np.nan
    return rb.SpacecraftFlux(doy, L, energy, flux, "RBSP-B", 2017)


@pytest.fixture(scope="module")
def comparison(run, data):
    return compare(run, data, mu=1000.0, t0_doy=244.0, label="test")


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------
def test_scores_of_known_errors():
    obs = np.geomspace(1e-9, 1e-5, 9)
    s = skill_scores(obs, obs)
    assert (s["n"], s["msa"], s["sspb"], s["within2"]) == (9, 0.0, 0.0, 1.0)
    assert s["r"] == pytest.approx(1.0) and s["pe"] == pytest.approx(1.0)
    # A constant factor: MSA and bias are the same size, in either direction.
    assert skill_scores(obs, 3 * obs)["sspb"] == pytest.approx(200.0)
    assert skill_scores(obs, obs / 3)["sspb"] == pytest.approx(-200.0)
    assert skill_scores(obs, obs / 3)["msa"] == pytest.approx(200.0)
    # Predicting the mean of the logarithms has no skill.
    mean = np.full(9, np.exp(np.log(obs).mean()))
    assert skill_scores(obs, mean)["pe"] == pytest.approx(0.0)


def test_scores_leave_out_and_count_zeros():
    s = skill_scores([1.0, 1.0, np.nan, 1.0], [2.0, 0.0, 1.0, np.nan])
    assert (s["n"], s["n_zero"]) == (1, 1)
    assert np.isnan(skill_scores([1.0], [0.0])["msa"])


def test_sample_model_is_exact_for_a_log_bilinear_field():
    t, L = np.linspace(0, 2, 5), np.linspace(3, 5, 9)
    f = 10.0 ** (0.3 * t[:, None] + 1.5 * L[None, :] - 9)
    res = {"t": t, "L": L, "f": f}
    assert sample_model(res, 0.77, 4.13) == pytest.approx(
        10.0 ** (0.3 * 0.77 + 1.5 * 4.13 - 9))
    assert sample_model(res, 2.0, 5.0) == pytest.approx(f[-1, -1])
    assert np.isnan(sample_model(res, [2.1, 1.0], [4.0, 5.1])).all()
    f[2, 3] = 0.0
    assert sample_model(res, t[2] + 0.1, L[3] + 0.1) == 0.0


def test_bin_observations_takes_the_median():
    grid = bin_observations([0.1, 0.2, 0.3, 1.5, 9.0], [4.05] * 5,
                            [1.0, 5.0, 100.0, np.nan, 1.0],
                            t_edges=[0, 1, 2], L_edges=[4.0, 4.1, 4.2])
    assert grid[0, 0] == 5.0
    assert np.isnan(grid).sum() == 3


def test_compare_recovers_a_known_factor(run, comparison):
    s = comparison.scores()
    assert s["n"] > 100
    assert s["sspb"] == pytest.approx(-100.0, abs=15.0)
    by_L = comparison.scores_by_L()
    assert sum(b["n"] for b in by_L.values()) == s["n"]
    # The start and the edge of the grid do not count towards the scores.
    when, where = np.where(comparison.scored)
    assert comparison.t[when].min() >= 0.5
    assert comparison.L[where].max() <= 6.4


def test_persistence_holds_the_first_profile(run):
    p = persistence(run)
    assert np.array_equal(p["f"][-1], run["f"][0])
    assert p["f"].shape == run["f"].shape


def test_sweep_result_matches_the_solver_format(run):
    doy = 244.0 + run["t"]
    by_mu = {1000.0: [("ozeke", doy, run["L"], run["f"])]}
    kp = (np.array([240.0, 250.0]), np.array([1.0, 6.0]))
    res = rb.sweep_result(by_mu, 1000.0, "ozeke", {"Kp": kp})
    assert np.allclose(res["t"], run["t"])
    assert res["Kp"][0] == pytest.approx(3.0)
    with pytest.raises(KeyError, match="no 'x' run"):
        rb.sweep_result(by_mu, 1000.0, "x")


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def test_colour_limits_ignore_shadowed_zeros(run):
    assert (run["f"][1:, 1:] == 0).any()
    low, high = rb.psd_limits(run["f"])
    positive = run["f"][run["f"] > 0]
    assert 1.0 <= np.log10(high / low) <= 6.0
    assert high >= np.percentile(positive, 99.9)
    assert rb.psd_limits(np.zeros(3)) == (1e-10, 1e-5)


def test_psd_map_masks_zeros_and_marks_the_magnetopause(run):
    ax = rb.plot_psd_map(run, magnetopause=True, plasmapause=True, epoch=EPOCH)
    mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
    hidden = np.ma.getmaskarray(mesh.get_array()).ravel()   # 1-D before mpl 3.8
    assert np.array_equal(hidden, (run["f"].T <= 0).ravel())
    limit = next(ln for ln in ax.lines if "shadowing" in ln.get_label())
    assert limit.get_ydata().min() == 6.0           # Kp = 8
    assert ax.get_ylim()[1] == 11.0
    assert any("Shue" in ln.get_label() for ln in ax.lines)


def test_magnetopause_needs_a_driver(run):
    bare = {**run, "Kp": np.full(len(run["t"]), np.nan), "drivers": {}}
    with pytest.raises(ValueError, match="no Kp"):
        rb.add_magnetopause(plt.gca(), bare)


def test_loss_against_mu_plots_the_model(run):
    mu = np.array([500.0, 1000.0, 2000.0])
    ax = rb.plot_loss_vs_mu(mu, L_values=[4.0, 5.5], Kp=2.0)
    want = [1.0 / rb.EnergyDependentLoss(m)(5.5, {"Kp": 2.0}) for m in mu]
    assert np.allclose(ax.lines[1].get_ydata(), want)
    ax = rb.plot_loss_vs_mu(mu, L_values=[5.5], Kp=2.0, rate=False)
    assert np.allclose(ax.lines[0].get_ydata(), 1.0 / np.array(want))


def test_panels_draw_on_the_axes_they_are_given(run, data):
    d, L, psd = rb.fedu_psd_at_mu(data, 1000.0)
    ts = rb.fixed_mu_boundary(data, 5.5, 1000.0, 244.0)
    comp = compare(run, data, 1000.0, 244.0)
    model = rb.EnergyDependentLoss(1000.0)
    panels = [
        lambda ax: rb.plot_psd_map(run, ax),
        lambda ax: rb.plot_observations(d - 244.0, L, psd, ax, epoch=EPOCH),
        lambda ax: rb.plot_orbits(data, ax),
        lambda ax: rb.plot_profiles(run, [1.0, 2.0], ax, comparison=comp),
        lambda ax: rb.plot_boundary([ts, ts], 3.0, ax, epoch=EPOCH),
        lambda ax: rb.plot_scatter(comp, ax),
        lambda ax: rb.plot_magnetopause(run, ax),
        lambda ax: rb.plot_loss_vs_energy(ax=ax),
        lambda ax: rb.plot_loss_map(run, model, ax, epoch=EPOCH),
        lambda ax: rb.plot_loss_map(run, ax=ax, rate=False),
        lambda ax: rb.plot_dll_map(run, "murphy_2023", ax),
        lambda ax: rb.plot_dll(["ozeke", "brautigam_albert"], {"Kp": 3.0}, ax=ax),
    ]
    for draw in panels:
        fig, ax = plt.subplots()
        assert draw(ax) is ax
        fig.canvas.draw()


def test_figures_with_several_panels(run, data, comparison):
    by_mu = {1000.0: [(m, 244.0 + run["t"], run["L"], run["f"])
                      for m in ("ozeke", "murphy_2023")]}
    figures = [
        rb.plot_comparison(run, comparison, magnetopause=True, epoch=EPOCH),
        rb.plot_time_series({"a": run, "b": persistence(run)}, (4.0, 5.0),
                            comparison=comparison, epoch=EPOCH),
        rb.plot_time_series(run, (4.0,)),
        rb.plot_skill([comparison, compare(persistence(run), data, 1000.0, 244.0)]),
        rb.plot_drivers(run, epoch=EPOCH),
        rb.plot_sweep(by_mu, data=data, epoch=EPOCH),
        rb.plot_sweep(by_mu),
    ]
    for fig in figures:
        fig.canvas.draw()
    with pytest.raises(ValueError, match="no driver"):
        rb.plot_drivers(run, ["AE"])
