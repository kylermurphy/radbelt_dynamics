"""Tests of the energy-dependent lifetimes and the magnetopause helpers."""

import pickle

import numpy as np
import pytest

from radbelt1d import (EnergyDependentLoss, RadialDiffusionSolver,
                       chorus_lifetime, hiss_lifetime, magnetopause_limit,
                       plasmapause_L, shue_standoff)
from radbelt1d.losses import _HISS_DRIFT_MEAN


def test_chorus_scaling_is_one_at_kp4():
    """At Kp = 4 the wave amplitude is the reference 57.6 pT (Gu et al. 2012).

    So the lifetime is 4 times the published fit, worked out here by hand for
    1 MeV at L = 5.
    """
    fit = (-0.1697 / 5 + 3.9861 / 25 + 0.1233 + 0.0264
           - 2.4348 / 5 + 13.9174 / 25)
    assert chorus_lifetime(5.0, 1.0, 4.0) == pytest.approx(4 * fit, rel=1e-3)


def test_chorus_lifetime_is_positive_continuous_and_falls_with_kp():
    L, E = np.meshgrid(np.linspace(3, 10, 29), np.linspace(0.1, 2.0, 39))
    assert (chorus_lifetime(L, E, 4.0) > 0).all()
    ratio = (chorus_lifetime([3.5, 4.5, 5.5], 0.3999, 4.0)
             / chorus_lifetime([3.5, 4.5, 5.5], 0.4001, 4.0))
    assert (np.abs(np.log(ratio)) < 0.3).all()
    taus = [float(chorus_lifetime(5.0, 1.0, kp)) for kp in range(7)]
    assert (np.diff(taus) < 0).all()


def test_hiss_reference_values():
    """The drift mean is 1 (Orlova et al. normalise to it); 1 MeV at L = 4."""
    assert _HISS_DRIFT_MEAN == pytest.approx(1.0, abs=1e-3)
    terms = hiss_lifetime(4.0, 1.0, 2.0)            # log10(E) = 0
    log_av = (77.323 - 92.641 * 4 + 44.497 * 16 - 10.704 * 64 + 1.294 * 256
              - 0.062765 * 1024)
    h = 10 ** (-0.01414 * 4 + 0.2321 * 2 + 2.598) / 1315.0
    assert terms == pytest.approx(10 ** log_av / h, rel=1e-3)


def test_hiss_makes_the_slot():
    """0.5 MeV electrons are lost fastest near L = 3-4, not at L = 2."""
    assert hiss_lifetime(3.0, 0.5, 2.0) < 10.0
    assert hiss_lifetime(2.0, 0.5, 2.0) > 100.0


def test_out_of_range_inputs_are_held_at_the_edge():
    assert chorus_lifetime(4.0, 8.0, 3.0) == chorus_lifetime(4.0, 2.0, 3.0)
    assert chorus_lifetime(4.0, 1.0, 9.0) == chorus_lifetime(4.0, 1.0, 6.0)


def test_plasmapause_prefers_the_24h_maximum():
    assert plasmapause_L({"Kp": 1.0}) == pytest.approx(5.14)
    assert plasmapause_L({"Kp": 1.0, "Kp_max24": 6.0}) == pytest.approx(2.84)


def test_loss_depends_on_mu_and_pickles():
    L = np.linspace(3.0, 5.5, 26)
    slow, fast = (EnergyDependentLoss(mu)(L, {"Kp": 3.0})
                  for mu in (4000.0, 300.0))
    assert (slow > fast).mean() > 0.9
    model = pickle.loads(pickle.dumps(EnergyDependentLoss(500.0)))
    assert model.mu == 500.0


def test_loss_model_runs_in_the_solver():
    final = {}
    for mu in (300.0, 4000.0):
        s = RadialDiffusionSolver(L_min=3.0, L_max=5.5, N_L=41, dt_hours=0.5,
                                  loss_model=EnergyDependentLoss(mu))
        r = s.solve(5.0, np.full(41, 1e-6), Kp_func=3.0)
        assert np.isfinite(r["f"]).all()
        assert set(r["drivers"]) == {"Kp"}
        assert r["drivers"]["Kp"].shape == r["t"].shape
        final[mu] = r["f"][-1, 20]
    assert final[300.0] < 0.8 * final[4000.0]


def test_magnetopause_helpers():
    assert magnetopause_limit({"Kp": 2.0}) == pytest.approx(9.4)
    assert magnetopause_limit({"Kp": 9.0}) == 6.0
    assert shue_standoff(2.0, 0.0) == pytest.approx(10.25, abs=0.01)
    assert shue_standoff(20.0, -20.0) < 6.0
