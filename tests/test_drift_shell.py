"""Tests of the last closed drift shell and its use as the shadowing limit."""

from datetime import datetime
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

from radbelt1d import (RadialDiffusionSolver, fixed_mu_boundary,
                       magnetopause_limit, moving_boundary,
                       plot_magnetopause, run_mu_sweep, sweep_result)
from radbelt1d import drift_shell as ds
from radbelt1d.spacecraft import SpacecraftFlux

matplotlib.use("Agg")


def _omni(n=6, **fields):
    base = dict(plasma_speed=400.0, proton_density=5.0, bz_gsm=-2.0, by_gsm=0.0,
                kp=2.0, dst=-10.0, flow_pressure=2.0)
    fields = {k: np.broadcast_to(np.asarray(fields.get(k, v), float), n).copy()
              for k, v in base.items()}
    time = [datetime(2017, 9, 1, h) for h in range(n)]
    return SimpleNamespace(fields=fields, time=np.array(time), epoch=time[0],
                           t_days=np.arange(n) / 24.0, doy_start=244.0)


def test_field_inputs_by_hand():
    """G2 = 0.005 V Bs and G3 = N V Bs / 2000, over the hour before."""
    i = ds.field_inputs(_omni(3, bz_gsm=[4.0, -2.0, -6.0]))
    np.testing.assert_allclose(i["G2"], [0.0, 2.0, 8.0])
    np.testing.assert_allclose(i["G3"], [0.0, 1.0, 4.0])
    assert i["time"][0] == np.datetime64("2017-09-01T00:30:00")


def test_search_finds_the_edge_of_the_closed_shells():
    edge = np.array([4.2, 7.0, 9.9])
    found = ds._outermost_closed(lambda r: np.where(r <= edge, 0.9 * r, np.nan),
                                 3, 3.0, 12.0, 0.01)
    np.testing.assert_allclose(found, 0.9 * edge, atol=0.01)


def test_search_keeps_the_largest_lstar_not_the_last():
    def falling(r):                 # rises to 5 at r = 7.5, then falls until 9
        return np.where(r <= 9.0, 5.0 - 0.2 * np.abs(r - 7.5), np.nan)
    assert ds._outermost_closed(falling, 1, 3.0, 12.0, 0.01) == pytest.approx(5.0)


def test_search_edge_cases():
    only_inner = ds._outermost_closed(
        lambda r: np.where(r <= 3.0, 2.9, np.nan), 1, 3.0, 12.0, 0.01)
    assert only_inner == pytest.approx(2.9)
    assert np.isnan(ds._outermost_closed(lambda r: r * np.nan, 1, 3.0, 12.0, 0.1))


def test_gaps_stay_gaps_and_the_driver_bridges_them():
    shell = ds.DriftShell(np.array([0.0, 1.0, 2.0]), np.array([8.0, np.nan, 6.0]),
                          "T01S", doy_start=244.0)
    assert shell.driver()(1.0) == pytest.approx(7.0)
    assert shell.driver(offset_days=1.5)(0.5) == pytest.approx(6.0)
    doy, L = shell.driver_array()
    np.testing.assert_allclose(doy, [244.0, 246.0])
    np.testing.assert_allclose(L, [8.0, 6.0])
    with pytest.raises(ValueError, match="no last closed"):
        ds.DriftShell(np.zeros(1), np.full(1, np.nan), "T01S").driver()


def test_lcds_driver_replaces_the_kp_limit():
    assert magnetopause_limit({"Kp": 1.0, "LCDS": 4.7}) == 4.7
    with pytest.raises(ValueError, match="not finite"):
        magnetopause_limit({"LCDS": np.nan})

    solver = RadialDiffusionSolver(L_min=3.0, L_max=6.6, N_L=37, dt_hours=0.5)
    res = solver.solve(1.0, np.ones(37), drivers={"Kp": 1.0, "LCDS": 5.05},
                       f_outer_func=1.0)
    last = res["f"][-1]
    assert (last[solver.L > 5.05] == 0).all()
    assert (last[(solver.L > 3.0) & (solver.L < 5.05)] > 0).all()
    assert (res["drivers"]["LCDS"] == 5.05).all()
    limit = plot_magnetopause(res).get_lines()[0]
    assert "Last closed drift shell" in limit.get_label()
    assert (limit.get_ydata() == 5.05).all()


def test_lcds_in_a_sweep():
    doy = np.linspace(243.0, 246.0, 1200)
    L = 4.25 + 1.45 * np.sin(2 * np.pi * doy / 0.375)
    energy = np.geomspace(0.03, 10.0, 25)
    data = SpacecraftFlux(doy, L, energy,
                          1e6 * np.exp(-energy / 0.4) * np.ones((doy.size, 1)))
    days = np.array([243.0, 247.0])
    drivers = {"Kp": (days, np.array([2.0, 2.0])),
               "LCDS": (days, np.array([4.9, 4.9]))}
    by_mu = run_mu_sweep(data, [1000.0], drivers, ["brautigam_albert"],
                         solver_kw=dict(L_min=3.0, L_max=5.5, N_L=26,
                                        dt_hours=0.5),
                         boundary_L=5.5, t_total=1.0, doy_start=244.5,
                         epoch=datetime(2017, 9, 1), n_jobs=1, verbose=0)
    res = sweep_result(by_mu, 1000.0, "brautigam_albert", drivers)
    assert (res["f"][-1][res["L"] > 4.9] == 0).all()
    assert res["f"][-1][10] > 0


def test_real_field_models():
    """Quiet, then stormy: the shell moves in, and L* near Earth is about r."""
    pytest.importorskip("spacepy")
    quiet = ds.last_closed_drift_shell(_omni(1, kp=1.0), "T89", n_jobs=1,
                                       use_cache=False)
    storm = ds.last_closed_drift_shell(_omni(1, kp=7.0), "T89", n_jobs=1,
                                       use_cache=False)
    assert 8.0 < quiet.L[0] < 11.0
    assert 4.0 < storm.L[0] < 7.0
    omni = _omni(1)
    at = ds.lstar(ds.field_inputs(omni)["time"], [[-3.0, 0.0, 0.0]],
                  ds.field_inputs(omni), "T01S", system="SM")
    assert at[0] == pytest.approx(3.0, abs=0.15)


def test_gap_in_the_inputs_and_the_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ds, "_spacepy", lambda: None)
    monkeypatch.setattr(ds, "_lcds_chunk", lambda task: 9.0 - task[1]["Kp"])
    omni = _omni(3, kp=[1.0, np.nan, 5.0])
    first = ds.last_closed_drift_shell(omni, "T89", n_jobs=1, cache_dir=tmp_path)
    np.testing.assert_allclose(first.L, [8.0, np.nan, 4.0])
    assert "none for 1 of 3 hours" in capsys.readouterr().out
    monkeypatch.setattr(ds, "_lcds_chunk", None)            # must not be called
    again = ds.last_closed_drift_shell(omni, "T89", n_jobs=1, cache_dir=tmp_path)
    np.testing.assert_allclose(again.L, first.L)


def _solver(L_max=6.6):
    return RadialDiffusionSolver(L_min=3.0, L_max=L_max, dt_hours=0.25,
                                 N_L=int(round((L_max - 3.0) / 0.05)) + 1)


def test_a_boundary_fixed_inside_the_grid_equals_a_shorter_grid():
    """Holding the points beyond L* = 5.5 must not change the ones inside."""
    long, short = _solver(6.6), _solver(5.5)
    outer = lambda t: 1.0 + 0.5 * np.sin(5 * t)                   # noqa: E731
    f0 = np.linspace(0.0, 1.0, short.N_L)
    a = short.solve(1.0, f0, Kp_func=4.0, f_outer_func=outer)
    b = long.solve(1.0, np.append(f0, np.ones(long.N_L - short.N_L)), Kp_func=4.0,
                   f_outer_func=outer, L_outer_func=5.5 - 1e-6)
    np.testing.assert_allclose(b["f"][:, :short.N_L], a["f"], rtol=1e-9,
                               atol=1e-14)
    np.testing.assert_allclose(b["f"][-1, short.N_L:], outer(1.0))


def test_moving_boundary_edge_cases():
    solver = _solver()
    f0 = np.ones(solver.N_L)
    plain = solver.solve(0.5, f0, Kp_func=4.0, f_outer_func=2.0)
    beyond = solver.solve(0.5, f0, Kp_func=4.0, f_outer_func=2.0, L_outer_func=7.0)
    np.testing.assert_array_equal(plain["f"], beyond["f"])
    shadowed = solver.solve(0.5, f0, drivers={"Kp": 4.0, "LCDS": 5.0},
                            f_outer_func=2.0, L_outer_func=5.5)
    assert (shadowed["f"][-1][solver.L > 5.0 + 1e-9] == 0).all()
    with pytest.raises(ValueError, match="inner"):
        solver.solve(0.5, f0, Kp_func=4.0, L_outer_func=2.0)


def test_moving_boundary_uses_every_record_with_an_lstar():
    energy = np.geomspace(0.05, 5.0, 12)
    doy = 244.0 + np.arange(48) / 24.0
    L = 6.2 + 0.3 * np.sin(2 * np.pi * doy)
    L[10] = np.nan                                              # open drift shell
    data = SpacecraftFlux(doy, L, energy, 1e5 * np.exp(-energy)
                          * np.ones((doy.size, 1)), "GOES-16", 2017)
    psd, where = moving_boundary(data, 1000.0, 244.0)
    assert psd.t_days.size == 47
    assert where(5 / 24.0) == pytest.approx(L[5])
    assert where(10 / 24.0) == pytest.approx(0.5 * (L[9] + L[11]))
    fixed = fixed_mu_boundary(data, 6.6, 1000.0, 244.0, tol=1.0)
    assert psd(1.0) == pytest.approx(fixed(1.0))


def test_moving_boundary_in_a_sweep():
    doy = np.linspace(243.0, 246.0, 1200)
    energy = np.geomspace(0.03, 10.0, 25)
    spectrum = 1e6 * np.exp(-energy / 0.4)
    probe = SpacecraftFlux(doy, 4.25 + 1.45 * np.sin(2 * np.pi * doy / 0.375),
                           energy, spectrum * np.ones((doy.size, 1)), year=2017)
    geo = SpacecraftFlux(doy, np.full(doy.size, 5.8), energy,
                         spectrum * np.ones((doy.size, 1)), year=2017)
    by_mu = run_mu_sweep(probe, [1000.0],
                         {"Kp": (np.array([243.0, 247.0]), np.array([2.0, 2.0]))},
                         ["brautigam_albert"], boundary_fedu=geo, moving=True,
                         solver_kw=dict(L_min=3.0, L_max=6.6, N_L=37,
                                        dt_hours=0.5),
                         boundary_L=6.6, t_total=0.5, doy_start=244.5,
                         epoch=datetime(2017, 9, 1), n_jobs=1, verbose=0)
    res = sweep_result(by_mu, 1000.0, "brautigam_albert")
    outside = res["f"][-1][res["L"] > 5.81]
    assert np.ptp(outside) == 0 and outside[0] > 0
    assert res["f"][-1][20] != outside[0]


def test_goes_t01s_needs_omni():
    from radbelt1d.data_loader.goes_archive import download_goes_range
    with pytest.raises(ValueError, match="needs omni"):
        download_goes_range(datetime(2017, 9, 1), datetime(2017, 9, 2), lstar="T01S")
