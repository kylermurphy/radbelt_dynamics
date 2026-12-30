"""Tests for the common spacecraft format, probe A and the GOES archive.

No network and no real files: CDFs are stood in for, and the GOES test writes
a small HDF5 file with the archive's variable names (skipped without h5py).
"""

from __future__ import annotations

import pickle
import types
import urllib.error
from datetime import datetime

import numpy as np
import pytest

from radbelt1d import (SpacecraftFlux, combine, fixed_mu_boundary,
                       initial_condition_fixed_mu, run_mu_sweep)
from radbelt1d.data_loader import goes_archive, rbsp_fedu
from radbelt1d.fixed_mu import fedu_psd_at_mu, fixed_mu_energy

ENERGY = np.geomspace(0.03, 8.0, 14)


def orbit(source, phase=0.0, scale=1.0, days=4.0, L0=4.0, dL=1.8):
    """A 9 h orbit in L* with a fixed power-law spectrum."""
    doy = 244.0 + np.arange(0, days, 1 / 288)
    L = L0 + dL * np.sin(2 * np.pi * (doy - 244.0) / 0.375 + phase)
    flux = scale * 1e4 * ENERGY ** -3.0 * np.ones((doy.size, 1))
    return SpacecraftFlux(doy, L, ENERGY, flux, source, 2017)


def test_format_checks_shapes_and_survives_pickling():
    d = orbit("RBSP-B")
    with pytest.raises(ValueError, match="flux has shape"):
        SpacecraftFlux(d["doy"], d["L_star"], ENERGY[:-1], d["flux"])
    with pytest.raises(ValueError, match="ascending"):
        SpacecraftFlux(d["doy"], d["L_star"], ENERGY[::-1], d["flux"])
    again = pickle.loads(pickle.dumps(d))
    assert again.sources == ["RBSP-B"]
    assert np.array_equal(again["flux"], d["flux"])
    assert d.time[0] == np.datetime64("2017-09-01T00:00:00")


def test_combine_orders_in_time_and_puts_fluxes_on_one_energy_grid():
    a, b = orbit("RBSP-A", 1.0), orbit("RBSP-B")
    coarse = SpacecraftFlux(b["doy"], b["L_star"], ENERGY[::3],
                            b["flux"][:, ::3], "RBSP-B", 2017)
    both = combine(a, coarse)
    assert both.sources == ["RBSP-A", "RBSP-B"]
    assert np.all(np.diff(both["doy"]) >= 0)
    # A power law is exact under log-log interpolation; outside is NaN.
    filled = both.only("RBSP-B")["flux"]
    inside = ENERGY <= ENERGY[::3][-1]
    assert np.allclose(filled[:, inside], b["flux"][:, inside])
    assert np.isnan(filled[:, ~inside]).all()
    b["year"] = 2018
    with pytest.raises(ValueError, match="same year"):
        combine(a, b)


def test_initial_condition_uses_one_pass_from_each_spacecraft():
    grid = np.linspace(3.0, 5.5, 26)
    b = orbit("RBSP-B")
    single = initial_condition_fixed_mu(b, grid, 1000.0, 246.0)
    # Same spectrum on a different orbit: combining must change nothing much.
    both = initial_condition_fixed_mu(combine(b, orbit("RBSP-A", 2.0)), grid,
                                      1000.0, 246.0)
    assert np.allclose(both, single, rtol=0.05)
    # A geostationary craft has no pass in L*, so it is ignored.
    goes = orbit("GOES-16", scale=100.0, L0=6.6, dL=0.0)
    assert np.allclose(initial_condition_fixed_mu(combine(b, goes), grid,
                                                  1000.0, 246.0), single)


def test_boundary_can_come_from_another_spacecraft():
    goes = orbit("GOES-16", L0=6.6, dL=0.0)
    bc = fixed_mu_boundary(goes, 6.6, 1000.0, 245.0)
    assert bc.E_MeV == pytest.approx(float(fixed_mu_energy(6.6, 1000.0)))
    assert bc(0.5) == pytest.approx(fedu_psd_at_mu(goes, 1000.0)[2][0])


def test_sweep_takes_the_boundary_from_boundary_fedu():
    doy = np.arange(244.0, 248.0, 1 / 24)
    kw = dict(driver_data={"Kp": (doy, np.full(doy.size, 2.0))},
              models=["brautigam_albert"], boundary_L=6.6, t_total=1.0,
              solver_kw=dict(L_min=3.0, L_max=6.6, N_L=37, dt_hours=1.0),
              doy_start=245.0, epoch=datetime(2017, 9, 2), n_jobs=1, verbose=0)
    rbsp = orbit("RBSP-B")
    with pytest.raises(ValueError, match="too few boundary samples"):
        run_mu_sweep(rbsp, [1000.0], **kw)
    edges = []
    for scale in (1.0, 10.0):
        goes = orbit("GOES-16", scale=scale, L0=6.6, dL=0.0)
        out = run_mu_sweep(rbsp, [1000.0], boundary_fedu=goes, **kw)
        edges.append(out[1000.0][0][3][-1, -1])
    assert edges[1] == pytest.approx(10 * edges[0])


# --------------------------------------------------------------------------
# Van Allen Probes: choice of probe, empty listings, REPT gaps
# --------------------------------------------------------------------------
def test_probe_option_downloads_the_named_probe(tmp_path, monkeypatch):
    asked = []

    def one_day(instrument, day, cache_dir, cache_hours, probe="b"):
        asked.append(probe)
        # Probe A has no MagEIS files in this range.
        return None if (probe, instrument) == ("a", "mageis") else tmp_path

    monkeypatch.setattr(rbsp_fedu, "_download_one_day", one_day)
    monkeypatch.setattr(rbsp_fedu, "_merge_fedu",
                        lambda m, r, y, prefer, source, field: orbit(source))
    span = (datetime(2017, 9, 1), datetime(2017, 9, 2))

    def load(**kw):
        return rbsp_fedu.download_rbsp_fedu_range(*span, cache_dir=tmp_path, **kw)

    assert load().sources == ["RBSP-B"] and set(asked) == {"b"}
    assert load(probe="ab").sources == ["RBSP-B"] and set(asked) == {"a", "b"}
    with pytest.raises(RuntimeError, match="no mageis FEDU files for RBSP-A"):
        load(probe="a")
    with pytest.raises(ValueError, match="probe must be"):
        load(probe="c")


def test_empty_directory_listing_is_not_remembered(tmp_path, monkeypatch):
    replies = []

    def fetch(url, path, hours, binary=False, label=""):
        assert "/rbspa/" in url
        text = replies.pop(0)
        path.write_text(text)
        return text

    monkeypatch.setattr(rbsp_fedu, "fetch_cached", fetch)
    name = "rbspa_rel03_ect-rept-sci-l3_20170901_v5.3.0.cdf"
    args = ("rept", datetime(2017, 9, 1), tmp_path, 24.0, "a")
    replies[:] = ["<html></html>", f"<a href='{name}'>"]
    assert rbsp_fedu._discover_filename(*args) == name
    replies[:] = ["<html></html>"] * 2
    with pytest.raises(RuntimeError, match="no CDF files listed"):
        rbsp_fedu._discover_filename(*args)
    assert not list(tmp_path.iterdir())


def test_rept_is_not_interpolated_across_a_missing_day(monkeypatch):
    def instrument(files, var, unit, year):
        days = [0, 1, 2] if var == "FEDU_CORR" else [0, 2]
        doy = np.concatenate([244.0 + d + np.arange(288) / 288 for d in days])
        energy = np.array([0.5, 1.0] if var == "FEDU_CORR" else [2.0, 4.0])
        return dict(doy=doy, L_star=np.full(doy.size, 4.0), energy=energy,
                    flux=np.ones((doy.size, 2)))

    monkeypatch.setattr(rbsp_fedu, "_load_instrument", instrument)
    d = rbsp_fedu.load_rbsp_fedu("m", "r", 2017, field_files=None)
    middle = (d["doy"] > 245.05) & (d["doy"] < 245.95)
    assert np.isnan(d["flux"][middle, 2:]).all()
    assert np.isfinite(d["flux"][middle, :2]).all()
    assert np.isfinite(d["flux"][d["doy"] < 245.0]).all()


# --------------------------------------------------------------------------
# GOES archive
# --------------------------------------------------------------------------
def write_goes_file(path, flux_keV, flagged=()):
    """Write a day in the archive's layout; telescope 4 holds ``flux_keV``."""
    h5py = pytest.importorskip("h5py")
    n = len(flux_keV)
    flux = np.full((n, 5, 10), 999.0, "f4")
    flux[:, 3, :] = np.asarray(flux_keV)[:, None]
    bad = np.zeros((n, 5, 10), "i4")
    bad[list(flagged), 3, :] = 1
    energy = np.tile(np.geomspace(75.0, 2900.0, 10), (5, 1)).astype("f4")
    start = (np.datetime64("2018-01-01") - np.datetime64("2000-01-01T12:00:00"))
    with h5py.File(path, "w") as nc:
        nc["time"] = start / np.timedelta64(1, "s") + 300.0 * np.arange(n)
        nc["AvgDiffElectronFlux"] = flux
        nc["DiffElectronEffectiveEnergy"] = energy
        nc["DiffElectronValidL1bSamplesInAvg"] = np.full((n, 5, 10), 300)
        nc["DiffElectronDQFerrSum"] = bad
    return path


def test_goes_archive_units_fill_flags_and_averaging(tmp_path):
    flux = np.concatenate([[5.0, -1.0] * 6,        # hour 0: mean is 2, not 5
                           [-1.0] * 12,            # hour 1: no signal
                           [4.0] * 11 + [-1e31],   # hour 2: one fill value
                           [6.0] * 11 + [1e6]])    # hour 3: one flagged
    path = write_goes_file(tmp_path / "day.nc", flux, flagged=[47])
    raw = goes_archive.read_goes_mps_file(path)
    assert raw["energy"][0] == pytest.approx(0.075)         # MeV
    assert np.nanmin(raw["flux"]) == pytest.approx(-1e3)    # negatives kept

    d = goes_archive.load_goes_mps([path], satellite=16, field_files=None)
    assert np.allclose(d["flux"][:, 0], [2e3, 4e3, 6e3])    # per MeV
    assert np.allclose(d["doy"], 1.0 + np.array([0.5, 2.5, 3.5]) / 24)
    assert d.sources == ["GOES-16"] and d["year"] == 2018
    assert np.all(d["L_star"] == 6.6)
    with pytest.raises(ValueError, match="telescope"):
        goes_archive.read_goes_mps_file(path, telescope=6)


def test_goes_download_picks_the_days_asked_for(tmp_path, monkeypatch):
    root = "GOES-R/GOES-16/SEISS/mpsh-l2-avg5m_science/2018/01/"
    keys = [f"{root}sci_mpsh-l2-avg5m_g16_d201801{d:02d}_v2-0-3.nc"
            for d in range(1, 6)]
    mag = "GOES-R/GOES-16/MAG/magn-l2-avg1m"
    keys += [f"{mag}/2018/01/dn_magn-l2-avg1m_g16_d201801{d:02d}_v2-0-0.nc"
             for d in range(1, 6)]
    keys += [f"{mag}_science/2018/01/sci_magn-l2-avg1m_g16_d20180103_v0-0-1.nc"]
    fetched = []

    def fetch(url, path, hours, binary=False, label=""):
        path.parent.mkdir(parents=True, exist_ok=True)
        if "list-type" in url:
            text = "".join(f"<Key>{k}</Key>" for k in keys
                           if k.startswith(url.split("prefix=")[1]))
            path.write_text(text)
            return text
        fetched.append(url)

    monkeypatch.setattr(goes_archive, "fetch_cached", fetch)
    monkeypatch.setattr(goes_archive, "_load_goes",
                        lambda *a: SpacecraftFlux(
                            [2.5, 3.5, 4.5], [6.6] * 3, ENERGY,
                            np.ones((3, ENERGY.size)), "GOES-16", 2018))
    span = (datetime(2018, 1, 2), datetime(2018, 1, 4))
    d = goes_archive.download_goes_range(*span, 16, cache_dir=tmp_path)
    names = [u.rsplit("/", 1)[-1] for u in fetched]
    assert [n.split("_d")[-1][:8] for n in names] == [
        "20180102", "20180103", "20180104"] * 2
    # The field files: science quality where it exists, else operational.
    assert [n.split("_")[0] for n in names[3:]] == ["dn", "sci", "dn"]
    assert np.allclose(d["doy"], [2.5, 3.5])        # t_end is 4 Jan 00:00

    keys.clear()
    with pytest.raises(RuntimeError, match="no GOES-16 files"):
        goes_archive.download_goes_range(*span, 16, cache_dir=tmp_path)
    assert not list(tmp_path.glob("_index_g16*"))  # empty answer not cached
    with pytest.raises(ValueError, match="needs kp"):
        goes_archive.download_goes_range(*span, 16, lstar="T89")
    with pytest.raises(ValueError, match="GOES-16 to GOES-19"):
        goes_archive.download_goes_range(*span, 13)


def test_goes16_longitude_before_and_after_its_move():
    assert goes_archive.goes_longitude(16, datetime(2017, 9, 1)) == -89.5
    assert goes_archive.goes_longitude(16, datetime(2018, 9, 1)) == -75.2


def test_download_is_retried_after_a_dropped_connection(tmp_path, monkeypatch):
    from radbelt1d.data_loader import _http
    calls = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"data"

    def urlopen(url, timeout):
        calls.append(url)
        if url == "missing":
            raise urllib.error.HTTPError(url, 404, "no", None, None)
        if len(calls) < 3:
            raise ConnectionResetError
        return Reply()

    monkeypatch.setattr(_http, "RETRY_PAUSES", (0.0, 0.0))
    monkeypatch.setattr(_http, "_HAS_REQUESTS", False)
    monkeypatch.setattr(_http, "_urllib_request",
                        types.SimpleNamespace(urlopen=urlopen), raising=False)
    assert _http.fetch_cached("ok", tmp_path / "a", 1.0) == "data"
    assert len(calls) == 3
    calls.clear()
    with pytest.raises(urllib.error.HTTPError):     # a 404 is final
        _http.fetch_cached("missing", tmp_path / "b", 1.0)
    assert len(calls) == 1
