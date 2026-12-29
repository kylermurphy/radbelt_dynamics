"""
End-to-end tests of the RBSP paths, from loader output to solver input.

No network or real CDFs: the FESA loader reads a stand-in ``cdflib``, and the
sweep uses the synthetic data from ``examples/run_parallel_sweep.py``. They
check that each loader returns the keys the physics functions read.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from radbelt1d import (initial_condition_from_rbsp, rbsp_boundary_series,
                       run_mu_sweep)
from radbelt1d.data_loader import rbsp_fedu
from radbelt1d.data_loader.rbsp_fesa import load_rbsp_fesa

ROOT = Path(__file__).resolve().parents[1]
FILL = -1e31


@pytest.fixture
def fake_cdf(tmp_path, monkeypatch):
    """One day of a 9 h orbit, served for any CDF, with L* fill values."""
    n = 1440
    t = np.arange(n) / n
    L = 4.0 + 1.8 * np.sin(2 * np.pi * t / 0.375)
    L_star = L - 0.1
    L_star[::50] = FILL
    energy = np.array([0.5, 1.0, 2.1, 5.0, 10.0])
    flux = 1e3 * energy[None, :] ** -3.0 * np.ones((n, 1))
    data = {
        "FESA": flux, "FESA_Energy": energy, "L": L, "L_star": L_star,
        "MLT": np.zeros(n), "Epoch": t,
        "FEDU": np.repeat(flux[:, None, :], 3, axis=1), "FEDU_Energy": energy,
        "FEDU_Alpha": np.array([45.0, 90.0, 135.0]),
    }

    class CDF:
        def __init__(self, path):
            pass

        def varget(self, name):
            return data[name].copy()

        def varattsget(self, name):
            return {}               # no UNITS: the loaders use their default

    def to_datetime(epoch):
        return (np.datetime64("2017-09-01T00:00:00")
                + (epoch * 86400).astype("timedelta64[s]"))

    monkeypatch.setitem(sys.modules, "cdflib", types.SimpleNamespace(
        CDF=CDF, cdfepoch=types.SimpleNamespace(to_datetime=to_datetime)))
    path = tmp_path / "day.cdf"
    path.touch()
    return str(path)


def test_fesa_loader_feeds_initial_condition_and_boundary(fake_cdf):
    rb = load_rbsp_fesa(fake_cdf, target_E_MeV=2.0, year=2017)
    assert np.isnan(rb["L_star"]).any(), "L* fill values must become NaN"
    assert np.nanmin(rb["L_star"]) > 0

    f0 = initial_condition_from_rbsp(rb, np.linspace(3.0, 5.5, 26), t0_doy=244.5)
    assert np.isfinite(f0).all() and (f0 > 0).all()

    doy, flux = rbsp_boundary_series(rb, 5.0)
    assert doy.size == flux.size > 5


def _example_module():
    path = ROOT / "examples" / "run_parallel_sweep.py"
    spec = importlib.util.spec_from_file_location("run_parallel_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_fedu_has_the_loader_keys_and_drives_the_sweep(fake_cdf):
    fedu = _example_module()._synthetic_fedu()
    real = rbsp_fedu._load_fedu_file(fake_cdf, "FEDU", "MeV", 2017)
    assert set(fedu) == set(real)

    by_mu = run_mu_sweep(
        fedu, mu_list=[200.0], driver_data={"Kp": (fedu["doy"], np.full(fedu["doy"].size, 3.0))},
        models=["ozeke"], solver_kw=dict(L_min=2.0, L_max=6.6, N_L=31, dt_hours=2.0),
        boundary_L=6.6, t_total=1.0, doy_start=10.75,
        epoch=datetime(2017, 1, 1, tzinfo=timezone.utc), n_jobs=1, verbose=0)
    (_, _, _, psd), = by_mu[200.0]
    assert np.isfinite(psd).all() and psd.max() > 0


def test_notebooks_only_read_keys_the_fedu_loader_returns(fake_cdf):
    keys = set(rbsp_fedu._load_fedu_file(fake_cdf, "FEDU", "MeV", 2017))
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        code = "".join("".join(c["source"]) for c in cells
                       if c["cell_type"] == "code")
        used = set(re.findall(r"""fedu\[["'](\w+)["']\]""", code))
        assert used <= keys, f"{path.name} reads {sorted(used - keys)}"
