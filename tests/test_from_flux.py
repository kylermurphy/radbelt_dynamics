"""End-to-end check that starts from flux, as a spacecraft reports it.

The other synthetic tests start from phase space density, so they cannot see a
mistake made on the way from flux to PSD (a missing 1/c, keV read as MeV, energy
flux read as particle flux). Here a known PSD is turned into the counts-per-area
numbers that instruments publish, written in each mission's file layout, and
then taken through the real loaders, the initial condition, the boundary and the
solver. The answer is compared, in absolute units, with an exact solution.

* The truth is an exact solution of the radial diffusion equation with
  Brautigam & Albert D_LL and a constant lifetime (Bessel functions).
* The conversion to flux is written here in SI units from CODATA constants. It
  shares no code or constants with the package.
"""

import inspect
import sys
import types
import warnings
from datetime import datetime

import numpy as np
import pytest
from scipy.special import jv, yv

from radbelt1d import (MissingFieldWarning, RadialDiffusionSolver,
                       fixed_mu_boundary, flux_to_psd,
                       SpacecraftFlux, combine, initial_condition_fixed_mu,
                       psd_to_flux)
from radbelt1d.data_loader import goes_archive, rbsp_fedu
from radbelt1d.data_loader.rbsp_fesa import load_rbsp_fesa
from radbelt1d.fixed_mu import fedu_psd_at_mu, record_energy
from radbelt1d.spacecraft import fetch_field_days
from radbelt1d.units import energy_to_MeV, to_differential_flux

# --- physics in SI, independent of the package ----------------------------
C, M_E, Q = 299792458.0, 9.1093837015e-31, 1.602176634e-19
MEV = 1e6 * Q                                       # J
B_SURFACE = 0.312e-4                                # T, the package's dipole
KP, TAU, RATE = 5.0, 20.0, 0.1                      # -, days, 1/day
L_IN, L_OUT = 3.0, 6.6
DOY0 = 2.0                                          # run starts on 2 January


def radial(L):
    """Shape Z(L), zero at L_IN: D L^2 (L^8 Z')' = -RATE Z, D_LL = D L^10."""
    k = np.sqrt(RATE / 10.0 ** (0.506 * KP - 9.325)) / 4.0
    x, x0, v = k * np.asarray(L, float) ** -4.0, k * L_IN ** -4.0, 0.875
    # Positive between L_IN and L_OUT because k (L_IN^-4 - L_OUT^-4) < pi.
    return np.abs(L ** -3.5 * (jv(v, x) * yv(v, x0) - yv(v, x) * jv(v, x0)))


def true_psd(mu, L, doy):
    """PSD in (c/MeV/cm)^3 at mu (MeV/G), L* and day of year."""
    decay = np.exp(-(RATE + 1.0 / TAU) * (doy - DOY0))
    return 1e-7 * (mu / 1000.0) ** -3.0 * radial(L) / radial(L_OUT) * decay


def spacecraft_flux(E_MeV, L, doy, field=1.0):
    """Differential flux in electrons / (cm^2 s sr MeV) from the true PSD.

    j dE = v f p^2 dp and v dp = dE, so j = p^2 f, all in SI. ``field`` is the
    field at the spacecraft divided by the dipole's.
    """
    E = E_MeV * MEV
    p2 = (E ** 2 + 2.0 * E * M_E * C ** 2) / C ** 2         # (kg m/s)^2
    mu_SI = p2 / (2.0 * M_E * field * B_SURFACE / L ** 3)           # J/T
    f = true_psd(mu_SI / MEV * 1e-4, L, doy)                # (c/MeV/cm)^3
    f_SI = f * (C / (MEV * 1e-2)) ** 3
    return p2 * f_SI * MEV * 1e-4           # per m^2 per J -> per cm^2 per MeV


# --- the instruments ------------------------------------------------------
UNITS = {
    "per keV": ("cm!e-2!ns!e-1!nsr!e-1!nkeV!e-1!n", lambda j, E: j / 1e3),
    "per MeV": ("cm!e-2!ns!e-1!nsr!e-1!nMeV!e-1!n", lambda j, E: j),
    "energy flux": ("eV/(cm^2-s-sr-eV)", lambda j, E: j * E),
}


def make_cdf(monkeypatch, files):
    """Stand in for cdflib; ``files`` is {path: (variables, units)}."""
    class CDF:
        def __init__(self, path):
            self.data, self.units = files[path]

        def varget(self, name):
            return np.array(self.data[name])

        def varattsget(self, name):
            return {"UNITS": self.units[name]} if name in self.units else {}

    monkeypatch.setitem(sys.modules, "cdflib", types.SimpleNamespace(
        CDF=CDF, cdfepoch=types.SimpleNamespace(to_datetime=lambda e: (
            np.datetime64("2017-01-01T00:00:00")
            + np.round((e - 1.0) * 86400).astype("timedelta64[s]")))))


def weak_field(doy):
    """A field 25% below the dipole that also varies through the day."""
    return 0.75 + 0.1 * np.sin(2 * np.pi * doy)


def equator_over_probe(doy):
    """Field at the magnetic equator / at the probe; its orbit is tilted."""
    return 0.8 + 0.2 * np.cos(2 * np.pi * (doy - 1.0) / 0.45)


MAGEIS_FILE = "rbspb_rel03_ect-mageis-l3_20170101_v7.0.0.cdf"


def fly_van_allen_probe(monkeypatch, mageis_units="per keV", field=None,
                        **load_kw):
    """Four days of MagEIS and REPT files, each in its own units.

    With ``field`` (equatorial field / dipole, a function of day of year),
    EMFISIS files are added. They hold the field at the probe, which is off the
    magnetic equator. The MagEIS files give the ratio from a model whose own
    field strength is 10% wrong.
    """
    doy = np.arange(1.0, 5.0, 1.0 / 720)
    L = 4.6 + 1.6 * np.sin(2 * np.pi * (doy - 1.0) / 0.375)
    alpha = np.array([45.0, 90.0, 135.0])
    pitch = np.array([0.5, 1.0, 0.5])[None, :, None]    # peaks at 90 degrees

    E_mag = np.append(np.geomspace(0.03, 2.8, 40), [3.5, 4.0])
    E_rept = np.append(np.geomspace(1.8, 12.3, 25), [15.2, 20.0])
    ratio = 1.0 if field is None else field(doy)[:, None]
    j_mag = spacecraft_flux(E_mag, L[:, None], doy[:, None], ratio)
    j_rept = spacecraft_flux(E_rept, L[:, None], doy[:, None], ratio)
    j_mag[:, -2:] *= 0.1                    # as measured: far below REPT
    j_rept[:, -2:] *= 1e3                   # integral, not differential
    text, publish = UNITS[mageis_units]
    orbit = {"Epoch": doy, "L_star": L, "FEDU_Alpha": alpha}
    model = 1.1e9 * B_SURFACE / L ** 3
    files = {
        MAGEIS_FILE: ({**orbit, "B_Eq": model,
                    "B_Calc": model / equator_over_probe(doy),
                    "FEDU_Energy": E_mag * 1e3,
                    "FEDU_CORR": publish(j_mag, E_mag)[:, None] * pitch},
                   {"FEDU_CORR": text, "FEDU_Energy": "keV"}),
        "rept": ({**orbit, "FEDU_Energy": E_rept,
                  "FEDU": j_rept[:, None] * pitch},
                 {"FEDU": UNITS["per MeV"][0], "FEDU_Energy": "MeV"}),
    }
    if field is not None:
        fast = np.arange(1.0, 5.0, 1.0 / 4320)              # every 20 s
        B = field(fast) * B_SURFACE / (
            4.6 + 1.6 * np.sin(2 * np.pi * (fast - 1.0) / 0.375)) ** 3 * 1e9
        B = B / equator_over_probe(fast)
        flags = {k: np.zeros(fast.size) for k in
                 ("magInvalid", "magFill", "calState")}
        for i, name in enumerate(flags):                    # spoil some samples
            flags[name][1000 * (i + 1)] = 1
            B[1000 * (i + 1)] *= 50.0
        B[5000] = -1e31
        files["emfisis"] = ({"Epoch": fast, "Magnitude": B, **flags},
                            {"Magnitude": "nT"})
    make_cdf(monkeypatch, files)
    return rbsp_fedu.load_rbsp_fedu(
        [MAGEIS_FILE], ["rept"], 2017,
        **{"field_files": None if field is None else ["emfisis"], **load_kw})


def goes_equator_over_satellite():
    """The same for GOES-16 at 89.5 W, from a dipole and its 2020 axis."""
    def unit(lat, lon):
        a, b = np.radians([lat, lon])
        return np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    lat = np.arcsin(unit(80.7, -72.7) @ unit(0.0, -89.5))
    return np.cos(lat) ** 6 / np.sqrt(1.0 + 3.0 * np.sin(lat) ** 2)


TILT = 33.0         # degrees the field at GOES leans towards the Earth


def fly_goes(tmp_path, field=None):
    """Four days of GOES files at L* = 6.6, in electrons/(cm^2 sr keV s).

    With ``field``, magnetometer files are added, the field is tilted, and each
    telescope sees sin^2 of its pitch angle, so only telescope 1 (35 degrees
    north) is close to the 90-degree flux.
    """
    h5py = pytest.importorskip("h5py")
    E = np.geomspace(0.07, 2.9, 10)
    paths, field_paths = [], []
    look = np.radians([35.0, -35.0, 70.0, 0.0, -70.0])
    seen = np.ones(5) if field is None else np.cos(look - np.radians(TILT)) ** 2
    for day in range(4):
        doy = 1.0 + day + (np.arange(288) + 0.5) / 288
        ratio = 1.0 if field is None else field(doy)[:, None]
        flux = spacecraft_flux(E, L_OUT, doy[:, None], ratio) / 1e3
        path = tmp_path / f"d{day}.nc"
        with h5py.File(path, "w") as nc:
            start = (np.datetime64("2017-01-01")
                     - np.datetime64("2000-01-01T12:00:00"))
            nc["time"] = start / np.timedelta64(1, "s") + (doy - 1.0) * 86400
            nc["AvgDiffElectronFlux"] = flux[:, None] * seen[:, None]
            nc["AvgDiffElectronFlux"].attrs["units"] = np.bytes_(
                b"electrons/(cm^2 sr keV s)")
            nc["DiffElectronEffectiveEnergy"] = np.tile(E * 1e3, (5, 1))
            nc["DiffElectronEffectiveEnergy"].attrs["units"] = np.bytes_(b"keV")
            nc["DiffElectronValidL1bSamplesInAvg"] = np.full(flux.shape[:1]
                                                             + (5, 10), 300)
            nc["DiffElectronDQFerrSum"] = np.zeros(flux.shape[:1] + (5, 10))
        paths.append(path)
        if field is not None:
            minute = 1.0 + day + (np.arange(1440) + 0.5) / 1440
            B = field(minute) * B_SURFACE / L_OUT ** 3 * 1e9
            B = B / goes_equator_over_satellite()
            t = np.radians(TILT)
            epn = np.stack([B * np.sin(t), B * np.cos(t), 0.0 * B], axis=1)
            epn[100:110] = -9999.0
            path = tmp_path / f"b{day}.nc"
            with h5py.File(path, "w") as nc:
                nc["time"] = start / np.timedelta64(1, "s") + (minute - 1) * 86400
                nc["b_epn"] = epn
                nc["b_epn"].attrs["units"] = np.bytes_(b"nT")
            field_paths.append(path)
    return goes_archive.load_goes_mps(paths, satellite=16,
                                      field_files=field_paths or None)


@pytest.mark.parametrize("mageis_units", ["per keV", "energy flux"])
@pytest.mark.parametrize("mu", [1000.0, 3000.0])
@pytest.mark.parametrize("field", [None, weak_field])
def test_model_run_from_flux_matches_the_exact_solution(
        monkeypatch, tmp_path, mu, mageis_units, field):
    """Initial condition from RBSP, boundary from GOES, absolute PSD out."""
    rbsp = fly_van_allen_probe(monkeypatch, mageis_units, field)
    goes = fly_goes(tmp_path, field)
    solver = RadialDiffusionSolver(
        L_IN, L_OUT, 109, dt_hours=0.5, dll_model="brautigam_albert",
        loss_model=lambda L, d: np.full(np.shape(L), TAU))
    f0 = initial_condition_fixed_mu(rbsp, solver.L, mu, DOY0)
    boundary = fixed_mu_boundary(goes, L_OUT, mu, DOY0)
    run = solver.solve(2.0, f0, Kp_func=KP, f_outer_func=boundary,
                       store_every=48)

    outer = solver.L >= 3.6             # nearer L_IN the PSD goes to zero
    truth = true_psd(mu, solver.L[outer], DOY0 + 2.0)
    np.testing.assert_allclose(run["f"][-1][outer], truth, rtol=0.06)

    # What a detector at L* = 5 would read at the end, back in flux per keV.
    i = int(np.argmin(np.abs(solver.L - 5.0)))
    p2c2 = 2.0 * M_E * (B_SURFACE / solver.L[i] ** 3) * mu * MEV * 1e4 * C ** 2
    E = (np.sqrt(p2c2 + (M_E * C ** 2) ** 2) - M_E * C ** 2) / MEV
    seen = psd_to_flux(run["f"][-1][i], E_MeV=E) / 1e3
    assert seen == pytest.approx(
        spacecraft_flux(E, solver.L[i], DOY0 + 2.0) / 1e3, rel=0.06)


@pytest.mark.parametrize("mu", [300.0, 1000.0, 3000.0])
def test_observed_psd_is_the_true_psd(monkeypatch, mu):
    """The comparison data, too, come back in absolute units."""
    doy, L, psd = fedu_psd_at_mu(fly_van_allen_probe(monkeypatch), mu)
    assert doy.size > 2000
    np.testing.assert_allclose(psd, true_psd(mu, L, doy), rtol=0.05)


def test_measured_field_gives_the_true_psd_and_the_dipole_does_not(monkeypatch):
    data = fly_van_allen_probe(monkeypatch, field=weak_field)
    doy, L, psd = fedu_psd_at_mu(data, 1000.0)
    assert doy.size > 2000
    np.testing.assert_allclose(psd, true_psd(1000.0, L, doy), rtol=0.05)
    doy, L, psd = fedu_psd_at_mu(data.without_field(), 1000.0)
    assert np.median(psd / true_psd(1000.0, L, doy)) < 0.6


def test_psd_does_not_follow_the_probe_away_from_the_magnetic_equator(
        monkeypatch):
    """One L*, many passes: only time may change the PSD, not latitude."""
    data = fly_van_allen_probe(monkeypatch, field=weak_field)
    ratio = equator_over_probe(data["doy"])
    assert ratio.min() < 0.65 and ratio.max() > 0.99

    def off(d):
        doy, L, psd = fedu_psd_at_mu(d, 1000.0)
        return np.log(psd / true_psd(1000.0, L, doy))

    assert np.std(off(data)) < 0.03
    data["B"] = data["B"] / ratio                   # the field at the probe
    assert np.std(off(data)) > 0.2


def test_files_on_disk_fetch_the_measured_field_by_default(monkeypatch):
    asked = []

    def one_day(instrument, day, cache_dir, cache_hours, probe):
        asked.append((instrument, f"{day:%Y%m%d}", probe))
        return "emfisis"

    monkeypatch.setattr(rbsp_fedu, "_download_one_day", one_day)
    given = fly_van_allen_probe(monkeypatch, field=weak_field)
    assert not asked
    fetched = fly_van_allen_probe(monkeypatch, field=weak_field,
                                  field_files="download")
    assert asked == [("emfisis", "20170101", "b")]
    np.testing.assert_array_equal(fetched["B"], given["B"])
    default = inspect.signature(rbsp_fedu.load_rbsp_fedu).parameters
    assert default["field_files"].default == "download"


def test_every_way_to_go_without_the_field_warns(monkeypatch):
    def offline(*args):
        raise OSError("offline")

    monkeypatch.setattr(rbsp_fedu, "_download_one_day", offline)
    with pytest.warns(MissingFieldWarning, match="offline.*dipole"):
        data = fly_van_allen_probe(monkeypatch, field=weak_field,
                                   field_files="download")
    assert np.isnan(data["B"]).all()                # so the dipole is used
    with pytest.warns(MissingFieldWarning, match="field_files is empty"):
        fly_van_allen_probe(monkeypatch, field_files=None)
    with pytest.warns(MissingFieldWarning, match="without_field"):
        data.without_field()
    for names in (["mine.cdf"],
                  [MAGEIS_FILE, MAGEIS_FILE.replace("rbspb", "rbspa")]):
        with pytest.warns(MissingFieldWarning, match="file names"):
            assert rbsp_fedu._fetch_field_files(names, "RBSP") == []
    with pytest.raises(ValueError, match="'download'"):
        rbsp_fedu.load_rbsp_fedu("m", "r", 2017, field_files="mine.cdf")


def test_field_files_with_nothing_usable_warn(monkeypatch):
    monkeypatch.setattr(rbsp_fedu, "field_at",
                        lambda doy, *a: np.full(doy.shape, np.nan))
    with pytest.warns(MissingFieldWarning, match="no usable values"):
        fly_van_allen_probe(monkeypatch, field=weak_field)


def test_loading_with_the_field_does_not_warn(monkeypatch, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingFieldWarning)
        fly_van_allen_probe(monkeypatch, field=weak_field)
        fly_goes(tmp_path, field=weak_field)


def test_missing_field_days_are_named_and_an_outage_stops_the_tries():
    days = [datetime(2017, 9, d) for d in range(1, 7)]
    with pytest.warns(MissingFieldWarning, match="2017-09-02 .no file"):
        assert len(fetch_field_days(
            lambda d: None if d.day == 2 else "f", days, "X")) == 5
    asked = []

    def outage(day):
        asked.append(day.day)
        if day.day > 1:
            raise OSError("down")
        return "f"

    with pytest.warns(MissingFieldWarning, match="2017-09-06 .download failed"):
        assert fetch_field_days(outage, days, "X") == ["f"]
    assert asked == [1, 2, 3]


def test_goes_files_on_disk_fetch_the_measured_field_by_default(monkeypatch,
                                                                tmp_path):
    asked, renamed = [], []
    given = fly_goes(tmp_path, field=weak_field)
    for day in range(4):
        path = tmp_path / f"sci_mpsh-l2-avg5m_g16_d2017010{day + 1}_v2-0-3.nc"
        (tmp_path / f"d{day}.nc").rename(path)
        renamed.append(path)

    def fetch(satellite, days, cache_dir, cache_hours):
        asked.extend(f"{d:%Y%m%d}" for d in days)
        return [tmp_path / f"b{d.day - 1}.nc" for d in days]

    monkeypatch.setattr(goes_archive, "_fetch_field", fetch)
    fetched = goes_archive.load_goes_mps(renamed, satellite=16)
    assert asked == ["20170101", "20170102", "20170103", "20170104"]
    np.testing.assert_array_equal(fetched["B"], given["B"])
    np.testing.assert_array_equal(fetched["flux"], given["flux"])
    for kw, why in (({"field_files": None}, "field_files is empty"),
                    ({"average_hours": 0}, "average_hours")):
        with pytest.warns(MissingFieldWarning, match=why):
            goes_archive.load_goes_mps(renamed, satellite=16, **kw)
    renamed[0].rename(tmp_path / "mine.nc")
    with pytest.warns(MissingFieldWarning, match="file names"):
        goes_archive.load_goes_mps([tmp_path / "mine.nc"], satellite=16)


def test_no_model_field_means_no_mapped_field(monkeypatch):
    data = {"m": ({"Epoch": np.array([2.0, 1.0, 3.0]),
                   "B_Calc": np.array([200.0, 100.0, -1e31]),
                   "B_Eq": np.array([100.0, 90.0, 50.0])}, {})}
    make_cdf(monkeypatch, data)
    doy, ratio = rbsp_fedu._load_equator_ratio(["m"], 2017)
    np.testing.assert_allclose(doy, [1.0, 2.0, 3.0])        # in time order
    np.testing.assert_allclose(ratio, [0.9, 0.5, np.nan])


def test_records_without_a_field_are_dropped_not_filled(monkeypatch):
    data = fly_van_allen_probe(monkeypatch)
    data["B"] = 1e-5 * np.ones(data["doy"].size)
    data["B"][data["doy"] > 2.0] = np.nan
    assert fedu_psd_at_mu(data, 100.0)[0].max(initial=0.0) <= 2.0
    E = record_energy(data, 100.0)
    assert np.isnan(E[data["doy"] > 2.0]).all()
    # A spacecraft that never measured a field still uses the dipole.
    both = combine(data, SpacecraftFlux(data["doy"], data["L_star"],
                                        data["energy"], data["flux"], "other",
                                        2017))
    other = both["source"] == "other"
    assert np.isfinite(record_energy(both, 100.0)[other]).all()
    np.testing.assert_array_equal(
        np.isnan(record_energy(both, 100.0)[~other]), np.isnan(data["B"]))


def test_field_gaps_longer_than_a_minute_stay_empty():
    t = np.array([0.0, 4.0, 8.0, 400.0]) / 86400
    B = rbsp_fedu.field_at(np.array([2.0, 60.0, 200.0, 380.0, 470.0]) / 86400,
                           t, np.array([1.0, 1.0, 1.0, 3.0]))
    np.testing.assert_array_equal(np.isfinite(B), [1, 1, 0, 1, 0])


def test_telescope_angles_and_yaw_flip():
    """Field leaning 35 degrees to the Earth: telescope 1 is at 90 degrees."""
    t = np.radians(35.0)
    B = np.array([[np.sin(t), np.cos(t), 0.0]])
    np.testing.assert_allclose(goes_archive.telescope_pitch_angles(B)[0],
                               [90.0, 20.0, 55.0, 55.0, 15.0], atol=1e-6)
    np.testing.assert_allclose(goes_archive.telescope_pitch_angles(B, True)[0],
                               [20.0, 90.0, 15.0, 55.0, 55.0], atol=1e-6)


@pytest.mark.parametrize("E", [0.03, 0.5, 2.0, 8.0])
def test_flux_to_psd_in_si_units(E):
    """1 electron/(cm^2 s sr MeV), through kg, m and s, against the package."""
    p = np.sqrt((E * MEV) ** 2 + 2 * E * MEV * M_E * C ** 2) / C
    f_SI = 1e4 / MEV / p ** 2                               # s^3 / (kg^3 m^6)
    assert flux_to_psd(1.0, E_MeV=E) == pytest.approx(
        f_SI * (MEV * 1e-2 / C) ** 3, rel=1e-5)


# --- the solver alone -----------------------------------------------------
def test_solver_converges_to_the_exact_solution_with_losses():
    """No source term: transport, loss and a moving boundary, second order."""
    errors = []
    for n, dt in ((37, 2.0), (73, 1.0), (145, 0.5)):
        s = RadialDiffusionSolver(
            L_IN, L_OUT, n, dt, loss_model=lambda L, d: np.full(np.shape(L), TAU))
        run = s.solve(5.0, true_psd(1e3, s.L, DOY0), Kp_func=KP,
                      f_outer_func=lambda t: true_psd(1e3, L_OUT, DOY0 + t))
        truth = true_psd(1e3, s.L, DOY0 + run["t"][-1])
        errors.append(np.max(np.abs(run["f"][-1] - truth)) / truth.max())
    assert errors[-1] < 2e-4
    assert np.all(np.log2(np.array(errors[:-1]) / errors[1:]) > 1.7)


# --- units ----------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("cm!e-2!ns!e-1!nsr!e-1!nkeV!e-1!n", 6000.0),       # MagEIS Level 3
    ("cm!U-2!N s!U-1!N sr!U-1!N keV!U-1!N", 6000.0),    # MagEIS Level 2
    ("cm!e-2!ns!e-1!nsr!e-1!nMeV!e-1!n", 6.0),          # REPT
    ("electrons/(cm^2 sr keV s)", 6000.0),              # GOES-16
    ("1/(cm^2 s sr MeV)", 6.0),
    ("cm^-2 s^-1 sr^-1 keV^-1", 6000.0),
    ("#/(m^2-s-sr-MeV)", 6e-4),
    ("eV/(cm^2-sec-sr-eV)", 3.0),                       # energy flux at 2 MeV
    ("keV/(cm^2 s sr keV)", 3.0),
    ("MeV/(cm^2 s sr keV)", 3000.0),
])
def test_units_become_particle_flux_per_mev(text, expected):
    got = to_differential_flux(np.array([[6.0]]), np.array([2.0]), text)
    assert got[0, 0] == pytest.approx(expected)


@pytest.mark.parametrize("text, reason", [
    ("electrons/(cm^2 sr s)", "integral"),              # GOES > 2 MeV
    ("1/(cm^2 s MeV)", "steradian"),                    # omnidirectional
    ("counts/s", "cannot read"),
    ("keV", "not a flux"),
])
def test_units_that_cannot_be_converted_are_refused(text, reason):
    with pytest.raises(ValueError, match=reason):
        to_differential_flux(1.0, 1.0, text)


def test_energy_units():
    assert energy_to_MeV([500.0], "keV")[0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="energy unit"):
        energy_to_MeV(1.0, "J")


# --- channel choices ------------------------------------------------------
def test_unusable_channels_are_left_out(monkeypatch):
    E = fly_van_allen_probe(monkeypatch)["energy"]
    assert E.max() < 15.0                               # integral REPT channels
    assert not np.isclose(E[:, None], [3.5, 4.0]).any()     # MagEIS above 3 MeV


def test_zero_counts_stay_low_and_the_lowest_rept_channel_stops_at_2_8(
        monkeypatch):
    """REPT zeros are data. They used to be replaced from their neighbours."""
    def instrument(files, var, unit, year):
        doy = 1.0 + np.arange(300) / 7200.0
        L = np.where(np.arange(300) < 150, 2.0, 4.0)
        E = np.array([0.5, 1.0] if var == "FEDU_CORR" else [1.8, 2.1, 3.4])
        flux = np.ones((300, E.size)) * 100.0
        if var == "FEDU":
            flux[10:290, 2] = 0.0
        return dict(doy=doy, L_star=L, energy=E, flux=flux)

    monkeypatch.setattr(rbsp_fedu, "_load_instrument", instrument)
    d = rbsp_fedu.load_rbsp_fedu("m", "r", 2017, field_files=None)
    assert np.all(d["flux"][20:280, 4] == 0.0)
    assert np.isnan(d["flux"][:150, 2]).all()
    assert np.isfinite(d["flux"][:, 3]).all()
    assert np.isfinite(d["flux"][150:, 2]).all()


def test_fesa_reads_its_units_and_skips_integral_channels(monkeypatch,
                                                          tmp_path):
    n = 50
    data = {"FESA": np.tile([5.0, 7.0, 9.0], (n, 1)),
            "FESA_Energy": np.array([1800.0, 12300.0, 20000.0]),
            "Epoch": 1.0 + np.arange(n) / n, "L": np.full(n, 4.0),
            "L_star": np.full(n, 3.9), "MLT": np.zeros(n)}
    path = tmp_path / "x.cdf"
    path.touch()
    make_cdf(monkeypatch, {str(path): (data, {
        "FESA": "cm!U-2!N s!U-1!N sr!U-1!N keV!U-1!N", "FESA_Energy": "keV"})})
    rb = load_rbsp_fesa(str(path), 20.0, 2017)
    assert rb["E_MeV"] == pytest.approx(12.3)
    assert np.allclose(rb["flux"], 7000.0)
