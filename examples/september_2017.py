"""
September 2017 storm: run, compare with Van Allen Probe B, score and plot.
==========================================================================

Uses real data from four sources: Van Allen Probe B (initial condition, one of
the boundaries, and the comparison), GOES-16 (the other boundary) and OMNI
(drivers). The first run downloads about 3 GB into ``data_cache/``; later runs
take about a minute. Needs the extras::

    pip install -e ".[rbsp,goes,sweep]"
    python examples/september_2017.py

Prints a table of skill scores and writes figures to ``examples/figures/``. The
figures in ``docs/figures/`` and the table in the README come from this script.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

import radbelt1d as rb                                             # noqa: E402
from radbelt1d.data_loader.goes_archive import download_goes_range  # noqa: E402
from radbelt1d.data_loader.omni import OMNIData                    # noqa: E402
from radbelt1d.data_loader.rbsp_fedu import download_rbsp_fedu_range  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
START, END = datetime(2017, 9, 1), datetime(2017, 10, 1)
DOY_START, DAYS = 244.0, 30.0
MUS = (500.0, 1000.0, 2000.0, 4000.0)                   # MeV/G
MODELS = ("brautigam_albert", "ozeke", "murphy_2023")
LOSSES = {"kp": "Kp-only loss", "energy": "energy-dependent loss"}


def save(figure, name):
    """Write a figure (or the figure an Axes belongs to) and close it."""
    fig = getattr(figure, "figure", None) or figure
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130)
    plt.close(fig)


def main():
    """Run the sweeps, print the scores, write the figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    margin = timedelta(days=2)
    rbsp = download_rbsp_fedu_range(START - margin, END, max_days=35)
    goes = download_goes_range(START - margin, END, satellite=16)
    omni = OMNIData.from_range(START - timedelta(days=1), END)
    drivers = omni.driver_arrays(time_axis="doy", include_kp_max24=True)

    boundaries = {"RBSP-B at L* 5.5": (5.5, None), "GOES-16 at L* 6.6": (6.6, goes)}
    sweeps = {}
    for name, (L_out, source) in boundaries.items():
        for loss in LOSSES:
            sweeps[name, loss] = rb.run_mu_sweep(
                rbsp, MUS, drivers, MODELS, boundary_L=L_out,
                boundary_fedu=source, loss_model=loss, t_total=DAYS,
                doy_start=DOY_START, epoch=START, store_every=2, verbose=0,
                solver_kw=dict(L_min=3.0, L_max=L_out, dt_hours=0.5,
                               N_L=int(round((L_out - 3.0) / 0.05)) + 1))

    print(f"\n{'boundary':18s} {'loss':22s} {'D_LL':17s} {'mu':>5s} "
          f"{'error %':>8s} {'bias %':>7s} {'r':>5s} {'PE':>6s}")
    for (name, loss), by_mu in sweeps.items():
        for model in MODELS:
            for mu in MUS:
                run = rb.sweep_result(by_mu, mu, model, drivers)
                s = rb.compare(run, rbsp, mu, DOY_START).scores()
                print(f"{name:18s} {LOSSES[loss]:22s} {model:17s} {mu:5.0f} "
                      f"{s['msa']:8.0f} {s['sspb']:+7.0f} {s['r']:5.2f} "
                      f"{s['pe']:6.2f}")

    # Figures for one population.
    mu, model = 1000.0, "brautigam_albert"

    def one(boundary, loss):
        return rb.sweep_result(sweeps[boundary, loss], mu, model, drivers)

    runs = {LOSSES[k]: one("RBSP-B at L* 5.5", k) for k in ("energy", "kp")}
    comps = [rb.compare(r, rbsp, mu, DOY_START, label=k) for k, r in runs.items()]
    best = next(iter(runs.values()))
    comps.append(rb.compare(rb.persistence(best), rbsp, mu, DOY_START,
                            label="persistence"))
    geo = one("GOES-16 at L* 6.6", "energy")

    save(rb.plot_comparison(best, comps[0], epoch=START), "sep2017_comparison")
    save(rb.plot_time_series(runs, (4.0, 4.5, 5.0), comparison=comps[0],
                             epoch=START), "sep2017_time_series")
    save(rb.plot_skill(comps), "sep2017_skill")
    save(rb.plot_scatter(comps[0]), "sep2017_scatter")
    save(rb.plot_profiles(best, [1, 5, 9, 12, 25], comparison=comps[0]),
         "sep2017_profiles")
    save(rb.plot_psd_map(geo, magnetopause=True, plasmapause=True, epoch=START,
                         title="GOES-16 boundary, mu = 1000 MeV/G"),
         "sep2017_magnetopause")
    save(rb.plot_drivers(geo, epoch=START), "sep2017_drivers")
    save(rb.plot_orbits(rb.combine(rbsp, goes)), "sep2017_orbits")
    save(rb.plot_boundary([rb.fixed_mu_boundary(goes, 6.6, mu, DOY_START),
                           rb.fixed_mu_boundary(rbsp, 5.5, mu, DOY_START)],
                          DAYS, epoch=START), "sep2017_boundaries")
    save(rb.plot_loss_vs_mu(Kp=2.0), "loss_vs_mu")
    save(rb.plot_loss_vs_energy(Kp=2.0), "loss_vs_energy")
    save(rb.plot_loss_map(best, rb.EnergyDependentLoss(mu), epoch=START),
         "sep2017_loss_map")
    save(rb.plot_dll_map(best, model, epoch=START), "sep2017_dll_map")
    save(rb.plot_sweep(sweeps["RBSP-B at L* 5.5", "energy"], data=rbsp,
                       epoch=START), "sep2017_sweep")
    print(f"\nfigures in {FIG_DIR}")


if __name__ == "__main__":
    main()
