"""
Where is GOES, and where does the belt end? September 2017, three ways.
========================================================================

Runs the September 2017 storm with the GOES-16 boundary and changes two things:

* the L* of the boundary: the label 6.6, or GOES-16's L* in the T01S field model;
* the magnetopause limit: from Kp, the last closed drift shell in T01S, or none.

Van Allen Probe B supplies the initial condition and the comparison. Prints the
table in the README and writes figures to ``examples/figures/``. Needs the same
data and extras as ``september_2017.py``, and SpacePy. The field model takes about
25 minutes on 4 cores the first time and is cached after that::

    pip install -e ".[rbsp,goes,sweep]" spacepy
    python examples/goes_drift_shell.py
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
from radbelt1d.drift_shell import last_closed_drift_shell          # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
START, END = datetime(2017, 9, 1), datetime(2017, 10, 1)
DOY_START, DAYS = 244.0, 30.0
MUS = (500.0, 1000.0, 2000.0, 4000.0)                   # MeV/G
MODELS = ("brautigam_albert", "ozeke", "murphy_2023")


def main():
    """Run the six cases, print the scores, write the figures."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    first = START - timedelta(days=2)
    rbsp = download_rbsp_fedu_range(first, END, max_days=35)
    omni = OMNIData.from_range(first, END)
    label = download_goes_range(first, END, satellite=16)
    traced = download_goes_range(first, END, satellite=16, lstar="T01S", omni=omni)
    shell = last_closed_drift_shell(omni)

    kp_limit = omni.driver_arrays(time_axis="doy", include_kp_max24=True)
    limits = {"Kp": kp_limit,
              "last closed shell": {**kp_limit, "LCDS": shell.driver_array()},
              # A limit that is never reached: no shadowing.
              "none": {**kp_limit, "LCDS": ([1.0, 366.0], [99.0, 99.0])}}
    sweeps = {}
    for where, goes in (("6.6", label), ("T01S", traced)):
        for limit, drivers in limits.items():
            sweeps[where, limit] = rb.run_mu_sweep(
                rbsp, MUS, drivers, MODELS, boundary_L=6.6, boundary_fedu=goes,
                moving=where != "6.6", loss_model="energy", t_total=DAYS,
                doy_start=DOY_START, epoch=START, store_every=2, verbose=0,
                solver_kw=dict(L_min=3.0, L_max=6.6, N_L=73, dt_hours=0.5))

    print(f"\n{'GOES L*':8s} {'limit':18s} {'D_LL':17s} {'mu':>5s} "
          f"{'error %':>8s} {'bias %':>7s} {'r':>5s} {'PE':>6s}")
    for (where, limit), by_mu in sweeps.items():
        for model in MODELS:
            for mu in MUS:
                run = rb.sweep_result(by_mu, mu, model, limits[limit])
                s = rb.compare(run, rbsp, mu, DOY_START).scores()
                print(f"{where:8s} {limit:18s} {model:17s} {mu:5.0f} "
                      f"{s['msa']:8.0f} {s['sspb']:+7.0f} {s['r']:5.2f} "
                      f"{s['pe']:6.2f}")

    mu, model = 1000.0, "brautigam_albert"

    def one(where, limit):
        return rb.sweep_result(sweeps[where, limit], mu, model, limits[limit])

    runs = {"L* 6.6, Kp limit": one("6.6", "Kp"),
            "T01S L*, last closed shell": one("T01S", "last closed shell"),
            "T01S L*, no limit": one("T01S", "none")}
    match = rb.compare(next(iter(runs.values())), rbsp, mu, DOY_START)
    figure = rb.plot_time_series(runs, (4.0, 5.0), comparison=match, epoch=START)
    figure.savefig(FIG_DIR / "goes_lstar_runs.png", dpi=130)
    plt.close(figure)

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    limit = one("6.6", "Kp")
    ax.plot(limit["t"], [rb.magnetopause_limit({"Kp": k}) for k in limit["Kp"]],
            color="#9aa1ab", lw=1.2, drawstyle="steps-mid", label="Limit from Kp")
    ax.plot(shell.t_days - 2.0, shell.L, color="#111111", lw=2,
            label="Last closed drift shell, T01S")
    ax.plot(traced["doy"] - DOY_START, traced["L_star"], ".", ms=3, color="#257de0",
            label="GOES-16, T01S")
    ax.axhline(6.6, color="#f47230", lw=1.5, label="GOES-16, label")
    ax.set(xlim=(0, DAYS), ylim=(4, 11.5), xlabel="Days since 1 September 2017",
           ylabel="L*")
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIG_DIR / "goes_lstar.png", dpi=130)
    plt.close(fig)
    print(f"\nfigures in {FIG_DIR}")


if __name__ == "__main__":
    main()
