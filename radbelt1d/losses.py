"""
Energy-dependent electron lifetimes from chorus and plasmaspheric hiss.
=======================================================================

:func:`radbelt1d.physics.loss_timescale`, the solver's default, depends only on
L* and Kp, so a 0.5 MeV and a 5 MeV electron on the same drift shell decay at
the same rate. The models here also depend on energy. Because a run is made at
fixed first invariant ``mu``, the energy differs at every L*;
:class:`EnergyDependentLoss` does that conversion and has the signature the
solver expects::

    from radbelt1d import EnergyDependentLoss, RadialDiffusionSolver
    solver = RadialDiffusionSolver(loss_model=EnergyDependentLoss(mu=1000.0))

Models
------
* :func:`chorus_lifetime` -- Gu et al. (2012), outside the plasmapause.
  Dayside chorus, 0.1-2 MeV, L 3-10, Kp 0-6.
* :func:`hiss_lifetime` -- Orlova et al. (2016), inside the plasmapause.
  1 keV-10 MeV, L 1.5-5.5, Kp 0-5.
* :func:`plasmapause_L` -- Carpenter & Anderson (1992).

Limits
------
Inputs outside a model's range are held at the edge of the range. That matters
most for chorus above 2 MeV: at high ``mu`` and low L* the 2 MeV lifetime is
used. EMIC waves, which can remove multi-MeV electrons quickly, are not
included. Chorus also accelerates electrons; only the loss is modelled here.

Sources of the coefficients
---------------------------
The coefficients were taken from the BSD-licensed ``rbamlib`` 26.2 package
(https://github.com/radiation-belts/rbamlib), not from the papers' own tables.
Two checks were made. The hiss scaling factors equal 1 at the mean MLT (18.0)
and Kp (2.68) quoted by Orlova et al., as they must. The chorus Kp scaling here
is ``(sqrt(2 * 10^x) / 57.6)^2``, which equals 1 at Kp = 4 and matches the wave
amplitude printed in https://arxiv.org/abs/1909.08615 (Table 1); ``rbamlib``
26.2 instead divides by 57.6 inside the square root, giving lifetimes 57.6
times shorter.

References
----------
Carpenter, D. L., & Anderson, R. R. (1992). JGR, 97(A2), 1097.
Gu, X., Shprits, Y. Y., & Ni, B. (2012). GRL, 39, L15102,
    doi:10.1029/2012GL052519; correction doi:10.1029/2012GL053568.
Orlova, K., Shprits, Y., & Spasojevic, M. (2016). JGR Space Physics, 121,
    1308-1314, doi:10.1002/2015JA021878.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .diffusion import Drivers, require_driver
from .fixed_mu import fixed_mu_energy

#: Energy range (MeV) of the chorus fits used here.
CHORUS_ENERGY_RANGE = (0.1, 2.0)
#: Energy range (MeV) of the hiss fit.
HISS_ENERGY_RANGE = (1e-3, 10.0)


def plasmapause_L(drivers: Drivers) -> float:
    """Plasmapause L from Carpenter & Anderson (1992): ``5.6 - 0.46 Kp_max``.

    ``Kp_max`` is the largest Kp of the previous 24 hours. It is read from
    ``drivers['Kp_max24']`` (see ``OMNIData.drivers(include_kp_max24=True)``)
    and falls back to the current ``Kp``. Floored at 2.
    """
    kp = drivers.get("Kp_max24")
    if kp is None:
        kp = require_driver(drivers, "Kp", "plasmapause_L")
    return max(5.6 - 0.46 * float(kp), 2.0)


def chorus_lifetime(L: ArrayLike, E_MeV: ArrayLike, Kp: float
                    ) -> NDArray[np.floating]:
    """Lifetime (days) from chorus waves, Gu et al. (2012), dayside fits.

    Includes the factor of 4 for waves covering a quarter of the drift orbit.
    ``L`` is held within 3-10, ``E_MeV`` within 0.1-2 and ``Kp`` within 0-6.
    """
    L, E = np.broadcast_arrays(np.asarray(L, float), np.asarray(E_MeV, float))
    L = np.clip(L, 3.0, 10.0)
    E = np.clip(E, *CHORUS_ENERGY_RANGE)
    low = (-0.6159 / L + 1.5126 / L ** 2 + 1.1247 * E - 3.4438 * E ** 2
           + 18.4731 * E ** 3 + 2.6884 * E / L - 7.9946 * E / L ** 2
           - 0.4590 * L * E ** 2 - 6.5927 * L * E ** 4
           + 0.5334 * L ** 2 * E ** 4)                      # 0.1-0.4 MeV
    high = (-0.1697 / L + 3.9861 / L ** 2 + 0.1233 * E + 0.0264 * E ** 2
            - 2.4348 * E / L + 13.9174 * E / L ** 2)        # 0.4-2 MeV
    base = np.where(E < 0.4, low, high)                     # days, at Kp = 4

    kp = float(np.clip(Kp, 0.0, 6.0))
    exponent = 0.73 + 0.91 * kp if kp <= 7.0 / 3.0 else 2.5 + 0.18 * kp
    power_ratio = 2.0 * 10.0 ** exponent / 57.6 ** 2        # (Bw(Kp)/Bw(4))^2
    return 4.0 * base / power_ratio


#: (coefficient, power of L, power of log10 E), Orlova et al. (2016), Eq. 2.
_HISS_TERMS = (
    (77.323, 0, 0), (-92.641, 1, 0), (-55.754, 0, 1), (44.497, 2, 0),
    (48.981, 1, 1), (8.9067, 0, 2), (-10.704, 3, 0), (-15.711, 2, 1),
    (-3.3326, 1, 2), (1.5189, 0, 3), (1.294, 4, 0), (2.2546, 3, 1),
    (0.31889, 2, 2), (-0.85916, 1, 3), (-0.22182, 0, 4), (0.034318, 1, 4),
    (0.097248, 2, 3), (-0.12192, 4, 1), (-0.062765, 5, 0), (0.0063218, 0, 5),
)


def _hiss_mlt_factor(mlt):
    return 10.0 ** (-0.007338 * mlt ** 2 + 0.1773 * mlt + 2.080) / 782.3


#: Hiss power averaged round the drift orbit, relative to MLT = 18.
_HISS_DRIFT_MEAN = float(np.mean(_hiss_mlt_factor(np.arange(0.05, 24.0, 0.1))))


def hiss_lifetime(L: ArrayLike, E_MeV: ArrayLike, Kp: float
                  ) -> NDArray[np.floating]:
    """Drift-averaged lifetime (days) from hiss, Orlova et al. (2016).

    ``L`` is held within 1.5-5.5, ``E_MeV`` within 0.001-10 and ``Kp`` within
    0-5. Below the energy at which the fit starts (where lifetimes exceed
    about 1000 days) the result is ``inf``, meaning no loss.
    """
    L, E = np.broadcast_arrays(np.asarray(L, float), np.asarray(E_MeV, float))
    L = np.clip(L, 1.5, 5.5)
    x = np.log10(np.clip(E, *HISS_ENERGY_RANGE))
    log_tau = sum(c * L ** i * x ** j for c, i, j in _HISS_TERMS)
    kp = float(np.clip(Kp, 0.0, 5.0))
    kp_factor = 10.0 ** (-0.01414 * kp ** 2 + 0.2321 * kp + 2.598) / 1315.0
    fitted = x >= 0.1328 * L ** 2 - 2.1463 * L + 3.7857
    tau = 10.0 ** np.minimum(log_tau, 10.0) / (_HISS_DRIFT_MEAN * kp_factor)
    return np.where(fitted, tau, np.inf)


@dataclass(frozen=True)
class EnergyDependentLoss:
    """Loss model for a fixed-``mu`` run: ``tau(L, drivers)`` in days.

    At each L* the energy is that of a 90-degree electron with invariant
    ``mu`` (MeV/G) in a dipole. Hiss acts inside the plasmapause and chorus
    outside it. Reads ``drivers['Kp']`` and, if present, ``Kp_max24``.
    Instances can be pickled, so they work in parallel sweeps.
    """

    mu: float
    name: str = "chorus (Gu 2012) + hiss (Orlova 2016)"

    def __call__(self, L: ArrayLike, drivers: Drivers) -> NDArray[np.floating]:
        """Return the lifetime in days at each L*."""
        L = np.asarray(L, dtype=float)
        Kp = require_driver(drivers, "Kp", self.name)
        E = fixed_mu_energy(L, self.mu)
        return np.where(L < plasmapause_L(drivers),
                        hiss_lifetime(L, E, Kp), chorus_lifetime(L, E, Kp))
