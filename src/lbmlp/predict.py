"""Predicted effect of rounded coefficients on the decay of a shear mode.

Two levels of prediction, both evaluated in fp64 with the *exact* values of
the rounded coefficients (``coefficient_values``):

* closed form, leading order in k and in the coefficient errors
  (:func:`closed_form_bias`);
* the exact linear (Fourier-mode) amplification factor of the D2Q9 BGK
  update with those coefficients (:func:`linear_decay_rate`), which also
  contains the lattice O(k^2) terms.

Relative decay-rate bias ``lambda / lambda_exact - 1`` is what is compared
with the simulations.  For a pure viscosity error it equals ``dnu / nu``; the
relative amplitude bias at time t is ``-(dlambda/lambda) * lambda t``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from .d2q9 import CX, CY, W, Config, coefficient_values, relaxation_constants


def nu_of_omega(omega: float) -> float:
    return (1.0 / omega - 0.5) / 3.0


def dnu_over_nu_omega(omega: float, omega_rounded: float) -> float:
    """Exact dnu/nu caused by using omega_rounded instead of omega.

    Leading order: -2 domega / (omega * sigma), sigma = 2 - omega."""
    return nu_of_omega(omega_rounded) / nu_of_omega(omega) - 1.0


def dnu_over_nu_sigma(sigma: float, sigma_rounded: float) -> float:
    """Exact dnu/nu caused by rounding sigma = 2 - omega.

    nu = sigma / (6 (2 - sigma)); leading order 2 dsigma / (sigma (2 - sigma))."""
    nu = lambda s: s / (6.0 * (2.0 - s))  # noqa: E731
    return nu(sigma_rounded) / nu(sigma) - 1.0


def weight_errors(K: list[Fraction], D: int) -> dict:
    """Relative errors of the moments of the weights that enter the dynamics.

    mass:  sum_i K_i / D - 1
    cs2:   3 sum_i c_ix^2 K_i / D - 1   (momentum carried by F_eq, c_s^2)
    visc:  9 sum_i c_x^2 c_y^2 K_i / D - 1  (= 36 K_diag / D - 1, sets nu)
    """
    k = [Fraction(x) / D for x in K]
    mass = sum(k) - 1
    cs2 = 3 * sum(int(CX[i]) ** 2 * k[i] for i in range(9)) - 1
    visc = 9 * sum(int(CX[i]) ** 2 * int(CY[i]) ** 2 * k[i] for i in range(9)) - 1
    return {"mass": float(mass), "cs2": float(cs2), "visc": float(visc)}


def _mass_decay(K, D, omega) -> float:
    """Per-step decay rate of the uniform (k=0) mass mode."""
    return -np.log(abs(1.0 - omega * (1.0 - float(sum(Fraction(x) for x in K) / D))))


def linear_decay_rate(K, D, omega: float, kvec, shift: bool) -> float:
    """Per-step decay rate of the velocity of the shear mode with wavevector kvec.

    The update is linear in the populations up to O(u^2), so this is exact
    for the linearised dynamics with the given coefficients.  Without
    shifting the velocity is J / R and the reference mass R itself evolves
    with the k=0 mass mode, whose rate is subtracted.
    """
    kx, ky = kvec
    w = np.array([float(Fraction(x) / D) for x in K])
    cc = np.outer(CX, CX) + np.outer(CY, CY)
    E = w[:, None] * (1.0 + 3.0 * cc)
    C = np.eye(9) - omega * (np.eye(9) - E)
    S = np.diag(np.exp(-1j * (kx * CX + ky * CY)))
    mu, vec = np.linalg.eig(S @ C)
    kn = np.hypot(kx, ky)
    tx, ty = -ky / kn, kx / kn  # unit vector normal to k
    # Expand the equilibrium shear mode in eigenvectors; take the eigenvalue
    # carrying most of its transverse momentum.
    g0 = w * 3.0 * (tx * CX + ty * CY)
    coef = np.linalg.solve(vec, g0.astype(complex))
    jt = (tx * CX + ty * CY) @ vec
    lam = -np.log(abs(mu[np.argmax(np.abs(coef * jt))]))
    if not shift:
        lam -= _mass_decay(K, D, omega)
    return float(lam)


def exact_coefficients(nu: float) -> dict:
    omega, _ = relaxation_constants(nu)
    return {"K": list(W), "D": 1, "omega_eff": omega}


def predicted_bias(cfg: Config, nu: float, kvec) -> float:
    """Linear-theory relative decay-rate bias of cfg vs exact coefficients."""
    co = coefficient_values(cfg, nu)
    ex = exact_coefficients(nu)
    lam = linear_decay_rate(co["K"], co["D"], float(co["omega_eff"]), kvec, cfg.shift)
    lam0 = linear_decay_rate(ex["K"], ex["D"], float(ex["omega_eff"]), kvec, True)
    return lam / lam0 - 1.0


def closed_form_bias(cfg: Config, nu: float, kvec) -> float:
    """Leading-order relative decay-rate bias.

    dlambda/lambda = (nu_eff / nu - 1) + leak / (nu |k|^2), with
    nu_eff = (1 + e_visc) (1/omega_eff - 1/2) / 3 and the per-step momentum
    leak omega_eff * (1 + e_mass - (1 + e_cs2)) without shifting (mass and
    momentum are rescaled together, only their ratio counts) or
    omega_eff * (-e_cs2) with shifting.
    """
    co = coefficient_values(cfg, nu)
    we = weight_errors(co["K"], co["D"])
    om = float(co["omega_eff"])
    nu_eff = (1.0 + we["visc"]) * nu_of_omega(om)
    leak = om * (we["mass"] - we["cs2"]) if not cfg.shift else om * (-we["cs2"])
    k2 = kvec[0] ** 2 + kvec[1] ** 2
    return (nu_eff / nu - 1.0) + leak / (nu * k2)
