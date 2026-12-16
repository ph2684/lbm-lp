"""Force-driven plane Poiseuille flow between half-way bounce-back walls.

Walls lie half a cell outside the first and last rows, so cell centres are at
``y_j = j + 1/2`` and the channel width is ``H``.  The flow starts from rest
and is driven by the body force ``F = 8 nu U / H**2`` (``U``: continuum
centreline velocity).  The steady BGK solution on the lattice is exactly

    u_j = F / (2 nu) * y_j (H - y_j) + u_s,   u_s = F (16 Lambda - 3) / (24 nu),

with ``Lambda = (tau - 1/2)**2 = 9 nu**2`` (He et al. 1997; Ginzburg's
"magic" parameter of TRT, for which ``Lambda = 3/16`` removes the slip).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .d2q9 import CX, D2Q9, W_INT36, Config, coefficient_values, relaxation_constants
from .precision import Arith


def force_for(H: int, nu: float, U: float) -> float:
    return 8.0 * nu * U / H**2


def diffusion_time(H: int, nu: float) -> float:
    """e-folding time H^2 / (pi^2 nu) of the slowest transient."""
    return H**2 / (np.pi**2 * nu)


def slip_velocity(nu: float, F: float) -> float:
    """Wall slip of the steady discrete BGK solution."""
    return F * (16.0 * 9.0 * nu * nu - 3.0) / (24.0 * nu)


def discrete_profile(H: int, nu: float, F: float) -> np.ndarray:
    y = np.arange(H) + 0.5
    return F / (2.0 * nu) * y * (H - y) + slip_velocity(nu, F)


def fit_profile(u: np.ndarray, F: float) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit u_j = a y_j (H - y_j) + b along the last axis.

    Returns (nu_eff, slip) = (F / (2 a), b)."""
    H = u.shape[-1]
    y = np.arange(H) + 0.5
    A = np.vstack([y * (H - y), np.ones(H)]).T
    coef = np.linalg.lstsq(A, u.reshape(-1, H).T, rcond=None)[0]
    a, b = coef.reshape((2,) + u.shape[:-1])
    return F / (2.0 * a), b


@dataclass
class PoiseuilleRun:
    t: np.ndarray  # sample times
    uc: np.ndarray  # (samples, replicas) centreline velocity
    q: np.ndarray  # (samples, replicas) mean velocity (flux / H)
    profile: np.ndarray  # (replicas, H) time-averaged over the last avg_frac
    rho: np.ndarray  # (samples,) mean density over replicas


def centreline(u: np.ndarray) -> np.ndarray:
    H = u.shape[-1]
    return 0.5 * (u[..., (H - 1) // 2] + u[..., H // 2])


def run(cfg: Config, H: int, nu: float, U: float, steps: int, replicas: int = 1,
        samples: int = 100, avg_frac: float = 0.2) -> PoiseuilleRun:
    """Start from rest, run ``steps`` and sample the x-averaged profile."""
    z = np.zeros((replicas, 1, H))
    s = D2Q9(cfg, nu, z + 1.0, z, z, force=force_for(H, nu, U), walls=True)
    every = max(1, steps // samples)
    ts, ucs, qs, rhos, profs = [], [], [], [], []
    while s.t < steps:
        s.step(min(every, steps - s.t))
        rho, ux, _ = s.macroscopic()
        u = ux.mean(axis=-2)  # (replicas, H)
        ts.append(s.t)
        ucs.append(centreline(u))
        qs.append(u.mean(axis=-1))
        rhos.append(float(rho.mean()))
        profs.append(u)
    t = np.array(ts, dtype=float)
    sel = t > (1.0 - avg_frac) * steps
    return PoiseuilleRun(t, np.array(ucs), np.array(qs), np.array(profs)[sel].mean(axis=0), np.array(rhos))



def predicted_bias(cfg: Config, H: int, nu: float, U: float) -> dict:
    """Coefficient-only prediction of the steady profile (int36 weights).

    The rounded relaxation rate sets ``nu_eff``; the momentum added per step is
    ``F_eff = omega_eff F_half~ / S + 3 sum_i c_ix^2 (K_i A~) / S`` with the
    source constant ``A~ = p~ F~`` exactly as the kernel forms them, i.e. F
    whenever nothing underflows and the prefactor comes from the relaxation
    coefficient in use.  Returns relative errors of the centreline velocity,
    flux, slip and force of ``discrete_profile``."""
    nan = float("nan")
    if cfg.weights != "int36":
        return {"uc": nan, "q": nan, "slip": nan, "force": nan}
    om = coefficient_values(cfg, nu)["omega_eff"]
    cr = Arith(cfg.coef)
    two_s = Fraction(2) ** cfg.scale_exp
    S = cfg.D * two_s
    F = force_for(H, nu, U)
    omega, sigma = relaxation_constants(nu)
    half = cr.const(Fraction(1, 2))
    if cfg.prefactor_form == "omega":
        p = cr.sub(cr.const(1), cr.mul(half, cr.const(omega)))
    else:
        p = cr.mul(half, cr.const(sigma))
    A = cr.mul(p, cr.const(Fraction(F) * two_s))
    src = sum(3 * int(CX[i]) ** 2 * Fraction(float(cr.mul(cr.const(W_INT36[i]), A))) for i in range(9)) / S
    Fh = Fraction(float(cr.const(Fraction(F) * S / 2))) / S
    F_eff = float(om * Fh + src)
    nu_eff = float((1 / om - Fraction(1, 2)) / 3)
    ex, pr = discrete_profile(H, nu, F), discrete_profile(H, nu_eff, F_eff)
    return {"uc": float(centreline(pr) / centreline(ex) - 1), "q": float(pr.mean() / ex.mean() - 1),
            "slip": slip_velocity(nu_eff, F_eff) / slip_velocity(nu, F) - 1, "force": F_eff / F - 1}
