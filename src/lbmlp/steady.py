"""Exact steady states of the fp64 lattice Boltzmann map, and sub-ulp replica dithering.

``newton_steady`` solves ``step(f) = f`` for an x-invariant flow (one column,
populations depending on y only) by Newton's method in fp64, with the
Jacobian from central differences of the compiled fp64 kernel.  The map is
nearly linear (only the u^2 terms of the equilibrium and ``u = j / rho`` are
not), so two or three iterations reach the fp64 round-off of one step.  The
conserved quantities make ``step - I`` singular; their values are fixed by
extra rows (total mass, and the total momenta for periodic flows).
"""

from __future__ import annotations

import numpy as np

from .d2q9 import CX, CY, D2Q9, Config
from .fast import Fast
from .precision import get_format, round_nearest, stochastic_round


def _stepper(nu, ny, force, walls, n):
    z = np.zeros((n, 1, ny))
    s = D2Q9(Config("fp64"), nu, z + 1, z, z, force=force, walls=walls)
    return s, Fast(s)


def newton_steady(nu: float, ny: int, force, walls: bool, iters: int = 6, delta: float = 1e-6):
    """fp64 steady populations (9, ny) (shifted, int36 units) and the final residual max |step(f) - f|."""
    nvar = 9 * ny
    s1, k1 = _stepper(nu, ny, force, walls, 1)
    sJ, kJ = _stepper(nu, ny, force, walls, 2 * nvar)
    rows = [np.ones(nvar)]  # total mass
    if not walls:  # periodic: x and y momentum are conserved as well
        rows += [np.repeat(CX, ny).astype(float), np.repeat(CY, ny).astype(float)]
    C = np.array(rows)
    f = np.zeros(nvar)

    def apply(k, fs):
        n = fs.shape[0]
        k.f[:, :, 0, :] = fs.reshape(n, 9, ny).transpose(1, 0, 2)
        k.step(1)
        return k.f[:, :, 0, :].transpose(1, 0, 2).reshape(n, nvar)

    for _ in range(iters):
        r = apply(k1, f[None])[0] - f
        E = np.eye(nvar) * delta
        P = apply(kJ, np.concatenate([f + E, f - E]))
        J = (P[:nvar] - P[nvar:]).T / (2 * delta) - np.eye(nvar)
        A = np.vstack([J, C])
        b = np.concatenate([-r, -(C @ f)])
        f = f + np.linalg.lstsq(A, b, rcond=None)[0]
    res = float(np.abs(apply(k1, f[None])[0] - f).max())
    return f.reshape(9, ny), res


def dither(pop: np.ndarray, fmt: str, seed: int) -> np.ndarray:
    """Round fp64 populations to ``fmt`` stochastically (independent sub-ulp replicas).

    Each value goes to one of its two neighbours with probabilities given by
    the distance, so the replica ensemble is unbiased around the exact state."""
    if fmt == "fp64":
        return pop.copy()
    return stochastic_round(pop, get_format(fmt), np.random.default_rng(seed)).astype(np.float64)


def nearest(pop: np.ndarray, fmt: str) -> np.ndarray:
    return round_nearest(pop, get_format(fmt)).astype(np.float64)
