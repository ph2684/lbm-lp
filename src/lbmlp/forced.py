"""Body-force-driven steady flows run to steady state: Poiseuille and Kolmogorov.

* ``poiseuille``: force ``F = 8 nu U / H^2`` along x, half-way bounce-back walls
  in y, measured by the mean velocity ``q`` (flux / H);
* ``kolmogorov``: periodic box, force ``F0 sin(k y)`` with ``k = 2 pi / L`` and
  ``F0 = nu k^2 U``, no walls, measured by the amplitude ``q`` of ``u_x`` on
  ``sin(k y)``.

In both, ``F / U`` is the per-step relative momentum input and
``chi = (F / U) / eps_u`` with ``eps_u = 2**-p``.  The reference is the exact
fp64 steady state of the lattice map (:func:`lbmlp.steady.newton_steady`).

Starts: ``rest`` (u = 0) or ``exact`` (the fp64 steady populations rounded to
the format).  Replicas: ``dither=False`` gives the deterministic run;
``dither=True`` makes independent replicas, by stochastic rounding of the
exact state (``exact``) or by a random velocity field of rms ``eps_u U``
(``rest``), which decays physically but changes every rounding afterwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .d2q9 import CX, D2Q9, Config
from .fast import Fast
from .precision import get_format
from .steady import dither as sr_dither
from .steady import nearest


@dataclass(frozen=True)
class Flow:
    kind: str  # "poiseuille" | "kolmogorov"
    n: int  # H or L
    nu: float
    U: float = 0.01

    @property
    def walls(self) -> bool:
        return self.kind == "poiseuille"

    @property
    def k(self) -> float:
        return 2 * math.pi / self.n

    @property
    def rate(self) -> float:
        """F / U: per-step relative momentum input."""
        return 8 * self.nu / self.n**2 if self.walls else self.nu * self.k**2

    def chi(self, prec: str) -> float:
        return self.rate / get_format(prec).eps

    @property
    def td(self) -> float:
        """e-folding time of the slowest transient."""
        return self.n**2 / (math.pi**2 * self.nu) if self.walls else 1 / (self.nu * self.k**2)

    @property
    def y(self) -> np.ndarray:
        return np.arange(self.n) + (0.5 if self.walls else 0.0)

    def force(self):
        F = self.rate * self.U
        return F if self.walls else F * np.sin(self.k * self.y)[None, :]

    def measure(self, ux: np.ndarray) -> np.ndarray:
        """q per replica from u_x (..., nx, n)."""
        if self.walls:
            return ux.mean(axis=(-2, -1))
        s = np.sin(self.k * self.y)
        return (ux * s).mean(axis=-2).sum(axis=-1) / (s * s).sum()


def velocity(f: np.ndarray, flow: Flow) -> np.ndarray:
    """fp64 u_x of shifted int36 populations f (9, ..., n), including F / 2."""
    F = flow.force()
    F = np.full(flow.n, F) if np.ndim(F) == 0 else np.asarray(F).reshape(-1)
    return (np.tensordot(CX, f, axes=1) + 36 * F / 2) / (36 + f.sum(axis=0))


@dataclass
class Result:
    t: np.ndarray  # sample times
    q: np.ndarray  # (samples, replicas)
    unchanged: np.ndarray  # (samples,) fraction of populations unchanged in the last step before the sample
    fixed_at: int | None  # step at which an exact fixed point was reached (RNE), else None
    profile: np.ndarray  # (replicas, n) final x-averaged u_x


def initial(flow: Flow, cfg: Config, start: str, f_exact: np.ndarray | None, nx: int, replicas: int,
            dither: bool, seed: int):
    """Constructed solver with the requested initial state."""
    eps = get_format(cfg.precision).eps
    shape = (replicas, nx, flow.n)
    z = np.zeros(shape)
    if start == "rest" and dither:
        rng = np.random.default_rng(seed)
        ux, uy = (eps * flow.U * rng.standard_normal(shape) for _ in range(2))
        ux, uy = (v - v.mean(axis=(-2, -1), keepdims=True) for v in (ux, uy))
    else:
        ux = uy = z
    s = D2Q9(cfg, flow.nu, z + 1, ux, uy, force=flow.force(), walls=flow.walls)
    if start == "exact":
        pop = np.broadcast_to(f_exact[:, None, None, :], (9,) + shape)
        s.f = (sr_dither(pop, cfg.precision, seed) if dither else nearest(pop, cfg.precision)).astype(s.ar.dtype)
    return s


def run(flow: Flow, cfg: Config, steps: int, start: str = "rest", f_exact=None, nx: int = 1,
        replicas: int = 1, dither: bool = False, seed: int = 0, samples: int = 400) -> Result:
    s = initial(flow, cfg, start, f_exact, nx, replicas, dither, seed)
    fast = Fast(s)
    every = max(1, steps // samples)
    ts, qs, un = [0], [flow.measure(s.macroscopic()[1])], [0.0]
    fixed_at = None
    total = 9 * replicas * nx * flow.n
    while s.t < steps:
        n = min(every, steps - s.t)
        u = fast.step(n, stop_on_fixed=cfg.rounding == "rne" and cfg.storage is None)
        ts.append(s.t)
        qs.append(flow.measure(s.macroscopic()[1]))
        un.append(u[-1] / total)
        if len(u) < n:  # exact fixed point: nothing changes any more
            fixed_at = s.t
            while ts[-1] < steps:
                ts.append(min(ts[-1] + every, steps))
                qs.append(qs[-1])
                un.append(1.0)
            break
    _, ux, _ = s.macroscopic()
    return Result(np.array(ts, dtype=float), np.array(qs), np.array(un), fixed_at, ux.mean(axis=-2))


