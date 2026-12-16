"""Periodic benchmark flows and decay-rate measurement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .d2q9 import D2Q9, Config


@dataclass(frozen=True)
class Case:
    name: str  # "shear" | "tgv"
    n: int = 32
    u0: float = 0.01
    nx: int | None = None  # cells along x (shear wave only; default n)

    @property
    def k(self) -> float:
        return 2.0 * np.pi / self.n

    @property
    def kvec(self) -> tuple[float, float]:
        return (0.0, self.k) if self.name == "shear" else (self.k, self.k)

    def fields(self, replicas: int = 1):
        """Initial fields of shape (replicas, n, n), indexed [r, x, y].

        Replica r is shifted by a sub-cell phase r / replicas (in cells), so
        that replicas see different rounding patterns of the same flow."""
        if self.nx is not None and self.name != "shear":
            raise ValueError("nx applies to the x-invariant shear wave only")
        X, Y = np.meshgrid(np.arange(self.nx or self.n), np.arange(self.n), indexing="ij")
        shift = (np.arange(replicas) / replicas)[:, None, None]
        X, Y = X[None] + shift, Y[None] + shift
        k, U = self.k, self.u0
        if self.name == "shear":
            ux = U * np.sin(k * Y)
            uy = np.zeros_like(ux)
            rho = np.ones_like(ux)
            modes = (np.sin(k * Y), np.zeros_like(ux))
        elif self.name == "tgv":
            ux = -U * np.cos(k * X) * np.sin(k * Y)
            uy = U * np.sin(k * X) * np.cos(k * Y)
            rho = 1.0 - 0.75 * U * U * (np.cos(2 * k * X) + np.cos(2 * k * Y))
            modes = (-np.cos(k * X) * np.sin(k * Y), np.sin(k * X) * np.cos(k * Y))
        else:
            raise ValueError(self.name)
        return rho, ux, uy, modes


def amplitude(solver: D2Q9, modes) -> np.ndarray:
    """Velocity amplitude of the initial mode, per replica."""
    _, ux, uy = solver.macroscopic()
    mx, my = modes
    ax = (-2, -1)
    return (ux * mx + uy * my).sum(axis=ax) / (mx * mx + my * my).sum(axis=ax)


@dataclass
class Measurement:
    lams: np.ndarray  # fitted per-step decay rate of the velocity amplitude, per replica
    t: np.ndarray
    amp: np.ndarray  # (samples, replicas)

    @property
    def lam(self) -> float:
        return float(np.mean(self.lams))

    @property
    def lam_err(self) -> float:
        """Standard error of the replica mean (nan for one replica)."""
        n = len(self.lams)
        return float(np.std(self.lams, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")


def measure_decay(case: Case, cfg: Config, nu: float, steps: int, replicas: int = 1,
                  samples: int = 50, skip_frac: float = 0.2) -> Measurement:
    """Run and fit ln A(t) = a - lambda t over t >= skip_frac * steps, per replica."""
    rho, ux, uy, modes = case.fields(replicas)
    s = D2Q9(cfg, nu, rho, ux, uy)
    every = max(1, steps // samples)
    ts, amps = [0], [amplitude(s, modes)]
    while s.t < steps:
        s.step(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(amplitude(s, modes))
    t = np.array(ts, dtype=float)
    a = np.array(amps)
    sel = t >= skip_frac * steps
    lams = np.full(replicas, np.nan)
    for r in range(replicas):
        ar = a[sel, r]
        if np.all(np.isfinite(ar)) and np.all(ar > 0):
            lams[r] = -np.polyfit(t[sel], np.log(ar), 1)[0]
    return Measurement(lams, t, a)
