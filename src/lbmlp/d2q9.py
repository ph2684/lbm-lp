"""Precision-generic periodic D2Q9 BGK solver.

Stored populations are ``F_i = S f_i`` with scale ``S = D * 2**s`` where
``D = 1`` for ``weights="rounded"`` and ``D = 36`` for ``weights="int36"``.
The equilibrium is

    F_eq_i = K_i * rho_hat * (1 + P_i),   P_i = 3 c.u + 4.5 (c.u)^2 - 1.5 u^2,

with ``rho_hat = R / D`` (``R = sum F``), ``u = J / R`` and weight
coefficients ``K_i = round(w_i)`` (rounded) or ``K_i = 36 w_i in {16, 4, 1}``
(exact).  Every multiplicative coefficient is then exact in the int36 mode;
the only non-exact constants left are 1/D and the relaxation rate, and 1/D is
applied by a correctly rounded division (no systematic bias).

With ``shift=True`` the solver stores ``G_i = F_i - K_i 2**s`` and works with
``dR = sum G`` directly (DDF shifting); the equilibrium becomes

    G_eq_i = K_i * (d_rho_hat + rho_hat * P_i).

Relaxation:  ``relax="omega"``: ``G* = G - omega~ (G - G_eq)``;
``relax="sigma"``: ``G* = G_eq + (sigma~ (G - G_eq) - (G - G_eq))`` with
``sigma = 2 - omega = 12 nu / (6 nu + 1)`` evaluated in fp64 and rounded once.

Body force (``force=F`` along x, Guo et al. 2002): the equilibrium velocity is
``u = (J + S F / 2) / R`` and the collision adds the source

    Q_i = p K_i 2**s F [3 (c_ix - u_x) + 9 (c_i.u) c_ix]

to the non-equilibrium part before it is added back to the large part.  The
prefactor ``p = 1 - omega/2 = sigma/2`` is formed from the stored rounded
coefficient: ``1 - omega~/2`` (``force_prefactor="omega"``, exact by Sterbenz)
or ``sigma~/2`` (``"sigma"``, exact); by default the form of ``relax``.

``walls=True`` puts half-way bounce-back walls below the first and above the
last row in y (pure copies, no arithmetic); x stays periodic.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .precision import Arith

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = [Fraction(4, 9)] + [Fraction(1, 9)] * 4 + [Fraction(1, 36)] * 4
W_INT36 = [16, 4, 4, 4, 4, 1, 1, 1, 1]
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]


@dataclass(frozen=True)
class Config:
    precision: str = "fp64"
    shift: bool = True
    relax: str = "sigma"  # "omega" | "sigma"
    weights: str = "int36"  # "rounded" | "int36"
    scale_exp: int = 0  # populations stored times 2**scale_exp
    rounding: str = "rne"  # "rne" | "sr" (stochastic rounding of every op)
    seed: int = 0
    coef_precision: str | None = None  # format the coefficients are rounded to (default: precision)
    force_prefactor: str | None = None  # "omega" | "sigma": form of 1 - omega/2 (default: relax)
    storage: str | None = None  # store populations in this (narrower) format after every step
    store_rounding: str | None = None  # "rne" | "sr" for the store (default: rounding)
    accum: str | None = None  # sum the moments in this (wider) format, RNE, then round
    sr_bits: int | None = None  # random bits per stochastic rounding (None: exact probabilities)

    @property
    def coef(self) -> str:
        return self.coef_precision or self.precision

    @property
    def D(self) -> int:
        return 36 if self.weights == "int36" else 1

    def label(self) -> str:
        return (f"{self.precision} shift={'on' if self.shift else 'off'} "
                f"{self.relax} {self.weights} {self.rounding}"
                + (f" s={self.scale_exp}" if self.scale_exp else "")
                + (f" coef={self.coef_precision}" if self.coef_precision else "")
                + (f" pref={self.force_prefactor}" if self.force_prefactor else "")
                + (f" store={self.storage}/{self.store_rounding or self.rounding}" if self.storage else "")
                + (f" accum={self.accum}" if self.accum else "")
                + (f" srbits={self.sr_bits}" if self.sr_bits else ""))

    @property
    def prefactor_form(self) -> str:
        return self.force_prefactor or self.relax


def relaxation_constants(nu: float) -> tuple[Fraction, Fraction]:
    """(omega, sigma) for kinematic viscosity ``nu`` in fp64 (as exact Fractions of the fp64 values)."""
    omega = 1.0 / (3.0 * nu + 0.5)
    sigma = 12.0 * nu / (6.0 * nu + 1.0)
    return Fraction(omega), Fraction(sigma)


def coefficient_values(cfg: Config, nu: float) -> dict:
    """The coefficients the kernel actually multiplies by, as exact Fractions."""
    ar = Arith(cfg.coef)
    if cfg.weights == "int36":
        K = [Fraction(k) for k in W_INT36]
    else:
        K = [Fraction(float(ar.const(w))) for w in W]
    omega, sigma = relaxation_constants(nu)
    if cfg.relax == "omega":
        omega_eff = Fraction(float(ar.const(omega)))
    else:
        omega_eff = 2 - Fraction(float(ar.const(sigma)))
    return {"K": K, "D": cfg.D, "omega_eff": omega_eff}


class D2Q9:
    """Fields have shape (..., nx, ny); leading axes are independent replicas."""

    def __init__(self, cfg: Config, nu: float, rho: np.ndarray, ux: np.ndarray, uy: np.ndarray,
                 force: float = 0.0, walls: bool = False):
        self.cfg = cfg
        self.ar = ar = Arith(cfg.precision, cfg.rounding, cfg.seed, cfg.sr_bits)
        # Store: populations are rounded to cfg.storage and held exactly in cfg.precision.
        self.store = (Arith(cfg.storage, cfg.store_rounding or cfg.rounding, cfg.seed + 7919, cfg.sr_bits)
                      if cfg.storage else None)
        self.nu = nu
        # Coefficients are rounded to cfg.coef and then held exactly in
        # cfg.precision (coef_precision must not be wider than precision).
        cf = Arith(cfg.coef)
        coef = lambda x: ar.dtype.type(cf.const(x))  # noqa: E731
        D = cfg.D
        two_s = Fraction(2) ** cfg.scale_exp
        if cfg.weights == "int36":
            self.K = [ar.const(k) for k in W_INT36]
        else:
            self.K = [coef(w) for w in W]
        omega, sigma = relaxation_constants(nu)
        self.omega = coef(omega)
        self.sigma = coef(sigma)
        self.D = ar.const(D)
        self.R_ref = ar.const(D * two_s)  # stored mass at rho = 1 (exact: 36 * 2**s)
        self.rho_ref = ar.const(two_s)
        self.c3 = ar.const(3)
        self.c45 = ar.const(Fraction(9, 2))
        self.c15 = ar.const(Fraction(3, 2))
        self.one = ar.const(1)
        self.cx = [ar.const(int(c)) for c in CX]
        self.cy = [ar.const(int(c)) for c in CY]
        self.walls = walls
        self.force = force
        self.has_force = bool(np.any(force))
        if self.has_force:
            # Constants formed once in the coefficient format (RNE), then held
            # exactly in the working format.  An array ``force`` (broadcastable
            # to (nx, ny), e.g. Kolmogorov flow) is rounded cell by cell.
            cr = Arith(cfg.coef)
            om, sg = (cr.dtype.type(x) for x in (self.omega, self.sigma))
            half = cr.const(Fraction(1, 2))
            if cfg.prefactor_form == "omega":
                p = cr.sub(cr.const(1), cr.mul(half, om))
            else:
                p = cr.mul(half, sg)
            self.prefactor = ar.dtype.type(p)
            if np.ndim(force):
                Fs = np.asarray(force, dtype=np.float64)

                def per_cell(g, dt):
                    return np.array([g(Fraction(float(v))) for v in Fs.ravel()], dtype=dt).reshape(Fs.shape)

                A = cr.mul(p, per_cell(lambda x: cr.const(x * two_s), cr.dtype))
                self.F_half = per_cell(lambda x: coef(x * D * two_s / 2), ar.dtype)
                self.KA = [cr.mul(cr.dtype.type(k), A).astype(ar.dtype) for k in self.K]
            else:
                A = cr.mul(p, cr.const(Fraction(force) * two_s))
                self.F_half = coef(Fraction(force) * D * two_s / 2)  # S F / 2
                self.KA = [ar.dtype.type(cr.mul(cr.dtype.type(k), A)) for k in self.K]
            self.c9 = ar.const(9)
        # Initial state: exact equilibrium (fp64, exact weights), rounded once.
        S = float(D * two_s)
        cx = CX.reshape((9,) + (1,) * ux.ndim)
        cy = CY.reshape((9,) + (1,) * ux.ndim)
        cu = cx * ux + cy * uy
        usq = ux * ux + uy * uy
        P = 3 * cu + 4.5 * cu * cu - 1.5 * usq
        w = np.array([float(x) for x in W]).reshape((9,) + (1,) * ux.ndim)
        if cfg.shift:
            pop = S * w * ((rho - 1.0) + rho * P)
        else:
            pop = S * w * rho * (1.0 + P)
        self.f = ar.asarray(pop)
        if self.store:
            self.f = self.store.asarray(pop).astype(ar.dtype)
        self.t = 0

    # -- moments, summed sequentially over directions 0..8 -------------------
    def _moments(self):
        ar, f = self.ar, self.f
        if self.cfg.accum:  # wide accumulator, result rounded once to the working format
            acc = Arith(self.cfg.accum)
            f = f.astype(acc.dtype)
            m = f[0]
            for i in range(1, 9):
                m = acc.add(m, f[i])
            jx = jy = None
            for c, name in ((CX, "x"), (CY, "y")):
                s = None
                for i in range(1, 9):
                    if c[i]:
                        s = f[i] if s is None else (acc.add(s, f[i]) if c[i] > 0 else acc.sub(s, f[i]))
                if name == "x":
                    jx = s
                else:
                    jy = s
            return ar.round(m).astype(ar.dtype), ar.round(jx).astype(ar.dtype), ar.round(jy).astype(ar.dtype)
        m = f[0]
        for i in range(1, 9):
            m = ar.add(m, f[i])

        def first_moment(c):
            # Directions with c_i = 0 are skipped (adding 0 is exact); the
            # first nonzero c_i is +1 for both components with this ordering.
            acc = None
            for i in range(1, 9):
                if c[i] == 0:
                    continue
                if acc is None:
                    assert c[i] > 0
                    acc = f[i]
                else:
                    acc = ar.add(acc, f[i]) if c[i] > 0 else ar.sub(acc, f[i])
            return acc

        return m, first_moment(CX), first_moment(CY)

    def _equilibrium(self, m, jx, jy):
        """Return (G_eq or F_eq) stacked over directions."""
        ar, cfg = self.ar, self.cfg
        if cfg.shift:
            R = ar.add(self.R_ref, m)
            if cfg.D == 1:
                drho = m
                rho = R
            else:
                drho = ar.div(m, self.D)
                rho = ar.div(R, self.D)
        else:
            R = m
            rho = R if cfg.D == 1 else ar.div(R, self.D)
        ux = ar.div(jx, R)
        uy = ar.div(jy, R)
        usq = ar.add(ar.mul(ux, ux), ar.mul(uy, uy))
        b = ar.mul(self.c15, usq)
        out = np.empty_like(self.f)
        self._cu = cus = [None] * 9
        self._ux = ux
        for i in range(9):
            # c.u with c in {-1,0,1}: products are exact, adding 0 is exact.
            if CX[i] == 0:
                cu = ar.mul(self.cy[i], uy)
            elif CY[i] == 0:
                cu = ar.mul(self.cx[i], ux)
            else:
                cu = ar.add(ar.mul(self.cx[i], ux), ar.mul(self.cy[i], uy))
            cus[i] = cu
            a = ar.add(ar.mul(self.c45, cu), self.c3)
            a = ar.mul(a, cu)
            P = ar.sub(a, b)  # 3cu + 4.5cu^2 - 1.5u^2
            if cfg.shift:
                out[i] = ar.mul(self.K[i], ar.add(drho, ar.mul(rho, P)))
            else:
                Kr = ar.mul(self.K[i], rho)
                out[i] = ar.add(Kr, ar.mul(Kr, P))
        return out

    def _source(self):
        """Guo source Q_i (stored units) from the last equilibrium's velocity."""
        ar, ux = self.ar, self._ux
        out = np.empty_like(self.f)
        for i in range(9):
            if CX[i] == 0:  # -3 u_x
                out[i] = np.negative(ar.mul(self.KA[i], ar.mul(self.c3, ux)))
                continue
            a = ar.sub(self.one, ux) if CX[i] > 0 else ar.add(self.one, ux)  # |c_ix - u_x|
            t = ar.add(ar.mul(self.c3, a), ar.mul(self.c9, self._cu[i]))  # 3|c_x - u_x| + 9 (c.u) c_x
            q = ar.mul(self.KA[i], t)
            out[i] = q if CX[i] > 0 else np.negative(q)
        return out

    def step(self, n: int = 1):
        ar = self.ar
        for _ in range(n):
            m, jx, jy = self._moments()
            if self.has_force:
                jx = ar.add(jx, self.F_half)
            feq = self._equilibrium(m, jx, jy)
            neq = ar.sub(self.f, feq)
            if self.has_force:
                Q = self._source()
                if self.cfg.relax == "omega":
                    post = ar.sub(self.f, ar.sub(ar.mul(self.omega, neq), Q))
                else:
                    post = ar.add(feq, ar.add(ar.sub(ar.mul(self.sigma, neq), neq), Q))
            elif self.cfg.relax == "omega":
                post = ar.sub(self.f, ar.mul(self.omega, neq))
            else:
                post = ar.add(feq, ar.sub(ar.mul(self.sigma, neq), neq))
            if self.walls:  # populations leaving through a wall, before streaming
                top = {i: post[i][..., -1].copy() for i in range(9) if CY[i] > 0}
                bot = {i: post[i][..., 0].copy() for i in range(9) if CY[i] < 0}
            for i in range(9):  # streaming (exact)
                post[i] = np.roll(post[i], (int(CX[i]), int(CY[i])), axis=(-2, -1))
            if self.walls:  # half-way bounce-back: reflect into the opposite direction
                for i, v in top.items():
                    post[OPP[i]][..., -1] = v
                for i, v in bot.items():
                    post[OPP[i]][..., 0] = v
            if self.store:
                post = self.store.round(post).astype(ar.dtype)
            self.f = post
            self.t += 1

    # -- diagnostics in fp64 ---------------------------------------------------
    def macroscopic(self):
        """(R/R_ref, ux, uy) evaluated in fp64 from the stored populations."""
        f = self.f.astype(np.float64)
        m = f.sum(axis=0)
        jx = np.tensordot(CX, f, axes=1)
        jy = np.tensordot(CY, f, axes=1)
        R_ref = float(self.R_ref)
        R = R_ref + m if self.cfg.shift else m
        if self.has_force:
            jx = jx + float(self.cfg.D * 2.0 ** self.cfg.scale_exp) * np.asarray(self.force, dtype=np.float64) / 2
        return R / R_ref, jx / R, jy / R
