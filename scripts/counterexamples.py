"""Counterexamples to the claim 'in the LBM, unlike in FD, the kinetic relaxation enters the round-off error'.

    uv run python scripts/counterexamples.py selftest
    uv run python scripts/counterexamples.py predict --test A [--jobs 4]   # -> results/counterexamples_pred_A.json
    uv run python scripts/counterexamples.py estimate --test A             # core-hour estimate
    uv run python scripts/counterexamples.py run --test A [--jobs 4] [--raw DIR]   # -> DIR/counterexamples_runs.jsonl
    uv run python scripts/counterexamples.py compact [--raw DIR]           # -> results/counterexamples_runs.jsonl.gz
    uv run python scripts/counterexamples.py analyse --test A              # -> results/counterexamples_A.{md,json}
    uv run --with matplotlib python scripts/counterexamples.py figure --test A

Registered design and criteria: ``notes/counterexamples-prereg.md``.  Kernels are the existing ones:

* LBM column: ``theory_lab.run_col`` (BGK sigma form, Horner / split / linear equilibrium, TRT via ``sigma_m``), with
  its new ``sr`` switch (default RNE path unchanged); initial state = exact fp64 equilibrium of arbitrary fields
  (``lbmlp.d2q9.D2Q9``), dithered per replica (``lbmlp.steady.dither``), as ``second_var_runs.build``.
* LBM 2D: ``lbmlp.fast`` (``Fast``) on an N x N grid, same initial-state construction.
* FTCS: ``ftcs_control._ftcs`` (modes 0 = a, 2 = d of ``results/ftcs_control``; new modes 3 = w, the non-delta weighted
  form u' = fl(fl(c0 u) + fl(nu fl(u[+1] + u[-1]))), c0 = fl(1 - 2 nu); 4 = s6, the integer-scaled moment form at
  nu = 1/6, u' = fl(fl(fl(4 u + u[-1]) + u[+1]) / 6)).
* D1Q3 (new, here): BGK diffusion with three integer-scaled populations K = (24, 6, 6), sigma form, the linear
  analogue of the x-odd shear sector of D2Q9; at omega = 1 it is the 1:4:1 update written with populations.

Estimators are those of ``sr_law.py``: every replica has an fp64 companion (the same stored coefficients) started from
the identical dithered state; beta = window-fit rate over [0.2, 1] decay times / companion rate - 1.  RtN thresholds:
chi50 of the logistic fit of beta against ln chi over a dense N scan at fixed rates (``ftcs_fine.chi50``, the
``intmap_band`` estimator), run and replica bootstrap.  SR prediction: the per-step kick covariance sampled from
single steps (``sr_law.sample_kicks`` procedure) projected on the measured mode, then the random-walk window formula
of ``sr_law.predict_point``.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.fast import _FMT, Fast, _round  # noqa: E402
from lbmlp.precision import Arith  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

import ftcs_control as fc  # noqa: E402
import sr_law as sl  # noqa: E402
from theory_lab import run_col  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24}
F64 = _FMT["fp64"]
PRECS = ("fp16", "bf16")
U_DEF = 0.01
SPD = sl.SPD
WIN = sl.WIN
LAMTS = sl.LAMTS
LAMTS_EARLY = (0.0, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 1.0)  # test F: the fast mode lives early
MDRAW = 512
TAG = "CX"


def kn_of(om):
    return 1.0 / om - 0.5


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def om_of_nu(nu):
    return 1.0 / (3.0 * nu + 0.5)


def kh2(n):
    return 4.0 * math.sin(math.pi / n) ** 2


def seed_of(s):
    return zlib.crc32(s.encode())


# --- D1Q3 kernel ------------------------------------------------------------------------------------------------

K3 = np.array([24.0, 6.0, 6.0])  # rest, +1, -1 (integer-scaled weights 2/3, 1/6, 1/6 times 36)


@nb.njit(cache=True, error_model="numpy")
def _d1q3(f, g, nsteps, fm, sr, st, sigma):
    """f, g (3, R, N): D1Q3 BGK diffusion, every operation rounded; m = fl(fl(f0 + f+) + f-), u = fl(m / 36),
    feq_i = fl(K_i u), neq = fl(f - feq), v = fl(fl(sigma neq) - neq), post = fl(feq + v); f+ streams +1, f- -1."""
    nR, N = f.shape[1], f.shape[2]
    for t in range(nsteps):
        for r in range(nR):
            for y in range(N):
                f0, fp, fq = f[0, r, y], f[1, r, y], f[2, r, y]
                m = _round(_round(f0 + fp, fm, sr, st) + fq, fm, sr, st)
                u = _round(m / 36.0, fm, sr, st)
                for i in range(3):
                    fe = _round(K3[i] * u, fm, sr, st)
                    fi = f0 if i == 0 else (fp if i == 1 else fq)
                    ne = _round(fi - fe, fm, sr, st)
                    v = _round(_round(sigma * ne, fm, sr, st) - ne, fm, sr, st)
                    v = _round(fe + v, fm, sr, st)
                    yy = y if i == 0 else ((y + 1) % N if i == 1 else (y - 1) % N)
                    g[i, r, yy] = v
        for i in range(3):
            for r in range(nR):
                for y in range(N):
                    f[i, r, y] = g[i, r, y]
    return nsteps


# --- runners --------------------------------------------------------------------------------------------------------
#
# A runner holds the state f of R replicas, steps it (rounding fixed at construction), and returns the measured
# amplitude of the tracked mode per replica.  ``companion()`` returns a copy that steps in fp64 with the same stored
# coefficients (the sr_law estimator).

class Runner:
    lam = None  # analytic decay rate per step (sets the window and the sampling)
    n = None

    def companion(self):
        c = copy.deepcopy(self)
        c.fm, c.sr = F64, 0
        return c


def _fields_col(n, U, reps, extra):
    """(rho, ux, uy, mode) of a column (R, 1, n): u_x = U0x + U sin(k y) + U2 sin(m k y), u_y = U0y, rho = rho0."""
    y = np.arange(n)
    k = 2 * math.pi / n
    mode = np.sin(k * y)
    ux = U * mode + extra.get("U0x", 0.0)
    m2 = extra.get("m2")
    if m2:
        ux = ux + extra["U2"] * np.sin(m2 * k * y)
    sh = (reps, 1, n)
    ux = np.broadcast_to(ux, sh).copy()
    uy = np.full(sh, extra.get("U0y", 0.0))
    rho = np.full(sh, extra.get("rho0", 1.0))
    return rho, ux, uy, mode


class LCol(Runner):
    """D2Q9 column, ``theory_lab.run_col``.  variant: horner, split, linear; om_m: TRT odd rate (None: BGK);
    extra: background / second mode (``_fields_col``); init: dither | exact | rne."""

    def __init__(self, prec, n, om, U, reps, rounding, variant="horner", om_m=None, extra=None, salt="",
                 init="dither"):
        extra = extra or {}
        self.prec, self.n, self.om, self.U, self.reps = prec, n, om, U, reps
        self.nu = nu_of(om)
        self.seed = seed_of(f"{TAG}|col|{prec}|{n}|{om!r}|{U!r}|{reps}|{variant}|{om_m}|{sorted(extra.items())}|{salt}")
        rho, ux, uy, self.mode = _fields_col(n, U, reps, extra)
        cfgp = "fp64" if prec == "fp64" else prec
        s = D2Q9(Config(cfgp, True, "sigma", "int36", 0, "rne", seed=self.seed), self.nu, rho, ux, uy)
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, rho, ux, uy).f.astype(np.float64)
        if init == "dither" and prec != "fp64":
            f = dither(ex, prec, self.seed)
        elif init == "rne":
            f = s.f.astype(np.float64)
        else:
            f = ex
        self.f = np.ascontiguousarray(f[:, :, 0, :])
        self.g = np.empty_like(self.f)
        self.fm = F64 if rounding == "fp64" else _FMT[prec]
        self.sr = {"sr": 1, "rz": 2}.get(rounding, 0)
        self.K = np.array([float(k) for k in s.K])
        self.sigma = float(s.sigma)
        self.sigma_m = float(s.ar.const(2.0 - om_m)) if om_m is not None else -1.0
        lin = variant == "linear"
        self.c45 = 0.0 if lin else float(s.c45)
        self.c15 = 0.0 if lin else float(s.c15)
        self.qmode = 3 if variant == "split" else 0
        self.st = np.array([(self.seed * 1000003 + 12345 + 7 * self.sr) % 2**64], dtype=np.uint64)
        self.lam = self.nu * (2 * math.pi / n) ** 2
        self.absamp = extra.get("U0y", 0.0) != 0.0
        self.t = 0

    def step(self, k):
        if k > 0:
            run_col(self.f, self.g, k, self.fm, self.K, self.sigma, self.sigma_m, 0.0, self.c45, self.c15, 36.0,
                    self.st, 0.0, False, True, False, self.qmode, F64, False, False, self.sr)
            self.t += k

    def amp(self, f=None):
        G = self.f if f is None else f
        m = G.sum(axis=0)
        ux = (G[1] - G[3] + G[5] - G[6] - G[7] + G[8]) / (36.0 + m)
        a = (ux * self.mode).sum(-1) / (self.mode**2).sum()
        if self.absamp:
            c = np.cos(2 * math.pi * np.arange(self.n) / self.n)
            b = (ux * c).sum(-1) / (c**2).sum()
            return np.sqrt(a * a + b * b)
        return a

    def odd(self, G):
        return sl.odd(G)

    def kernel_one(self, F, sr, fm):
        st = self._kst
        run_col(F, np.empty_like(F), 1, fm, self.K, self.sigma, self.sigma_m, 0.0, self.c45, self.c15, 36.0, st,
                0.0, False, True, False, self.qmode, F64, False, False, sr)

    def model(self):
        if self.sigma_m < 0:
            return sl.Model(self.n, self.sigma)
        return sl.Model(self.n, self.sigma, C=trt_C(2 - self.sigma, 2 - self.sigma_m))


def trt_C(om_p, om_m):
    """x-odd sector (a0, a+, a-) TRT collision: post = feq + (1 - om+) P_s neq + (1 - om-) P_a neq, neq = (I - e 1^T) a,
    P_s the projector on Pi_xy = a+ - a- (the only symmetric part of the x-odd sector)."""
    e = np.array([2 / 3, 1 / 6, 1 / 6])
    Ps = np.array([[0, 0, 0], [0, 0.5, -0.5], [0, -0.5, 0.5]])
    Pa = np.eye(3) - Ps
    E = np.outer(e, np.ones(3))
    return E + (1 - om_p) * Ps @ (np.eye(3) - E) + (1 - om_m) * Pa @ (np.eye(3) - E)


class D3Col(Runner):
    """D1Q3 diffusion column (``_d1q3``); u = sum f / 36, mode sin(k y)."""

    def __init__(self, prec, n, om, U, reps, rounding, salt="", init="dither"):
        self.prec, self.n, self.om, self.U, self.reps = prec, n, om, U, reps
        self.nu = nu_of(om)
        self.seed = seed_of(f"{TAG}|d1q3|{prec}|{n}|{om!r}|{U!r}|{reps}|{salt}")
        y = np.arange(n)
        self.mode = np.sin(2 * math.pi * y / n)
        ex = np.ascontiguousarray(np.broadcast_to(K3[:, None, None] * U * self.mode[None, None, :], (3, reps, n)))
        self.f = np.ascontiguousarray(dither(ex.copy(), prec, self.seed) if init == "dither" and prec != "fp64"
                                      else ex.copy())
        self.g = np.empty_like(self.f)
        self.fm = F64 if rounding == "fp64" else _FMT[prec]
        self.sr = {"sr": 1, "rz": 2}.get(rounding, 0)
        ar = Arith(prec)
        self.sigma = float(ar.const(2.0 - om))
        self.st = np.array([(self.seed * 1000003 + 12345 + 7 * self.sr) % 2**64], dtype=np.uint64)
        self.lam = self.nu * (2 * math.pi / n) ** 2
        self.t = 0

    def step(self, k):
        if k > 0:
            _d1q3(self.f, self.g, k, self.fm, self.sr, self.st, self.sigma)
            self.t += k

    def amp(self, f=None):
        G = self.f if f is None else f
        return ((G.sum(0) / 36.0) * self.mode).sum(-1) / (self.mode**2).sum()

    def odd(self, G):
        return G

    def kernel_one(self, F, sr, fm):
        _d1q3(F, np.empty_like(F), 1, fm, sr, self._kst, self.sigma)

    def model(self):
        return sl.Model(self.n, self.sigma)


FTCS_MODE = {"ftcs_a": 0, "ftcs_d": 2, "ftcs_w": 3, "ftcs_s6": 4}


class FCol(Runner):
    """FTCS column, ``ftcs_control._ftcs`` (u (R, 1, n)), nu rounded once to the format; chi uses k_h^2."""

    def __init__(self, prec, n, nu, U, reps, rounding, scheme="ftcs_d", salt="", init="dither"):
        self.prec, self.n, self.U, self.reps, self.scheme = prec, n, U, reps, scheme
        self.nu = nu
        self.seed = seed_of(f"{TAG}|ftcs|{scheme}|{prec}|{n}|{nu!r}|{U!r}|{reps}|{salt}")
        y = np.arange(n)
        self.mode = np.sin(2 * math.pi * y / n)
        ex = np.ascontiguousarray(np.broadcast_to(U * self.mode, (reps, 1, n)))
        self.f = np.ascontiguousarray(dither(ex.copy(), prec, self.seed) if init == "dither" and prec != "fp64"
                                      else ex.copy())
        self.g = np.empty_like(self.f)
        self.fm = F64 if rounding == "fp64" else _FMT[prec]
        self.sr = {"sr": 1, "rz": 2}.get(rounding, 0)
        self.nu_used = nu if prec == "fp64" else float(Arith(prec).const(nu))
        self.mcode = FTCS_MODE[scheme]
        # w: c0 = 1 - 2 nu is a stored coefficient, rounded once in the format (also for the fp64 companion)
        c0 = 1.0 - 2.0 * self.nu_used
        self.c0 = c0 if prec == "fp64" else float(Arith(prec).const(c0))
        self.st = np.array([(self.seed * 1000003 + 12345 + 7 * self.sr) % 2**64], dtype=np.uint64)
        self.a = (self.c0 if self.mcode == 3 else 1.0 - 2.0 * self.nu_used) + self.nu_used * (2.0 - kh2(n))
        self.lam = -math.log(1.0 - nu * kh2(n))
        self.t = 0

    def step(self, k):
        if k > 0:
            fc._ftcs(self.f, self.g, k, self.fm, self.sr, self.st, self.nu_used, self.mcode, False, self.c0)
            self.t += k

    def kernel_one(self, F, sr, fm):
        fc._ftcs(F, np.empty_like(F), 1, fm, sr, self._kst, self.nu_used, self.mcode, False, self.c0)

    def amp(self, f=None):
        G = self.f if f is None else f
        return (G[:, 0, :] * self.mode).sum(-1) / (self.mode**2).sum()


class L2D(Runner):
    """D2Q9 on N x N (``lbmlp.fast``): plane shear wave with wave vector (kx, ky) 2 pi / N and velocity perpendicular
    to it, u = U e_perp sin(k . x); every node dithered independently."""

    def __init__(self, prec, n, om, U, reps, rounding, kvec=(0, 1), salt="", init="dither"):
        self.prec, self.n, self.om, self.U, self.reps, self.kvec = prec, n, om, U, reps, tuple(kvec)
        self.nu = nu_of(om)
        self.seed = seed_of(f"{TAG}|2d|{prec}|{n}|{om!r}|{U!r}|{reps}|{kvec}|{salt}")
        kx, ky = kvec
        X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        ph = 2 * math.pi * (kx * X + ky * Y) / n
        self.mode = np.sin(ph)
        nrm = math.hypot(kx, ky)
        self.ep = (ky / nrm, -kx / nrm)  # perpendicular to k: (0, 1) -> u along +x
        sh = (reps, n, n)
        ux = np.broadcast_to(U * self.ep[0] * self.mode, sh).copy()
        uy = np.broadcast_to(U * self.ep[1] * self.mode, sh).copy()
        rho = np.ones(sh)
        s = D2Q9(Config(prec, True, "sigma", "int36", 0, rounding if rounding != "fp64" else "rne",
                        seed=self.seed), self.nu, rho, ux, uy)
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, rho, ux, uy).f.astype(np.float64)
        if init == "dither":
            s.f = dither(ex, prec, self.seed).astype(s.ar.dtype)
        self.fast = Fast(s)
        if rounding == "fp64":
            self._to64(self.fast)
        self.lam = self.nu * (2 * math.pi / n) ** 2 * (kx * kx + ky * ky)
        self.t = 0

    @staticmethod
    def _to64(fa):
        fa.fmt, fa.sr, fa.mom_sr, fa.acc, fa.sto, fa.sto_sr = F64, 0, 0, F64, F64, 0

    @property
    def f(self):
        return self.fast.f

    def companion(self):
        c = copy.deepcopy(self)
        self._to64(c.fast)
        return c

    def step(self, k):
        if k > 0:
            fa = self.fast
            D, K, omega, sigma, R_ref = fa.args
            from lbmlp.fast import _run
            unchanged = np.zeros(k, dtype=np.int64)
            _run(fa.f, fa.g, k, fa.fmt, fa.sr, fa.acc, fa.mom_sr, fa.sto, fa.sto_sr, True, D, K, omega, sigma, R_ref,
                 False, fa.F_half, fa.KA, False, False, unchanged, fa.st, float(fa.s.c45), float(fa.s.c15))
            self.t += k

    def amp(self, f=None):
        G = self.f if f is None else f
        m = G.sum(axis=0)
        jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
        jy = G[2] - G[4] + G[5] + G[6] - G[7] - G[8]
        up = (jx * self.ep[0] + jy * self.ep[1]) / (36.0 + m)
        return (up * self.mode).sum((-2, -1)) / (self.mode**2).sum()


# --- test R: the column wave rotated or reflected, same kernel (lbmlp.fast) and the same index order of every sum --

ROT = (0, 2, 3, 4, 1, 6, 7, 8, 5)   # c_sigma(j) = R c_j, R: (x, y) -> (-y, x)
REF = (0, 1, 4, 3, 2, 8, 7, 6, 5)   # c_rho(j) = M c_j, M: (x, y) -> (x, -y)


def tf_forward(Fc, tf):
    """Column layout (9, R, 1, n) -> layout of the transformed wave (rot: (9, R, n, 1); ref: (9, R, 1, n))."""
    if tf == "col":
        return Fc.copy()
    n = Fc.shape[-1]
    y = np.arange(n)
    if tf == "rot":
        out = np.empty((9, Fc.shape[1], n, 1))
        for j in range(9):
            out[ROT[j], :, (-y) % n, 0] = Fc[j, :, 0, :].T
        return out
    out = np.empty_like(Fc)
    for j in range(9):
        out[REF[j], :, 0, (-y) % n] = Fc[j, :, 0, :].T
    return out


def tf_backward(F, tf):
    if tf == "col":
        return F
    if tf == "rot":
        n = F.shape[2]
        y = np.arange(n)
        out = np.empty((9, F.shape[1], 1, n))
        for j in range(9):
            out[j, :, 0, :] = F[ROT[j], :, (-y) % n, 0].T
        return out
    n = F.shape[-1]
    y = np.arange(n)
    out = np.empty_like(F)
    for j in range(9):
        out[j, :, 0, :] = F[REF[j], :, 0, (-y) % n].T
    return out


class TCol(Runner):
    """The column shear wave u_x(y) (tf = col), rotated by 90 degrees to u_y(x) on NX = N, NY = 1 (rot), or reflected
    y -> -y (ref).  All three are stepped by ``lbmlp.fast._run`` (the same code path and the same index order of every
    sum); they start from the same dithered column state, mapped exactly (populations relabelled, nodes moved), so a
    paired difference is the order of operations alone.  ``ordered`` (rot only): step in the rotated index order, i.e.
    map back, step the column, map forward (test R4).  The amplitude is measured after mapping back to the column."""

    def __init__(self, prec, n, om, U, reps, rounding, tf="col", salt="", init="dither", ordered=False):
        self.prec, self.n, self.om, self.U, self.reps, self.tf, self.ordered = prec, n, om, U, reps, tf, ordered
        self.nu = nu_of(om)
        self.seed = seed_of(f"{TAG}|tcol|{prec}|{n}|{om!r}|{U!r}|{reps}|{salt}")  # independent of tf: paired states
        rho, ux, uy, self.mode = _fields_col(n, U, reps, {})
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, rho, ux, uy).f.astype(np.float64)
        Fc = dither(ex, prec, self.seed) if init == "dither" and prec != "fp64" else ex
        F = tf_forward(np.ascontiguousarray(Fc), tf)
        shp = F.shape[2:]
        z = np.zeros((reps,) + shp)
        rr = rounding if rounding in ("sr", "rz") else "rne"
        cp = "fp16" if prec == "fp64" else prec
        s = D2Q9(Config(cp, True, "sigma", "int36", 0, rr, seed=self.seed), self.nu, z + 1.0, z, z)
        self.fast = Fast(s)
        self.fast.f = np.ascontiguousarray(F)
        self.fast.g = np.empty_like(self.fast.f)
        if rounding == "fp64" or prec == "fp64":
            L2D._to64(self.fast)
        self.sigma = float(s.sigma)
        self.lam = self.nu * (2 * math.pi / n) ** 2
        self.t = 0

    @property
    def f(self):
        return self.fast.f

    def companion(self):
        c = copy.deepcopy(self)
        L2D._to64(c.fast)
        return c

    def _run(self, F, k, fmt, sr, st):
        from lbmlp.fast import _run
        fa = self.fast
        D, K, omega, sigma, R_ref = fa.args
        nx, ny = F.shape[2], F.shape[3]
        z2, z9 = np.zeros((nx, ny)), np.zeros((9, nx, ny))
        _run(F, np.empty_like(F), k, fmt, sr, F64, sr, F64, sr, True, D, K, omega, sigma, R_ref, False, z2, z9,
             False, False, np.zeros(k, dtype=np.int64), st, float(fa.s.c45), float(fa.s.c15))

    def step(self, k):
        if k > 0:
            fa = self.fast
            if self.ordered:
                Fc = np.ascontiguousarray(tf_backward(fa.f, self.tf))
                self._run(Fc, k, fa.fmt, fa.sr, fa.st)
                fa.f = np.ascontiguousarray(tf_forward(Fc, self.tf))
            else:
                self._run(fa.f, k, fa.fmt, fa.sr, fa.st)
            self.t += k

    def amp(self, f=None):
        G = tf_backward(self.f if f is None else f, self.tf)[:, :, 0, :]
        m = G.sum(axis=0)
        ux = (G[1] - G[3] + G[5] - G[6] - G[7] + G[8]) / (36.0 + m)
        return (ux * self.mode).sum(-1) / (self.mode**2).sum()

    def odd(self, G):
        return sl.odd(tf_backward(G, self.tf)[:, :, 0, :])

    def kernel_one(self, F, sr, fm):
        self._run(F, 1, fm, sr, self._kst)

    def model(self):
        return sl.Model(self.n, self.sigma)


# --- measurement (the sr_law estimator) -------------------------------------------------------------------------

def measure(a, ne=1.0, extra_t=()):
    """Step the runner and its fp64 companion from the identical state; beta per replica over [0.2, 1] decay times
    (sr_law._rates on the measured amplitude), dA at one decay time; with ``ne`` > 1 also the first-passage estimator
    of ``rz_scan`` (beta_1 = t64 / t - 1, the passage of A / A(0) through e^-1)."""
    b = a.companion()
    assert np.array_equal(a.f, b.f)
    lam = a.lam
    steps = math.ceil(ne / lam)
    every = max(1, int(1 / (lam * SPD)))
    marks = sorted(set(range(0, steps + 1, every)) | {steps})
    ts, A, B = [], [], []
    for m in marks:
        a.step(m - a.t)
        b.step(m - b.t)
        ts.append(m)
        A.append(a.amp())
        B.append(b.amp())
    t = np.array(ts, float)
    A, B = np.array(A), np.array(B)
    r, r64 = sl._rates(t, A, lam), sl._rates(t, B, lam)
    i1 = int(np.argmin(np.abs(lam * t - 1.0)))
    out = {"beta": sl._f(r / r64 - 1), "r64": sl._f(r64), "dA_1": sl._f(A[i1] / B[i1] - 1), "steps": steps}
    if ne > 1.0:
        from rz_scan import passage
        tp, tp64 = passage(t, A, 1.0), passage(t, B, 1.0)
        out["beta_1"] = sl._f(tp64 / tp - 1)
    return out


# --- SR prediction: sampled kicks, projected on the measured mode -----------------------------------------------

def sample_q(make, prec, lamts=LAMTS, M=MDRAW, functional=None, phase_avg=False):
    """Per-step variance q of the relative amplitude kick at snapshots ``lamts`` (decay times).

    ``make(rounding, init, reps)`` builds the runner; the state at each snapshot is the fp64 trajectory from the exact
    initial state, rounded to ``prec`` by SR (a stored state); the kick is (one SR step) - (one fp64 step) from it,
    drawn M times; projected with the shear functional of the linear model (LBM, D1Q3: ``Model.shear_k`` on the
    post-streaming x-odd kick, divided by a) or exactly (FTCS: the sin projection, divided by the eigenvalue)."""
    c = make("fp64", "exact", 1)
    c._kst = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    if isinstance(c, FCol):
        ws, a, lam = None, c.a, -math.log(c.a)
    else:
        mdl = c.model()
        ws, a, lam = mdl.shear_k(), mdl.a, mdl.lam
        if phase_avg:
            W, V = mdl.shear_rows([1, c.n - 1])
            cosc = (V.sum(axis=1) / 36.0 * np.cos(2 * math.pi * np.arange(c.n) / c.n)).sum(-1) / \
                (np.cos(2 * math.pi * np.arange(c.n) / c.n) ** 2).sum()
            wc = np.einsum("m,mcy->cy", cosc, W).real
    out = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), prec, c.seed + c.t + 1)
        A = float(np.abs(c.amp(S)).ravel()[0])
        F = np.ascontiguousarray(np.repeat(S, M, axis=0 if ws is None else 1))
        c.kernel_one(F, 1, _FMT[prec])
        E = S.copy()
        c.kernel_one(E, 0, F64)
        kick = F - E
        if ws is None:
            d = (kick[:, 0, :] * c.mode).sum(-1) / (c.mode**2).sum()
            q = float(d.var(ddof=1)) / (a * A) ** 2
        else:
            o = c.odd(kick)  # (3, M, n)
            d = np.einsum("cy,cmy->m", ws, o)
            q = float(d.var(ddof=1)) / (a * A) ** 2
            if phase_avg:
                dc = np.einsum("cy,cmy->m", wc, o)
                q = 0.5 * (q + float(dc.var(ddof=1)) / (a * A) ** 2)
        out.append({"lamt": lt, "A": A, "q": q})
    return out, lam, a


def window_pred(snaps, lam_an, lam):
    """sr_law.predict_point: V(t) = sum_{s<t} q(s) (q interpolated between snapshots), window-fit sd and bias."""
    lts = np.array([s["lamt"] for s in snaps])
    q = np.array([s["q"] for s in snaps])
    t, steps = sl.sample_times(lam_an)
    grid = np.arange(steps)
    Vc = np.concatenate([[0.0], np.cumsum(np.interp(lam_an * grid, lts, q))])
    V = Vc[t]
    sel = (lam_an * t >= WIN[0] - 1e-12) & (lam_an * t <= WIN[1] + 1e-12)
    g = sl.ols_weights(t[sel])
    return {"beta_sd": math.sqrt(float(g @ np.minimum(V[sel][:, None], V[sel][None, :]) @ g)) / lam,
            "beta_bias": float(g @ (V[sel] / 2)) / lam, "V_end": float(V[-1])}


# --- designs ----------------------------------------------------------------------------------------------------

def make_runner(j, rounding=None, init="dither", reps=None):
    rnd = rounding or j["rounding"]
    R = reps or j["reps"]
    s = j["scheme"]
    salt = j.get("salt", "")
    if s in FTCS_MODE:
        return FCol(j["prec"], j["n"], j["nu"], j["U"], R, rnd, s, salt, init)
    if s == "d1q3":
        return D3Col(j["prec"], j["n"], j["om"], j["U"], R, rnd, salt, init)
    if s == "l2d":
        return L2D(j["prec"], j["n"], j["om"], j["U"], R, rnd, j.get("kvec", (0, 1)), salt, init)
    if s == "tcol":
        return TCol(j["prec"], j["n"], j["om"], j["U"], R, rnd, j["tf"], salt, init)
    var = {"lbm": "horner", "lbm_split": "split", "lbm_linear": "linear"}[s]
    return LCol(j["prec"], j["n"], j["om"], j["U"], R, rnd, var, j.get("om_m"), j.get("extra"), salt, init)


def chi_of(j):
    if j["scheme"] in FTCS_MODE:
        return j["nu"] * kh2(j["n"]) / EPS[j["prec"]]
    kk = sum(x * x for x in j.get("kvec", (0, 1)))
    return nu_of(j["om"]) * (2 * math.pi / j["n"]) ** 2 * kk / EPS[j["prec"]]


def lam_of(j):
    return chi_of(j) * EPS[j["prec"]]


def jkey(j):
    return json.dumps({k: j[k] for k in sorted(j) if k not in ("pred",)}, sort_keys=True, default=str)


def sr_point(test, prec, scheme, n, U=U_DEF, reps=64, **kw):
    return {"test": test, "kind": "sr", "rounding": "sr", "prec": prec, "scheme": scheme, "n": int(n), "U": U,
            "reps": reps, **kw}


def n_lbm(prec, om, chi, kk=1):
    return 2 * math.pi * math.sqrt(nu_of(om) * kk / (chi * EPS[prec]))


def scan(test, prec, scheme, chi_lo, chi_hi, reps=16, nmin=8, nmax=400, maxpts=40, U=U_DEF, kk=1, nu=None,
         om=None, **kw):
    """RtN dense N scan at fixed rates: every integer N with chi in [chi_lo, chi_hi] (thinned to <= maxpts)."""
    if scheme in FTCS_MODE:
        ns = [n for n in range(nmin, nmax + 1) if chi_lo <= nu * kh2(n) / EPS[prec] <= chi_hi]
    else:
        lo, hi = n_lbm(prec, om, chi_hi, kk), n_lbm(prec, om, chi_lo, kk)
        ns = [n for n in range(max(nmin, math.ceil(lo)), min(nmax, math.floor(hi)) + 1)]
    if len(ns) > maxpts:
        idx = np.unique(np.round(np.linspace(0, len(ns) - 1, maxpts)).astype(int))
        ns = [ns[i] for i in idx]
    out = []
    for n in ns:
        j = {"test": test, "kind": "rtn", "rounding": "rne", "prec": prec, "scheme": scheme, "n": n, "U": U,
             "reps": reps, **kw}
        if nu is not None:
            j["nu"] = nu
        if om is not None:
            j["om"] = om
        out.append(j)
    return out


KN_A = (0.01, 0.03, 0.1, 0.25, 0.5, 1.0)
CHI_A = (0.03, 0.3, 3.0)
N_A = (16, 32, 64, 128)


def design_A():
    out = []
    for prec in PRECS:
        eps = EPS[prec]
        for kn in KN_A:
            for chi in CHI_A:
                # FTCS: nu = Kn / 3, N from k_h^2 = chi eps / nu, then nu from (N, chi): chi exact
                x = chi * eps / (4 * kn / 3)
                if x < 1:
                    n = round(math.pi / math.asin(math.sqrt(x)))
                    if n >= 8:
                        nu = chi * eps / kh2(n)
                        if nu <= 0.45:
                            for s in ("ftcs_d", "ftcs_a", "ftcs_w"):
                                out.append(sr_point("A", prec, s, n, nu=nu, block="AC", kn_t=kn, chi_t=chi))
                n = round(n_lbm(prec, 1 / (kn + 0.5), chi))
                if n >= 8:
                    om = om_of_nu(chi * eps / (2 * math.pi / n) ** 2)
                    if 0.5 < om < 2:
                        out.append(sr_point("A", prec, "d1q3", n, om=om, block="AC", kn_t=kn, chi_t=chi))
            for n in N_A:  # the N axis: chi follows from (Kn, N)
                nu = kn / 3
                chi = nu * kh2(n) / eps
                if 0.003 <= chi <= 30:
                    out.append(sr_point("A", prec, "ftcs_d", n, nu=nu, block="AN", kn_t=kn, chi_t=round(chi, 4)))
                    out.append(sr_point("A", prec, "d1q3", n, om=1 / (kn + 0.5), block="AN", kn_t=kn,
                                        chi_t=round(chi, 4)))
    return out


B_SCHEMES = ("lbm", "lbm_split", "lbm_linear", "d1q3", "ftcs_d", "ftcs_a", "ftcs_w", "ftcs_s6")
B_OMS = (1.2, 1.5, 1.9)


def design_B():
    out = []
    for prec in PRECS:
        for s in B_SCHEMES:
            if s in FTCS_MODE:
                out += scan("B", prec, s, 0.4, 3.5, nu=1 / 6, maxpts=400, block="B1")
            else:
                out += scan("B", prec, s, 0.4, 3.5, om=1.0, maxpts=400, block="B1")
        for om in B_OMS:  # B2: a kinetic linear scheme and the D2Q9 linear equilibrium off omega = 1
            for s in ("d1q3", "lbm_linear", "lbm"):
                out += scan("B", prec, s, 0.1, 6.0, om=om, maxpts=40, block="B2")
    return out


C_OMS = (1.2, 1.5, 1.9)


def design_C():
    out = []
    for prec in PRECS:
        for op in C_OMS:
            for om in C_OMS:
                for chi in (0.3, 3.0):
                    n = round(n_lbm(prec, op, chi))
                    if n >= 8:
                        out.append(sr_point("C", prec, "lbm", n, om=op, om_m=om, block="CS", chi_t=chi))
                out += scan("C", prec, "lbm", 0.1, 5.0, om=op, om_m=om, maxpts=36, block="CR")
    return out


D_SR = (("fp16", 1.5, 1.0), ("fp16", 1.9, 0.3), ("fp16", 1.2, 3.0), ("bf16", 1.2, 0.3), ("bf16", 1.5, 0.3),
        ("bf16", 1.9, 0.03))
D_RTN = (("fp16", 1.5), ("fp16", 1.9), ("bf16", 1.2), ("bf16", 1.5), ("bf16", 1.9))
D_OBL = ((1, 1), (1, 2))


def design_D():
    out = []
    for prec, om, chi in D_SR:
        n = round(n_lbm(prec, om, chi))
        out.append(sr_point("D", prec, "l2d", n, om=om, reps=16, block="D2S", chi_t=chi))  # cut 32 -> 16 (cost)
        out.append(sr_point("D", prec, "lbm", n, om=om, reps=64, block="D1S", chi_t=chi))
    for prec, om in D_RTN:
        out += scan("D", prec, "l2d", 0.1, 5.0, om=om, reps=4, nmax=96, maxpts=15, block="D2R")  # cut 8/30 -> 4/15
        out += scan("D", prec, "lbm", 0.1, 5.0, om=om, reps=16, nmax=96, maxpts=15, block="D1R")
    for kv in D_OBL:
        kk = kv[0] ** 2 + kv[1] ** 2
        for om in B_OMS:
            out += scan("D", "bf16", "l2d", 0.1, 5.0, om=om, reps=4, nmax=96, maxpts=15, kk=kk, kvec=kv,
                        block="DOR")
            chi = {1.2: 0.3, 1.5: 0.3, 1.9: 0.1}[om]
            n = round(n_lbm("bf16", om, chi, kk))
            out.append(sr_point("D", "bf16", "l2d", n, om=om, reps=16, kvec=kv, block="DOS", chi_t=chi))
        out += scan("D", "fp16", "l2d", 0.1, 5.0, om=1.9, reps=4, nmax=96, maxpts=15, kk=kk, kvec=kv, block="DOR")
    return out


E_CASES = {"rest": {}, "Ux1": {"U0x": 0.01}, "Ux10": {"U0x": 0.1}, "Uy1": {"U0y": 0.01}, "Uy10": {"U0y": 0.1},
           "rho01": {"rho0": 1.01}, "rho10": {"rho0": 1.1}}


def design_E():
    out = []
    for name, ex in E_CASES.items():
        for prec in PRECS:
            n = round(n_lbm(prec, 1.5, 0.3))
            out.append(sr_point("E", prec, "lbm", n, om=1.5, extra=ex, case=name, block="ES", chi_t=0.3))
            for om in B_OMS:
                out += scan("E", prec, "lbm", 0.1, 20.0, om=om, extra=ex, case=name, maxpts=36, block="ER")
    return out


F_M = (3, 8, "N/4")
F_RATIO = (0.1, 1.0, 10.0)


def design_F():
    out = []
    for prec in PRECS:
        for m in F_M:
            for rr in F_RATIO:
                for om in B_OMS:
                    for j in scan("F", prec, "lbm", 0.1, 6.0, om=om, maxpts=36, block="FR", m2=str(m), ratio=rr):
                        mm = j["n"] // 4 if m == "N/4" else m
                        if j["n"] / mm >= 4 and mm != 1:
                            j["extra"] = {"m2": mm, "U2": rr * U_DEF}
                            out.append(j)
    for prec, m, rr in (("fp16", 3, 10.0), ("fp16", 3, 1.0), ("fp16", 8, 10.0), ("fp16", "N/4", 10.0),
                        ("bf16", 3, 10.0), ("bf16", "N/4", 10.0)):
        n = round(n_lbm(prec, 1.5, 0.3))
        mm = n // 4 if m == "N/4" else m
        out.append(sr_point("F", prec, "lbm", n, om=1.5, extra={"m2": mm, "U2": rr * U_DEF}, m2=str(m), ratio=rr,
                            block="FS", chi_t=0.3))
    return out


H_OMS = (0.6, 0.8, 1.0, 1.2, 1.35, 1.5, 1.9)
H_N = (8, 12, 16, 32, 64)  # 8 and 12 added: RZ needs large chi for 0.01 < beta < 0.5
H_KN = (0.01, 0.1, 0.5, 1.0)
H_CHI_FD = (3.0, 10.0, 30.0)


def rz_point(prec, scheme, n, block, reps=8, **kw):
    return {"test": "H", "kind": "rz", "rounding": "rz", "prec": prec, "scheme": scheme, "n": int(n), "U": U_DEF,
            "reps": reps, "block": block, **kw}


def design_H():
    """RZ.  H1: D2Q9 standard, omega x N (chi follows), kept where 0.3 <= chi; H3: split and linear at omega 1, 1.5,
    1.9 on the H1 points; H2: FTCS d on fixed-chi lines over Kn (N follows); H4: fp32 at two points."""
    out = []
    for prec in PRECS:
        for om in H_OMS:
            for n in H_N:
                chi = nu_of(om) * (2 * math.pi / n) ** 2 / EPS[prec]
                if chi < 0.3:
                    continue
                out.append(rz_point(prec, "lbm", n, "H1", om=om, chi_t=round(chi, 4)))
                if om in (1.0, 1.5, 1.9):
                    for s in ("lbm_split", "lbm_linear"):
                        out.append(rz_point(prec, s, n, "H3", om=om, chi_t=round(chi, 4)))
        for kn in H_KN:
            for chi in H_CHI_FD:
                x = chi * EPS[prec] / (4 * kn / 3)
                if x >= 1:
                    continue
                n = round(math.pi / math.asin(math.sqrt(x)))
                if n >= 8:
                    out.append(rz_point(prec, "ftcs_d", n, "H2", nu=chi * EPS[prec] / kh2(n), kn_t=kn, chi_t=chi))
    for om in (0.6, 1.0, 1.5, 1.9):  # fp32: small beta at every omega (format independence and the clean c(omega))
        n = round(n_lbm("fp32", om, 300.0))
        out.append(rz_point("fp32", "lbm", n, "H4", reps=4, om=om, chi_t=300.0))
    return out


R_OMS = (1.2, 1.5, 1.9)


def design_R():
    """Column (tf col), rotated (rot) and reflected (ref) wave from the same dithered state, all via lbmlp.fast.
    R1/R5: RtN scans; R2: SR at 6 points; R3: RZ at 3 points."""
    out = []
    for prec in PRECS:
        for om in R_OMS:
            for tf in ("col", "rot", "ref"):
                out += scan("R", prec, "tcol", 0.1, 6.0, om=om, maxpts=24, block="RR", tf=tf)
            n = round(n_lbm(prec, om, 0.3))
            for tf in ("col", "rot"):
                out.append(sr_point("R", prec, "tcol", n, om=om, tf=tf, block="RS", chi_t=0.3))
    for om, n in ((0.8, 16), (1.2, 16), (1.5, 12)):
        for tf in ("col", "rot"):
            out.append({"test": "R", "kind": "rz", "rounding": "rz", "prec": "fp16", "scheme": "tcol", "n": n,
                        "U": U_DEF, "reps": 8, "block": "RZ", "om": om, "tf": tf})
    return out


DESIGNS = {"A": design_A, "B": design_B, "C": design_C, "D": design_D, "E": design_E, "F": design_F, "H": design_H, "R": design_R}


def specs(tests):
    out = []
    for t in tests:
        out += DESIGNS[t]()
    seen, uniq = set(), []
    for j in out:
        k = jkey(j)
        if k not in seen:
            seen.add(k)
            uniq.append(j)
    return uniq


NS_PER = {"tcol": 1.0e-6, "lbm": 0.55e-6, "lbm_split": 0.55e-6, "lbm_linear": 0.55e-6, "l2d": 1.6e-6,  # l2d measured on host B "d1q3": 0.12e-6,
          "ftcs_a": 0.05e-6, "ftcs_d": 0.05e-6, "ftcs_w": 0.05e-6, "ftcs_s6": 0.05e-6}


def cost(j):
    """Seconds on one core (estimate, per replica-node-step; SR 1.4 x RNE; companion included)."""
    cells = j["n"] ** 2 if j["scheme"] == "l2d" else j["n"]
    steps = 1.0 / lam_of(j)
    return steps * cells * (j["reps"] + 1) * NS_PER[j["scheme"]] * (1.4 if j["rounding"] == "sr" else 1.0)


# --- run --------------------------------------------------------------------------------------------------------

def work(j):
    t0 = time.time()
    a = make_runner(j)
    res = {**j, "key": jkey(j), "chi": chi_of(j)}
    if j["scheme"] not in FTCS_MODE:
        res["kn"] = kn_of(j["om"])
    else:
        res["kn"] = 3 * j["nu"]
    res.update(measure(a, ne=1.4 if j["rounding"] == "rz" else 1.0))
    res["seconds"] = time.time() - t0
    return res


def load(path):
    done = {}
    if os.path.exists(path):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:  # a line cut by a killed writer: the point is rerun
                        print("skipping a truncated line", flush=True)
                        continue
                    done[r["key"]] = r
    return done


def run(tests, raw, njobs):
    path = os.path.join(raw, "counterexamples_runs.jsonl")
    js = specs(tests)
    done = load(path)
    todo = [j for j in js if jkey(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h (estimate)",
          flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            bb = [x for x in r["beta"] if x is not None]
            print(json.dumps({k: r.get(k) for k in ("test", "block", "prec", "scheme", "n", "kind")}
                             | {"chi": round(r["chi"], 4), "kn": round(r["kn"], 4),
                                "beta": round(float(np.mean(bb)), 4) if bb else None,
                                "sd": round(float(np.std(bb, ddof=1)), 4) if len(bb) > 1 else None,
                                "s": round(r["seconds"], 1)}), flush=True)


def compact(raw):
    rows = list(load(os.path.join(raw, "counterexamples_runs.jsonl")).values())
    old = load(os.path.join(ROOT, "results", "counterexamples_runs.jsonl.gz"))
    for r in rows:
        old[r["key"]] = r
    rows = sorted(old.values(), key=lambda r: r["key"])
    with gzip.open(os.path.join(ROOT, "results", "counterexamples_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(len(rows), "rows")


# --- predictions --------------------------------------------------------------------------------------------------

def sample_c(make, prec, lamts=LAMTS, R=32):
    """RZ: the mean extra decay per step in units of eps (c of ``rz_theory``, the total of the per-operation count to
    first order), from single RZ steps of R independently stored states on the fp64 trajectory, projected on the
    measured mode as ``sample_q``."""
    c = make("fp64", "exact", 1)
    c._kst = np.zeros(1, np.uint64)
    eps = EPS[prec]
    if isinstance(c, FCol):
        ws, a = None, c.a
    else:
        mdl = c.model()
        ws, a = mdl.shear_k(), mdl.a
    out = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(np.ascontiguousarray(np.repeat(c.f, R, axis=0 if ws is None else 1)), prec, c.seed + c.t + 1)
        A = c.amp(S).ravel()
        F = S.copy()
        c.kernel_one(F, 2, _FMT[prec])
        E = S.copy()
        c.kernel_one(E, 0, F64)
        kick = F - E
        if ws is None:
            d = (kick[:, 0, :] * c.mode).sum(-1) / (c.mode**2).sum()
        else:
            d = np.einsum("cy,cmy->m", ws, c.odd(kick))
        cc = -d / (a * A) / eps
        out.append({"lamt": lt, "c": float(cc.mean()), "c_se": float(cc.std(ddof=1) / math.sqrt(R))})
    return out


def _pred_job(j):
    if j["rounding"] == "rz":
        snaps = sample_c(lambda rounding, init, reps: make_runner(j, rounding, init, reps), j["prec"])
        cm = float(np.mean([s["c"] for s in snaps]))
        return {"c": cm, "c_snaps": snaps, "beta_pred": cm / chi_of(j), "beta_sd": 0.0, "beta_bias": cm / chi_of(j),
                "kappa": [s["c"] for s in snaps]}
    if j["scheme"] == "l2d":  # registered: the column law averaged over N columns (axis wave); isotropy (oblique)
        kk = sum(x * x for x in j.get("kvec", (0, 1)))
        nc = round(n_lbm(j["prec"], j["om"], chi_of(j)))  # the column with the same omega and chi
        jc = dict(j, scheme="lbm", n=nc)
        jc.pop("kvec", None)
        p = _pred_job(jc)
        fac = 1.0 / j["n"] if kk == 1 else nc / j["n"] ** 2  # V = kappa eps / (N_nodes chi), kappa from the column
        return {**p, "beta_sd": p["beta_sd"] * math.sqrt(fac), "beta_bias": p["beta_bias"] * fac,
                "V_end": p["V_end"] * fac, "kappa": p["kappa"], "from_column_n": nc}
    lamts = LAMTS_EARLY if j["test"] == "F" else LAMTS
    phase = bool(j.get("extra", {}).get("U0y"))

    def make(rounding, init, reps):
        return make_runner(j, rounding, init, reps)
    snaps, lam, a = sample_q(make, j["prec"], lamts, phase_avg=phase)
    p = window_pred(snaps, lam_of(j), lam)
    eps = EPS[j["prec"]]
    p["kappa"] = [s["q"] * j["n"] / eps**2 for s in snaps]
    p["lamts"] = list(lamts)
    return p


def predict(tests, njobs):
    js = [j for j in specs(tests) if j["kind"] in ("sr", "rz")]
    out = {}
    with ProcessPoolExecutor(njobs) as ex:
        futs = {ex.submit(_pred_job, j): j for j in js}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                out[jkey(j)] = {**j, "chi": chi_of(j), **fu.result()}
            except Exception as e:  # reported, not hidden: a point without a prediction is listed as such
                print("prediction failed:", j, repr(e), flush=True)
    for t in tests:
        rows = [v for v in out.values() if v["test"] == t]
        with open(os.path.join(ROOT, "results", f"counterexamples_pred_{t}.json"), "w", encoding="utf-8") as fh:
            json.dump(sorted(rows, key=lambda r: json.dumps(r, sort_keys=True, default=str)), fh, indent=0)
        print(t, len(rows), "predictions")
    pred_md()


PRED_COLS = ("block", "prec", "scheme", "n", "om", "om_m", "nu", "kvec", "case", "m2", "ratio", "kn_t", "chi_t")


def pred_md():
    """results/counterexamples_pred.md: every registered SR prediction (sd, bias, kappa at the snapshots)."""
    L = ["# Registered SR predictions (scripts/counterexamples.py predict)", "",
         "sd, bias: predicted replica sd and mean of beta; kappa = q N / eps^2 at the snapshot times (the column value "
         "for 2D points, whose sd is the column sd x sqrt(N_col / N^2)).", ""]
    for t in ("A", "C", "D", "E", "F", "H"):
        p = os.path.join(ROOT, "results", f"counterexamples_pred_{t}.json")
        if not os.path.exists(p):
            continue
        rows = json.load(open(p))
        L += [f"## Test {t} ({len(rows)} points)", "",
              "| " + " | ".join(PRED_COLS) + " | chi | Kn | sd | bias | kappa |", "|" + "---|" * (len(PRED_COLS) + 5)]
        for r in sorted(rows, key=lambda r: tuple(str(r.get(k)) for k in PRED_COLS)):
            kn = 3 * r["nu"] if r["scheme"] in FTCS_MODE else kn_of(r["om"])
            L.append("| " + " | ".join(("-" if r.get(k) is None else
                                         (f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]))) for k in PRED_COLS)
                     + f" | {r['chi']:.4g} | {kn:.4g} | {r['beta_sd']:.4g} | {r['beta_bias']:.3g} | "
                     + ", ".join(f"{x:.3g}" for x in r["kappa"]) + " |")
        L.append("")
    with open(os.path.join(ROOT, "results", "counterexamples_pred.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def _ops_job(cfg):
    import rz_theory
    r = rz_theory.work(cfg)
    post = sum(o["c"] for k, o in r["ops"].items() if k.startswith("post"))
    return {**{k: r[k] for k in ("prec", "omega", "omega_eff", "steps", "bit_identical", "c_total", "c_total_se",
                                 "c_sum")},
            "kappa_post": post, "B": (r["c_sum"] - post) / r["omega_eff"],
            "exact_post": float(np.mean([o["exact"] for k, o in r["ops"].items() if k.startswith("post")])),
            "groups": rz_theory.grouped(r["ops"])}


def predict_ops(njobs):
    """Test H1: the per-operation count of ``rz_theory.work`` (N = 32, every op RZ, its kappa and exact fractions
    measured on the RZ trajectory itself) at the H omegas -> results/counterexamples_pred_H_ops.json."""
    cfgs = [{"prec": p, "omega": om} for p in PRECS for om in H_OMS]
    with ProcessPoolExecutor(njobs) as ex:
        rows = list(ex.map(_ops_job, cfgs))
    with open(os.path.join(ROOT, "results", "counterexamples_pred_H_ops.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(r["prec"], r["omega"], f"c_total {r['c_total']:.3f} c_sum {r['c_sum']:.3f} kappa_post "
              f"{r['kappa_post']:.3f} B {r['B']:.3f} exact_post {r['exact_post']:.2f}", flush=True)


def estimate(tests):
    js = specs(tests)
    by = {}
    for j in js:
        k = (j["test"], j.get("block"), j["kind"])
        c = by.setdefault(k, [0, 0.0])
        c[0] += 1
        c[1] += cost(j)
    for k, (n, s) in sorted(by.items()):
        print(k, n, f"{s / 3600:.2f} core-h")
    print("total", len(js), f"{sum(cost(j) for j in js) / 3600:.2f} core-h")


# --- selftest -----------------------------------------------------------------------------------------------------

def selftest():
    import theory_lab
    theory_lab.selftest()
    fc.check()
    # LCol (RNE, horner, BGK) from the build() state is bit-identical to theory_lab.Col
    from second_var_runs import build, job, key
    for prec in PRECS:
        c = theory_lab.Col(prec, 24, 0.02, reps=2)
        L = LCol(prec, 24, om_of_nu(0.02), 0.01, 2, "rne")
        L.f = c.f.copy()
        L.sigma = c.sigma
        c.step(300)
        L.step(300)
        assert np.array_equal(c.f, L.f), prec
    # TRT at om- = om+ in exact arithmetic = BGK; trt_C reduces to the BGK matrix
    om = 1.37
    e = np.array([2 / 3, 1 / 6, 1 / 6])
    assert np.allclose(trt_C(om, om), (1 - om) * np.eye(3) + om * np.outer(e, np.ones(3)))
    # trt_C against the kernel: numerical Jacobian of one fp64 TRT step on the x-odd sector at rest
    for op, omm in ((1.5, 1.2), (1.2, 1.9)):
        n = 16
        c = LCol("fp16", n, op, 1e-9, 1, "fp64", om_m=omm, init="exact")
        mdl = c.model()
        L, S, _ = mdl.dense()
        h = 1e-7
        cols = []
        for cc in range(3):
            for y in range(n):
                G = np.zeros((9, 1, n))
                pair = ((1, 3), (5, 6), (8, 7))[cc]
                G[pair[0], 0, y] += h / 2
                G[pair[1], 0, y] -= h / 2
                c.kernel_one_test = None
                Gp = G.copy()
                run_col(Gp, np.empty_like(Gp), 1, F64, c.K, c.sigma, c.sigma_m, 0.0, c.c45, c.c15, 36.0,
                        np.zeros(1, np.uint64), 0.0, False, True, False, 0, F64, False, False, 0)
                cols.append(sl.odd(Gp)[:, 0, :].reshape(-1) / h)
        Jn = np.array(cols).T
        assert np.allclose(Jn, L, atol=1e-6), (op, omm, np.abs(Jn - L).max())
    # D1Q3 at omega = 1 in fp64 = the exact 1:4:1 update at nu = 1/6
    d = D3Col("fp64", 20, 1.0, 0.01, 1, "fp64", init="exact")
    u = d.f.sum(0)[0] / 36
    d.step(1)
    u1 = (4 * u + np.roll(u, 1) + np.roll(u, -1)) / 6
    assert np.allclose(d.f.sum(0)[0] / 36, u1, atol=1e-16), "d1q3"
    # D1Q3 linear model: the fp64 decay of the sin mode equals Model.a
    d = D3Col("fp64", 32, 1.6, 0.01, 1, "fp64", init="exact")
    m = d.model()
    a0 = d.amp()[0]
    d.step(2000)
    lam_meas = -math.log(d.amp()[0] / a0) / 2000
    assert abs(lam_meas / m.lam - 1) < 1e-3, (lam_meas, m.lam)
    # FTCS modes 3 (w) and 4 (s6) against numpy/Arith (RNE)
    for prec in PRECS:
        ar = Arith(prec)
        for mode, nu in ((3, 0.07), (4, 1 / 6)):
            fco = FCol(prec, 16, nu, 0.01, 2, "rne", "ftcs_w" if mode == 3 else "ftcs_s6")
            w = fco.f[:, 0, :].astype(ar.dtype)
            nuu = ar.const(nu)
            for _ in range(20):
                if mode == 3:
                    c0 = ar.const(1 - 2 * float(nuu))
                    w = ar.add(ar.mul(c0, w), ar.mul(nuu, ar.add(np.roll(w, -1, -1), np.roll(w, 1, -1))))
                else:
                    w = ar.div(ar.add(ar.add(ar.mul(ar.const(4), w), np.roll(w, 1, -1)), np.roll(w, -1, -1)),
                               ar.const(6))
            fco.step(20)
            assert np.array_equal(fco.f[:, 0, :], w.astype(np.float64)), (prec, mode)
    # 2D, axis wave, identical columns (RNE-rounded init, no dither): bit-identical to the column
    for prec in PRECS:
        n, om = 12, 1.4
        a = L2D(prec, n, om, 0.01, 2, "rne", init="rne")
        b = LCol(prec, n, om, 0.01, 2, "rne", init="rne")
        assert np.array_equal(a.f[:, :, 0, :], b.f)
        a.step(50)
        b.step(50)
        for x in range(n):
            assert np.array_equal(a.f[:, :, x, :], b.f), (prec, x)
    # generic SR predictor reproduces sr_law.predict_point (BGK horner column) within sampling error
    for prec, n, om in (("fp16", 48, 1.5), ("bf16", 24, 1.9)):
        nu = nu_of(om)
        p0 = sl.predict_point(prec, n, nu, 0.01)
        j = sr_point("T", prec, "lbm", n, om=om)
        p1 = _pred_job(j)
        assert abs(p1["beta_sd"] / p0["beta_sd"] - 1) < 0.1, (prec, p1["beta_sd"], p0["beta_sd"])
    selftest_R()
    print("selftest: theory_lab default path bit-identical; FTCS a/b/c/d unchanged, w/s6 = numpy; LCol = Col; "
          "trt_C = kernel Jacobian; D1Q3(omega=1) = 1:4:1; 2D(identical columns) = column; predictor = sr_law")


def selftest_R():
    """Test R: (1) the maps are exact (fp64: rotated / reflected = column to 1e-15); (2) TCol col (lbmlp.fast) = LCol
    (theory_lab) bit for bit from the same state (RNE); (3) R4: the rotated wave stepped in the rotated index order is
    bit-identical to the column, population for population; (4) how many populations differ between the rotated wave
    in the kernel's own order and the column (RNE, 200 steps)."""
    for prec in PRECS:
        n, om = 24, 1.4
        c64 = TCol(prec, n, om, 0.01, 2, "fp64", "col")
        for tf in ("rot", "ref"):
            t64 = TCol(prec, n, om, 0.01, 2, "fp64", tf)
            c64b = copy.deepcopy(c64)
            c64b.step(200)
            t64.step(200)
            assert np.allclose(tf_backward(t64.f, tf), c64b.f, atol=1e-15, rtol=0), (prec, tf)
        c = TCol(prec, n, om, 0.01, 2, "rne", "col")
        L = LCol(prec, n, om, 0.01, 2, "rne")
        L.f = np.ascontiguousarray(c.f[:, :, 0, :])
        L.sigma = c.sigma
        c.step(200)
        L.step(200)
        assert np.array_equal(c.f[:, :, 0, :], L.f), prec
        out = {}
        for tf in ("rot", "ref"):
            c = TCol(prec, n, om, 0.01, 2, "rne", "col")
            r4 = TCol(prec, n, om, 0.01, 2, "rne", tf, ordered=True)
            rr = TCol(prec, n, om, 0.01, 2, "rne", tf)
            c.step(200)
            r4.step(200)
            rr.step(200)
            assert np.array_equal(tf_backward(r4.f, tf), c.f), (prec, tf)
            out[tf] = int(np.sum(tf_backward(rr.f, tf) != c.f))
        print(f"R selftest {prec}: R4 (rotated / reflected index order) bit-identical to the column; in the kernel's "
              f"own order {out['rot']} (rotated) and {out['ref']} (reflected) of {c.f.size} populations differ after "
              "200 steps (RNE)", flush=True)


# --- main ---------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "predict", "predops", "estimate", "run", "compact", "analyse",
                                    "figure"))
    ap.add_argument("--test", default="A")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw"))
    a = ap.parse_args()
    tests = a.test.split(",")
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "predict":
        predict(tests, a.jobs)
    elif a.cmd == "predops":
        predict_ops(a.jobs)
    elif a.cmd == "estimate":
        estimate(tests)
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        run(tests, a.raw, a.jobs)
    elif a.cmd == "compact":
        compact(a.raw)
    elif a.cmd == "analyse":
        import counterexamples_analysis as an
        for t in tests:
            an.analyse(t)
    elif a.cmd == "figure":
        import counterexamples_analysis as an
        for t in tests:
            an.figure(t)


if __name__ == "__main__":
    main()
