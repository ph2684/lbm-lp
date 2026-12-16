"""Controls asked for by the v10 referees (tests K1-K7, registered in notes/v11-controls-prereg.md).

    uv run python scripts/v11_controls.py selftest                       # -> results/v11_selftest.log
    uv run python scripts/v11_controls.py estimate --test K1             # core-hour estimate of the runs
    uv run python scripts/v11_controls.py time --test K1                 # time one configuration of each kind
    uv run python scripts/v11_controls.py predict --test K1 [--jobs 4]   # -> results/v11_pred_K1.json
    uv run python scripts/v11_controls.py run --test K1 [--jobs 4] [--raw DIR]   # -> DIR/v11_runs.jsonl
    uv run python scripts/v11_controls.py compact [--raw DIR]            # -> results/v11_runs.jsonl.gz
    uv run python scripts/v11_controls.py k3 [--jobs 4]                  # K3 sampling and counts -> results/v11_K3_samples.json
    uv run python scripts/v11_controls.py k4 [--jobs 4]                  # K4 2D kicks -> results/v11_K4_pred.json
    uv run python scripts/v11_controls.py k6ops [--jobs 4]               # K6 fp32 per-operation count
    uv run python scripts/v11_controls.py analyse --test K1              # -> results/v11_K1.{md,json}
    uv run --with matplotlib python scripts/v11_controls.py figure --test K1

Kernels.

* ``_colx``: the column D2Q9 kernel of ``theory_lab.run_col`` on its shifted path (sigma form, Horner / split / linear
  equilibrium, BGK or TRT), with two new switches.  ``coll`` 0 is the standard collision, the same operations in the
  same order (bit-identical to ``run_col`` under RNE, SR and RZ: ``selftest``); 1 (``mrt``) the moment-space collision
  that passes the conserved moments through; 2 (``proj``) the population-space collision whose non-equilibrium part
  is projected to zero density and momentum.  ``mask`` (bits EQ, REL, STO) selects the operation groups that are
  rounded; the others are carried in fp64 (kick attribution only; the runs use all three).
* ``_fdrelax``: finite differences in relaxation form, u <- u + omega (u_tilde - u).

Estimators and the SR / RZ predictors are those of ``scripts/counterexamples.py`` (``measure``, ``sample_q``,
``window_pred``, ``sample_c``) applied to the runners below; ``measure_x`` adds the linear estimator beta_lin (K5).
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
from lbmlp.fast import _FMT, _radd, _round  # noqa: E402
from lbmlp.precision import Arith  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

import counterexamples as cx  # noqa: E402
import sr_law as sl  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24}
F64 = _FMT["fp64"]
PRECS = ("fp16", "bf16")
U_DEF = 0.01
TAG = "V11"
RES = os.path.join(ROOT, "results")
EQ, REL, STO = 1, 2, 4
ALLM = 7
COLL = {"std": 0, "mrt": 1, "proj": 2, "imx": 3, "irb": 4}

# Lallemand-Luo moments in the population order of the kernel (c_x = 0 1 0 -1 0 1 -1 -1 1, c_y = 0 0 1 0 -1 1 1 -1 -1):
# rho, e, eps, j_x, q_x, j_y, q_y, p_xx, p_xy; norms sum_i M_ki^2.
MLL = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [-4, -1, -1, -1, -1, 2, 2, 2, 2],
    [4, -2, -2, -2, -2, 1, 1, 1, 1],
    [0, 1, 0, -1, 0, 1, -1, -1, 1],
    [0, -2, 0, 2, 0, 1, -1, -1, 1],
    [0, 0, 1, 0, -1, 1, 1, -1, -1],
    [0, 0, -2, 0, 2, 1, 1, -1, -1],
    [0, 1, -1, 1, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 1, -1, 1, -1]], dtype=np.float64)
NLL = np.array([9.0, 36.0, 36.0, 6.0, 12.0, 6.0, 12.0, 4.0, 4.0])
ODDK = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0])  # q_x, q_y relax with the odd rate


@nb.njit(cache=True)
def _r(y, fm, sr, st, on):
    return _round(y, fm, sr, st) if on else y


@nb.njit(cache=True)
def _ra(a, b, fm, sr, st, on):
    """Rounded a + b with the TwoSum correction of ``_radd`` under RZ (RNE and SR: the same value and draws as ``_r``)."""
    return _radd(a, b, fm, sr, st) if on else a + b


@nb.njit(cache=True, error_model="numpy")
def _colx(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, qmode, coll, mask, M, NM, ODD, MI):
    """f, g: (9, R, NY) shifted int36 populations.  coll 0 / mask 7: ``theory_lab.run_col`` (shift, no noise, no demass,
    qmode 0 or 3, R_ref = 36) operation for operation.  sigma_m < 0: BGK.  See the module docstring."""
    nR, NY = f.shape[1], f.shape[2]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    opp = (0, 3, 4, 1, 2, 7, 8, 5, 6)
    c3 = 3.0
    oe, orl, osto = mask & 1, (mask >> 1) & 1, (mask >> 2) & 1
    fi = np.empty(9)
    feq = np.empty(9)
    neq = np.empty(9)
    mom = np.empty(9)
    meq = np.empty(9)
    bk = np.empty(9)
    trt = sigma_m >= 0.0
    lin = c45 == 0.0 and c15 == 0.0
    kb = 2.0 if coll == 2 else 1.0  # proj: G* = G + (sigma - 2) neq' (2 neq' exact); std: G_eq + (sigma - 1) neq
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                for i in range(9):
                    fi[i] = f[i, r, y]
                m = fi[0]
                for i in range(1, 9):
                    m = _ra(m, fi[i], fm, sr, st, oe)
                jx = fi[1]
                jx = _ra(jx, -fi[3], fm, sr, st, oe)
                jx = _ra(jx, fi[5], fm, sr, st, oe)
                jx = _ra(jx, -fi[6], fm, sr, st, oe)
                jx = _ra(jx, -fi[7], fm, sr, st, oe)
                jx = _ra(jx, fi[8], fm, sr, st, oe)
                jy = fi[2]
                jy = _ra(jy, -fi[4], fm, sr, st, oe)
                jy = _ra(jy, fi[5], fm, sr, st, oe)
                jy = _ra(jy, fi[6], fm, sr, st, oe)
                jy = _ra(jy, -fi[7], fm, sr, st, oe)
                jy = _ra(jy, -fi[8], fm, sr, st, oe)
                if coll == 1 or coll >= 3:
                    # moment space: the six non-conserved moments, summed in population order
                    for k in (1, 2, 4, 6, 7, 8):
                        acc = 0.0
                        first = True
                        for i in range(9):
                            if M[k, i] != 0.0:
                                if first:
                                    acc = M[k, i] * fi[i]
                                    first = False
                                else:
                                    acc = _ra(acc, M[k, i] * fi[i], fm, sr, st, orl)
                        mom[k] = acc
                    mom[0], mom[3], mom[5] = m, jx, jy
                    R = _ra(36.0, m, fm, sr, st, oe)
                    ux = _r(jx / R, fm, sr, st, oe)
                    uy = _r(jy / R, fm, sr, st, oe)
                    uxx = _r(ux * ux, fm, sr, st, oe)
                    uyy = _r(uy * uy, fm, sr, st, oe)
                    if lin:
                        meq[1], meq[2], meq[7], meq[8] = -2.0 * m, m, 0.0, 0.0
                    else:
                        usq = _ra(uxx, uyy, fm, sr, st, oe)
                        t3 = _r(3.0 * _r(R * usq, fm, sr, st, oe), fm, sr, st, oe)
                        meq[1] = _ra(t3, -2.0 * m, fm, sr, st, oe)
                        meq[2] = _ra(m, -t3, fm, sr, st, oe)
                        meq[7] = _r(R * _ra(uxx, -uyy, fm, sr, st, oe), fm, sr, st, oe)
                        meq[8] = _r(R * _r(ux * uy, fm, sr, st, oe), fm, sr, st, oe)
                    meq[4], meq[6] = -jx, -jy
                    if coll >= 3:
                        # increment form (v13): r_k = (sigma_k - 2) (m_k - m_eq,k) = -omega_k n_k for the six
                        # non-conserved moments; G* = G + M^-1 r.  imx: dense M^-1 with stored entries MI[i, k];
                        # irb: M^-1 = M^T N^-1, b_k = r_k / N_k first, then sum_k M_ki b_k (exact products).
                        for k in (1, 2, 4, 6, 7, 8):
                            s = sigma_m if (trt and ODD[k] == 1) else sigma
                            nk = _ra(mom[k], -meq[k], fm, sr, st, orl)
                            mom[k] = _ra(_r(s * nk, fm, sr, st, orl), -2.0 * nk, fm, sr, st, orl)
                            if coll == 4:
                                bk[k] = _r(mom[k] / NM[k], fm, sr, st, orl)
                        for i in range(9):
                            acc = 0.0
                            first = True
                            for k in (1, 2, 4, 6, 7, 8):
                                if M[k, i] != 0.0:
                                    if coll == 4:
                                        term = M[k, i] * bk[k]
                                    else:
                                        term = _r(MI[i, k] * mom[k], fm, sr, st, orl)
                                    if first:
                                        acc = term
                                        first = False
                                    else:
                                        acc = _ra(acc, term, fm, sr, st, orl)
                            g[i, r, (y + cy[i]) % NY] = _ra(fi[i], acc, fm, sr, st, osto)
                        continue
                    for k in (1, 2, 4, 6, 7, 8):
                        s = sigma_m if (trt and ODD[k] == 1) else sigma
                        nk = _ra(mom[k], -meq[k], fm, sr, st, orl)
                        v = _ra(_r(s * nk, fm, sr, st, orl), -nk, fm, sr, st, orl)
                        mom[k] = _ra(meq[k], v, fm, sr, st, orl)
                    for k in range(9):
                        bk[k] = _r(mom[k] / NM[k], fm, sr, st, orl)
                    for i in range(9):
                        acc = 0.0
                        first = True
                        last = 8
                        while M[last, i] == 0.0:
                            last -= 1
                        for k in range(9):
                            if M[k, i] != 0.0:
                                if first:
                                    acc = M[k, i] * bk[k]
                                    first = False
                                else:
                                    acc = _ra(acc, M[k, i] * bk[k], fm, sr, st, osto if k == last else orl)
                        g[i, r, (y + cy[i]) % NY] = acc
                    continue
                R = _ra(36.0, m, fm, sr, st, oe)
                drho = _r(m / 36.0, fm, sr, st, oe)
                rho = _r(R / 36.0, fm, sr, st, oe)
                ux = _r(jx / R, fm, sr, st, oe)
                uy = _r(jy / R, fm, sr, st, oe)
                usq = _ra(_r(ux * ux, fm, sr, st, oe), _r(uy * uy, fm, sr, st, oe), fm, sr, st, oe)
                b = _r(c15 * usq, fm, sr, st, oe)
                for i in range(9):
                    if cx[i] == 0:
                        c = cy[i] * uy
                    elif cy[i] == 0:
                        c = cx[i] * ux
                    else:
                        c = _ra(cx[i] * ux, cy[i] * uy, fm, sr, st, oe)
                    if qmode == 0:
                        a = _ra(_r(c45 * c, fm, sr, st, oe), c3, fm, sr, st, oe)
                        a = _r(a * c, fm, sr, st, oe)
                        P = _ra(a, -b, fm, sr, st, oe)
                    else:
                        aq = _r(_r(c45 * c, fm, sr, st, oe) * c, fm, sr, st, oe)
                        P = _ra(_r(c3 * c, fm, sr, st, oe), _ra(aq, -b, fm, sr, st, oe), fm, sr, st, oe)
                    feq[i] = _r(K[i] * _ra(drho, _r(rho * P, fm, sr, st, oe), fm, sr, st, oe), fm, sr, st, oe)
                for i in range(9):
                    neq[i] = _ra(fi[i], -feq[i], fm, sr, st, orl)
                if coll == 2:
                    dm = neq[0]
                    for i in range(1, 9):
                        dm = _ra(dm, neq[i], fm, sr, st, orl)
                    dx = neq[1]
                    dx = _ra(dx, -neq[3], fm, sr, st, orl)
                    dx = _ra(dx, neq[5], fm, sr, st, orl)
                    dx = _ra(dx, -neq[6], fm, sr, st, orl)
                    dx = _ra(dx, -neq[7], fm, sr, st, orl)
                    dx = _ra(dx, neq[8], fm, sr, st, orl)
                    dy = neq[2]
                    dy = _ra(dy, -neq[4], fm, sr, st, orl)
                    dy = _ra(dy, neq[5], fm, sr, st, orl)
                    dy = _ra(dy, neq[6], fm, sr, st, orl)
                    dy = _ra(dy, -neq[7], fm, sr, st, orl)
                    dy = _ra(dy, -neq[8], fm, sr, st, orl)
                    pm = _r(dm / 36.0, fm, sr, st, orl)
                    px = _r(dx / 12.0, fm, sr, st, orl)
                    py = _r(dy / 12.0, fm, sr, st, orl)
                    for i in range(9):
                        if cx[i] == 0:
                            cp = cy[i] * py
                        elif cy[i] == 0:
                            cp = cx[i] * px
                        else:
                            cp = _ra(cx[i] * px, cy[i] * py, fm, sr, st, orl)
                        mom[i] = _ra(neq[i], -_r(K[i] * _ra(pm, cp, fm, sr, st, orl), fm, sr, st, orl), fm, sr,
                                     st, orl)
                    for i in range(9):
                        neq[i] = mom[i]
                        feq[i] = fi[i]  # base of the store: the stored population
                for i in range(9):
                    if trt:
                        sp = _r(0.5 * _ra(neq[i], neq[opp[i]], fm, sr, st, orl), fm, sr, st, orl)
                        am = _r(0.5 * _ra(neq[i], -neq[opp[i]], fm, sr, st, orl), fm, sr, st, orl)
                        vs = _ra(_r(sigma * sp, fm, sr, st, orl), -kb * sp, fm, sr, st, orl)
                        va = _ra(_r(sigma_m * am, fm, sr, st, orl), -kb * am, fm, sr, st, orl)
                        v = _ra(feq[i], _ra(vs, va, fm, sr, st, orl), fm, sr, st, osto)
                    else:
                        v = _ra(_r(sigma * neq[i], fm, sr, st, orl), -kb * neq[i], fm, sr, st, orl)
                        v = _ra(feq[i], v, fm, sr, st, osto)
                    g[i, r, (y + cy[i]) % NY] = v
        for i in range(9):
            for r in range(nR):
                for y in range(NY):
                    f[i, r, y] = g[i, r, y]
    return nsteps


@nb.njit(cache=True, error_model="numpy")
def _fdrelax(u, v, nsteps, fm, sr, st, dp, om):
    """u, v (R, 1, N): u_tilde = fl(u + fl(dp fl(fl(u+ - u) - fl(u - u-)))), delta = fl(u_tilde - u),
    u' = fl(u + fl(om delta)).  Exact: u' = u + om dp Delta^2 u."""
    R, NX, NY = u.shape
    for _ in range(nsteps):
        for r in range(R):
            for x in range(NX):
                for y in range(NY):
                    w = u[r, x, y]
                    t = _round(_round(u[r, x, (y + 1) % NY] - w, fm, sr, st)
                               - _round(w - u[r, x, (y - 1) % NY], fm, sr, st), fm, sr, st)
                    ut = _round(w + _round(dp * t, fm, sr, st), fm, sr, st)
                    de = _round(ut - w, fm, sr, st)
                    v[r, x, y] = _round(w + _round(om * de, fm, sr, st), fm, sr, st)
        for r in range(R):
            for x in range(NX):
                for y in range(NY):
                    u[r, x, y] = v[r, x, y]
    return nsteps


# --- runners ----------------------------------------------------------------------------------------------------

class XCol(cx.LCol):
    """D2Q9 column stepped by ``_colx``; the initial state and the seeds do not depend on ``coll`` (paired designs)."""

    def __init__(self, prec, n, om, U, reps, rounding, variant="horner", om_m=None, coll="std", salt="",
                 init="dither", mask=ALLM, exact_mi=False):
        self.prec, self.n, self.om, self.U, self.reps = prec, n, om, U, reps
        self.nu = cx.nu_of(om)
        self.seed = cx.seed_of(f"{TAG}|col|{prec}|{n}|{om!r}|{U!r}|{reps}|{variant}|{om_m}|{salt}")
        rho, ux, uy, self.mode = cx._fields_col(n, U, reps, {})
        cfgp = "fp16" if prec == "fp64" else prec
        s = D2Q9(Config(cfgp, True, "sigma", "int36", 0, "rne", seed=self.seed), self.nu, rho, ux, uy)
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, rho, ux, uy).f.astype(np.float64)
        f = dither(ex, prec, self.seed) if init == "dither" and prec != "fp64" else ex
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
        self.coll = COLL[coll]
        assert not (self.coll in (1, 3, 4) and self.qmode == 3), "moment collisions have no split form"
        # imx: stored entries of the dense M^-1 = M^T N^-1 (rounded to the format unless exact_mi; M_ki is a power of
        # two, so column k carries one relative rounding of 1/N_k and M^-1 r keeps zero density and momentum)
        mi = MLL.T / NLL[None, :]
        self.MI = mi if exact_mi else np.array([[float(s.ar.const(x)) for x in row] for row in mi])
        self.mask = mask
        self.st = np.array([(self.seed * 1000003 + 12345 + 7 * self.sr) % 2**64], dtype=np.uint64)
        self.lam = self.nu * (2 * math.pi / n) ** 2
        self.absamp = False
        self.t = 0

    def _go(self, F, k, fm, sr, st, mask):
        _colx(F, np.empty_like(F) if F is not self.f else self.g, k, fm, sr, st, self.K, self.sigma, self.sigma_m,
              self.c45, self.c15, self.qmode, self.coll, mask, MLL, NLL, ODDK, self.MI)

    def step(self, k):
        if k > 0:
            self._go(self.f, k, self.fm, self.sr, self.st, ALLM)
            self.t += k

    def kernel_one(self, F, sr, fm):
        self._go(F, 1, fm, sr, self._kst, self.mask)


class FRCol(cx.FCol):
    """FD in relaxation form (``_fdrelax``), mesh ratio d (exact scheme: FTCS with d_eff = om_hat fl(d / om_hat))."""

    def __init__(self, prec, n, d, om, U, reps, rounding, salt="", init="dither"):
        self.prec, self.n, self.U, self.reps, self.scheme, self.om = prec, n, U, reps, "fd_relax", om
        self.nu = d
        self.seed = cx.seed_of(f"{TAG}|fdr|{prec}|{n}|{d!r}|{om!r}|{U!r}|{reps}|{salt}")
        y = np.arange(n)
        self.mode = np.sin(2 * math.pi * y / n)
        ex = np.ascontiguousarray(np.broadcast_to(U * self.mode, (reps, 1, n)))
        self.f = np.ascontiguousarray(dither(ex.copy(), prec, self.seed) if init == "dither" and prec != "fp64"
                                      else ex.copy())
        self.g = np.empty_like(self.f)
        self.fm = F64 if rounding == "fp64" else _FMT[prec]
        self.sr = {"sr": 1, "rz": 2}.get(rounding, 0)
        ar = None if prec == "fp64" else Arith(prec)
        self.om_hat = om if ar is None else float(ar.const(om))
        self.dp = d / self.om_hat if ar is None else float(ar.const(d / self.om_hat))
        self.nu_used = self.om_hat * self.dp
        self.st = np.array([(self.seed * 1000003 + 12345 + 7 * self.sr) % 2**64], dtype=np.uint64)
        self.a = 1.0 - self.nu_used * cx.kh2(n)
        self.lam = -math.log(self.a)
        self.t = 0

    def step(self, k):
        if k > 0:
            _fdrelax(self.f, self.g, k, self.fm, self.sr, self.st, self.dp, self.om_hat)
            self.t += k

    def kernel_one(self, F, sr, fm):
        _fdrelax(F, np.empty_like(F), 1, fm, sr, self._kst, self.dp, self.om_hat)


LBM_VAR = {"lbm": "horner", "lbm_split": "split", "lbm_linear": "linear"}


def make_runner(j, rounding=None, init="dither", reps=None, mask=ALLM):
    rnd = rounding or j["rounding"]
    R = reps or j["reps"]
    s = j["scheme"]
    salt = TAG + j.get("salt", "")
    if s in LBM_VAR:
        return XCol(j["prec"], j["n"], j["om"], j["U"], R, rnd, LBM_VAR[s], j.get("om_m"), j.get("coll", "std"),
                    j.get("salt", ""), init, mask)
    if s == "fd_relax":
        return FRCol(j["prec"], j["n"], j["d"], j["om"], j["U"], R, rnd, j.get("salt", ""), init)
    if s in cx.FTCS_MODE:
        return cx.FCol(j["prec"], j["n"], j["nu"], j["U"], R, rnd, s, salt, init)
    if s == "d1q3":
        return cx.D3Col(j["prec"], j["n"], j["om"], j["U"], R, rnd, salt, init)
    if s == "l2d":
        return cx.L2D(j["prec"], j["n"], j["om"], j["U"], R, rnd, tuple(j.get("kvec", (0, 1))), salt, init)
    raise ValueError(s)


def chi_of(j):
    if j["scheme"] == "fd_relax":
        return j["d"] * cx.kh2(j["n"]) / EPS[j["prec"]]
    return cx.chi_of(j)


def jkey(j):
    return json.dumps({k: j[k] for k in sorted(j)}, sort_keys=True, default=str)


# --- measurement ----------------------------------------------------------------------------------------------

def rates_v(t, a, lam, w=sl.WIN):
    """Vectorised ``sr_law._rates`` (window fit of ln A; NaN where A is not positive throughout the window)."""
    sel = (lam * t >= w[0] - 1e-12) & (lam * t <= w[1] + 1e-12)
    ts, A = t[sel], a[sel]
    g = sl.ols_weights(ts)
    ok = np.all(np.isfinite(A) & (A > 0), axis=0)
    la = np.log(np.where(A > 0, A, 1.0))
    r = -(g @ la)
    return np.where(ok, r, np.nan)


def measure_x(a, ne=1.0):
    """``counterexamples.measure`` plus beta_lin = -slope(A / A_64 - 1) / r_64 over the window (defined for every
    replica) and the count of replicas lost by the log fit.  beta agrees with ``measure`` (``selftest``)."""
    b = a.companion()
    assert np.array_equal(a.f, b.f)
    lam = a.lam
    steps = math.ceil(ne / lam)
    every = max(1, int(1 / (lam * sl.SPD)))
    marks = sorted(set(range(0, steps + 1, every)) | {steps})
    A, B = [], []
    for m in marks:
        a.step(m - a.t)
        b.step(m - b.t)
        A.append(np.asarray(a.amp(), float).reshape(-1))
        B.append(np.asarray(b.amp(), float).reshape(-1))
    t = np.array(marks, float)
    A, B = np.array(A), np.array(B)
    r, r64 = rates_v(t, A, lam), rates_v(t, B, lam)
    sel = (lam * t >= sl.WIN[0] - 1e-12) & (lam * t <= sl.WIN[1] + 1e-12)
    gw = sl.ols_weights(t[sel])
    blin = -(gw @ (A[sel] / B[sel] - 1.0)) / r64
    i1 = int(np.argmin(np.abs(lam * t - 1.0)))
    out = {"beta": sl._f(r / r64 - 1), "beta_lin": sl._f(blin), "r64": sl._f(r64), "dA_1": sl._f(A[i1] / B[i1] - 1),
           "steps": steps, "nan": int(np.sum(~np.isfinite(r)))}
    if ne > 1.0:
        from rz_scan import passage
        out["beta_1"] = sl._f(passage(t, B, 1.0) / passage(t, A, 1.0) - 1)
    return out


# --- designs ------------------------------------------------------------------------------------------------------

K1_OMS = (0.6, 1.0, 1.2, 1.5, 1.9, 1.98)
COLLS = ("std", "mrt", "proj")
TRT_OMS = (1.2, 1.5, 1.9)


def pt(test, kind, prec, scheme, n, reps, **kw):
    rnd = {"sr": "sr", "rz": "rz", "rtn": "rne"}[kind]
    return {"test": test, "kind": kind, "rounding": rnd, "prec": prec, "scheme": scheme, "n": int(n), "U": U_DEF,
            "reps": reps, **kw}


def design_K1():
    out = []
    for prec in PRECS:
        eps = EPS[prec]
        for om in K1_OMS:
            for coll in COLLS:
                for chi in (0.3, 3.0):
                    n = round(cx.n_lbm(prec, om, chi))
                    if n >= 8:
                        out.append(pt("K1", "sr", prec, "lbm", n, 64, om=om, coll=coll, block="K1c", chi_t=chi))
                for n in (32, 64):
                    chi = cx.nu_of(om) * (2 * math.pi / n) ** 2 / eps
                    if 0.01 <= chi <= 30:
                        out.append(pt("K1", "sr", prec, "lbm", n, 64, om=om, coll=coll, block="K1n",
                                      chi_t=round(chi, 4)))
        for op in TRT_OMS:
            for omm in TRT_OMS:
                n = round(cx.n_lbm(prec, op, 0.3))
                for coll in COLLS:
                    out.append(pt("K1", "sr", prec, "lbm", n, 64, om=op, om_m=omm, coll=coll, block="K1t", chi_t=0.3))
    return out


def design_K1rz():
    out = []
    for coll in COLLS:
        for om in (0.6, 1.0, 1.5, 1.9):
            n = round(cx.n_lbm("fp32", om, 300.0))
            out.append(pt("K1", "rz", "fp32", "lbm", n, 4, om=om, coll=coll, block="K1z32", chi_t=300.0))
            for prec in PRECS:
                out.append(pt("K1", "rz", prec, "lbm", 12, 8, om=om, coll=coll, block="K1z16"))
    return out


def rtn_scan(test, prec, scheme, om, block, chi_lo=0.1, chi_hi=6.0, maxpts=40, reps=16, nmin=8, nmax=400, **kw):
    lo, hi = cx.n_lbm(prec, om, chi_hi), cx.n_lbm(prec, om, chi_lo)
    ns = list(range(max(nmin, math.ceil(lo)), min(nmax, math.floor(hi)) + 1))
    if len(ns) > maxpts:
        idx = np.unique(np.round(np.linspace(0, len(ns) - 1, maxpts)).astype(int))
        ns = [ns[i] for i in idx]
    return [pt(test, "rtn", prec, scheme, n, reps, om=om, block=block, **kw) for n in ns]


def design_K1rtn():
    out = []
    for prec in PRECS:
        for om in (1.2, 1.5, 1.9):
            for coll in COLLS:
                out += rtn_scan("K1", prec, "lbm", om, "K1r", coll=coll)
    return out


K2_D = (0.05, 0.25)


def design_K2():
    out = []
    for prec in PRECS:
        eps = EPS[prec]
        for d in K2_D:
            for chi in (0.3, 3.0):
                x = chi * eps / (4 * d)
                n = round(math.pi / math.asin(math.sqrt(x)))
                if n < 8:
                    continue
                dd = chi * eps / cx.kh2(n)  # chi exact at the integer N (d recomputed, as test A)
                out.append(pt("K2", "sr", prec, "ftcs_d", n, 64, nu=dd, block="K2", d_t=d, chi_t=chi))
                for om in K1_OMS:
                    out.append(pt("K2", "sr", prec, "fd_relax", n, 64, d=dd, om=om, block="K2", d_t=d, chi_t=chi))
    return out


K5_PTS = ((8, 1.2), (8, 1.5), (8, 1.9), (12, 1.2), (12, 1.5), (12, 1.9))


def design_K5():
    """K5a: the powered mean test (replicas set per point from the registered prediction, ``k5_reps``)."""
    out = []
    for prec in PRECS:
        for n, om in K5_PTS:
            out.append(pt("K5", "sr", prec, "lbm", n, 0, om=om, coll="std", block="K5a"))
    return out


K5B = (("bf16", 41, 1.98, 20.48), ("bf16", 41, 1.98, 2.56), ("bf16", 66, 1.95, 20.48), ("bf16", 94, 1.9, 20.48),
       ("bf16", 172, 1.7, 20.48), ("bf16", 24, 1.98, 20.48), ("bf16", 38, 1.95, 20.48), ("bf16", 54, 1.9, 20.48),
       ("bf16", 13, 1.98, 20.48), ("bf16", 21, 1.95, 20.48), ("fp16", 117, 1.98, 20.48), ("fp16", 488, 1.7, 20.48))


def design_K5b():
    """K5b: the WP2 points above the band or with lost replicas, re-run (new seeds, amplitude estimators)."""
    return [dict(pt("K5", "sr", prec, "lbm", n, 64, om=om, coll="std", block="K5b"), U=r * EPS[prec])
            for prec, n, om, r in K5B]


def design_K6():
    out = []
    for om in K6_OMS:
        n = round(cx.n_lbm("fp32", om, 300.0))
        out.append(pt("K6", "rz", "fp32", "lbm", n, 4, om=om, coll="std", block="K6a", chi_t=300.0))
    for prec in PRECS:  # H2 design, FD forms w and a under RZ
        for kn in cx.H_KN:
            for chi in cx.H_CHI_FD:
                x = chi * EPS[prec] / (4 * kn / 3)
                if x >= 1:
                    continue
                n = round(math.pi / math.asin(math.sqrt(x)))
                if n >= 8:
                    for s in ("ftcs_d", "ftcs_w", "ftcs_a"):
                        out.append(pt("K6", "rz", prec, s, n, 8, nu=chi * EPS[prec] / cx.kh2(n), block="K6b", kn_t=kn,
                                      chi_t=chi))
    for op in TRT_OMS:
        for omm in TRT_OMS:
            n = round(cx.n_lbm("fp32", op, 300.0))
            out.append(pt("K6", "rz", "fp32", "lbm", n, 4, om=op, om_m=omm, coll="std", block="K6c32", chi_t=300.0))
            out.append(pt("K6", "rz", "fp16", "lbm", 12, 8, om=op, om_m=omm, coll="std", block="K6c16"))
    return out


K6_OMS = (0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.7, 1.75, 1.8, 1.9, 1.95)
K7_OMS = (1.15, 1.35, 1.55, 1.7, 1.85)


def design_K7():
    out = []
    for prec in ("bf16", "fp16"):
        for om in K7_OMS:
            for s in ("lbm", "lbm_linear", "d1q3"):
                kw = {"coll": "std"} if s != "d1q3" else {}
                out += rtn_scan("K7", prec, s, om, "K7", **kw)
    return out


def design_Z12():
    """v12: the RZ points re-run after the TwoSum fix of ``_colx`` (standard and projected collisions of K1z32 / K1z16,
    and K6a), with the keys of the v11 runs (``scripts/v12_checks.py rz`` pairs them)."""
    return [j for j in design_K1rz() if j["coll"] != "mrt"] + [j for j in design_K6() if j["block"] == "K6a"]


DESIGNS = {"K1": design_K1, "K1rz": design_K1rz, "K1rtn": design_K1rtn, "K2": design_K2, "K5": design_K5, "K5b": design_K5b,
           "K6": design_K6, "K7": design_K7, "Z12": design_Z12}


def specs(tests):
    out, seen = [], set()
    for t in tests:
        for j in DESIGNS[t]():
            if t == "K5" and j["reps"] == 0:
                j["reps"] = k5_reps(j)
            k = jkey(j)
            if k not in seen:
                seen.add(k)
                out.append(j)
    return out


NS_PER = {"lbm": 0.55e-6, "lbm_split": 0.55e-6, "lbm_linear": 0.55e-6, "d1q3": 0.12e-6, "fd_relax": 0.08e-6,
          "ftcs_a": 0.05e-6, "ftcs_d": 0.05e-6, "ftcs_w": 0.05e-6, "l2d": 1.6e-6}
COLL_COST = {"std": 1.0, "mrt": 1.6, "proj": 1.3}


def cost(j):
    lam = chi_of(j) * EPS[j["prec"]]
    steps = (1.4 if j["kind"] == "rz" else 1.0) / lam
    f = COLL_COST.get(j.get("coll", "std"), 1.0) * (1.4 if j["kind"] == "sr" else 1.0)
    return steps * j["n"] * (j["reps"] + 1) * NS_PER[j["scheme"]] * f


# --- predictions ----------------------------------------------------------------------------------------------

def pred_job(j, M=sl.MDRAW):
    def make(rounding, init, reps):
        return make_runner(j, rounding, init, reps)
    if j["kind"] == "rz":
        snaps = cx.sample_c(make, j["prec"])
        cm = float(np.mean([s["c"] for s in snaps]))
        return {"c": cm, "c_snaps": snaps, "beta_pred": cm / chi_of(j)}
    snaps, lam, a = cx.sample_q(make, j["prec"], M=M)
    r = make("fp64", "exact", 1)
    p = cx.window_pred(snaps, r.lam, lam)
    eps = EPS[j["prec"]]
    p["kappa"] = [s["q"] * j["n"] / eps**2 for s in snaps]
    return p


def k5_reps(j):
    """Replicas for an expected z >= 5 of the mean V/2 against zero (z^2 = R bias^2 / sd^2), from the registered
    prediction ``results/v11_pred_K5.json`` (or computed), rounded up to a multiple of 1024, at most 2^19."""
    path = os.path.join(RES, "v11_pred_K5.json")
    key = jkey(dict(j, reps=0))
    if os.path.exists(path):
        P = {r["key"]: r for r in json.load(open(path))}
        p = P[key]
    else:
        p = pred_job(dict(j, reps=1))
    R = 25.0 * (p["beta_sd"] / p["beta_bias"]) ** 2
    return int(min(2**19, 1024 * math.ceil(R / 1024)))


def predict(tests, njobs):
    for t in tests:
        js = [j for j in DESIGNS[t]() if j["kind"] in ("sr", "rz")]
        rows = []
        with ProcessPoolExecutor(njobs) as ex:
            futs = {ex.submit(pred_job, dict(j, reps=max(j["reps"], 1))): j for j in js}
            for fu in as_completed(futs):
                j = futs[fu]
                try:
                    rows.append({**j, "key": jkey(j), "chi": chi_of(j), **fu.result()})
                except Exception as e:  # reported, not hidden
                    print("prediction failed:", j, repr(e), flush=True)
        rows.sort(key=lambda r: r["key"])
        with open(os.path.join(RES, f"v11_pred_{t}.json"), "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=0)
        print(t, len(rows), "predictions", flush=True)


# --- runs -----------------------------------------------------------------------------------------------------

def work(j):
    t0 = time.time()
    res = {**j, "key": jkey(j), "chi": chi_of(j)}
    if j["reps"] > 65536:  # K5: chunks with independent seeds
        parts = []
        left, c = j["reps"], 0
        while left > 0:
            rr = min(65536, left)
            a = make_runner(dict(j, salt=f"{j.get('salt', '')}#{c}"), reps=rr)
            parts.append(measure_x(a))
            left -= rr
            c += 1
        out = {k: sum((p[k] for p in parts), []) for k in ("beta", "beta_lin", "dA_1")}
        out.update({"r64": parts[0]["r64"][:1], "steps": parts[0]["steps"], "nan": sum(p["nan"] for p in parts)})
        res.update(out)
    else:
        res.update(measure_x(make_runner(j), ne=1.4 if j["kind"] == "rz" else 1.0))
    res["seconds"] = time.time() - t0
    return res


def run(tests, raw, njobs):
    path = os.path.join(raw, "v11_runs.jsonl")
    js = specs(tests)
    done = cx.load(path)
    todo = [j for j in js if jkey(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h (estimate)", flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a", encoding="utf-8") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            bb = [x for x in r["beta"] if x is not None]
            print(json.dumps({k: r.get(k) for k in ("test", "block", "prec", "scheme", "coll", "n", "om", "om_m",
                                                     "kind")}
                             | {"chi": round(r["chi"], 4), "beta": round(float(np.mean(bb)), 4) if bb else None,
                                "sd": round(float(np.std(bb, ddof=1)), 4) if len(bb) > 1 else None,
                                "nan": r["nan"], "s": round(r["seconds"], 1)}), flush=True)


def compact(raw):
    rows = cx.load(os.path.join(raw, "v11_runs.jsonl"))
    old = cx.load(os.path.join(RES, "v11_runs.jsonl.gz"))
    old.update(rows)
    with gzip.open(os.path.join(RES, "v11_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for k in sorted(old):
            fh.write(json.dumps(old[k], separators=(",", ":")) + "\n")
    print(len(old), "rows")


def estimate(tests):
    by = {}
    for j in specs(tests):
        k = (j["test"], j.get("block"), j["kind"], j.get("coll"))
        c = by.setdefault(k, [0, 0.0])
        c[0] += 1
        c[1] += cost(j)
    for k, (n, s) in sorted(by.items(), key=str):
        print(k, n, f"{s / 3600:.3f} core-h")
    print("total", f"{sum(v[1] for v in by.values()) / 3600:.2f} core-h")


def time_one(tests):
    """Time the most expensive job of each (block, coll, kind) at a tenth of its replicas (>= 4) and compare with the
    estimate."""
    groups = {}
    for j in specs(tests):
        k = (j["test"], j.get("block"), j.get("coll"), j["scheme"], j["kind"])
        if k not in groups or cost(j) > cost(groups[k]):
            groups[k] = j
    for k, j in groups.items():
        jj = dict(j, reps=max(4, j["reps"] // 10), salt="timing")
        t0 = time.time()
        work(jj)
        dt = time.time() - t0
        print(k, f"n {j['n']} reps {jj['reps']}: {dt:.1f} s measured, {cost(jj):.1f} s estimated "
              f"(x{dt / max(cost(jj), 1e-9):.2f}); full job {cost(j) * dt / max(cost(jj), 1e-9) / 3600:.3f} core-h",
              flush=True)


# --- K3: decomposition of the sampled kick, per-operation count -----------------------------------------------------

def pre_odd(kick):
    """Post-streaming kick (9, M, n) -> pre-streaming x-odd (3, M, n)."""
    pre = np.stack([np.roll(kick[i], -sl.CY[i], axis=-1) for i in range(9)])
    return sl.odd(pre)


def jpq_rows(u):
    """Split the pre-streaming functional u (3, n) on (a0, a+, a-) into its action on J, Pi, Q:
    a0 = 2J/3 - Q, a+ = (Q + J/3 + Pi)/2, a- = (Q + J/3 - Pi)/2."""
    u0, up, um = u
    return 2 * u0 / 3 + (up + um) / 6, (up - um) / 2, -u0 + (up + um) / 2


def decomp_snap(c, prec, S, M, masks=(ALLM, EQ, REL, STO)):
    """Single SR steps of the stored state S (9, 1, n): q (in kappa units) by J / ghost part and by mask group."""
    mdl = c.model()
    ws, a = mdl.shear_k(), mdl.a
    u = mdl.unstream_rows(ws[None])[0]
    uJ, uP, uQ = jpq_rows(u)
    A = float(c.amp(S)[0])
    eps = EPS[prec]
    norm = c.n / (eps**2 * (a * A) ** 2)
    E = S.copy()
    c._go(E, 1, F64, 0, np.zeros(1, np.uint64), ALLM)
    out = {}
    for mk in masks:
        F = np.ascontiguousarray(np.repeat(S, M, axis=1))
        c._go(F, 1, _FMT[prec], 1, c._kst, mk)
        o = pre_odd(F - E)
        if mk == ALLM:
            a0, ap, am = o
            J, P, Q = a0 + ap + am, ap - am, ap + am - (a0 + ap + am) / 3
            dJ = np.einsum("y,my->m", uJ, J)
            dG = np.einsum("y,my->m", uP, P) + np.einsum("y,my->m", uQ, Q)
            d = dJ + dG
            out.update({"kappa": float(d.var(ddof=1)) * norm, "kappa_J": float(dJ.var(ddof=1)) * norm,
                        "kappa_G": float(dG.var(ddof=1)) * norm,
                        "kappa_JG": 2 * float(np.cov(dJ, dG)[0, 1]) * norm})
        else:
            d = np.einsum("cy,cmy->m", u, o)
            out[f"kappa_m{mk}"] = float(d.var(ddof=1)) * norm
    return out, u, a, A


def k3_job(cfg):
    """One (prec, n, omega, variant): kick decomposition at the snapshots and the per-operation count."""
    prec, n, om, var = cfg["prec"], cfg["n"], cfg["om"], cfg["variant"]
    lamts, M = cfg.get("lamts", (0.0, 0.2, 0.6, 1.0, 2.0)), cfg.get("M", 512)
    c = XCol(prec, n, om, U_DEF, 1, "fp64", var, None, "std", "K3", "exact")
    c._kst = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    rows = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), prec, c.seed + c.t + 1)
        d, u, a, A = decomp_snap(c, prec, S, M)
        rec = {"lamt": lt, "t": c.t, **d}
        if lt in cfg.get("count_at", (0.6,)):
            rec.update(op_count(c, prec, S, u, a, A))
        rows.append(rec)
    return {**cfg, "sigma": c.sigma, "snaps": rows}


@nb.njit(cache=True)
def _rne_arr(x, fm):
    out = np.empty_like(x)
    st = np.zeros(1, np.uint64)
    for i in range(x.size):
        out.flat[i] = _round(x.flat[i], fm, 0, st)
    return out


class Chain:
    """The standard BGK collision of ``_colx`` (coll 0) as named operations on node arrays (n,), pre-streaming.
    ``rnd``: operands rounded RNE to the format and every exact result y_k recorded; ``pert``: (name, h) adds h to
    the result of operation ``name`` (fp64 linear response)."""

    def __init__(self, c, prec):
        self.c, self.fm = c, _FMT[prec]

    def op(self, name, y):
        if self.rec is not None:
            self.rec[name] = y.copy()
            return _rne_arr(y, self.fm)
        if self.pert is not None and self.pert[0] == name:
            return y + self.pert[1]
        return y

    def run(self, G, rec=None, pert=None):
        self.rec, self.pert = rec, pert
        c, o = self.c, self.op
        cxv, cyv = (0, 1, 0, -1, 0, 1, -1, -1, 1), (0, 0, 1, 0, -1, 1, 1, -1, -1)
        m = G[0]
        for i in range(1, 9):
            m = o(f"m{i}", m + G[i])
        jx = G[1]
        for i, s in ((3, -1), (5, 1), (6, -1), (7, -1), (8, 1)):
            jx = o(f"jx{i}", jx + s * G[i])
        jy = G[2]
        for i, s in ((4, -1), (5, 1), (6, 1), (7, -1), (8, -1)):
            jy = o(f"jy{i}", jy + s * G[i])
        R = o("R", 36.0 + m)
        drho = o("drho", m / 36.0)
        rho = o("rho", R / 36.0)
        ux = o("ux", jx / R)
        uy = o("uy", jy / R)
        usq = o("usq", o("uxux", ux * ux) + o("uyuy", uy * uy))
        b = o("b", c.c15 * usq)
        post = []
        feqs = []
        for i in range(9):
            if cxv[i] == 0:
                cu = cyv[i] * uy
            elif cyv[i] == 0:
                cu = cxv[i] * ux
            else:
                cu = o(f"cu{i}", cxv[i] * ux + cyv[i] * uy)
            if c.qmode == 0:
                a = o(f"a{i}", o(f"45cu{i}", c.c45 * cu) + 3.0)
                a = o(f"acu{i}", a * cu)
                P = o(f"P{i}", a - b)
            else:
                aq = o(f"aq{i}", o(f"45cu{i}", c.c45 * cu) * cu)
                P = o(f"P{i}", o(f"3cu{i}", 3.0 * cu) + o(f"aqb{i}", aq - b))
            feqs.append(o(f"K{i}", c.K[i] * o(f"eq{i}", drho + o(f"rhoP{i}", rho * P))))
        for i in range(9):
            neq = o(f"neq{i}", G[i] - feqs[i])
            v = o(f"bq{i}", o(f"sneq{i}", c.sigma * neq) - neq)
            post.append(o(f"post{i}", feqs[i] + v))
        return np.stack(post)


FMT_P = {"fp16": (11, -14), "bf16": (8, -126), "fp32": (24, -126)}


def ulp_frac(y, prec):
    p, emin = FMT_P[prec]
    ay = np.abs(y)
    _, ex = np.frexp(np.where(ay > 0, ay, 1.0))
    e = np.where(ay > 0, np.maximum(ex - 1, emin), emin)
    ulp = np.ldexp(1.0, e - p + 1)
    fr = ay / ulp - np.floor(ay / ulp)
    return ulp, fr, (ay < 2.0**emin) & (ay > 0)


LOGM_REG = 1 / (2 * math.log(2))  # registered <1/m^2> (an arithmetic slip: the log-uniform value is 3 / (8 ln 2))
LOGM = 3 / (8 * math.log(2))


def op_count(c, prec, S, u, a, A):
    """Second-moment per-operation count at the stored state S: kappa_count (exact p), (a priori, measured exact
    fractions), (a priori, no exact results), and the per-group split of the a-priori count."""
    ch = Chain(c, prec)
    G = S[:, 0, :]
    rec = {}
    ch.run(G, rec=rec)
    base = ch.run(G)
    eps = EPS[prec]
    norm = c.n / (eps**2 * (a * A) ** 2)
    p, emin = FMT_P[prec]
    tot = {"exact_p": 0.0, "apriori": 0.0, "apriori_c": 0.0, "apriori_f0": 0.0}
    groups = {}
    h = 1e-6 * float(np.abs(G).max() + 1e-300)
    for name, y in rec.items():
        resp = (ch.run(G, pert=(name, np.full_like(y, h))) - base) / h  # (9, n), local per node
        s = np.einsum("cy,cy->y", u, sl.odd(resp[:, None, :])[:, 0, :])
        ulp, fr, sub = ulp_frac(y, prec)
        exact = fr == 0
        fex = float(exact.mean())
        v_exact = ulp**2 * fr * (1 - fr)
        v_norm = (2.0 / 3.0) * eps**2 * y**2  # times <1/m^2>
        v_sub = ulp**2 / 6.0
        nz = y != 0  # a zero result of rounded operands is exact
        v_n = np.where(nz & ~sub, v_norm, 0.0)
        v_s = np.where(sub, v_sub, 0.0)
        k_ex = float(np.sum(s**2 * v_exact)) * norm
        k_ap = float(np.sum(s**2 * (LOGM_REG * v_n + v_s))) * (1 - fex) * norm
        k_c = float(np.sum(s**2 * (LOGM * v_n + v_s))) * (1 - fex) * norm
        k_f0 = float(np.sum(s**2 * (LOGM * v_n + v_s))) * norm
        tot["exact_p"] += k_ex
        tot["apriori"] += k_ap
        tot["apriori_c"] += k_c
        tot["apriori_f0"] += k_f0
        grp = op_group(name)
        gg = groups.setdefault(grp, {"exact_p": 0.0, "apriori": 0.0, "apriori_c": 0.0, "sites": 0, "fex_sum": 0.0})
        gg["exact_p"] += k_ex
        gg["apriori"] += k_ap
        gg["apriori_c"] += k_c
        gg["sites"] += 1
        gg["fex_sum"] += fex
    for g in groups.values():
        g["fex"] = g.pop("fex_sum") / g["sites"]
    return {"count_" + k: v for k, v in tot.items()} | {"count_groups": groups}


def op_group(name):
    import re
    for g, pat in (("moments", r"^(m|jx|jy)\d$"), ("divide", r"^(R|drho|rho|ux|uy)$"), ("usq", r"^(usq|uxux|uyuy|b)$"),
                   ("poly", r"^(cu|45cu|a|acu|P|aq|3cu|aqb)\d$"), ("feq", r"^(rhoP|eq|K)\d$"), ("neq", r"^neq\d$"),
                   ("relax", r"^(sneq|bq)\d$"), ("store", r"^post\d$")):
        if re.match(pat, name):
            return g
    return "other"


K3_OMS = (0.6, 0.8, 1.0, 1.2, 1.5, 1.7, 1.9, 1.98)
K3_N = (16, 32, 64, 128)


def k3(njobs):
    cfgs = []
    for prec in PRECS:
        for var in ("horner", "split", "linear"):
            for n in K3_N:
                for om in K3_OMS:
                    cfgs.append({"prec": prec, "variant": var, "n": n, "om": om,
                                 "count_at": (0.0, 0.2, 0.6, 1.0, 2.0) if n == 32 else (0.6,)})
    rows = []
    with ProcessPoolExecutor(njobs) as ex:
        futs = {ex.submit(k3_job, c): c for c in cfgs}
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            s = r["snaps"][2]
            print(r["prec"], r["variant"], r["n"], r["om"], f"kappa {s['kappa']:.3f} J {s['kappa_J']:.3f} "
                  f"count {s.get('count_exact_p', float('nan')):.3f} / {s.get('count_apriori', float('nan')):.3f}",
                  flush=True)
    rows.sort(key=lambda r: (r["prec"], r["variant"], r["n"], r["om"]))
    with open(os.path.join(RES, "v11_K3_samples.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=0)


# --- K4: kick sampled at the 2D state ----------------------------------------------------------------------------

CX9 = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)
CY9 = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)


def functional_2d(n, kvec, omega, ep, K):
    """w (9, n, n) on post-streaming kicks: change of the measured amplitude (sin(k . x) projection of the polarised
    velocity) carried by the shear modes at +-k, from the 9 x 9 symbol of the linear BGK step; and the eigenvalue a."""
    E = np.array([[K[i] * (1 + 3 * (CX9[i] * CX9[j] + CY9[i] * CY9[j])) / 36 for j in range(9)] for i in range(9)])
    C = omega * E + (1 - omega) * np.eye(9)
    X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    cpol = CX9 * ep[0] + CY9 * ep[1]
    snm = np.sin(2 * math.pi * (kvec[0] * X + kvec[1] * Y) / n)
    w = np.zeros((9, n, n))
    nu = (1 / omega - 0.5) / 3
    kk = (2 * math.pi / n) ** 2 * (kvec[0] ** 2 + kvec[1] ** 2)
    a = None
    for sgn in (1, -1):
        kx, ky = sgn * 2 * math.pi * kvec[0] / n, sgn * 2 * math.pi * kvec[1] / n
        S = np.diag(np.exp(-1j * (kx * CX9 + ky * CY9)))
        Mk = S @ C
        mu, Rv = np.linalg.eig(Mk)
        carries = np.abs(cpol @ Rv) > 0.1 * np.linalg.norm(Rv, axis=0)
        idx = int(np.argmin(np.where(carries, np.abs(mu - (1 - nu * kk)), np.inf)))
        r = Rv[:, idx]
        _, _, vh = np.linalg.svd((Mk - mu[idx] * np.eye(9)).conj().T)
        lft = vh[-1].conj()
        ph = np.exp(1j * (kx * X + ky * Y))
        V = r[:, None, None] * ph[None]
        W = lft.conj()[:, None, None] * ph.conj()[None] / (n * n * (lft.conj() @ r))
        coef = ((cpol @ V.reshape(9, -1)).reshape(n, n) / 36.0 * snm).sum() / (snm**2).sum()
        w += (coef * W).real
        a = float(mu[idx].real)
    return w, a


def sample_q2d(j, M=512, chunk=64, lamts=sl.LAMTS):
    c = make_runner(j, "fp64", "exact", 1)
    sr_runner = make_runner(j, "sr", "dither", chunk)
    fa = c.fast
    w, a = functional_2d(j["n"], tuple(j.get("kvec", (0, 1))), 2.0 - float(fa.args[3]), c.ep, fa.K)
    kst = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    out = []
    for lt in lamts:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), j["prec"], c.seed + c.t + 1)
        A = float(np.asarray(c.amp(S)).ravel()[0])
        E = copy.deepcopy(c)
        E.fast.f = S.copy()
        E.step(1)
        ds = []
        for _ in range(M // chunk):
            sr_runner.fast.f = np.ascontiguousarray(np.repeat(S, chunk, axis=1))
            sr_runner.fast.g = np.empty_like(sr_runner.fast.f)
            sr_runner.fast.st = kst
            sr_runner.step(1)
            kick = sr_runner.f - E.f
            ds.append(np.einsum("ixy,imxy->m", w, kick))
        d = np.concatenate(ds)
        out.append({"lamt": lt, "A": A, "q": float(d.var(ddof=1)) / (a * A) ** 2})
    return out, a, c


def k4_job(r):
    j = {"test": "D", "prec": r["prec"], "scheme": "l2d", "n": r["n"], "om": r["om"], "U": 0.01,
         "kvec": tuple(r.get("kvec") or (0, 1)), "reps": 16}
    snaps, a, c = sample_q2d(j)
    lam = -math.log(a)
    p = cx.window_pred(snaps, c.lam, lam)
    eps = EPS[r["prec"]]
    return {**{k: r.get(k) for k in ("block", "prec", "n", "om", "kvec", "chi_t", "sd", "sd95", "sd_pred", "nfin")},
            "chi": c.lam / eps, "sd_pred2d": p["beta_sd"], "bias_pred2d": p["beta_bias"],
            "kappa2d": [s["q"] * r["n"] ** 2 / eps**2 for s in snaps], "ratio2d": r["sd"] / p["beta_sd"]}


def k4(njobs):
    import counterexamples_analysis as an
    pts = [p for p in an.sr_table("D") if p["block"] in ("D2S", "DOS")]
    with ProcessPoolExecutor(njobs) as ex:
        rows = list(ex.map(k4_job, pts))
    with open(os.path.join(RES, "v11_K4_pred.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    for r in rows:
        print(r["block"], r["prec"], r["n"], r["om"], r["kvec"], f"sd {r['sd']:.4g} old pred {r['sd_pred']:.4g} "
              f"2d pred {r['sd_pred2d']:.4g} ratio {r['ratio2d']:.3f}", flush=True)


# --- K6: per-operation RZ count in fp32 ---------------------------------------------------------------------------

def k6ops_job(cfg):
    import rz_theory
    rz_theory.EPS.setdefault("fp32", 2.0**-24)
    r = rz_theory.work(cfg)
    post = sum(o["c"] for k, o in r["ops"].items() if k.startswith("post"))
    return {**{k: r[k] for k in ("prec", "omega", "omega_eff", "steps", "bit_identical", "c_total", "c_total_se",
                                 "c_sum")}, "kappa_post": post, "B": (r["c_sum"] - post) / r["omega_eff"],
            "exact_post": float(np.mean([o["exact"] for k, o in r["ops"].items() if k.startswith("post")])),
            "groups": rz_theory.grouped(r["ops"])}


def k6ops(njobs):
    cfgs = [{"prec": p, "omega": om} for p in ("fp32",) for om in K6_OMS]
    with ProcessPoolExecutor(njobs) as ex:
        rows = list(ex.map(k6ops_job, cfgs))
    with open(os.path.join(RES, "v11_K6_ops.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(r["prec"], r["omega"], f"c_total {r['c_total']:.3f} c_sum {r['c_sum']:.3f} kappa_post "
              f"{r['kappa_post']:.3f} B {r['B']:.3f}", flush=True)


def k6dec_job(j):
    """Single-step RZ decomposition of c by mask group (eq / rel / store) at one point."""
    out = {}
    for name, mk in (("all", ALLM), ("eq", EQ), ("rel", REL), ("sto", STO)):
        def make(rounding, init, reps, mk=mk):
            return make_runner(j, rounding, init, reps, mask=mk)
        snaps = cx.sample_c(make, j["prec"])
        out[name] = float(np.mean([s["c"] for s in snaps]))
    return {**j, "key": jkey(j), "c_dec": out}


# --- self-test --------------------------------------------------------------------------------------------------

def selftest():
    import theory_lab
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)
    # 1. default path bit-identical to theory_lab.run_col (RNE, SR, RZ; horner, split, linear; BGK, TRT)
    for prec in PRECS:
        for rnd in ("rne", "sr", "rz"):
            for var in ("horner", "split", "linear"):
                for om_m in (None, 1.7):
                    a = XCol(prec, 20, 1.37, U_DEF, 3, rnd, var, om_m, "std")
                    L = cx.LCol(prec, 20, 1.37, U_DEF, 3, rnd, var, om_m)
                    L.f, L.st = a.f.copy(), a.st.copy()
                    a.step(300)
                    L.step(300)
                    assert np.array_equal(a.f, L.f) and np.array_equal(a.st, L.st), (prec, rnd, var, om_m)
    say("1. coll=std, mask=all: bit-identical to theory_lab.run_col (populations and RNG state) after 300 steps, "
        "fp16/bf16 x RNE/SR/RZ x horner/split/linear x BGK/TRT")
    # 2. the new collisions are the same scheme in exact arithmetic (fp64)
    worst = 0.0
    for coll in ("mrt", "proj"):
        for var in ("horner", "linear"):
            for om, om_m in ((0.6, None), (1.5, None), (1.98, None), (1.2, 1.9), (1.9, 1.2)):
                s = XCol("fp16", 24, om, 0.05, 1, "fp64", var, om_m, "std", init="exact")
                t = XCol("fp16", 24, om, 0.05, 1, "fp64", var, om_m, coll, init="exact")
                f0 = np.abs(s.f).max()
                d = 0.0
                for _ in range(20):
                    s.step(100)
                    t.step(100)
                    d = max(d, float(np.abs(s.f - t.f).max() / f0))
                worst = max(worst, d)
                assert d < 1e-12, (coll, var, om, om_m, d)
    say(f"2. mrt and proj = std in fp64 (U = 0.05, N 24, 2000 steps, BGK omega 0.6/1.5/1.98, TRT (1.2,1.9)/(1.9,1.2), "
        f"horner and linear): max relative difference {worst:.2e}")
    # 3. momentum conservation of one SR step (exact sum of the stored populations): rms change of column-total J_x
    for prec in PRECS:
        res = {}
        for coll in COLLS:
            s = XCol(prec, 32, 1.9, U_DEF, 256, "sr", "horner", None, coll, salt="cons")
            J0 = (s.f[1] - s.f[3] + s.f[5] - s.f[6] - s.f[7] + s.f[8]).sum(-1)
            s.step(1)
            J1 = (s.f[1] - s.f[3] + s.f[5] - s.f[6] - s.f[7] + s.f[8]).sum(-1)
            res[coll] = float(np.sqrt(np.mean((J1 - J0) ** 2)) / EPS[prec])
        say(f"3. {prec} omega 1.9: rms change of the column momentum in one SR step / eps: " +
            ", ".join(f"{k} {v:.3g}" for k, v in res.items()))
    # 4. FD relaxation form: fp64 = FTCS with d_eff; at omega = 1 (RNE) bit-identical to the first-difference form
    import ftcs_control as fc
    for prec in PRECS:
        r = FRCol(prec, 24, 0.13, 1.0, U_DEF, 2, "rne")
        f = cx.FCol(prec, 24, 0.13, U_DEF, 2, "rne", "ftcs_d")
        f.f = r.f.copy()
        assert f.nu_used == r.dp
        r.step(200)
        f.step(200)
        assert np.array_equal(r.f, f.f), prec
        r = FRCol(prec, 24, 0.13, 1.7, U_DEF, 1, "fp64", init="exact")
        u = r.f.copy()
        r.step(50)
        v = np.empty_like(u)
        fc._ftcs(u, v, 50, F64, 0, np.zeros(1, np.uint64), r.nu_used, 2, False, -1.0)
        assert np.allclose(r.f, u, rtol=0, atol=1e-15), prec
    say("4. fd_relax: omega = 1 (RNE) bit-identical to ftcs_d with the same stored d; fp64 = FTCS with d_eff")
    # 5. measure_x reproduces counterexamples.measure (beta, r64) on one SR point
    j = pt("T", "sr", "fp16", "lbm", 24, 8, om=1.5, coll="std")
    m1 = measure_x(make_runner(j))
    m0 = cx.measure(make_runner(j))
    assert np.allclose(np.array(m1["beta"], float), np.array(m0["beta"], float), rtol=1e-9, atol=1e-12)
    say("5. measure_x beta = counterexamples.measure beta (one SR point, 8 replicas)")
    # 6. 2D functional: equals the column functional on x-invariant kicks; left eigenvector of the fp64 step
    for prec, n, om in (("fp16", 12, 1.4), ("bf16", 10, 1.8)):
        j2 = {"prec": prec, "scheme": "l2d", "n": n, "om": om, "U": 0.01, "kvec": (0, 1), "reps": 1}
        c2 = make_runner(j2, "fp64", "exact", 1)
        w, a = functional_2d(n, (0, 1), 2.0 - float(c2.fast.args[3]), c2.ep, c2.fast.K)
        mdl = sl.Model(n, float(c2.fast.args[3]))
        ws = mdl.shear_k()
        rng = np.random.default_rng(1)
        dG = rng.standard_normal((9, n))
        d2 = float(np.einsum("ixy,iy->", w, dG))
        d1 = float(np.einsum("cy,cy->", ws, sl.odd(dG[:, None, :])[:, 0, :]))
        assert abs(d2 - d1) < 1e-10 * max(1, abs(d1)) and abs(a - mdl.a) < 1e-12, (d1, d2, a, mdl.a)
    for kv in ((1, 1), (1, 2)):
        n, om = 15, 1.5
        j2 = {"prec": "bf16", "scheme": "l2d", "n": n, "om": om, "U": 1e-9, "kvec": kv, "reps": 1}
        c2 = make_runner(j2, "fp64", "exact", 1)
        w, a = functional_2d(n, kv, 2.0 - float(c2.fast.args[3]), c2.ep, c2.fast.K)
        rng = np.random.default_rng(2)
        dG = 1e-9 * rng.standard_normal(c2.f.shape)
        base = copy.deepcopy(c2)
        pert = copy.deepcopy(c2)
        pert.fast.f = c2.f + dG
        base.step(1)
        pert.step(1)
        lhs = float(np.einsum("ixy,ixy->", w, (pert.f - base.f)[:, 0]))
        rhs = a * float(np.einsum("ixy,ixy->", w, dG[:, 0]))
        assert abs(lhs - rhs) < 1e-6 * abs(rhs), (kv, lhs, rhs)
    say("6. 2D functional: = column functional (Model.shear_k) on x-invariant kicks; left eigenvector of the fp64 "
        "step for oblique waves (1,1), (1,2)")
    with open(os.path.join(RES, "v11_selftest.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# --- main ---------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--test", default="K1")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw"))
    a = ap.parse_args()
    tests = a.test.split(",")
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "estimate":
        estimate(tests)
    elif a.cmd == "time":
        time_one(tests)
    elif a.cmd == "predict":
        predict(tests, a.jobs)
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        run(tests, a.raw, a.jobs)
    elif a.cmd == "compact":
        compact(a.raw)
    elif a.cmd == "k3":
        k3(a.jobs)
    elif a.cmd == "k4":
        k4(a.jobs)
    elif a.cmd == "k6ops":
        k6ops(a.jobs)
    elif a.cmd == "k6dec":
        js = [j for j in design_K6() if j["block"] in ("K6c32", "K6c16")]
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(k6dec_job, js))
        with open(os.path.join(RES, "v11_K6_dec.json"), "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
    elif a.cmd in ("analyse", "figure"):
        import v11_analysis as an
        for t in tests:
            getattr(an, a.cmd)(t)
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
