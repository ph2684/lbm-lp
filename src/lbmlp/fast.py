"""Compiled (numba) kernel for :class:`lbmlp.d2q9.D2Q9`, same operations in the same order.

Every operation is evaluated in fp64 and rounded once to the target format.
For ``+ - * /`` on fp16, bf16 or fp32 operands fp64 has at least ``2p + 2``
significand bits, so this is the correctly rounded IEEE result, i.e. the same
value the numpy reference produces by evaluating in fp32 (16-bit targets) or
fp64 (fp32 target).  With RNE the two kernels are bit-identical
(``tests/test_fast.py``); with SR they draw different random streams.

Only DDF shifting (``shift=True``) is implemented.  Extra switches, for the
mechanism tests only (they are not in :class:`~lbmlp.d2q9.Config`):

* ``moment_rounding="sr"``: the moment sums (and, with ``accum``, the final
  rounding of the wide sums) are rounded stochastically while everything else
  stays RNE -- a dither confined to the moments.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from llvmlite import ir
from numba.core import types
from numba.extending import intrinsic

from .d2q9 import CX, CY, OPP, D2Q9

# (p, emin, max finite, 2**-(emin-p+1), 2**(emin-p+1)) per format; p = 0 means no rounding (fp64)
def _fmt(p, emin, vmax):
    return (p, emin, vmax, 2.0 ** -(emin - p + 1), 2.0 ** (emin - p + 1))


_FMT = {"fp64": (0, 0, 0.0, 1.0, 1.0), "fp32": _fmt(24, -126, float(np.finfo(np.float32).max)),
        "fp16": _fmt(11, -14, 65504.0), "bf16": _fmt(8, -126, 3.3895313892515355e38)}
# "wide" fp16: fp16 significand with the bf16 exponent range (no subnormals); mechanism tests only
WIDE16 = _fmt(11, -126, 3.3895313892515355e38)
_TWO52 = 4503599627370496.0
_SIGN = np.int64(-9223372036854775808)


@intrinsic
def _f2i(typingctx, x):
    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], ir.IntType(64))
    return types.int64(types.float64), codegen


@intrinsic
def _i2f(typingctx, x):
    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], ir.DoubleType())
    return types.float64(types.int64), codegen


_GOLD, _M1, _M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


@nb.njit(inline="always", error_model="numpy")
def _next(st):
    """splitmix64: next 64 random bits from the state ``st[0]``."""
    z = st[0] + _GOLD
    st[0] = z
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


@nb.njit(inline="always", error_model="numpy")
def _round(y, fmt, sr, st):
    """Round the fp64 value ``y`` to the format ``fmt``: ``sr`` = 0 RNE, 1 SR, 2 RZ (truncation)."""
    p, emin, vmax, sub_scale, sub_ulp = fmt
    if p == 0:
        return y
    b = _f2i(y)
    s = b & _SIGN
    a = b ^ s  # magnitude bits
    E = (a >> 52) - 1023
    if E >= emin:  # normal in the target (also catches inf / nan: returned unchanged below)
        if E == 1024:
            return y
        drop = 53 - p
        if sr == 1:
            a = ((a + np.int64(_next(st) >> np.uint64(64 - drop))) >> drop) << drop
        elif sr == 2:
            a = a & ~((1 << drop) - 1)
        else:
            a = (a + ((1 << (drop - 1)) - 1) + ((a >> drop) & 1)) & ~((1 << drop) - 1)
        out = _i2f(a)
        if out > vmax:
            out = vmax if sr == 2 else math.inf
        return -out if s else out
    if y == 0.0:
        return y
    q = y * sub_scale  # exact power-of-two scaling into units of the smallest subnormal
    if sr == 1:
        q = math.floor(q + float(_next(st) >> np.uint64(11)) * 1.1102230246251565e-16)
    elif sr == 2:
        q = math.copysign(math.floor(abs(q)), q)
    else:  # ties to even (|q| < 2**p << 2**52)
        q = math.copysign((abs(q) + _TWO52) - _TWO52, q)
    return q * sub_ulp


@nb.njit(inline="always", error_model="numpy")
def _radd(a, b, fmt, sr, st):
    """Round the exact a + b.  The fp64 sum is inexact only for bf16 with an exponent gap
    beyond fp64; RNE and SR ignore that (as in :class:`~lbmlp.precision.Arith`), RZ corrects
    it with the TwoSum error e: if fl64(a + b) is a target value and e points towards zero,
    the exact sum lies just below it in magnitude."""
    s = a + b
    r = _round(s, fmt, sr, st)
    if sr == 2 and r == s and fmt[0] > 0 and math.isfinite(s):
        bb = s - a
        e = (a - (s - bb)) + (b - bb)
        if e != 0.0 and (e < 0.0) != (s < 0.0):
            r = _round(_i2f(_f2i(s) - 1), fmt, sr, st)
    return r


@nb.njit(cache=True, error_model="numpy")  # IEEE semantics: x / 0 gives inf or nan, as in numpy
def _run(f, g, nsteps, fmt, sr, acc_fmt, mom_sr, sto_fmt, sto_sr, relax_sigma, D, K, omega, sigma,
         R_ref, has_force, F_half, KA, walls, stop_on_fixed, unchanged, st, c45, c15):
    """Advance ``f`` (9, R, NX, NY) by up to ``nsteps``; ``g`` is a buffer of the same shape.

    ``unchanged[t]`` receives the number of populations that did not change in
    step t.  Returns the number of steps taken (fewer if ``stop_on_fixed`` and
    a step left every population unchanged)."""
    fm = fmt
    use_acc = acc_fmt[0] > 0
    use_sto = sto_fmt[0] > 0
    msr = mom_sr
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    opp = (0, 3, 4, 1, 2, 7, 8, 5, 6)
    c3, c9, one = 3.0, 9.0, 1.0
    fi = np.empty(9)
    feq = np.empty(9)
    cu = np.empty(9)
    post = np.empty(9)
    for t in range(nsteps):
        for r in range(nR):
            for x in range(NX):
                for y in range(NY):
                    for i in range(9):
                        fi[i] = f[i, r, x, y]
                    # moments, sequential over directions
                    if use_acc:
                        m = fi[0]
                        for i in range(1, 9):
                            m = _round(m + fi[i], acc_fmt, False, st)
                        jx = fi[1]
                        jx = _round(jx - fi[3], acc_fmt, False, st)
                        jx = _round(jx + fi[5], acc_fmt, False, st)
                        jx = _round(jx - fi[6], acc_fmt, False, st)
                        jx = _round(jx - fi[7], acc_fmt, False, st)
                        jx = _round(jx + fi[8], acc_fmt, False, st)
                        jy = fi[2]
                        jy = _round(jy - fi[4], acc_fmt, False, st)
                        jy = _round(jy + fi[5], acc_fmt, False, st)
                        jy = _round(jy + fi[6], acc_fmt, False, st)
                        jy = _round(jy - fi[7], acc_fmt, False, st)
                        jy = _round(jy - fi[8], acc_fmt, False, st)
                        m = _round(m, fm, msr, st)
                        jx = _round(jx, fm, msr, st)
                        jy = _round(jy, fm, msr, st)
                    else:
                        m = fi[0]
                        for i in range(1, 9):
                            m = _radd(m, fi[i], fm, msr, st)
                        jx = fi[1]
                        jx = _radd(jx, -fi[3], fm, msr, st)
                        jx = _radd(jx, fi[5], fm, msr, st)
                        jx = _radd(jx, -fi[6], fm, msr, st)
                        jx = _radd(jx, -fi[7], fm, msr, st)
                        jx = _radd(jx, fi[8], fm, msr, st)
                        jy = fi[2]
                        jy = _radd(jy, -fi[4], fm, msr, st)
                        jy = _radd(jy, fi[5], fm, msr, st)
                        jy = _radd(jy, fi[6], fm, msr, st)
                        jy = _radd(jy, -fi[7], fm, msr, st)
                        jy = _radd(jy, -fi[8], fm, msr, st)
                    if has_force:
                        jx = _radd(jx, F_half[x, y], fm, sr, st)
                    # equilibrium (shifted)
                    R = _radd(R_ref, m, fm, sr, st)
                    if D == 1.0:
                        drho = m
                        rho = R
                    else:
                        drho = _round(m / D, fm, sr, st)
                        rho = _round(R / D, fm, sr, st)
                    ux = _round(jx / R, fm, sr, st)
                    uy = _round(jy / R, fm, sr, st)
                    usq = _radd(_round(ux * ux, fm, sr, st), _round(uy * uy, fm, sr, st), fm, sr, st)
                    b = _round(c15 * usq, fm, sr, st)
                    for i in range(9):
                        if cx[i] == 0:
                            c = cy[i] * uy
                        elif cy[i] == 0:
                            c = cx[i] * ux
                        else:
                            c = _radd(cx[i] * ux, cy[i] * uy, fm, sr, st)
                        cu[i] = c
                        a = _radd(_round(c45 * c, fm, sr, st), c3, fm, sr, st)
                        a = _round(a * c, fm, sr, st)
                        P = _radd(a, -b, fm, sr, st)
                        feq[i] = _round(K[i] * _radd(drho, _round(rho * P, fm, sr, st), fm, sr, st),
                                        fm, sr, st)
                    for i in range(9):
                        neq = _radd(fi[i], -feq[i], fm, sr, st)
                        if has_force:
                            ka = KA[i, x, y]
                            if cx[i] == 0:
                                q = -_round(ka * _round(c3 * ux, fm, sr, st), fm, sr, st)
                            else:
                                if cx[i] > 0:
                                    aa = _radd(one, -ux, fm, sr, st)
                                else:
                                    aa = _radd(one, ux, fm, sr, st)
                                tt = _radd(_round(c3 * aa, fm, sr, st), _round(c9 * cu[i], fm, sr, st), fm, sr, st)
                                q = _round(ka * tt, fm, sr, st)
                                if cx[i] < 0:
                                    q = -q
                            if relax_sigma:
                                v = _radd(_round(sigma * neq, fm, sr, st), -neq, fm, sr, st)
                                v = _radd(v, q, fm, sr, st)
                                v = _radd(feq[i], v, fm, sr, st)
                            else:
                                v = _radd(_round(omega * neq, fm, sr, st), -q, fm, sr, st)
                                v = _radd(fi[i], -v, fm, sr, st)
                        elif relax_sigma:
                            v = _radd(_round(sigma * neq, fm, sr, st), -neq, fm, sr, st)
                            v = _radd(feq[i], v, fm, sr, st)
                        else:
                            v = _radd(fi[i], -_round(omega * neq, fm, sr, st), fm, sr, st)
                        if use_sto:
                            v = _round(v, sto_fmt, sto_sr, st)
                        post[i] = v
                    # streaming with half-way bounce-back
                    for i in range(9):
                        yd = y + cy[i]
                        if walls and (yd < 0 or yd >= NY):
                            g[opp[i], r, x, y] = post[i]
                        else:
                            g[i, r, (x + cx[i]) % NX, yd % NY] = post[i]
        n = 0
        for i in range(9):
            for r in range(nR):
                for x in range(NX):
                    for y in range(NY):
                        if g[i, r, x, y] == f[i, r, x, y]:
                            n += 1
                        f[i, r, x, y] = g[i, r, x, y]
        unchanged[t] = n
        if stop_on_fixed and n == 9 * nR * NX * NY:
            return t + 1
    return nsteps


class Fast:
    """Wrap a constructed :class:`D2Q9` and advance it with the compiled kernel.

    The solver's constants (including ``c45``, ``c15``: set them to 0 for the
    linear equilibrium) and initial state are used as they are; ``solver.f``
    is kept in sync after every :meth:`step`, so ``solver.macroscopic()`` and
    the other diagnostics work unchanged."""

    def __init__(self, solver: D2Q9, moment_rounding: str | None = None):
        cfg = solver.cfg
        if not cfg.shift:
            raise NotImplementedError("the compiled kernel implements DDF shifting only")
        self.s = solver
        shp = solver.f.shape
        self.shape = shp
        nx, ny = shp[-2], shp[-1]
        self.f = np.ascontiguousarray(solver.f.astype(np.float64).reshape(9, -1, nx, ny))
        self.g = np.empty_like(self.f)
        self.fmt = _FMT[cfg.precision]
        mode = {"rne": 0, "sr": 1, "rz": 2}
        self.sr = mode[cfg.rounding]
        self.acc = _FMT[cfg.accum] if cfg.accum else _FMT["fp64"]
        self.mom_sr = mode[moment_rounding or cfg.rounding]
        self.sto = _FMT[cfg.storage] if cfg.storage else _FMT["fp64"]
        self.sto_sr = mode[cfg.store_rounding or cfg.rounding]
        if cfg.sr_bits:
            raise NotImplementedError("sr_bits")
        f64 = lambda v: np.ascontiguousarray(np.broadcast_to(np.asarray(v, dtype=np.float64), (nx, ny)))  # noqa: E731
        if solver.has_force:
            self.F_half = f64(solver.F_half)
            self.KA = np.ascontiguousarray(np.stack([f64(k) for k in solver.KA]))
        else:
            self.F_half = np.zeros((nx, ny))
            self.KA = np.zeros((9, nx, ny))
        self.K = np.array([float(k) for k in solver.K])
        self.args = (float(solver.D), self.K, float(solver.omega), float(solver.sigma), float(solver.R_ref))
        self.st = np.array([(int(cfg.seed) * 1000003 + 12345) % 2**64], dtype=np.uint64)

    def step(self, n: int = 1, stop_on_fixed: bool = False) -> np.ndarray:
        """Advance ``n`` steps; returns the per-step count of unchanged populations."""
        unchanged = np.zeros(n, dtype=np.int64)
        cfg = self.s.cfg
        D, K, omega, sigma, R_ref = self.args
        done = _run(self.f, self.g, n, self.fmt, self.sr, self.acc, self.mom_sr, self.sto, self.sto_sr,
                    cfg.relax == "sigma", D, K, omega, sigma, R_ref, self.s.has_force, self.F_half, self.KA,
                    self.s.walls, stop_on_fixed, unchanged, self.st,
                    float(self.s.c45), float(self.s.c15))
        self.s.t += done
        self.s.f = self.f.reshape(self.shape).astype(self.s.ar.dtype)
        return unchanged[:done]

    @property
    def size(self) -> int:
        return self.f.size


__all__ = ["Fast", "CX", "CY", "OPP"]
