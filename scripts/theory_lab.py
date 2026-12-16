"""Column D2Q9 kernel for the sqrt(nu) theory experiments (variants of lbmlp.fast._run).

Same operations in the same order as ``lbmlp.fast._run`` (shift, sigma form, no
force, no walls, NX = 1), rounded with the same ``_round``; with the default
switches it is bit-identical to ``Fast`` (checked by ``selftest``).  Switches:

* ``sigma_m``: TRT -- the antisymmetric part of the non-equilibrium relaxes with
  ``2 - sigma_m`` (sigma_m = sigma: BGK, but a different rounding sequence;
  ``sigma_m < 0`` keeps the BGK sequence);
* ``noise``: after the collision, add fp64 Gaussian noise of std ``noise`` ulp
  of each diagonal population, with the pattern (+, -, +, -) on 5..8 so that it
  enters Pi_xy only (mass, J_x, J_y untouched), and round again;
* ``linear``: drop the u^2 terms of the equilibrium (c45 = c15 = 0);
* ``pimode`` (with ``noise``): instead of one Gaussian per diagonal population
  (which, despite the description above, also kicks Q, the mass and J), draw
  one Gaussian xi per node and add (+xi, -xi, +xi, -xi) to 5..8, which changes
  Pi_xy only at the node (mass and J exact up to the final rounding; streaming
  then spreads it as a momentum flux); std(xi) = noise eps_u rms(post_5..8)
  makes the variance added to Pi at the node equal to that of the
  per-population injection;
* ``wide`` (fp16 only): fp16 significand with the bf16 exponent range (``lbmlp.fast.WIDE16``), so no
  value is subnormal; the initial state is the same fp16 one;
* ``demass``: after each step, subtract K_i <m> / 36 from every population (one rounding), <m> the column
  mean of the mass deviation m = sum_i f_i, as ``scripts/lock_cause.py`` (shifted storage only);
* ``shift=False``: store the full populations F_i (no DDF shift), the
  operation sequence of ``D2Q9`` with ``Config(shift=False)`` (checked by
  ``selftest``);
* ``qmode`` (shifted storage, ``scripts/quad_control.py``): the equilibrium deviation is
  P_i = L_i + Q_i with L_i = 3 c.u and Q_i = 4.5 (c.u)^2 - 1.5 u^2.  ``"exact"``: every operation rounded as
  usual except that Q_i is evaluated in fp64 from the rounded u and added to the rounded linear part,
  P_i = rnd(rnd(3 c.u) + Q_i) (one rounding of the sum; Q_i -> 0 gives the linear equilibrium exactly).
  ``"only"``: everything in fp64 (populations stored in fp64) except the operations of Q_i, which are rounded
  to the target format in the order of the full scheme, Q_i = rnd(rnd(rnd(4.5 c.u) c.u) - rnd(1.5 rnd(rnd(ux^2)
  + rnd(uy^2)))) with c.u = rnd(ux + uy) on the diagonals, and P_i = 3 c.u + Q_i in fp64.
  ``"split"``: Q_i rounded as in the full scheme but without the mixed rounding of 4.5 c.u + 3,
  P_i = rnd(rnd(3 c.u) + rnd(rnd(rnd(4.5 c.u) c.u) - b)) with the full scheme's c.u and b = rnd(1.5 usq);
* ``lin024``: P_i of the rest and y populations (0, 2, 4) as with the linear equilibrium, P_i = rnd(3 c.u);
* ``mass64``: the mass sum m and R, drho, rho derived from it in fp64 (unrounded);
* ``sr`` (``run_col`` only): 1 rounds every operation stochastically (``scripts/counterexamples.py``); the default
  0 is the RNE path above, unchanged.
"""
from __future__ import annotations

import math
import os
import sys
import zlib

import numba as nb
import numpy as np

from lbmlp.fast import _FMT, WIDE16, _next, _radd, _round

_F64 = _FMT["fp64"]

sys.path.insert(0, os.path.dirname(__file__))
from second_var_runs import EPS, build, fields, job, key, lam0  # noqa: E402


@nb.njit(inline="always")
def _gauss(st):
    u1 = (float(_next(st) >> np.uint64(11)) + 0.5) * 1.1102230246251565e-16
    u2 = float(_next(st) >> np.uint64(11)) * 1.1102230246251565e-16
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


@nb.njit(cache=True, error_model="numpy")
def run_col(f, g, nsteps, fm, K, sigma, sigma_m, noise, c45, c15, R_ref, st, eps, pimode=False, shift=True,
            demass=False, qmode=0, fq=_FMT["fp64"], lin024=False, mass64=False, sr=0):
    """f, g: (9, R, NY) shifted int36 populations (fp64 holding format values).  ``sr``: rounding mode of
    ``lbmlp.fast._round`` (0 RNE, the default; 1 SR).

    qmode 0: as usual; 1: exact Q (fm everywhere else); 2: only Q rounded, to ``fq`` (fm = fp64); 3: split."""
    nR, NY = f.shape[1], f.shape[2]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    opp = (0, 3, 4, 1, 2, 7, 8, 5, 6)
    pat = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0)
    c3 = 3.0
    fi = np.empty(9)
    feq = np.empty(9)
    neq = np.empty(9)
    post = np.empty(9)
    trt = sigma_m >= 0.0
    fmm = _F64 if mass64 else fm
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                for i in range(9):
                    fi[i] = f[i, r, y]
                m = fi[0]
                for i in range(1, 9):
                    m = _radd(m, fi[i], fmm, sr, st)
                jx = fi[1]
                jx = _radd(jx, -fi[3], fm, sr, st)
                jx = _radd(jx, fi[5], fm, sr, st)
                jx = _radd(jx, -fi[6], fm, sr, st)
                jx = _radd(jx, -fi[7], fm, sr, st)
                jx = _radd(jx, fi[8], fm, sr, st)
                jy = fi[2]
                jy = _radd(jy, -fi[4], fm, sr, st)
                jy = _radd(jy, fi[5], fm, sr, st)
                jy = _radd(jy, fi[6], fm, sr, st)
                jy = _radd(jy, -fi[7], fm, sr, st)
                jy = _radd(jy, -fi[8], fm, sr, st)
                if shift:
                    R = _radd(R_ref, m, fmm, sr, st)
                    drho = _round(m / 36.0, fmm, sr, st)
                else:
                    R = m
                    drho = 0.0
                rho = _round(R / 36.0, fmm, sr, st)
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
                    if lin024 and cx[i] == 0:
                        P = _round(c3 * c, fm, sr, st)
                    elif qmode == 0:
                        a = _radd(_round(c45 * c, fm, sr, st), c3, fm, sr, st)
                        a = _round(a * c, fm, sr, st)
                        P = _radd(a, -b, fm, sr, st)
                    elif qmode == 1:
                        ce = cx[i] * ux + cy[i] * uy
                        P = _round(_round(c3 * c, fm, sr, st) + (4.5 * ce * ce - 1.5 * (ux * ux + uy * uy)),
                                   fm, sr, st)
                    elif qmode == 3:
                        aq = _round(_round(c45 * c, fm, sr, st) * c, fm, sr, st)
                        P = _radd(_round(c3 * c, fm, sr, st), _radd(aq, -b, fm, sr, st), fm, sr, st)
                    else:
                        if cx[i] == 0 or cy[i] == 0:
                            cq = c
                        else:
                            cq = _round(cx[i] * ux + cy[i] * uy, fq, sr, st)
                        uq = _round(_round(ux * ux, fq, sr, st) + _round(uy * uy, fq, sr, st), fq, sr, st)
                        bq = _round(1.5 * uq, fq, sr, st)
                        aq = _round(_round(4.5 * cq, fq, sr, st) * cq, fq, sr, st)
                        P = c3 * c + _round(aq - bq, fq, sr, st)
                    if shift:
                        feq[i] = _round(K[i] * _radd(drho, _round(rho * P, fm, sr, st), fm, sr, st),
                                        fm, sr, st)
                    else:
                        Kr = _round(K[i] * rho, fm, sr, st)
                        feq[i] = _radd(Kr, _round(Kr * P, fm, sr, st), fm, sr, st)
                for i in range(9):
                    neq[i] = _radd(fi[i], -feq[i], fm, sr, st)
                for i in range(9):
                    if trt:
                        sp = _round(0.5 * _radd(neq[i], neq[opp[i]], fm, sr, st), fm, sr, st)
                        am = _round(0.5 * _radd(neq[i], -neq[opp[i]], fm, sr, st), fm, sr, st)
                        vs = _radd(_round(sigma * sp, fm, sr, st), -sp, fm, sr, st)
                        va = _radd(_round(sigma_m * am, fm, sr, st), -am, fm, sr, st)
                        v = _radd(feq[i], _radd(vs, va, fm, sr, st), fm, sr, st)
                    else:
                        v = _radd(_round(sigma * neq[i], fm, sr, st), -neq[i], fm, sr, st)
                        v = _radd(feq[i], v, fm, sr, st)
                    if noise > 0.0 and pat[i] != 0.0 and not pimode:
                        v = _round(v + pat[i] * noise * 2.0 * eps * abs(v) * _gauss(st), fm, sr, st)
                    post[i] = v
                if noise > 0.0 and pimode:
                    ss = post[5] * post[5] + post[6] * post[6] + post[7] * post[7] + post[8] * post[8]
                    xi = 0.5 * noise * eps * math.sqrt(ss) * _gauss(st)
                    for i in range(5, 9):
                        post[i] = _round(post[i] + pat[i] * xi, fm, sr, st)
                for i in range(9):
                    g[i, r, (y + cy[i]) % NY] = post[i]
        if demass:
            for r in range(nR):
                M = 0.0
                for i in range(9):
                    for y in range(NY):
                        M += g[i, r, y]
                M /= NY * 36.0
                for i in range(9):
                    for y in range(NY):
                        f[i, r, y] = _round(g[i, r, y] - K[i] * M, fm, sr, st)
        else:
            for i in range(9):
                for r in range(nR):
                    for y in range(NY):
                        f[i, r, y] = g[i, r, y]
    return nsteps


def build_unshifted(j, seed):
    """As ``second_var_runs.build`` with ``Config(shift=False)``: full populations, dithered per replica."""
    from lbmlp.d2q9 import D2Q9, Config
    from lbmlp.steady import dither
    rho, ux, uy, modes = fields(j, np.zeros(j["reps"]))
    cfg = Config(j["prec"], False, "sigma", "int36", j["scale_exp"], "rne", seed=seed)
    s = D2Q9(cfg, j["nu"], rho, ux, uy)
    if j["prec"] != "fp64":
        exact = D2Q9(Config("fp64", False, "sigma", "int36", j["scale_exp"]), j["nu"], rho, ux, uy).f
        s.f = dither(exact.astype(np.float64), j["prec"], seed).astype(s.ar.dtype)
    return s, modes


class Col:
    """Column runner built from the same initial state as scripts/second_var_runs.py."""

    def __init__(self, prec, n, nu, U=0.01, reps=16, sigma_m=-1.0, noise=0.0, linear=False, tag="T",
                 pimode=False, shift=True, scale=0, wide=False, demass=False, qmode=None,
                 lin024=False, mass64=False):
        self.j = job(tag, "shear", prec, n, nu, U=U, s=scale, reps=reps)
        seed = zlib.crc32(key(self.j).encode())
        s, modes = build(self.j, seed) if shift else build_unshifted(self.j, seed)
        assert not demass or shift
        self.pimode, self.shift, self.demass = pimode, shift, demass
        self.R_ref = 36.0 * 2.0**scale
        self.s = s
        self.mode = modes[0][:, 0, :]  # (R, ny)
        self.f = np.ascontiguousarray(s.f.astype(np.float64)[:, :, 0, :])
        self.g = np.empty_like(self.f)
        assert not wide or prec == "fp16"
        self.fm = WIDE16 if wide else _FMT[prec]
        assert qmode in (None, "exact", "only", "split")
        assert (qmode is None and not lin024 and not mass64) or (shift and not linear and not wide)
        self.qmode = {None: 0, "exact": 1, "only": 2, "split": 3}[qmode]
        self.lin024, self.mass64 = lin024, mass64
        self.fq = _FMT["fp64"]
        if qmode == "only":
            self.fm, self.fq = _FMT["fp64"], _FMT[prec]
        self.K = np.array([float(k) for k in s.K])
        self.sigma = float(s.sigma)
        self.sigma_m = float(s.ar.const(sigma_m)) if sigma_m >= 0 else -1.0
        self.noise = noise
        self.c45 = 0.0 if linear else float(s.c45)
        self.c15 = 0.0 if linear else float(s.c15)
        self.st = np.array([(seed * 1000003 + 12345) % 2**64], dtype=np.uint64)
        self.eps = EPS.get(prec, 0.0)
        self.t = 0
        self.lam = lam0(self.j)

    def step(self, n):
        run_col(self.f, self.g, n, self.fm, self.K, self.sigma, self.sigma_m, self.noise, self.c45, self.c15,
                self.R_ref, self.st, self.eps, self.pimode, self.shift, self.demass, self.qmode, self.fq,
                self.lin024, self.mass64)
        self.t += n

    def amp(self):
        G = self.f
        m = G.sum(axis=0)
        jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
        ux = jx / ((self.R_ref + m) if self.shift else m)
        return (ux * self.mode).sum(-1) / (self.mode**2).sum(-1)

    def moments(self):
        G = self.f
        a0, ap, am = G[1] - G[3], G[5] - G[6], G[8] - G[7]
        J = a0 + ap + am
        return J, ap - am, ap + am - J / 3


def decay(prec, n, nu, ref=None, samples=200, ne=1.0, **kw):
    """beta per replica over lambda_64 t in [0.2, ne] against the fp64 run (same switches).

    Also returns the ghost amplitudes (Pi, Q: half the rms step-to-step change,
    in ulp of the diagonal populations at the crest, max|J| / 12) and the rms
    step-to-step change of J (same unit), medians over the window."""
    out = {}
    gh = {"gP": [], "gQ": [], "dJ": []}
    for p in ([prec] if ref is not None else [prec, "fp64"]):
        c = Col(p, n, nu, reps=1 if p == "fp64" else kw.get("reps", 16),
                **{k: v for k, v in kw.items() if k != "reps"})
        steps = math.ceil(ne / c.lam)
        every = max(2, steps // samples)
        ts, amps = [0], [c.amp()]
        while c.t < steps:
            k = min(every, steps - c.t)
            c.step(k - 1)
            J0, P0, Q0 = c.moments()
            c.step(1)
            if p != "fp64" and c.lam * c.t >= 0.2:
                J1, P1, Q1 = c.moments()
                ulp = 2 * c.eps * np.abs(J1).max(axis=-1, keepdims=True) / 12
                gh["gP"].append(np.sqrt(np.mean((((P1 - P0) / 2) / ulp) ** 2)))
                gh["gQ"].append(np.sqrt(np.mean((((Q1 - Q0) / 2) / ulp) ** 2)))
                gh["dJ"].append(np.sqrt(np.mean(((J1 - J0) / ulp) ** 2)))
            ts.append(c.t)
            amps.append(c.amp())
        t, a = np.array(ts, float), np.array(amps)
        sel = (c.lam * t >= 0.2) & (c.lam * t <= ne)
        rates = []
        for r in range(a.shape[1]):
            ar = a[sel, r]
            rates.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(ar > 0) else np.nan)
        out[p] = np.array(rates)
    r64 = ref if ref is not None else out["fp64"][0]
    b = out[prec] / r64 - 1
    b = b[np.isfinite(b)]
    res = {"beta": float(b.mean()), "se": float(b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 1 else float("nan"),
           "r64": float(r64)}
    res.update({k: float(np.median(v)) if v else float("nan") for k, v in gh.items()})
    return res


def selftest():
    from lbmlp.fast import Fast
    for prec in ("fp16", "bf16"):
        j = job("T", "shear", prec, 16, 0.01, reps=2)
        s, _ = build(j, zlib.crc32(key(j).encode()))
        fa = Fast(s)
        c = Col(prec, 16, 0.01, reps=2)
        fa.step(500)
        c.step(500)
        assert np.array_equal(fa.f[:, :, 0, :], c.f), prec
        j = job("T", "shear", prec, 16, 0.01, reps=2)
        s, _ = build_unshifted(j, zlib.crc32(key(j).encode()))
        c = Col(prec, 16, 0.01, reps=2, shift=False)
        assert np.array_equal(s.f.astype(np.float64)[:, :, 0, :], c.f)
        s.step(200)
        c.step(200)
        assert np.array_equal(s.f.astype(np.float64)[:, :, 0, :], c.f), prec + " unshifted"
        # column totals of mass and J_x: the per-population injection changes them, pimode does not
        d = {}
        for pm in (False, True):
            c, c0 = Col(prec, 32, 0.01, noise=8.0, pimode=pm), Col(prec, 32, 0.01)
            c.step(1)
            c0.step(1)
            dm = (c.f.sum(0) - c0.f.sum(0)).sum(-1)
            dJ = (c.moments()[0] - c0.moments()[0]).sum(-1)
            dP = (c.moments()[1] - c0.moments()[1]).sum(-1)
            d[pm] = (np.abs(dm).max(), np.abs(dJ).max(), np.abs(dP).max())
        assert d[True][0] < 0.1 * d[False][0] and d[True][1] < 0.1 * d[False][1], d
        assert d[True][2] > 0.5 * d[False][2], d
    print("selftest: bit-identical to Fast (shifted) and D2Q9 (unshifted); pimode conserves mass and J")


if __name__ == "__main__":
    selftest()
