"""v14 (preliminary): 16-bit round-off of the LBM at relaxation rates close to 2, per flow-through time
(notes/v14-highomega-prereg.md).

    uv run python scripts/v14_highomega.py selftest                  # checks (fp64 identity, v13 agreement, law algebra)
    uv run python scripts/v14_highomega.py consts                    # fl(2 - omega), fl(omega) per format -> stdout
    uv run python scripts/v14_highomega.py smoke [--jobs 8] [--raw D] # small lattices, short, salt hw14smoke
    uv run python scripts/v14_highomega.py estimate                  # core-hours of the design
    uv run python scripts/v14_highomega.py predict [--jobs 8]        # sampled D -> results/v14hw_pred.jsonl
    uv run python scripts/v14_highomega.py run [--jobs 8] [--raw D]  # -> D/v14hw_runs.jsonl
    uv run python scripts/v14_highomega.py compact [--raw D]         # -> results/v14hw_runs.jsonl.gz
    uv run python scripts/v14_highomega.py analyse                   # -> results/v14hw.md, v14hw.json

Kernel: ``v13_square._sq`` unchanged (std, proj, irb; BGK and TRT at Lambda = 1/4), runner state and seeds of
``v13_counter.Lat`` (shear wave u_x = U sin(k y) on N x N periodic nodes, every node dithered independently, fp64
companion from the same state, with the same rounded constants K, sigma, sigma_m, c45, c15).  New here: the run
length is counted in flow-through times T_a = N / U, snapshots are log-spaced, and each snapshot records the
conserved totals, the mean flow and its integral, the energy outside the wave mode, and the field error.

Laws (no fitted parameter; D_x, D_y, D_m the single-step variances of the SR kicks of the total momentum and mass,
eps^2, sampled on states of the fp64 trajectory rounded to the format by SR):
  walk   Var theta(t) = (k eps / 36 N^2)^2 sum_{s<=t} D_y(s) (t - s + 1)^2                       (v13, Eq. 8)
  noise  E_noise(t) = eps^2 / (1296 N^4) sum_{q != 0} sum_{s<=t} r(s) exp(-2 nu q~^2 (t - s)),
         r = (3/4)(D_x + D_y) + D_m / 6,  q~^2 = 4 - 2 cos q_x - 2 cos q_y
         (white per-node kicks; transverse part kept, longitudinal part half kinetic as sound; viscous damping)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _radd, _round  # noqa: E402
from lbmlp.precision import round_scalar, FORMATS  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

import v13_square as sq  # noqa: E402  (sets v13_counter.Lat = SqLat)
import v13_counter as c13  # noqa: E402

RES = os.path.join(ROOT, "results")
EPS = c13.EPS
F64 = c13.F64
SALT = "hw14"
SMOKE_SALT = "hw14smoke"
MDRAW = 256
NSNAP = 40
COLLS = (("std", "bgk"), ("proj", "bgk"), ("irb", "bgk"), ("std", "l4"))
# 2 - omega: a decade series from v13's top (2e-2) to the molecular-viscosity value of the application (2e-6);
# 2e-3 stands for the LES-like eddy viscosity (about 3e-3)
DELTAS = (2e-2, 2e-3, 2e-4, 2e-5, 2e-6)
NS = {"std": 2.3e-6, "proj": 3.0e-6, "irb": 3.6e-6}  # s per node-step-replica, SR + companion (v13 block A, host B)


def om_of(delta):
    return 2.0 - delta


# --- one run ----------------------------------------------------------------------------------------------------------

def _f(x, d=5):
    return c13._f(x, d)


def snap_steps(steps, Ta, mode="log"):
    if mode == "lin":  # stability runs: every 0.1 T_a (onset times to 0.1 T_a)
        return sorted({0, steps} | {int(round(x)) for x in np.arange(0.1 * Ta, steps, 0.1 * Ta)})
    s = np.geomspace(0.01 * Ta, steps, NSNAP)
    return sorted({0, steps} | {int(round(x)) for x in s})


def neq_rms(G):
    """Per replica: rms over nodes of |G - G_eq(rho, u of G)| (the non-equilibrium part, eps-free units of G), and the
    variance of the density deviation m / 36 over nodes."""
    m, jx, jy = c13.moments(G)
    R = 36.0 + m
    ux, uy = jx / R, jy / R
    rho = R / 36.0
    K = np.array([16.0, 4, 4, 4, 4, 1, 1, 1, 1])[:, None, None, None]
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)[:, None, None, None]
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)[:, None, None, None]
    cu = cx * ux[None] + cy * uy[None]
    Geq = K * (m[None] / 36.0 + rho[None] * (4.5 * cu * cu + 3 * cu - 1.5 * (ux * ux + uy * uy)[None]))
    return np.sqrt(((G - Geq) ** 2).sum(0).mean((-2, -1))), (m / 36.0).var((-2, -1))


def fields(G):
    m, jx, jy = c13.moments(G)
    R = 36.0 + m
    return m, jx, jy, jx / R, jy / R


class HWLat(sq.SqLat):
    """``SqLat`` (background flow U0x, U0y as in ``v13_counter.Lat``) plus an optional registered perturbation:
    ``pert`` = eps_p adds the Taylor-Green mode psi' = eps_p (U / k) cos(k x) cos(k y), i.e.
    u' = -eps_p U cos(k x) sin(k y), v' = eps_p U sin(k x) cos(k y) (wave vectors (±k, ±k), orthogonal to the tracked
    (0, k) mode), before the dither; same seed rule plus the perturbation in the salt."""

    def __init__(self, j, rounding=None, reps=None, init="dither"):
        # ``start`` = "xinv": the exact x-invariant state rounded to the format by RtN (no dither: nothing x-dependent
        # until rounding during the run puts it there); ``fmt_run`` = "fp32": every operation and the store in FP32
        # RtN, from the same (16-bit) start as the 16-bit runs.
        ep = j.get("pert", 0.0)
        xinv = j.get("start") == "xinv" and init == "dither"
        super().__init__(dict(j, salt=f"{j.get('salt', '')}|p{ep!r}") if ep else j, rounding, reps,
                         "exact" if xinv else init)
        self.j = j
        if xinv and self.prec != "fp64":
            self.f = np.ascontiguousarray(c13._rne_arr(self.f, _FMT[self.prec]))
        if j.get("fmt_run") == "fp32" and self.rounding != "fp64":
            self.fm, self.sr = _FMT["fp32"], 0
        ysh = j.get("ysh", 0) and init == "dither"
        if not ep and not ysh:
            return
        from lbmlp.d2q9 import D2Q9, Config
        R, nx, ny, U, k = self.f.shape[1], self.nx, self.ny, self.U, self.k
        X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        # ``ysh``: replica r starts from the wave shifted by r / R of a lattice spacing along y (block U, RtN store)
        Ys = Y[None] + (np.arange(R) / R)[:, None, None] if ysh else Y
        ux = U * np.sin(k * Ys) + j.get("U0x", 0.0) - ep * U * np.cos(k * X) * np.sin(k * Y)
        uy = 0.0 * ux + j.get("U0y", 0.0) + ep * U * np.sin(k * X) * np.cos(k * Y)
        sh = (R, nx, ny)
        ux, uy = np.broadcast_to(ux, sh).copy(), np.broadcast_to(uy, sh).copy()
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, np.ones(sh), ux, uy).f.astype(np.float64)
        f = dither(ex, self.prec, self.seed) if init == "dither" and self.prec != "fp64" else ex
        self.f = np.ascontiguousarray(f.reshape(9, R, nx, ny))

    # Block P: ``arith`` = "fp32" (RtN) or "fp64": every operation of the step in that format, then the populations
    # rounded to the 16-bit store (``prec``) with the run's rounding (``rounding`` = rne or sr), as a GPU code that
    # computes in FP32 and converts to FP16 on store (double rounding fp32 -> 16 bit).
    # Block Q: ``qcorr`` = n: every n steps the total momentum (exact sum of the stored values, a double scalar per
    # component) is compared with its initial value and the defect put back, spread over the nodes with the equilibrium
    # weights, Delta G_i = fl16(K_i c_i . dj / 12) (dj the per-node defect; mass-free), added with ``qround``.
    def step(self, n):
        arith, q = self.j.get("arith"), self.j.get("qcorr", 0)
        if n <= 0:
            return
        if self.rounding == "fp64" or not (arith or q):
            return super().step(n)
        if not hasattr(self, "J0"):
            self.J0 = tot(self.f)
        while n > 0:
            m = min(n, q - self.t % q) if q else n
            if arith:
                fa = F64 if arith == "fp64" else _FMT["fp32"]
                for _ in range(m):
                    self.kernel(self.f, 1, fa, 0, self.st)
                    _store_round(self.f, self.fm, self.sr, self.st)
            else:
                self.kernel(self.f, m, self.fm, self.sr, self.st)
            self.t += m
            n -= m
            if q and self.t % q == 0:
                _, jx, jy = tot(self.f)
                nn = self.nx * self.ny
                _mom_correct(self.f, (self.J0[1] - jx) / nn, (self.J0[2] - jy) / nn, self.K, self.fm,
                             {"sr": 1, "rne": 0}[self.j["qround"]], self.st)


@nb.njit
def _store_round(f, fs, ss, st):
    v = f.ravel()
    for i in range(v.size):
        v[i] = _round(v[i], fs, ss, st)


@nb.njit
def _mom_correct(f, djx, djy, K, fs, ss, st):
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    for i in range(1, 9):
        for r in range(nR):
            d = _round(K[i] * (cx[i] * djx[r] + cy[i] * djy[r]) / 12.0, fs, 0, st)  # the stored increment (RtN once)
            if d == 0.0:
                continue
            for x in range(NX):
                for y in range(NY):
                    f[i, r, x, y] = _radd(f[i, r, x, y], d, fs, ss, st)


def work14(j):
    """Step the 16-bit run (SR, RtN or RZ) and its fp64 companion for ``nta`` flow-through times."""
    t0 = time.time()
    a = HWLat(j)
    b = a.companion()
    N, U, k = a.ny, a.U, a.k
    eps = EPS[j["prec"]]
    Ta = N / U
    steps = math.ceil(j["nta"] * Ta)
    snaps = snap_steps(steps, Ta, j.get("snap", "log"))
    dint = max(1, min(10, int(Ta // 50)))
    marks = sorted(set(range(0, steps + 1, dint)) | set(snaps))
    nR = a.f.shape[1]
    Yint = np.zeros(nR)
    prev_t, prev_dv = 0, np.zeros(nR)
    M0b, Jx0b, Jy0b = (x.sum((-2, -1)) for x in c13.moments(b.f))
    rec = {key: [] for key in ("t", "theta", "theta_walk", "dA", "Aa", "Ab", "dM", "dJx", "dJy", "Va", "Vb", "Mb",
                               "Jxb", "Jyb", "Etot", "Ek0", "Eph", "Eamp", "Esig", "Eoth_a", "Eoth_b", "Erho",
                               "Grms", "umax", "nf_a", "nf_b", "pa", "pb", "Ean_a", "Ean_b",
                               "Gneq_a", "Gneq_b", "Vrho_a", "Vrho_b", "nfm_a", "nfm_b",
                               "E2D_a", "E2D_b")}
    Y = np.arange(N)
    e = np.exp(-1j * k * Y)[None, None, :]
    # analytic shear wave: u_x = U exp(-nu k^2 t) sin(k (y - U0y t)) + U0x, u_y = U0y, nu from the rounded sigma
    U0x, U0y = j.get("U0x", 0.0), j.get("U0y", 0.0)
    nu_s = a.sigma / (6.0 * (2.0 - a.sigma))
    c0 = None
    stopped = None
    for mk in marks:
        a.step(mk - a.t)
        b.step(mk - b.t)
        ma, jxa, jya, ua, va = fields(a.f)
        mb, jxb, jyb, ub, vb = fields(b.f)
        dv = (va - vb).mean((-2, -1))
        Yint += 0.5 * (dv + prev_dv) * (mk - prev_t)
        prev_t, prev_dv = mk, dv
        if mk not in snaps:
            continue
        ca = (ua * e).sum((-2, -1)) * (2.0 / (a.nx * N))
        cb = (ub * e).sum((-2, -1)) * (2.0 / (a.nx * N))
        A, B = np.abs(ca), np.abs(cb)
        dph = np.angle(ca * np.conj(cb))
        dux, duy = ua - ub, va - vb
        if c0 is None:
            c0 = cb.copy()
        dec = math.exp(-nu_s * k * k * mk)
        can = c0 * dec * np.exp(-1j * k * U0y * mk)
        uan = U * dec * np.sin(k * (Y - U0y * mk))[None, None, :] + U0x

        def oth(u, v, c):
            return (u**2).mean((-2, -1)) - u.mean((-2, -1)) ** 2 - np.abs(c) ** 2 / 2 + \
                (v**2).mean((-2, -1)) - v.mean((-2, -1)) ** 2

        r = rec
        r["t"].append(mk)
        r["theta"].append(_f(-dph))
        r["theta_walk"].append(_f(k * Yint))
        r["dA"].append(_f(A / B - 1))
        r["Aa"].append(_f(A / U))
        r["Ab"].append(_f(B / U))
        r["dM"].append(_f((ma.sum((-2, -1)) - mb.sum((-2, -1))) / eps))
        r["dJx"].append(_f((jxa.sum((-2, -1)) - jxb.sum((-2, -1))) / eps))
        r["dJy"].append(_f((jya.sum((-2, -1)) - jyb.sum((-2, -1))) / eps))
        r["Va"].append(_f(va.mean((-2, -1))))
        r["Vb"].append(_f(vb.mean((-2, -1))))
        r["Mb"].append(_f(mb.sum((-2, -1)) - M0b, 3))
        r["Jxb"].append(_f(jxb.sum((-2, -1)) - Jx0b, 3))
        r["Jyb"].append(_f(jyb.sum((-2, -1)) - Jy0b, 3))
        r["Etot"].append(_f((dux**2 + duy**2).mean((-2, -1))))
        r["Ek0"].append(_f(dux.mean((-2, -1)) ** 2 + duy.mean((-2, -1)) ** 2))
        r["Eph"].append(_f(A * B * (1 - np.cos(dph))))
        r["Eamp"].append(_f((A - B) ** 2 / 2))
        r["Esig"].append(_f(B**2 / 2))
        r["Eoth_a"].append(_f(oth(ua, va, ca)))
        r["Eoth_b"].append(_f(oth(ub, vb, cb)))
        r["Erho"].append(_f((((ma - mb) / 36.0) ** 2).mean((-2, -1))))
        r["pa"].append(_f(np.angle(ca * np.conj(can))))
        r["pb"].append(_f(np.angle(cb * np.conj(can))))
        r["Ean_a"].append(_f(((ua - uan) ** 2 + (va - U0y) ** 2).mean((-2, -1))))
        r["Ean_b"].append(_f(((ub - uan) ** 2 + (vb - U0y) ** 2).mean((-2, -1))))
        r["Grms"].append(_f(np.sqrt(((a.f - b.f) ** 2).mean((0, 2, 3))) / eps))
        r["umax"].append(_f(np.sqrt(dux**2 + duy**2).max((-2, -1))))
        nfa = (~np.isfinite(a.f)).any((0, 2, 3))
        nfb = (~np.isfinite(b.f)).any((0, 2, 3))
        r["nf_a"].append(int(nfa.sum()))
        r["nf_b"].append(int(nfb.sum()))
        for key, u, v in (("a", ua, va), ("b", ub, vb)):  # energy in modes with q_x != 0 (2D modes)
            r["E2D_" + key].append(_f(((u - u.mean(1, keepdims=True)) ** 2 + (v - v.mean(1, keepdims=True)) ** 2)
                                      .mean((-2, -1)), 6))
        r["nfm_a"].append(nfa.astype(int).tolist())
        r["nfm_b"].append(nfb.astype(int).tolist())
        for key, G in (("a", a.f), ("b", b.f)):
            with np.errstate(all="ignore"):
                gq, vr = neq_rms(G)
            r["Gneq_" + key].append(_f(gq))
            r["Vrho_" + key].append(_f(vr))
        # stop a run that has blown up everywhere (instability): nothing more to learn, and it saves the budget
        Ea = np.nan_to_num(np.array(oth(ua, va, ca)), nan=np.inf)
        Eb = np.nan_to_num(np.array(oth(ub, vb, cb)), nan=np.inf)
        both = j.get("snap") != "lin" or nfb.all() or (Eb > 100 * U * U).all()  # stability runs: wait for both
        if 0 < mk < steps and (nfa.all() or (Ea > 100 * U * U).all()) and both:
            stopped = mk
            break
    res = {**j, "key": c13.jkey(j), "steps": steps, "Ta": Ta, "lam": a.lam, "sigma": a.sigma, "sigma_m": a.sigma_m,
           "nu": a.nu, "stopped": stopped, "seconds": time.time() - t0, **rec}
    return res


# --- design -----------------------------------------------------------------------------------------------------------

def P(prec, N, delta, U, reps, coll, rates, rounding, nta, salt=SALT, blk="HW"):
    return c13.P(blk, "shear", prec, N, N, om_of(delta), U, reps, coll, rates, rounding, ne=0.0, nta=nta, salt=salt,
                 delta=delta)


def specs():
    """The design of notes/v14-highomega-prereg.md (filled in at registration)."""
    out = []
    for prec in ("bf16", "fp16"):
        for d in DELTAS:
            for coll, rates in COLLS:
                out.append(P(prec, 24, d, 0.08, 32, coll, rates, "sr", 100))
                out.append(P(prec, 24, d, 0.08, 8, coll, rates, "rne", 100))
    for d in (2e-2, 2e-4, 1e-6):
        for coll, rates in COLLS:
            out.append(P("bf16", 66, d, 0.08, 16, coll, rates, "sr", 30))
            out.append(P("bf16", 66, d, 0.08, 4, coll, rates, "rne", 30))
            out.append(P("bf16", 24, d, 0.02, 32, coll, rates, "sr", 30))
            out.append(P("bf16", 24, d, 0.02, 8, coll, rates, "rne", 30))
    return out


# --- the stability design drafted for option 1 of section 5: not run (decision 2026-11-16) ----------------------------

# arms: (label, rounding, extra spec keys); every arm of a cell starts from the same seeds (the seed depends on the state
# only), and its fp64 companion is the same run for every arm
ARMS16 = (("sr", "sr", {}), ("rtn", "rne", {}), ("rz", "rz", {}))
ARMS32 = (("fp32", "rne", {"fmt_run": "fp32"}), ("p-rtn", "rne", {"arith": "fp32"}), ("p-sr", "sr", {"arith": "fp32"}))
SCOLLS = (("std", "bgk"), ("irb", "bgk"), ("std", "l4"))


def _arm(prec, n, d, U, reps, coll, rates, arm, nta, salt, blk, nx=None, **kw):
    lab, rnd, extra = arm
    return c13.P(blk, "shear", prec, n if nx is None else nx, n, om_of(d), U, reps, coll, rates, rnd, ne=0.0, nta=nta,
                 salt=salt, delta=d, arm=lab, **extra, **kw)


def s_specs():
    """Block S: stability on N x N squares, snapshots every 0.2 T_a, 20 T_a (a run stops when it and its companion
    have both blown up)."""
    out = []
    for d in DELTAS:
        for coll, rates in SCOLLS:
            for start in ("dither", "xinv"):
                for prec in ("bf16", "fp16"):
                    if start == "dither":
                        arms = ARMS16 + (ARMS32 if prec == "bf16" else ARMS32[1:])
                    else:
                        arms = ARMS16 + ARMS32 if prec == "bf16" else ARMS16
                    for arm in arms:
                        out.append(_arm(prec, 24, d, 0.08, 8, coll, rates, arm, 20, "hw14S", "S", snap="lin",
                                        start=start))
        for coll, rates in (("std", "bgk"), ("std", "l4")):
            for arm in ARMS16 + ARMS32:
                out.append(_arm("bf16", 48, d, 0.08, 4, coll, rates, arm, 20, "hw14S", "S48", snap="lin",
                                start="dither"))
        for arm in ARMS16 + ARMS32:
            out.append(_arm("bf16", 24, d, 0.02, 8, "std", "bgk", arm, 20, "hw14S", "S02", snap="lin", start="dither"))
    return out


def sc_specs():
    """Block SC: N_x = 1 columns (N_y = 24, U = 0.08), 40 T_a, 32 replicas: blow-up, and accuracy before it."""
    out = []
    for d in DELTAS:
        for coll, rates in SCOLLS:
            for prec in ("bf16", "fp16"):
                for arm in ARMS16 + (ARMS32 if prec == "bf16" else ARMS32[1:]):
                    out.append(_arm(prec, 24, d, 0.08, 32, coll, rates, arm, 40, "hw14SC", "SC", nx=1))
    return out


def a_specs():
    """Block A: accuracy where the companion is stable.  A1: 24 x 24, 2e-2, 100 T_a; A2: 66 x 66, 2e-2, 30 T_a;
    A3: 24 x 24, 2e-3 at U = 0.01, 20 T_a; block P arms at A1 and A2 (A1P, A2P); MF: background flow at 2e-2."""
    out = []
    four = (("std", "bgk"), ("proj", "bgk"), ("irb", "bgk"), ("std", "l4"))
    for coll, rates in four:
        for prec in ("bf16", "fp16"):
            out.append(_arm(prec, 24, 2e-2, 0.08, 32, coll, rates, ARMS16[0], 100, "hw14A", "A1"))
            out.append(_arm(prec, 24, 2e-2, 0.08, 8, coll, rates, ARMS16[1], 100, "hw14A", "A1"))
            out.append(_arm(prec, 24, 2e-3, 0.01, 16, coll, rates, ARMS16[0], 20, "hw14A", "A3"))
            out.append(_arm(prec, 24, 2e-3, 0.01, 8, coll, rates, ARMS16[1], 20, "hw14A", "A3"))
        out.append(_arm("bf16", 66, 2e-2, 0.08, 16, coll, rates, ARMS16[0], 30, "hw14A", "A2"))
        out.append(_arm("bf16", 66, 2e-2, 0.08, 4, coll, rates, ARMS16[1], 30, "hw14A", "A2"))
    for coll, rates in (("std", "bgk"), ("irb", "bgk")):
        for arm in ARMS32[1:]:
            for prec in ("bf16", "fp16"):
                out.append(_arm(prec, 24, 2e-2, 0.08, 16, coll, rates, arm, 100, "hw14A", "A1P"))
            out.append(_arm("bf16", 66, 2e-2, 0.08, 8, coll, rates, arm, 30, "hw14A", "A2P"))
        for prec in ("bf16", "fp16"):
            for bg in ({"U0x": 0.08}, {"U0y": 0.08}):
                out.append(_arm(prec, 24, 2e-2, 0.08, 32, coll, rates, ARMS16[0], 30, "hw14MF", "MF", **bg))
                out.append(_arm(prec, 24, 2e-2, 0.08, 8, coll, rates, ARMS16[1], 30, "hw14MF", "MF", **bg))
    return out


def main_specs():
    return s_specs() + sc_specs() + a_specs()


def pred_specs():
    """Walk- and noise-law predictions: every SR arm (16-bit SR and P with SR store) of blocks A, MF and SC."""
    return [j for j in a_specs() + sc_specs() if j["rounding"] == "sr"]


def repcheck():
    """Registered representation checks (section 7.3).  Per format and 2 - omega, over the non-equilibrium values n of a
    column state (fp64 trajectory at 1 T_a, rounded by RtN): the fraction of relaxations fl(fl(sigma n) - kb n) that
    return exactly -kb n under RtN (sigma n lost; kb = 1 std, 2 projected), and the mean over 64 SR draws of
    (fl(fl(sigma n) - kb n) + kb n) / (sigma n) (1 if SR keeps it in expectation); and the TRT odd rate fl(omega)."""
    out = []
    st = np.array([12345], dtype=np.uint64)
    K = np.array([16.0, 4, 4, 4, 4, 1, 1, 1, 1])[:, None, None, None]
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)[:, None, None, None]
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)[:, None, None, None]
    for d in DELTAS:
        for prec in ("bf16", "fp16"):
            fm = _FMT[prec]
            j = c13.P("REP", "shear", prec, 1, 24, om_of(d), 0.08, 1, "std", "bgk", "fp64", ne=0.0, nta=1, salt="rep")
            c = HWLat(j, rounding="fp64", reps=1, init="exact")
            c.step(int(round(24 / 0.08)))
            G = c13._rne_arr(c.f.copy(), fm)
            m, jx, jy = c13.moments(G)
            Rr = 36.0 + m
            ux, uy = jx / Rr, jy / Rr
            cu = cx * ux[None] + cy * uy[None]
            Geq = K * (m[None] / 36.0 + (Rr / 36.0)[None] * (4.5 * cu * cu + 3 * cu - 1.5 * (ux * ux + uy * uy)[None]))
            nvals = [float(_round(float(v), fm, 0, st)) for v in (G - Geq).ravel()]
            nvals = [v for v in nvals if v != 0.0]
            sig = c.sigma
            row = {"delta": d, "prec": prec, "sigma": sig, "n_values": len(nvals), "trt_sigma_m": float(
                round_scalar(om_of(d), FORMATS[prec]))}
            for kb, name in ((1.0, "std"), (2.0, "proj")):
                lost, kept = 0, []
                for n in nvals:
                    if _round(_round(sig * n, fm, 0, st) - kb * n, fm, 0, st) == -kb * n:
                        lost += 1
                    acc = 0.0
                    for _ in range(64):
                        acc += _round(_round(sig * n, fm, 1, st) - kb * n, fm, 1, st) + kb * n
                    kept.append(acc / 64 / (sig * n))
                row[f"rtn_lost_{name}"] = lost / len(nvals)
                row[f"sr_kept_mean_{name}"] = float(np.mean(kept))
                row[f"sr_kept_se_{name}"] = float(np.std(kept, ddof=1) / math.sqrt(len(kept)))
            out.append(row)
            print(json.dumps(row), flush=True)
    with open(os.path.join(RES, "v14hw_repcheck.jsonl"), "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")


def smoke_specs():
    out = []
    for prec in ("bf16", "fp16"):
        for d in DELTAS:
            for coll, rates in COLLS:
                for rnd, reps in (("sr", 8), ("rne", 4)):
                    out.append(P(prec, 16, d, 0.08, reps, coll, rates, rnd, 20, salt=SMOKE_SALT, blk="SMOKE"))
    return out


def cost(j):
    steps = math.ceil(j["nta"] * j["ny"] / j["U"])
    return steps * j["nx"] * j["ny"] * j["reps"] * NS[j["coll"]] * (1.0 if j["rounding"] == "sr" else 0.95)


# --- predictions ------------------------------------------------------------------------------------------------------

def pred_times(j):
    """Flow-through times at which D is sampled (linear interpolation in steps between them)."""
    return [x for x in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0) if x <= j["nta"] + 1e-9]


def tot(F):
    m, jx, jy = c13.moments(F)
    return m.sum((-2, -1)), jx.sum((-2, -1)), jy.sum((-2, -1))


def floors(G, prec):
    """Store floor (eps^2): sum over nodes of sum_i c_i^2 ulp(G_i)^2 / 6, for x, y and the mass (c^2 -> 1)."""
    ulp = np.zeros_like(G)
    nz = G != 0
    ee = np.floor(np.log2(np.abs(G[nz])))
    p = _FMT[prec][0]
    ulp[nz] = 2.0 ** (np.maximum(ee, _FMT[prec][1]) - (p - 1))
    cxv = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)[:, None, None, None]
    cyv = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)[:, None, None, None]
    e2 = EPS[prec] ** 2
    return (float((cxv**2 * ulp**2 / 6).sum() / e2), float((cyv**2 * ulp**2 / 6).sum() / e2),
            float((ulp**2 / 6).sum() / e2))


def sample_D(j, M=MDRAW):
    """D_x, D_y, D_m (eps^2) at ``pred_times``: two consecutive steps (both parities of the period-2 non-equilibrium
    oscillation at omega -> 2) of states of the fp64 trajectory from the exact initial state, each rounded to the
    format by SR; kick = one SR step of the collision minus one fp64 step, M draws each."""
    prec = j["prec"]
    eps = EPS[prec]
    c = HWLat(dict(j, rounding="sr"), rounding="fp64", reps=1, init="exact")
    st = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    Ta = c.ny / c.U
    out = []
    for ta in pred_times(j):
        c.step(max(0, int(round(ta * Ta)) - c.t))
        acc = []
        for par in (0, 1):
            if par:
                c.step(1)
            S = dither(c.f.copy(), prec, c.seed + c.t + 1)
            E = S.copy()
            c.kernel(E, 1, F64, 0, np.zeros(1, np.uint64))
            F = np.ascontiguousarray(np.repeat(S, M, axis=1))
            if j.get("arith"):  # block P: the step in FP32 (or fp64) RtN, then the SR store
                c.kernel(F, 1, F64 if j["arith"] == "fp64" else _FMT["fp32"], 0, st)
                _store_round(F, _FMT[prec], 1, st)
            else:
                c.kernel(F, 1, _FMT[prec], 1, st)
            m1, x1, y1 = tot(F)
            m0, x0, y0 = tot(E)
            km, kx, ky = (m1 - m0[0]) / eps, (x1 - x0[0]) / eps, (y1 - y0[0]) / eps
            fx, fy, fm = floors(E, prec)
            acc.append((np.var(kx, ddof=1), np.var(ky, ddof=1), np.var(km, ddof=1), np.mean(ky), fx, fy, fm))
        A = np.mean(np.array(acc), axis=0)
        out.append({"ta": ta, "t": c.t - 1, "Dx": float(A[0]), "Dy": float(A[1]), "Dm": float(A[2]),
                    "mean_y": float(A[3]), "floor_x": float(A[4]), "floor_y": float(A[5]), "floor_m": float(A[6])})
    return out


def var_theta_series(N, prec, ts_D, D, T_eval, nx=None):
    """Var theta at each step T of T_eval: (k eps / 36 N^2)^2 sum_{s<=T} D(s) (T - s + 1)^2, D linear in s."""
    k = 2 * math.pi / N
    kc = k * EPS[prec] / (36.0 * (N if nx is None else nx) * N)
    Tm = int(max(T_eval))
    s = np.arange(1, Tm + 1, dtype=float)
    ds = np.interp(s, ts_D, D)
    # sum D (T - s + 1)^2 = (T+1)^2 S0 - 2 (T+1) S1 + S2 with cumulative S_n = sum_{s<=T} D s^n
    S0, S1, S2 = np.cumsum(ds), np.cumsum(ds * s), np.cumsum(ds * s * s)
    out = []
    for T in T_eval:
        if T < 1:
            out.append(0.0)
            continue
        i = int(T) - 1
        out.append(float(kc * kc * ((T + 1) ** 2 * S0[i] - 2 * (T + 1) * S1[i] + S2[i])))
    return out


def noise_series(N, prec, nu, U, ts_D, r, T_eval, nx=None):
    """E_noise(T) / Esig, Esig = U^2 / 2: white per-node kicks of rate r(s) (eps^2, summed over the lattice) spread over
    the M - 1 non-zero modes of the nx x N lattice (M = nx N nodes), each damped at 2 nu q~^2."""
    nx = N if nx is None else nx
    qx = 2 * math.pi * np.arange(nx) / nx
    qy = 2 * math.pi * np.arange(N) / N
    q2 = (4 - 2 * np.cos(qx)[:, None] - 2 * np.cos(qy)[None, :]).ravel()[1:]
    M = nx * N
    eps2 = EPS[prec] ** 2
    out = []
    # r piecewise linear in s; integrate on a coarse grid of the source time (the decay is slow except at small T)
    for T in T_eval:
        if T < 1:
            out.append(0.0)
            continue
        ns = min(int(T), 400)
        sgrid = np.linspace(0.5, T - 0.5, ns)
        w = T / ns
        rs = np.interp(sgrid, ts_D, r)
        damp = np.exp(-2 * nu * q2[:, None] * (T - sgrid)[None, :])  # (modes, ns)
        E = eps2 / (1296.0 * M**2) * float((damp @ rs).sum()) * w
        out.append(E / (U * U / 2))
    return out


def predict_one(j):
    t0 = time.time()
    d = sample_D(j)
    N, U, nx = j["ny"], j["U"], j["nx"]
    nu = c13.nu_of(j["om"])
    steps = math.ceil(j["nta"] * N / U)
    T_eval = snap_steps(steps, N / U, j.get("snap", "log"))
    ts = [x["t"] for x in d]
    if len(ts) == 1:
        ts = [0, steps]
        d2 = [d[0], d[0]]
    else:
        d2 = d
    th = np.sqrt(var_theta_series(N, j["prec"], ts, [x["Dy"] for x in d2], T_eval, nx)).tolist()
    thf = np.sqrt(var_theta_series(N, j["prec"], ts, [x["floor_y"] for x in d2], T_eval, nx)).tolist()
    # kinetic share of the kicks: transverse kept, longitudinal half (sound), density kicks 1/6 (c_s^2 / 2)
    if nx == 1:  # column: x-kicks transverse, y-kicks longitudinal
        r = [x["Dx"] + 0.5 * x["Dy"] + x["Dm"] / 6 for x in d2]
    else:
        r = [0.75 * (x["Dx"] + x["Dy"]) + x["Dm"] / 6 for x in d2]
    en = noise_series(N, j["prec"], nu, U, ts, r, T_eval, nx)
    return {"key": c13.jkey(j), "spec": j, "steps": steps, "t": T_eval, "D": d, "theta_pred": th,
            "theta_floor": thf, "noise_pred": en, "seconds": time.time() - t0}


# --- representation -------------------------------------------------------------------------------------------------

def consts():
    """fl(2 - omega) (sigma) and fl(omega) (sigma_- of TRT at Lambda = 1/4), RtN once, per format, as the runs use."""
    rows = []
    for d in DELTAS:
        om = om_of(d)
        nu = c13.nu_of(om)
        sig = 12.0 * nu / (6.0 * nu + 1.0)
        for prec in ("bf16", "fp16"):
            s = float(round_scalar(sig, FORMATS[prec]))
            sm = float(round_scalar(om, FORMATS[prec]))
            p, emin = _FMT[prec][0], _FMT[prec][1]
            sub = math.floor(math.log2(s)) < emin if s > 0 else True
            rows.append({"delta": d, "prec": prec, "sigma_exact": sig, "sigma": s, "sigma_rel_err": s / sig - 1,
                         "sigma_subnormal": bool(sub), "sigma_m": sm, "omega_minus_eff": 2.0 - sm,
                         "omega_minus_exact": d, "nu_eff": s / (6.0 * (2.0 - s)) if s < 2 else float("nan")})
    return rows


# --- checks -----------------------------------------------------------------------------------------------------------

def selftest():
    ok = True
    # (1) fp64 "16-bit" run equals its companion: every difference record is zero
    j = P("bf16", 8, 1e-6, 0.08, 2, "proj", "bgk", "fp64", 0.5, salt="t")
    r = work14(j)
    z = max(abs(v) for key in ("dA", "dM", "dJx", "dJy", "Etot", "Grms") for row in r[key] for v in row if v is not None)
    zt = max(abs(v) for row in r["theta"] for v in row if v is not None)  # angle(c conj(c)): FMA-sized imaginary part
    good = z == 0.0 and zt < 1e-15
    ok &= good
    print(f"fp64 run vs companion: max |difference record| {z:.3g}, |theta| {zt:.3g} {'ok' if good else 'NONZERO'}")
    # (2) the phase agrees with v13_counter.work at the same step (same seeds, same kernel)
    for coll in ("std", "irb"):
        j = P("bf16", 12, 0.05, 0.08, 3, coll, "bgk", "sr", 2.0, salt="t")
        r = work14(j)
        jc = dict(j)
        jc.pop("nta")
        jc.pop("delta")
        a = sq.SqLat(jc)
        b = a.companion()
        a.step(r["t"][-1])
        b.step(r["t"][-1])
        ca, _ = c13.coefs(a, c13.vel(a.f)[0])
        cb, _ = c13.coefs(b, c13.vel(b.f)[0])
        th = -np.angle(ca[:, 0] * np.conj(cb[:, 0]))
        d = float(np.max(np.abs(th - np.array(r["theta"][-1]))))
        good = d < 1e-4
        ok &= good
        print(f"theta vs v13_counter at step {r['t'][-1]} ({coll}): {d:.2e} {'ok' if good else 'DIFFERENT'}")
    # (3) walk-law algebra: constant D gives sum_{s<=T} (T-s+1)^2 = T (T+1) (2T+1) / 6
    v = var_theta_series(10, "bf16", [0, 100], [2.0, 2.0], [37])[0]
    kc = (2 * math.pi / 10) * EPS["bf16"] / 3600.0
    exact = kc * kc * 2.0 * 37 * 38 * 75 / 6
    good = abs(v / exact - 1) < 1e-12
    ok &= good
    print(f"walk sum, constant D: {v / exact:.15f} {'ok' if good else 'WRONG'}")
    # (4) noise law, undamped limit: E / Esig = 2 eps^2 r T (N^2 - 1) / (1296 N^4 U^2)
    N, T, U = 8, 200, 0.08
    e = noise_series(N, "bf16", 0.0, U, [0, T], [3.0, 3.0], [T])[0]
    ex = EPS["bf16"] ** 2 * 3.0 * T * (N * N - 1) / (1296.0 * N**4) / (U * U / 2)
    good = abs(e / ex - 1) < 1e-9
    ok &= good
    print(f"noise sum, nu = 0: {e / ex:.12f} {'ok' if good else 'WRONG'}")
    # (5) sampled D at t = 0 equals the v13_square sampler's (same seeds; first parity only is shared) in order
    jj = P("bf16", 10, 0.05, 0.08, 1, "irb", "bgk", "sr", 0.0, salt="t")
    d = sample_D(jj, M=64)[0]
    fl = d["floor_y"]
    good = 0.5 < d["Dy"] / fl < 2.0
    ok &= good
    print(f"D_y / floor at t = 0 (irb): {d['Dy'] / fl:.3f} {'ok' if good else 'OFF'}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# --- drivers ----------------------------------------------------------------------------------------------------------

def _warm():
    w = sq.SqLat(c13.P("W", "shear", "bf16", 2, 8, 1.9, 0.08, 1, "irb"))
    w.step(1)
    w.companion().step(1)


def _pool(fn, js, path, njobs, label):
    import multiprocessing as mp
    _warm()
    with ProcessPoolExecutor(njobs, mp_context=mp.get_context("fork")) as ex, open(path, "a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(fn, j) for j in js]):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            s = r.get("spec", r)
            print(label, json.dumps({k: s.get(k) for k in ("prec", "ny", "delta", "U", "coll", "rates", "rounding",
                                                            "reps")} | {"s": round(r["seconds"], 1),
                                                                        "stopped": r.get("stopped")}), flush=True)


def run(raw, njobs, js, name):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, name + ".jsonl")
    done = c13.load(path)
    todo = [j for j in js if c13.jkey(j) not in done]
    print(f"{len(js)} runs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h (rates of v13)",
          flush=True)
    todo.sort(key=lambda j: -cost(j))
    _pool(work14, todo, path, njobs, "run")


def predict(njobs, out=os.path.join(RES, "v14hw_pred.jsonl")):
    js = [j for j in specs() if j["rounding"] == "sr"]
    tmp = out + ".part"
    if os.path.exists(tmp):
        os.remove(tmp)
    _pool(predict_one, js, tmp, njobs, "pred")
    rows = [json.loads(x) for x in open(tmp, encoding="utf-8")]
    with open(out, "w", encoding="utf-8") as fh:
        for r in sorted(rows, key=lambda r: r["key"]):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.remove(tmp)


def stab64(j):
    """The double-precision scheme alone: seeded by the dither of ``prec`` (``seed`` = "dither") or started exact
    (``seed`` = "exact": only fp64 round-off seeds it).  Energy outside the wave mode and the mean flow (Eoth) and the
    error against the analytic wave (Ean), over U^2/2, at log-spaced snapshots; stops at 100 U^2 or non-finite."""
    t0 = time.time()
    a = HWLat(j, rounding="fp64", reps=1, init="exact" if j["seed"] == "exact" else "dither")
    N, U, k = a.ny, a.U, a.k
    Ta = N / U
    steps = math.ceil(j["nta"] * Ta)
    Y = np.arange(N)
    e = np.exp(-1j * k * Y)[None, None, :]
    nu_s = a.sigma / (6.0 * (2.0 - a.sigma))
    out = {**j, "key": c13.jkey(j), "Ta": Ta, "sigma": a.sigma, "sigma_m": a.sigma_m, "t": [], "Eoth": [], "Ean": [],
           "A": [], "stopped": None}
    for mk in snap_steps(steps, Ta):
        a.step(mk - a.t)
        _, _, _, u, v = fields(a.f)
        c = (u * e).sum((-2, -1)) * (2.0 / (a.nx * N))
        eo = float(((u**2).mean() - u.mean() ** 2 - np.abs(c[0]) ** 2 / 2 + (v**2).mean() - v.mean() ** 2) /
                   (U * U / 2))
        uan = U * math.exp(-nu_s * k * k * mk) * np.sin(k * Y)[None, None, :]
        ean = float(((u - uan) ** 2 + v**2).mean() / (U * U / 2))
        out["t"].append(mk)
        out["Eoth"].append(eo if math.isfinite(eo) else None)
        out["Ean"].append(ean if math.isfinite(ean) else None)
        out["A"].append(float(abs(c[0]) / U) if math.isfinite(abs(c[0])) else None)
        if not math.isfinite(eo) or eo > 200:
            out["stopped"] = mk
            break
    out["seconds"] = time.time() - t0
    return out


# --- block R: D along the SR trajectory ------------------------------------------------------------------------------

RM = 64  # draws per replica and snapshot


def kick_var(c, S, prec, M, st):
    """Var of the total J_y kick (eps^2) of one SR step from each replica state of S (9, R, NX, NY), M draws each,
    against one fp64 step from the same state; returns per-replica variances and means."""
    eps = EPS[prec]
    E = S.copy()
    c.kernel(E, 1, F64, 0, np.zeros(1, np.uint64))
    y0 = tot(E)[2]
    F = np.ascontiguousarray(np.repeat(S, M, axis=1))
    c.kernel(F, 1, _FMT[prec], 1, st)
    k = (tot(F)[2].reshape(S.shape[1], M) - y0[:, None]) / eps
    return k.var(1, ddof=1), k.mean(1)


def traj_one(j):
    """Run the SR trajectory (``reps`` replicas) and its fp64 companion to one decay time; at sq.LAMTS sample D from
    the SR replicas' own states (D_traj) and from the companion's states rounded once by SR (D_once, the v13 rule but
    on the dithered companion), RM draws per replica; record theta at one decay time."""
    t0 = time.time()
    a = sq.SqLat(j)
    b = a.companion()
    prec = j["prec"]
    st = np.array([(a.seed * 104729 + 7) % 2**64], dtype=np.uint64)
    rows = []
    for lt in sq.LAMTS:
        tt = int(round(lt / a.lam))
        a.step(tt - a.t)
        b.step(tt - b.t)
        vt, mt = kick_var(a, a.f, prec, RM, st)
        S1 = dither(b.f.copy(), prec, a.seed + a.t + 11)
        vo, mo = kick_var(a, S1, prec, RM, st)
        fx, fy, fm = floors(a.f, prec)
        rows.append({"lamt": lt, "t": a.t, "D_traj": float(vt.mean()), "D_traj_sd": float(vt.std(ddof=1)),
                     "mean_traj": float(mt.mean()), "D_once": float(vo.mean()), "floor_traj": fy})
    T = math.ceil(1.0 / a.lam)
    a.step(T - a.t)
    b.step(T - b.t)
    ca, _ = c13.coefs(a, c13.vel(a.f)[0])
    cb, _ = c13.coefs(b, c13.vel(b.f)[0])
    th = -np.angle(ca[:, 0] * np.conj(cb[:, 0]))
    lts = [x["lamt"] for x in rows]
    res = {"key": c13.jkey(j), "spec": j, "steps": T, "D": rows, "theta": _f(th),
           "pred_traj": math.sqrt(sq.var_theta(j, lts, [x["D_traj"] for x in rows], T)),
           "pred_once": math.sqrt(sq.var_theta(j, lts, [x["D_once"] for x in rows], T)), "seconds": time.time() - t0}
    return res


def traj_specs():
    out = []
    for prec, n, o, U, _ in sq.cells():
        for coll in ("std", "proj"):
            out.append(c13.P("R", "shear", prec, n, n, o, U, 8, coll, "bgk", salt="hw14R"))
    for prec, n, chi, U, om in (("bf16", 38, None, 0.08, 1.95), ("bf16", 38, None, 0.02, 1.95),
                                ("fp16", 96, None, 0.08, 1.98)):
        for coll in ("std", "proj"):
            out.append(c13.P("R", "shear", prec, 1, n, om, U, 32, coll, "bgk", salt="hw14R"))
    return out


def analyse_R():
    """Criteria R1-R3 and F_R of notes/v14-highomega-prereg.md section 2 -> results/v14R.md, results/v14R.json."""
    tr = [json.loads(x) for x in open(os.path.join(RES, "v14R_traj.jsonl"), encoding="utf-8")]
    v13 = json.load(open(os.path.join(RES, "v13s.json"), encoding="utf-8"))["rows"]
    rows = []
    for t in tr:
        s = t["spec"]
        th = np.array([np.nan if v is None else v for v in t["theta"]], float)
        own = float(np.sqrt(np.nanmean(th**2)))
        r = {"Nx": s["nx"], "Ny": s["ny"], "k": f"2π/{s['ny']}", "U": s["U"], "two_minus_omega": 2 - s["om"],
             "format": s["prec"], "collision": f"{s['coll']}/{s['rates']}", "reps": s["reps"],
             "pred_traj": t["pred_traj"], "pred_once": t["pred_once"], "theta_own": own,
             "W": (t["pred_traj"] / t["pred_once"]) ** 2,
             "D_ratio": [d["D_traj"] / d["D_once"] for d in t["D"]]}
        if s["nx"] > 1:
            m = next(x for x in v13 if x["prec"] == s["prec"] and x["N"] == s["ny"] and x["U"] == s["U"] and
                     x["coll"] == f"{s['coll']}/bgk")
            r |= {"theta_v13": m["theta"], "pred_v13": m["pred"], "reps_v13": m["reps"]}
            r["theta_ref"] = m["theta"]
        else:
            r["theta_ref"] = own
        r["r_traj"] = r["theta_ref"] / r["pred_traj"]
        r["r_once"] = r["theta_ref"] / r["pred_once"]
        rows.append(r)
    rows.sort(key=lambda r: (r["Nx"] == 1, r["collision"], r["format"], r["Ny"], r["U"]))
    sq_ = [r for r in rows if r["Nx"] > 1]
    res = {"rows": rows}
    for c, lo, hi in (("std/bgk", 1.3, 2.3), ("proj/bgk", 0.8, 1.25)):
        rr = [r for r in sq_ if r["collision"] == c]
        res[f"R1_{c}"] = {"W": [r["W"] for r in rr], "in": sum(lo <= r["W"] <= hi for r in rr), "n": len(rr),
                          "pass": sum(lo <= r["W"] <= hi for r in rr) >= 4}
        res[f"R2_{c}"] = {"r_traj": [r["r_traj"] for r in rr], "in": sum(0.8 <= r["r_traj"] <= 1.25 for r in rr),
                          "n": len(rr), "pass": sum(0.8 <= r["r_traj"] <= 1.25 for r in rr) >= 4}
    po = [r["pred_once"] / r["pred_v13"] for r in sq_]
    res["R3"] = {"ratio": po, "in": sum(0.8 <= x <= 1.25 for x in po), "n": len(po),
                 "pass": sum(0.8 <= x <= 1.25 for x in po) >= 8}
    std = [r for r in sq_ if r["collision"] == "std/bgk"]
    res["F_R"] = sum(r["W"] < 1.2 and r["theta_v13"] / r["pred_v13"] >= 1.15 for r in std) >= 3
    L = ["# v14 block R: D along the SR trajectory (against notes/v14-highomega-prereg.md section 2)", "",
         "Flow: decaying shear wave u_x = U sin(k y), k = 2π/N_y; the N × N cases are the v13 square cells "
         "(`results/v13s.md`), the 1 × N_y cases those named in the registration. theta at one decay time; W = "
         "(pred_traj / pred_once)^2; reference theta: v13's measured value on N × N, the runs' own on 1 × N_y.", "",
         "| N_x | N_y | k | U | 2 − omega | format | collision | pred_once | pred_traj | W | theta (reference) | "
         "theta / pred_traj | theta / pred_once | pred_v13 | D_traj / D_once at 0, 0.1, 0.2, 0.4, 0.6, 0.8, 1 decay time |",
         "|" + "---|" * 15]
    for r in rows:
        L.append(f"| {r['Nx']} | {r['Ny']} | {r['k']} | {r['U']} | {r['two_minus_omega']:.4f} | {r['format']} | "
                 f"{r['collision']} | {r['pred_once']:.4g} | {r['pred_traj']:.4g} | {r['W']:.2f} | {r['theta_ref']:.4g} | "
                 f"{r['r_traj']:.2f} | {r['r_once']:.2f} | {r.get('pred_v13', float('nan')):.4g} | "
                 + ", ".join(f"{x:.2f}" for x in r["D_ratio"]) + " |")
    L += ["", "| criterion | result | verdict |", "|---|---|---|"]
    for c in ("std/bgk", "proj/bgk"):
        a, b = res[f"R1_{c}"], res[f"R2_{c}"]
        L.append(f"| R1 {c} | W {', '.join(f'{x:.2f}' for x in a['W'])}: {a['in']}/{a['n']} in band | "
                 f"{'pass' if a['pass'] else 'fail'} |")
        L.append(f"| R2 {c} | theta/pred_traj {', '.join(f'{x:.2f}' for x in b['r_traj'])}: {b['in']}/{b['n']} | "
                 f"{'pass' if b['pass'] else 'fail'} |")
    L.append(f"| R3 | pred_once/pred_v13 {', '.join(f'{x:.2f}' for x in res['R3']['ratio'])}: "
             f"{res['R3']['in']}/{res['R3']['n']} | {'pass' if res['R3']['pass'] else 'fail'} |")
    L.append(f"| F_R | std W < 1.2 with theta_v13/pred_v13 ≥ 1.15 at ≥ 3 cells | {'fired' if res['F_R'] else 'not fired'} |")
    open(os.path.join(RES, "v14R.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(RES, "v14R.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(L))


# --- block P: FP32 arithmetic, one store rounding to 16 bits ----------------------------------------------------------

P_SALT = "hw14P"
P_E = ("fp16", 24, 1.998, 0.01, 16)  # the 2 - omega = 2e-3 cell: U k / (2 - omega) = 1.31, below the fp64 boundary


def kick_var_p(c, S, prec, M, st, arith):
    """``kick_var`` for the step of the run: with ``arith`` the step in that format (RtN), then the SR store."""
    if not arith:
        return kick_var(c, S, prec, M, st)
    eps = EPS[prec]
    E = S.copy()
    c.kernel(E, 1, F64, 0, np.zeros(1, np.uint64))
    y0 = tot(E)[2]
    F = np.ascontiguousarray(np.repeat(S, M, axis=1))
    c.kernel(F, 1, F64 if arith == "fp64" else _FMT["fp32"], 0, st)
    _store_round(F, _FMT[prec], 1, st)
    k = (tot(F)[2].reshape(S.shape[1], M) - y0[:, None]) / eps
    return k.var(1, ddof=1), k.mean(1)


def p_one(j):
    """Run the arm (``reps`` replicas) and its fp64 companion to one decay time; at sq.LAMTS record theta, the modulus
    error, the total-momentum and mass differences (eps), and for SR arms D_traj (the run's own first PD replicas) and
    D_once (the companion's states rounded once by SR), RM draws each, with the run's own step."""
    t0 = time.time()
    a = HWLat(j)
    b = a.companion()
    prec, arith = j["prec"], j.get("arith")
    eps = EPS[prec]
    st = np.array([(a.seed * 104729 + 13) % 2**64], dtype=np.uint64)
    nd = min(PD, a.f.shape[1])
    fr = j.get("frac", 1.0)  # smoke only: a fraction of the decay time
    rows = []
    for lt in sq.LAMTS:
        tt = int(round(fr * lt / a.lam))
        a.step(tt - a.t)
        b.step(tt - b.t)
        ca, _ = c13.coefs(a, c13.vel(a.f)[0])
        cb, _ = c13.coefs(b, c13.vel(b.f)[0])
        ma, xa, ya = tot(a.f)
        mb, xb, yb = tot(b.f)
        r = {"lamt": lt, "t": a.t, "theta": _f(-np.angle(ca[:, 0] * np.conj(cb[:, 0]))),
             "dA": _f(np.abs(ca[:, 0]) / np.abs(cb[:, 0]) - 1), "dM": _f((ma - mb) / eps),
             "dJx": _f((xa - xb) / eps), "dJy": _f((ya - yb) / eps),
             "nf": int((~np.isfinite(a.f).all(axis=(0, 2, 3))).sum())}
        if j["rounding"] == "sr":
            vt, _ = kick_var_p(a, np.ascontiguousarray(a.f[:, :nd]), prec, RM, st, arith)
            S1 = dither(np.ascontiguousarray(b.f[:, :nd]), prec, a.seed + a.t + 11)
            vo, _ = kick_var_p(a, S1, prec, RM, st, arith)
            r |= {"D_traj": float(vt.mean()), "D_once": float(vo.mean()), "floor_y": floors(b.f[:, :nd], prec)[1] / nd}
        rows.append(r)
    T = math.ceil(fr / a.lam)
    a.step(T - a.t)
    b.step(T - b.t)
    ca, _ = c13.coefs(a, c13.vel(a.f)[0])
    cb, _ = c13.coefs(b, c13.vel(b.f)[0])
    ma, xa, ya = tot(a.f)
    mb, xb, yb = tot(b.f)
    res = {"key": c13.jkey(j), "spec": j, "steps": T, "D": rows,
           "theta": _f(-np.angle(ca[:, 0] * np.conj(cb[:, 0]))), "dA": _f(np.abs(ca[:, 0]) / np.abs(cb[:, 0]) - 1),
           "dM": _f((ma - mb) / eps), "dJx": _f((xa - xb) / eps), "dJy": _f((ya - yb) / eps),
           "nf": int((~np.isfinite(a.f).all(axis=(0, 2, 3))).sum()), "sigma": a.sigma, "seconds": time.time() - t0}
    if j["rounding"] == "sr":
        lts = [fr * x["lamt"] for x in rows]
        for key in ("D_traj", "D_once", "floor_y"):
            res["pred_" + key[2:] if key != "floor_y" else "pred_floor"] = math.sqrt(
                sq.var_theta(j, lts, [x[key] for x in rows], T))
    return res


PD = 8  # replicas used for the D sampling of block P


def p_specs():
    """Block P (notes/v14-highomega-prereg.md section 7)."""
    out = []

    def add(prec, n, om, U, reps, coll, rates, rnd, arith):
        kw = {"arith": arith} if arith else {}
        out.append(c13.P("P", "shear", prec, n, n, om, U, reps, coll, rates, rnd, ne=0.0, salt=P_SALT,
                         delta=2.0 - om, **kw))

    for prec, n, om, U, reps in sq.cells():
        add(prec, n, om, U, reps, "std", "bgk", "sr", "fp32")
        add(prec, n, om, U, 8 if n < 60 else 4, "std", "bgk", "rne", "fp32")
        if n < 60:
            add(prec, n, om, U, reps, "irb", "bgk", "sr", "fp32")
            add(prec, n, om, U, reps, "std", "l4", "sr", "fp32")
    prec, n, om, U, reps = P_E
    add(prec, n, om, U, reps, "std", "bgk", "sr", None)
    add(prec, n, om, U, reps, "irb", "bgk", "sr", None)
    add(prec, n, om, U, reps, "std", "bgk", "sr", "fp32")
    add(prec, n, om, U, 8, "std", "bgk", "rne", "fp32")
    return out


def p_cost(j):
    """Seconds (v13 rates on host B, x1.3 for the store pass and the D sampling)."""
    lam = c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    return 1.3 * math.ceil(1 / lam) * j["nx"] * j["ny"] * j["reps"] * NS[j["coll"]] * (1.5 if j["rates"] == "l4" else 1)


def analyse_Q():
    """Criteria Q1-Q5 and F_Q of notes/v14-highomega-prereg.md section 3 -> results/v14Q.md, results/v14Q.json."""
    def arr(x):
        return np.array([np.nan if v is None else v for v in x], float)

    runs = list(c13.load(os.path.join(RES, "v14Q_runs.jsonl.gz")).values())
    rows = []
    for r in runs:
        th, dA, dM, dJy, dJx = (arr(r[k][-1]) for k in ("theta", "dA", "dM", "dJy", "dJx"))
        n = np.isfinite(dA).sum()
        rows.append({"Nx": r["nx"], "Ny": r["ny"], "U": r["U"], "two_minus_omega": 2 - r["om"], "format": r["prec"],
                     "collision": f"{r['coll']}/{r['rates']}", "n": r.get("qcorr", 0), "qround": r.get("qround"),
                     "reps": r["reps"], "t": r["t"][-1], "steps": r["steps"],
                     "theta_rms": float(np.sqrt(np.nanmean(th**2))), "dJy_rms": float(np.sqrt(np.nanmean(dJy**2))),
                     "dJx_rms": float(np.sqrt(np.nanmean(dJx**2))), "dM_rms": float(np.sqrt(np.nanmean(dM**2))),
                     "dA_mean": float(np.nanmean(dA)), "dA_se": float(np.nanstd(dA, ddof=1) / math.sqrt(n)),
                     "nonfinite": int(r["reps"] - n), "seconds": r["seconds"]})
    for x in rows:
        base = next(y for y in rows if y["Ny"] == x["Ny"] and y["collision"] == x["collision"] and y["n"] == 0)
        x["ratio"] = x["theta_rms"] / base["theta_rms"]
        x["dJy_ratio"] = x["dJy_rms"] / base["dJy_rms"]
        x["dM_ratio"] = x["dM_rms"] / base["dM_rms"]
        x["dA_z"] = (x["dA_mean"] - base["dA_mean"]) / math.hypot(x["dA_se"], base["dA_se"]) if x["n"] else 0.0
    rows.sort(key=lambda x: (x["collision"], x["Ny"], x["qround"] or "", x["n"]))

    def get(ny, coll, n, qr):
        return next(x for x in rows if x["Ny"] == ny and x["collision"] == coll and x["n"] == n and x["qround"] == qr)

    cells = sorted({x["Ny"] for x in rows})
    res = {"rows": rows}
    q1 = [(ny, c, n, get(ny, c, n, "sr")["ratio"]) for ny in cells for c in ("proj/bgk", "std/bgk") for n in (1, 16)]
    res["Q1"] = {"ratios": q1, "pass": all(v <= (0.3 if c == "proj/bgk" else 0.6) for _, c, _, v in q1)}
    q2 = [(ny, get(ny, "proj/bgk", 256, "sr")["ratio"]) for ny in cells]
    res["Q2"] = {"ratios": q2, "pass": all(v <= 0.5 for _, v in q2)}
    q3a = [(ny, n, get(ny, "proj/bgk", n, "rne")["ratio"]) for ny in cells for n in (1, 256)]
    q3b = [(ny, get(ny, "proj/bgk", 1, "rne")["ratio"] / get(ny, "proj/bgk", 1, "sr")["ratio"]) for ny in cells]
    res["Q3"] = {"ratios": q3a, "rtn_over_sr": q3b, "pass_a": all(v <= 0.5 for *_, v in q3a),
                 "pass_b": all(v >= 1.5 for _, v in q3b)}
    res["Q3"]["pass"] = res["Q3"]["pass_a"] and res["Q3"]["pass_b"]
    q4 = [(ny, c, get(ny, c, 1, "sr")["dJy_ratio"]) for ny in cells for c in ("proj/bgk", "std/bgk")]
    res["Q4"] = {"ratios": q4, "pass": all(v <= 0.2 for *_, v in q4)}
    sr = [x for x in rows if x["n"] and x["qround"] == "sr"]
    res["Q5"] = {"dA_z": [(x["Ny"], x["collision"], x["n"], x["dA_z"]) for x in sr],
                 "dM_ratio": [(x["Ny"], x["collision"], x["n"], x["dM_ratio"]) for x in sr],
                 "pass_dA": all(abs(x["dA_z"]) <= 3 for x in sr), "pass_dM": all(x["dM_ratio"] <= 2 for x in sr)}
    res["Q5"]["pass"] = res["Q5"]["pass_dA"] and res["Q5"]["pass_dM"]
    res["F_Q"] = any(get(ny, "proj/bgk", 1, "sr")["ratio"] > 0.6 for ny in cells)
    res["core_h"] = sum(x["seconds"] for x in rows) / 3600

    def lab(x):
        return "none" if not x["n"] else f"{'SR' if x['qround'] == 'sr' else 'RtN'} n = {x['n']}"

    L = ["# v14 block Q: realizable correction of the total momentum (against notes/v14-highomega-prereg.md section 3)",
         "", "Flow: decaying shear wave u_x = U sin(k y), k = 2π/N_y, on N_x × N_y = N × N (the v13 cells), BF16, U = 0.08, "
         "all operations by SR; correction every n steps by the exact total momentum (double), the defect spread with "
         "the equilibrium weights and added by SR or RtN. Values at one decay time; ratio = theta_rms / theta_rms "
         "(uncorrected, same cell and collision); dJ_y, dM in eps.", "",
         "| N_x × N_y | k | U | 2 − omega | format | collision | correction | replicas | theta_rms | ratio | rms dJ_y | "
         "dJ_y ratio | rms dM | dM ratio | mean dA (se) | dA z | non-finite |", "|" + "---|" * 17]
    for x in rows:
        L.append(f"| {x['Nx']} × {x['Ny']} | 2π/{x['Ny']} | {x['U']} | {x['two_minus_omega']:.4f} | {x['format']} | "
                 f"{x['collision']} | {lab(x)} | {x['reps']} | {x['theta_rms']:.4g} | {x['ratio']:.3f} | "
                 f"{x['dJy_rms']:.4g} | {x['dJy_ratio']:.3f} | {x['dM_rms']:.4g} | {x['dM_ratio']:.2f} | "
                 f"{x['dA_mean']:.4f} ({x['dA_se']:.4f}) | {x['dA_z']:.1f} | {x['nonfinite']} |")

    def fmt(v):
        return ", ".join(f"{a:.3f}" if isinstance(a, float) else str(a) for a in v)

    L += ["", "| criterion | result | verdict |", "|---|---|---|",
          "| Q1 SR n = 1, 16: proj ≤ 0.3, std ≤ 0.6 (both cells) | "
          + "; ".join(f"{ny} {c} n={n}: {v:.3f}" for ny, c, n, v in q1) + f" | {'pass' if res['Q1']['pass'] else 'fail'} |",
          "| Q2 SR n = 256 proj ≤ 0.5 | " + "; ".join(f"{ny}: {v:.3f}" for ny, v in q2)
          + f" | {'pass' if res['Q2']['pass'] else 'fail'} |",
          "| Q3 RtN n = 1, 256 proj ≤ 0.5; RtN n = 1 ≥ 1.5 × SR n = 1 | "
          + "; ".join(f"{ny} n={n}: {v:.3f}" for ny, n, v in q3a) + " / RtN/SR " + "; ".join(f"{ny}: {v:.2f}" for ny, v in q3b)
          + f" | {'pass' if res['Q3']['pass'] else 'fail'} (part a {'pass' if res['Q3']['pass_a'] else 'fail'}, "
          f"part b {'pass' if res['Q3']['pass_b'] else 'fail'}) |",
          "| Q4 SR n = 1 rms dJ_y ≤ 0.2 × uncorrected | " + "; ".join(f"{ny} {c}: {v:.4f}" for ny, c, v in q4)
          + f" | {'pass' if res['Q4']['pass'] else 'fail'} |",
          "| Q5 SR arms: mean dA within 3 se; rms dM ≤ 2 × uncorrected | dA z "
          + fmt([round(z, 1) for *_, z in res["Q5"]["dA_z"]]) + "; dM ratio " + fmt([round(v, 2) for *_, v in res["Q5"]["dM_ratio"]])
          + f" | {'pass' if res['Q5']['pass'] else 'fail'} (dA {'pass' if res['Q5']['pass_dA'] else 'fail'}, "
          f"dM {'pass' if res['Q5']['pass_dM'] else 'fail'}) |",
          f"| F_Q SR n = 1 proj ratio > 0.6 at either cell | | {'fired' if res['F_Q'] else 'not fired'} |",
          "", f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v14Q.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(RES, "v14Q.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(L))


def analyse_P():
    """Criteria P1-P7 and F_P of notes/v14-highomega-prereg.md section 7 -> results/v14P.md, results/v14P.json."""
    def arr(x):
        return np.array([np.nan if v is None else v for v in x], float)

    def rms(x):
        return float(np.sqrt(np.nanmean(arr(x) ** 2)))

    runs = list(c13.load(os.path.join(RES, "v14P_runs.jsonl.gz")).values())
    v13 = json.load(open(os.path.join(RES, "v13s.json"), encoding="utf-8"))["rows"]
    v13j = {}
    for r in c13.load(os.path.join(RES, "v13s_runs.jsonl.gz")).values():
        v13j[(r["prec"], r["ny"], r["U"], f"{r['coll']}/{r['rates']}")] = rms(r["dJy"][-1])

    def ref(prec, n, U, coll):
        return next(x for x in v13 if x["prec"] == prec and x["N"] == n and x["U"] == U and x["coll"] == coll)

    rows = []
    for r in runs:
        s = r["spec"]
        arm = ("P-" if s.get("arith") else "16-bit ") + ("SR" if s["rounding"] == "sr" else "RtN")
        x = {"Nx": s["nx"], "Ny": s["ny"], "U": s["U"], "two_minus_omega": 2 - s["om"], "format": s["prec"],
             "collision": f"{s['coll']}/{s['rates']}", "arm": arm, "reps": s["reps"],
             "theta_rms": rms(r["theta"]), "dJy_rms": rms(r["dJy"]), "dJx_rms": rms(r["dJx"]), "dM_rms": rms(r["dM"]),
             "dA_mean": float(np.nanmean(arr(r["dA"]))), "nonfinite": r["nf"], "seconds": r["seconds"],
             "dA_t": [float(np.nanmean(arr(d["dA"]))) for d in r["D"]] + [float(np.nanmean(arr(r["dA"])))],
             "theta_t": [rms(d["theta"]) for d in r["D"]] + [rms(r["theta"])]}
        if s["rounding"] == "sr":
            x |= {"pred_once": r["pred_once"], "pred_traj": r["pred_traj"], "pred_floor": r["pred_floor"],
                  "D0_floor": r["D"][0]["D_once"] / r["D"][0]["floor_y"],
                  "W": (r["pred_traj"] / r["pred_once"]) ** 2, "law": x["theta_rms"] / r["pred_once"]}
        if s["ny"] == s["nx"] and abs(s["om"] - 1.998) > 1e-9:
            irb = ref(s["prec"], s["ny"], s["U"], "irb/bgk")
            x |= {"v13_irb_theta": irb["theta"], "v13_irb_dJy": v13j[(s["prec"], s["ny"], s["U"], "irb/bgk")],
                  "v13_theta": ref(s["prec"], s["ny"], s["U"], x["collision"])["theta"],
                  "v13_floor": ref(s["prec"], s["ny"], s["U"], x["collision"])["floor"]}
            x["Pi"] = x["theta_rms"] / x["v13_irb_theta"]
            x["Pi_J"] = x["dJy_rms"] / x["v13_irb_dJy"]
        rows.append(x)
    rows.sort(key=lambda x: (abs(x["two_minus_omega"] - 0.002) < 1e-6, x["format"], x["Ny"], x["U"], x["collision"],
                             x["arm"]))
    V = [x for x in rows if "Pi" in x]
    E = [x for x in rows if "Pi" not in x]

    def pick(rr, coll, arm):
        return [x for x in rr if x["collision"] == coll and x["arm"] == arm]

    bs, br = pick(V, "std/bgk", "P-SR"), pick(V, "std/bgk", "P-RtN")
    res = {"rows": rows}

    def count(vals, lo, hi):
        return sum(lo <= v <= hi for v in vals)

    p1 = [x["D0_floor"] for x in bs]
    res["P1"] = {"vals": p1, "in": count(p1, 0.8, 1.25), "pass": count(p1, 0.8, 1.25) >= 4}
    for key, name in (("Pi", "P2"), ("Pi_J", "P3")):
        v = [x[key] for x in bs]
        gone, surv = count(v, 0.7, 1.4) >= 4, sum(a >= 2 for a in v) >= 3
        res[name] = {"vals": v, "in": count(v, 0.7, 1.4), "ge2": sum(a >= 2 for a in v),
                     "verdict": "gone" if gone else "survives" if surv else "partial"}
    law, W = [x["law"] for x in bs], [x["W"] for x in bs]
    res["P4"] = {"law": law, "W": W, "in_law": count(law, 0.8, 1.25), "in_W": count(W, 0.8, 1.25),
                 "pass": count(law, 0.8, 1.25) >= 4 and count(W, 0.8, 1.25) >= 4}
    p5a, p5b = [], []
    for x in pick(V, "irb/bgk", "P-SR"):
        b = next(y for y in bs if y["Ny"] == x["Ny"] and y["U"] == x["U"])
        p5a.append(x["theta_rms"] / b["theta_rms"])
    for x in pick(V, "std/l4", "P-SR"):
        p5b.append(x["theta_rms"] / x["v13_floor"])
    res["P5"] = {"irb_over_bgk": p5a, "trt_over_floor": p5b,
                 "pass": count(p5a, 0.7, 1.4) == len(p5a) == 3 and count(p5b, 0.7, 1.4) == len(p5b) == 3}
    p6r, p6s = [x["dA_mean"] for x in br], [x["dA_mean"] for x in bs]
    res["P6"] = {"rtn_dA": p6r, "sr_dA": p6s, "pass": sum(v >= 0.3 for v in p6r) >= 4 and
                 sum(abs(v) <= 0.05 for v in p6s) >= 4}
    if E:
        e16s, e16i = pick(E, "std/bgk", "16-bit SR")[0], pick(E, "irb/bgk", "16-bit SR")[0]
        eps_, epr = pick(E, "std/bgk", "P-SR")[0], pick(E, "std/bgk", "P-RtN")[0]
        p7 = {"a": e16s["theta_rms"] / e16i["theta_rms"], "b": eps_["theta_rms"] / e16i["theta_rms"],
              "c": eps_["law"], "d": sum(x["nonfinite"] for x in E), "e": epr["dA_mean"]}
        p7["pass"] = {"a": p7["a"] >= 3, "b": 0.7 <= p7["b"] <= 1.4, "c": 0.8 <= p7["c"] <= 1.25, "d": p7["d"] == 0,
                      "e": p7["e"] >= 0.3}
        res["P7"] = p7
    res["F_P"] = sum(v >= 2 for v in res["P2"]["vals"]) >= 3
    res["core_h"] = sum(x["seconds"] for x in rows) / 3600

    def f(v, d=3):
        return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}g}"

    L = ["# v14 block P: FP32 arithmetic, one store rounding to 16 bits (against notes/v14-highomega-prereg.md section 7)",
         "", "Flow: decaying shear wave u_x = U sin(k y), k = 2π/N_y, on N_x × N_y = N × N; values at one decay time. "
         "P = the step in FP32 RtN, then the populations rounded to the 16-bit format by SR or RtN. Pi = theta_rms / v13's "
         "16-bit SR irb theta_rms at the same cell, Pi_J the same with rms dJ_y (eps); law = theta_rms / pred_once; "
         "W = (pred_traj / pred_once)^2; D0/floor = D_once / store floor at t = 0.", "",
         "| N_x × N_y | k | U | 2 − omega | format | collision | arm | replicas | theta_rms | pred_once | law | W | "
         "D0/floor | rms dJ_y | Pi | Pi_J | mean dA | v13 theta (same collision) | v13 floor theta | non-finite |",
         "|" + "---|" * 20]
    for x in rows:
        L.append(f"| {x['Nx']} × {x['Ny']} | 2π/{x['Ny']} | {x['U']} | {x['two_minus_omega']:.4f} | {x['format']} | "
                 f"{x['collision']} | {x['arm']} | {x['reps']} | {f(x['theta_rms'], 4)} | {f(x.get('pred_once'), 4)} | "
                 f"{f(x.get('law'))} | {f(x.get('W'))} | {f(x.get('D0_floor'))} | {f(x['dJy_rms'], 4)} | "
                 f"{f(x.get('Pi'))} | {f(x.get('Pi_J'))} | {x['dA_mean']:+.4f} | {f(x.get('v13_theta'), 4)} | "
                 f"{f(x.get('v13_floor'), 4)} | {x['nonfinite']} |")
    L += ["", "Mean dA of P-RtN BGK at 0, 0.1, 0.2, 0.4, 0.6, 0.8, 1 decay time:", ""]
    for x in br + pick(E, "std/bgk", "P-RtN"):
        L.append(f"- {x['format']} {x['Nx']} × {x['Ny']}, U = {x['U']}, 2 − omega {x['two_minus_omega']:.4f}: "
                 + ", ".join(f"{v:+.3f}" for v in x["dA_t"][1:]))

    def js(v):
        return ", ".join(f"{a:.3g}" for a in v)

    L += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| P1 D0/floor in [0.8, 1.25] at ≥ 4/5 | {js(p1)} | {'pass' if res['P1']['pass'] else 'fail'} |",
          f"| P2 Pi: gone [0.7, 1.4] at ≥ 4/5; survives ≥ 2 at ≥ 3/5 | {js(res['P2']['vals'])} | {res['P2']['verdict']} |",
          f"| P3 Pi_J: same bands | {js(res['P3']['vals'])} | {res['P3']['verdict']} |",
          f"| P4 law in [0.8, 1.25] at ≥ 4/5 and W in [0.8, 1.25] at ≥ 4/5 | law {js(law)}; W {js(W)} | "
          f"{'pass' if res['P4']['pass'] else 'fail'} |",
          f"| P5 irb/BGK in [0.7, 1.4] 3/3; TRT / v13 TRT floor in [0.7, 1.4] 3/3 | {js(p5a)}; {js(p5b)} | "
          f"{'pass' if res['P5']['pass'] else 'fail'} |",
          f"| P6 P-RtN mean dA ≥ 0.3 at ≥ 4/5; P-SR \\|dA\\| ≤ 0.05 at ≥ 4/5 | RtN {js(p6r)}; SR {js(p6s)} | "
          f"{'pass' if res['P6']['pass'] else 'fail'} |"]
    if E:
        p7 = res["P7"]
        L.append(f"| P7 2e-3 cell: (a) ≥ 3, (b) [0.7, 1.4], (c) [0.8, 1.25], (d) 0, (e) ≥ 0.3 | "
                 f"(a) {p7['a']:.3g}, (b) {p7['b']:.3g}, (c) {p7['c']:.3g}, (d) {p7['d']}, (e) {p7['e']:+.3g} | "
                 + ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in p7["pass"].items()) + " |")
    L += [f"| F_P Pi ≥ 2 at ≥ 3/5 | | {'fired' if res['F_P'] else 'not fired'} |", "",
          f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v14P.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(RES, "v14P.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(L))


# --- blocks S, T, B (notes/v14-highomega-prereg.md section 8) ---------------------------------------------------------

M_SALT = "hw14M"
M_MARKS = 20  # records per decay time
T_COLS = {"bf16": ((0.03, 54), (0.1, 30), (0.3, 17)), "fp16": ((0.03, 154), (0.1, 84), (0.3, 49))}  # (chi, N_y), omega ≈ 1.9
B_U0 = (0.02, 0.08)
B_SCAN_N = (16, 24, 38, 54, 66, 96, 128)
B_SCAN_OM = (c13.om_for(0.03, 24, "bf16"), c13.om_for(0.03, 38, "bf16"), 1.9)


def _wave(lat, u):
    return (u * np.exp(-1j * lat.k * np.arange(lat.ny))[None, None, :]).sum((-2, -1)) * (2.0 / (lat.nx * lat.ny))


def m_one(j):
    """Run the arm and its fp64 companion for ``ndt`` decay times; M_MARKS records per decay time of the phase and
    modulus errors against the companion, the total-momentum and mass differences (eps), the relative energy of the
    velocity difference, and the companion against the analytic wave (viscosity from the rounded sigma)."""
    t0 = time.time()
    a = HWLat(j)
    b = a.companion()
    eps = EPS[j["prec"]]
    k, U0y = a.k, j.get("U0y", 0.0)
    nu_s = a.sigma / (6.0 * (2.0 - a.sigma))
    T = 1.0 / a.lam
    marks = [int(round(i * T / M_MARKS)) for i in range(int(round(j.get("ndt", 1.0) * M_MARKS)) + 1)]
    rec = {key: [] for key in ("t", "theta", "dA", "dM", "dJx", "dJy", "erel", "nf", "nf_b", "tb", "ab")}
    c0 = None
    for mk in marks:
        a.step(mk - a.t)
        b.step(mk - b.t)
        ma, jxa, jya, ua, va = fields(a.f)
        mb, jxb, jyb, ub, vb = fields(b.f)
        ca, cb = _wave(a, ua), _wave(b, ub)
        if c0 is None:
            c0 = cb.copy()
        can = c0 * math.exp(-nu_s * k * k * mk) * np.exp(-1j * k * U0y * mk)
        rec["t"].append(mk)
        rec["theta"].append(_f(-np.angle(ca * np.conj(cb))))
        rec["dA"].append(_f(np.abs(ca) / np.abs(cb) - 1))
        rec["dM"].append(_f((ma.sum((-2, -1)) - mb.sum((-2, -1))) / eps))
        rec["dJx"].append(_f((jxa.sum((-2, -1)) - jxb.sum((-2, -1))) / eps))
        rec["dJy"].append(_f((jya.sum((-2, -1)) - jyb.sum((-2, -1))) / eps))
        rec["erel"].append(_f(((ua - ub) ** 2 + (va - vb) ** 2).mean((-2, -1)) / (np.abs(cb) ** 2 / 2)))
        rec["nf"].append(int((~np.isfinite(a.f).all(axis=(0, 2, 3))).sum()))
        rec["nf_b"].append(int((~np.isfinite(b.f).all(axis=(0, 2, 3))).sum()))
        rec["tb"].append(float(np.mean(-np.angle(cb * np.conj(can)))))
        rec["ab"].append(float(np.mean(np.abs(cb) / np.abs(can) - 1)))
        if rec["nf"][-1] == a.f.shape[1]:
            break
    return {"key": c13.jkey(j), "spec": j, "steps": a.t, "T": T, "sigma": a.sigma, "seconds": time.time() - t0, **rec}


def trunc_one(j):
    """The scheme in fp64 (constants of the format ``prec``) from the exact state, against the analytic wave
    u_x = U exp(-nu k^2 t) sin(k (y - U0y t)): modulus and (unwrapped) phase errors at M_MARKS marks per decay time."""
    t0 = time.time()
    a = HWLat(j, "fp64", 1, "exact")
    k, U0y = a.k, j.get("U0y", 0.0)
    nu_s = a.sigma / (6.0 * (2.0 - a.sigma))
    T = 1.0 / a.lam
    ts, ph, am = [], [], []
    c0 = None
    for i in range(M_MARKS + 1):
        mk = int(round(i * T / M_MARKS))
        a.step(mk - a.t)
        c = _wave(a, fields(a.f)[3])[0]
        if c0 is None:
            c0 = c
        can = c0 * math.exp(-nu_s * k * k * mk) * np.exp(-1j * k * U0y * mk)
        ts.append(mk)
        ph.append(float(-np.angle(c * np.conj(can))))
        am.append(float(abs(c) / abs(can) - 1))
    ph = np.unwrap(np.array(ph)).tolist()
    return {"key": c13.jkey(j), "spec": j, "steps": a.t, "T": T, "sigma": a.sigma, "t": ts, "theta": ph, "dA": am,
            "seconds": time.time() - t0}


def m_cells():
    """N x N conditions of blocks S and T: (name, prec, N, omega, U)."""
    oa, ob = c13.om_for(0.03, 24, "bf16"), c13.om_for(0.03, 38, "bf16")
    return [("c24", "bf16", 24, oa, 0.08), ("c38", "bf16", 38, ob, 0.08), ("c38u", "bf16", 38, ob, 0.02),
            ("c38f", "fp16", 38, ob, 0.08)]


def m_specs():
    out = []

    def add(blk, prec, nx, ny, om, U, coll, rates, rnd, arith, ndt=1.0, **kw):
        if arith:
            kw["arith"] = arith
        out.append(c13.P(blk, "shear", prec, nx, ny, om, U, 32, coll, rates, rnd, ne=0.0, salt=M_SALT,
                         delta=2.0 - om, ndt=ndt, **kw))

    for name, prec, n, om, U in m_cells():
        long = name in ("c24", "c38")
        add("T", prec, n, n, om, U, "std", "bgk", "rne", "fp32", 1.0 if name == "c38u" else 3.0)
        add("T", prec, n, n, om, U, "std", "bgk", "sr", "fp32", 3.0 if long else 1.0)
        add("T", prec, n, n, om, U, "irb", "bgk", "rne", "fp32")
        add("T", prec, n, n, om, U, "std", "l4", "rne", "fp32")
        if long:
            for q in (1, 256):
                add("S", prec, n, n, om, U, "std", "bgk", "sr", "fp32", qcorr=q, qround="sr")
                add("S", prec, n, n, om, U, "std", "bgk", "rne", "fp32", qcorr=q, qround="rne")
            add("S", prec, n, n, om, U, "irb", "bgk", "sr", "fp32")
            add("S", prec, n, n, om, U, "irb", "bgk", "sr", "fp32", qcorr=1, qround="sr")
    for prec, cl in T_COLS.items():
        for chi, n in cl:
            om = c13.om_for(chi, n, prec)
            add("TC", prec, 1, n, om, 0.01, "std", "bgk", "rne", None, 3.0)
            add("TC", prec, 1, n, om, 0.01, "std", "bgk", "rne", "fp32", 3.0)
            add("TC", prec, 1, n, om, 0.01, "irb", "bgk", "rne", "fp32")
            add("TC", prec, 1, n, om, 0.01, "std", "l4", "rne", "fp32")
    _, prec, n, om, U = m_cells()[1]
    for u0 in B_U0:
        add("B", prec, n, n, om, U, "std", "bgk", "sr", None, U0y=u0)
        add("B", prec, n, n, om, U, "irb", "bgk", "sr", None, U0y=u0)
        add("B", prec, n, n, om, U, "std", "bgk", "sr", "fp32", U0y=u0)
        add("B", prec, n, n, om, U, "std", "bgk", "rne", "fp32", U0y=u0)
        add("B", prec, n, n, om, U, "std", "bgk", "sr", "fp32", U0y=u0, qcorr=1, qround="sr")
    return out


def trunc_specs():
    """fp64 on 1 x N_y (the flow is x-invariant): the scan and every condition of the round-off records it is
    compared with (the v13 N x N conditions, the 2e-3 condition of block P, the conditions of blocks S, T, B)."""
    seen, out = set(), []

    def add(prec, n, om, U, u0=0.0):
        j = c13.P("BT", "shear", prec, 1, n, om, U, 1, "std", "bgk", "rne", ne=0.0, salt=M_SALT, delta=2.0 - om,
                  **({"U0y": u0} if u0 else {}))
        if c13.jkey(j) not in seen:
            seen.add(c13.jkey(j))
            out.append(j)

    for om in B_SCAN_OM:
        for n in B_SCAN_N:
            for U in (0.02, 0.08):
                for u0 in (0.0,) + B_U0:
                    add("bf16", n, om, U, u0)
    for prec, n, om, U, _ in sq.cells():
        add(prec, n, om, U)
    add(*P_E[:4])
    for _, prec, n, om, U in m_cells():
        add(prec, n, om, U)
    for prec, cl in T_COLS.items():
        for chi, n in cl:
            add(prec, n, c13.om_for(chi, n, prec), 0.01)
    return out


def m_cost(j):
    """Seconds: rates measured for block P on host B (µs per node-step-replica, companion included)."""
    lam = c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    rate = (2.7e-6 if j["rounding"] == "sr" else 1.9e-6) if j.get("arith") else 2.3e-6
    rate *= {"irb": 1.6, "proj": 1.3}.get(j["coll"], 1.0) * (1.5 if j["rates"] in ("l4", "l4w") else 1.0)
    return 1.2 * j.get("ndt", 1.0) / lam * j["nx"] * j["ny"] * j["reps"] * rate * (1.15 if j.get("qcorr") else 1.0)


def analyse_M():
    """Criteria S1-S5, F_S, T1-T7, B1-B3 of notes/v14-highomega-prereg.md section 8 -> results/v14M.md, v14M.json."""
    def arr(x):
        return np.array([np.nan if v is None else v for v in x], float)

    def rms(x):
        return float(np.sqrt(np.nanmean(arr(x) ** 2)))

    def near(a, b):
        return abs(a - b) < 1e-9

    runs = list(c13.load(os.path.join(RES, "v14M_runs.jsonl.gz")).values())
    trunc = list(c13.load(os.path.join(RES, "v14M_trunc.jsonl.gz")).values())

    def at(r, dt):
        """Statistics of an M record at ``dt`` decay times (theta unwrapped along the marks per replica)."""
        i = int(round(dt * M_MARKS))
        if i >= len(r["t"]):
            return None
        th = np.unwrap(np.array([arr(x) for x in r["theta"][: i + 1]]), axis=0)[-1]
        dA = arr(r["dA"][i])
        n = int(np.isfinite(dA).sum())
        return {"theta_rms": rms(th), "dA_mean": float(np.nanmean(dA)), "dA_rms": rms(dA),
                "dA_se": float(np.nanstd(dA, ddof=1) / math.sqrt(max(n, 1))), "dJy_rms": rms(r["dJy"][i]),
                "dM_rms": rms(r["dM"][i]), "erel_rms": float(np.sqrt(np.nanmean(arr(r["erel"][i])))),
                "nf": r["nf"][i], "nf_b": r["nf_b"][i], "mod": float(np.nanmean(1 + dA))}

    def find(blks, prec, nx, ny, U, coll, rates, rnd, arith, q=0, u0=0.0, om=None):
        out = [r for r in runs if (s := r["spec"])["blk"] in blks and s["prec"] == prec and s["nx"] == nx
               and s["ny"] == ny and near(s["U"], U) and s["coll"] == coll and s["rates"] == rates
               and s["rounding"] == rnd and s.get("arith") == arith and s.get("qcorr", 0) == q
               and near(s.get("U0y", 0.0), u0) and (om is None or near(s["om"], om))]
        assert len(out) == 1, (blks, prec, nx, ny, U, coll, rates, rnd, arith, q, u0, len(out))
        return out[0]

    def cond(prec, n, om, U, nx=None):
        return f"{prec.upper()} {nx or n} × {n}, k = 2π/{n}, U = {U}, 2 − omega {2 - om:.4f}"

    res = {"core_h": sum(r["seconds"] for r in runs) / 3600}
    L = ["# v14 blocks S, T, B (against notes/v14-highomega-prereg.md section 8)", "",
         "Flow: decaying shear wave u_x = U sin(k y), k = 2π/N_y; 32 replicas; values at one decay time unless stated. "
         "FP32 arithmetic = the update in FP32 RtN, then one rounding of the populations to the 16-bit format (SR store "
         "or RtN store).", ""]

    # --- S ---
    L += ["## S — the total-momentum correction with FP32 arithmetic", "",
          "| condition | store | collision | correction | theta_rms | ratio | rms dJ_y | dJ_y ratio | rms dM | dM ratio | "
          "mean dA (se) | dA z | non-finite |", "|" + "---|" * 13]
    S = []
    for name, prec, n, om, U in m_cells()[:2]:
        for coll, rnd, qs in (("std", "sr", (1, 256)), ("std", "rne", (1, 256)), ("irb", "sr", (1,))):
            base = at(find(("T", "S"), prec, n, n, U, coll, "bgk", rnd, "fp32"), 1)
            for q in (0,) + qs:
                x = base if q == 0 else at(find(("S",), prec, n, n, U, coll, "bgk", rnd, "fp32", q), 1)
                y = {"cond": name, "N": n, "store": rnd, "coll": coll, "q": q, **x,
                     "ratio": x["theta_rms"] / base["theta_rms"], "dJ_ratio": x["dJy_rms"] / base["dJy_rms"],
                     "dM_ratio": x["dM_rms"] / base["dM_rms"],
                     "dA_z": (x["dA_mean"] - base["dA_mean"]) / math.hypot(x["dA_se"], base["dA_se"]) if q else 0.0}
                S.append(y)
                L.append(f"| {cond(prec, n, om, U)} | {'SR' if rnd == 'sr' else 'RtN'} | {coll}/bgk | "
                         f"{'none' if q == 0 else f'n = {q}'} | {y['theta_rms']:.4g} | {y['ratio']:.3f} | "
                         f"{y['dJy_rms']:.4g} | {y['dJ_ratio']:.4f} | {y['dM_rms']:.4g} | {y['dM_ratio']:.2f} | "
                         f"{y['dA_mean']:+.4f} ({y['dA_se']:.4f}) | {y['dA_z']:+.1f} | {y['nf']} |")

    def sel(store, coll, qs):
        return [y for y in S if y["store"] == store and y["coll"] == coll and y["q"] in qs]

    s1, s2, s3 = sel("sr", "std", (1, 256)), sel("sr", "irb", (1,)), sel("rne", "std", (1, 256))
    s4 = [y for y in S if y["q"] == 1]
    s5 = [y for y in S if y["q"]]
    res["S"] = {"rows": S,
                "S1": all(y["ratio"] <= 0.3 for y in s1) and len(s1) == 4,
                "S2": all(y["ratio"] <= 0.3 for y in s2) and len(s2) == 2,
                "S3": all(y["ratio"] <= 0.5 for y in s3) and len(s3) == 4,
                "S4": all(y["dJ_ratio"] <= 0.2 for y in s4) and len(s4) == 6,
                "S5_dA": all(abs(y["dA_z"]) <= 3 for y in s5), "S5_dM": all(y["dM_ratio"] <= 2 for y in s5),
                "F_S": any(y["ratio"] > 0.6 for y in sel("sr", "std", (1,)))}

    def js(v, d=3):
        return ", ".join(f"{a:.{d}g}" for a in v)

    def pf(b):
        return "pass" if b else "fail"

    crit = ["", "| criterion | result | verdict |", "|---|---|---|",
            f"| S1 SR store, BGK, n = 1, 256: ratio ≤ 0.3 at 4/4 | {js([y['ratio'] for y in s1])} | {pf(res['S']['S1'])} |",
            f"| S2 SR store, irb, n = 1: ratio ≤ 0.3 at 2/2 | {js([y['ratio'] for y in s2])} | {pf(res['S']['S2'])} |",
            f"| S3 RtN store, BGK, n = 1, 256: ratio ≤ 0.5 at 4/4 | {js([y['ratio'] for y in s3])} | {pf(res['S']['S3'])} |",
            f"| S4 n = 1: rms dJ_y ratio ≤ 0.2 at 6/6 | {js([y['dJ_ratio'] for y in s4], 2)} | {pf(res['S']['S4'])} |",
            f"| S5 mean dA within 3 se; rms dM ≤ 2 × | dA z {js([y['dA_z'] for y in s5], 2)}; dM ratio "
            f"{js([y['dM_ratio'] for y in s5])} | {pf(res['S']['S5_dA'] and res['S']['S5_dM'])} "
            f"(dA {pf(res['S']['S5_dA'])}, dM {pf(res['S']['S5_dM'])}) |",
            f"| F_S SR store, BGK, n = 1: ratio > 0.6 at either condition | | {'fired' if res['S']['F_S'] else 'not fired'} |"]
    L += crit

    # --- T, N x N ---
    L += ["", "## T — the RtN store with FP32 arithmetic", "", "### N × N", "",
          "| condition | store | collision | theta_rms | mean dA (se) at 1 | rms dJ_y | rel. field error | mean dA at 2 | "
          "mean dA at 3 | decay rate over 2–3 | non-finite |", "|" + "---|" * 11]
    T = []
    for name, prec, n, om, U in m_cells():
        for coll, rates, rnd in (("std", "bgk", "rne"), ("irb", "bgk", "rne"), ("std", "l4", "rne"), ("std", "bgk", "sr")):
            r = find(("T",), prec, n, n, U, coll, rates, rnd, "fp32")
            x, x2, x3 = at(r, 1), at(r, 2), at(r, 3)
            y = {"cond": name, "store": rnd, "coll": f"{coll}/{rates}", **x,
                 "dA2": x2 and x2["dA_mean"], "dA3": x3 and x3["dA_mean"],
                 "late": (1 - math.log(x3["mod"] / x2["mod"])) if x3 and x3["mod"] > 0 and x2["mod"] > 0 else None}
            T.append(y)

            def o(v, f="+.4f"):
                return "" if v is None else format(v, f)

            L.append(f"| {cond(prec, n, om, U)} | {'SR' if rnd == 'sr' else 'RtN'} | {y['coll']} | {x['theta_rms']:.4g} | "
                     f"{x['dA_mean']:+.4f} ({x['dA_se']:.4f}) | {x['dJy_rms']:.4g} | {x['erel_rms']:.4g} | {o(y['dA2'])} | "
                     f"{o(y['dA3'])} | {o(y['late'], '.3f')} | {x['nf']} |")

    def tsel(store, coll):
        return [y for y in T if y["store"] == store and y["coll"] == coll]

    t1 = {c: [y["dA_mean"] for y in tsel("rne", c)] for c in ("std/bgk", "irb/bgk", "std/l4")}
    t2 = [y["late"] for y in tsel("rne", "std/bgk") if y["late"] is not None]
    t3 = [a["theta_rms"] / b["theta_rms"] for a, b in zip(tsel("rne", "std/bgk"), tsel("sr", "std/bgk"))]
    t4 = {c: [a["theta_rms"] / b["theta_rms"] for a, b in zip(tsel("rne", c), tsel("rne", "std/bgk"))]
          for c in ("irb/bgk", "std/l4")}
    res["T"] = {"rows": T, "T1": all(-0.10 <= v <= 0.05 for vs in t1.values() for v in vs),
                "T2": len(t2) == 3 and all(0.7 <= v <= 1.3 for v in t2), "T3": all(v <= 1 for v in t3),
                "T4": all(0.5 <= v <= 2 for vs in t4.values() for v in vs), "t1": t1, "t2": t2, "t3": t3, "t4": t4}

    # --- T, 1 x N_y ---
    L += ["", "### 1 × N_y (U = 0.01, omega ≈ 1.9)", "",
          "| condition | chi | arithmetic | collision | mean dA (se) at 1 | theta_rms | mean dA at 2 | mean dA at 3 | "
          "decay rate over 2–3 | non-finite |", "|" + "---|" * 10]
    C = []
    for prec, cl in T_COLS.items():
        for chi, n in cl:
            om = c13.om_for(chi, n, prec)
            for coll, rates, arith in (("std", "bgk", None), ("std", "bgk", "fp32"), ("irb", "bgk", "fp32"),
                                       ("std", "l4", "fp32")):
                r = find(("TC",), prec, 1, n, 0.01, coll, rates, "rne", arith)
                x, x2, x3 = at(r, 1), at(r, 2), at(r, 3)
                y = {"prec": prec, "N": n, "chi": chi, "arith": arith or "16-bit", "coll": f"{coll}/{rates}", **x,
                     "dA2": x2 and x2["dA_mean"], "dA3": x3 and x3["dA_mean"],
                     "late": (1 - math.log(x3["mod"] / x2["mod"])) if x3 and x3["mod"] > 0 and x2["mod"] > 0 else None}
                C.append(y)

                def o(v, f="+.4f"):
                    return "" if v is None else format(v, f)

                L.append(f"| {cond(prec, n, om, 0.01, 1)} | {chi} | "
                         f"{'all-16-bit RtN' if not arith else 'FP32, RtN store'} | {y['coll']} | "
                         f"{x['dA_mean']:+.4f} ({x['dA_se']:.4f}) | {x['theta_rms']:.4g} | {o(y['dA2'])} | {o(y['dA3'])} | "
                         f"{o(y['late'], '.3f')} | {x['nf']} |")
    ref = {(y["prec"], y["N"]): y["dA_mean"] >= 0.3 for y in C if y["arith"] == "16-bit"}
    t5 = all(ref[(p, T_COLS[p][0][1])] for p in T_COLS)
    tested = [y for y in C if y["arith"] != "16-bit" and ref[(y["prec"], y["N"])]]
    t6 = bool(tested) and all(y["dA_mean"] < 0.3 for y in tested)
    t7v = [y["late"] for y in tested if y["coll"] == "std/bgk" and y["late"] is not None and y["dA_mean"] < 0.3]
    res["TC"] = {"rows": C, "ref_stalled": {f"{p} {n}": v for (p, n), v in ref.items()}, "T5": t5, "T6": t6,
                 "T7": bool(t7v) and all(0.7 <= v <= 1.3 for v in t7v), "t7": t7v}
    L += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| T1 N × N, RtN store: mean dA in [−0.10, +0.05] at 4/4 for BGK, irb, TRT | BGK {js(t1['std/bgk'])}; irb "
          f"{js(t1['irb/bgk'])}; TRT {js(t1['std/l4'])} | {pf(res['T']['T1'])} |",
          f"| T2 N × N, BGK, RtN store: decay rate over 2–3 decay times in [0.7, 1.3] at 3/3 | {js(t2)} | "
          f"{pf(res['T']['T2'])} |",
          f"| T3 N × N, BGK: theta_rms RtN store / SR store ≤ 1 at 4/4 | {js(t3)} | {pf(res['T']['T3'])} |",
          f"| T4 N × N, RtN store: irb / BGK and TRT / BGK in [0.5, 2] at 4/4 each | irb {js(t4['irb/bgk'])}; TRT "
          f"{js(t4['std/l4'])} | {pf(res['T']['T4'])} |",
          f"| T5 1 × N_y: all-16-bit RtN BGK stalled (mean dA ≥ 0.3) at chi = 0.03, both formats | stalled: "
          + ", ".join(f"{k}: {'yes' if v else 'no'}" for k, v in res["TC"]["ref_stalled"].items()) + f" | {pf(t5)} |",
          f"| T6 1 × N_y, FP32 with RtN store not stalled wherever the reference is | mean dA "
          f"{js([y['dA_mean'] for y in tested])} ({len(tested)} arms) | {pf(t6)} |",
          f"| T7 1 × N_y, BGK, RtN store: decay rate over 2–3 decay times in [0.7, 1.3] | {js(t7v)} | "
          f"{pf(res['TC']['T7'])} |"]

    # --- B ---
    tr = {}
    for r in trunc:
        s = r["spec"]
        tr[(s["prec"], s["ny"], round(2 - s["om"], 6), s["U"], s.get("U0y", 0.0))] = {
            "dA": r["dA"][-1], "theta": r["theta"][-1], "e": math.hypot(r["dA"][-1], r["theta"][-1])}

    def etr(prec, n, om, U, u0=0.0):
        # nearest 2 - omega of the scan records: block Q used omega rounded to four decimals (2 - omega within 1e-5)
        ks = [q for q in tr if (q[0], q[1], q[3], q[4]) == (prec, n, U, u0) and abs(q[2] - (2 - om)) < 1e-4]
        return tr[min(ks, key=lambda q: abs(q[2] - (2 - om)))]

    L += ["", "## B — round-off against the truncation error", "",
          "### Truncation error of the scheme (fp64 against the Navier–Stokes solution, one decay time, BF16 constants)", "",
          "| 2 − omega | U | U0y | " + " | ".join(f"N_y = {n}" for n in B_SCAN_N) + " | exponent p |", "|" + "---|" * (len(B_SCAN_N) + 4)]
    pfit = {}
    for om in B_SCAN_OM:
        for U in (0.02, 0.08):
            for u0 in (0.0,) + B_U0:
                e = [etr("bf16", n, om, U, u0)["e"] for n in B_SCAN_N]
                p = -float(np.polyfit(np.log(B_SCAN_N), np.log(e), 1)[0])
                pfit[(round(2 - om, 6), U, u0)] = p
                L.append(f"| {2 - om:.4f} | {U} | {u0} | " + " | ".join(f"{v:.3g}" for v in e) + f" | {p:.2f} |")
    L += ["", "(each entry e_tr = sqrt(dA_tr² + theta_tr²); p from a least-squares line of ln e_tr against ln N_y)", ""]

    def ro(theta, dA):
        return math.hypot(rms(theta), rms(dA))

    B = []

    def addB(config, prec, n, om, U, e_ro, reps, u0=0.0, src="", erel=None):
        t = etr(prec, n, om, U, u0)
        B.append({"config": config, "prec": prec, "N": n, "om": om, "U": U, "U0y": u0, "e_ro": e_ro, "e_tr": t["e"],
                  "dA_tr": t["dA"], "theta_tr": t["theta"], "R": e_ro / t["e"], "reps": reps, "src": src, "erel": erel})

    for r in c13.load(os.path.join(RES, "v13s_runs.jsonl.gz")).values():
        if r["rounding"] == "sr" and (r["coll"], r["rates"]) in (("std", "bgk"), ("irb", "bgk")):
            addB(f"all-16-bit SR, {r['coll']}/{r['rates']}", r["prec"], r["ny"], r["om"], r["U"],
                 ro(r["theta"][-1], r["dA_mod_end"]), r["reps"], src="v13s")
    for r in c13.load(os.path.join(RES, "v14P_runs.jsonl.gz")).values():
        s = r["spec"]
        if s["coll"] == "std" and s["rates"] == "bgk":
            cfg = ("FP32, " + ("SR" if s["rounding"] == "sr" else "RtN") + " store, std/bgk") if s.get("arith") \
                else "all-16-bit SR, std/bgk"
            addB(cfg, s["prec"], s["ny"], s["om"], s["U"], ro(r["theta"], r["dA"]), s["reps"], src="P")
        elif not s.get("arith"):
            addB("all-16-bit SR, irb/bgk", s["prec"], s["ny"], s["om"], s["U"], ro(r["theta"], r["dA"]), s["reps"], src="P")
    for r in c13.load(os.path.join(RES, "v14Q_runs.jsonl.gz")).values():
        if r.get("qcorr") == 1 and r.get("qround") == "sr":
            addB(f"all-16-bit SR, {r['coll']}/bgk, correction n = 1", r["prec"], r["ny"], r["om"], r["U"],
                 ro(r["theta"][-1], r["dA"][-1]), r["reps"], src="Q")
    for r in runs:
        s = r["spec"]
        if s["blk"] == "TC" or s.get("qcorr", 0) not in (0, 1):
            continue
        x = at(r, 1)
        cfg = ("FP32, " + ("SR" if s["rounding"] == "sr" else "RtN") + " store, " if s.get("arith") else "all-16-bit SR, ") \
            + f"{s['coll']}/{s['rates']}" + (", correction n = 1" if s.get("qcorr") else "")
        addB(cfg, s["prec"], s["ny"], s["om"], s["U"], math.hypot(x["theta_rms"], x["dA_rms"]), s["reps"],
             s.get("U0y", 0.0), src=s["blk"], erel=x["erel_rms"])
    B.sort(key=lambda x: (x["U0y"], x["prec"], x["N"], x["U"], 2 - x["om"], x["config"], x["src"]))
    nu = c13.nu_of
    for x in B:
        d = round(2 - x["om"], 6)
        key = min(pfit, key=lambda q: (abs(math.log(q[0] / d)), abs(q[1] - x["U"]), abs(q[2] - x["U0y"])))
        x["p"] = pfit[key] if abs(math.log(key[0] / d)) < 0.05 else None
        sr_law = "SR" in x["config"] and "correction" not in x["config"]
        x["N_star"] = x["N"] * x["R"] ** (-1 / (1 + x["p"])) if sr_law and x["p"] is not None and x["p"] > 0 else None
        x["delta_star"] = None
        if sr_law and x["prec"] == "bf16" and x["N"] in B_SCAN_N and x["U"] in (0.02, 0.08) and x["p"] is not None and x["p"] > 0:
            ds = sorted(round(2 - o, 6) for o in B_SCAN_OM)
            le = [math.log(tr[("bf16", x["N"], dd, x["U"], x["U0y"])]["e"]) for dd in ds]
            g = np.exp(np.linspace(math.log(ds[0]), math.log(ds[-1]), 400))
            f = [math.log(x["e_ro"]) - 1.5 * math.log(nu(2 - dd) / nu(x["om"])) - float(np.interp(math.log(dd), np.log(ds), le))
                 for dd in g]
            sc = [i for i in range(len(g) - 1) if f[i] * f[i + 1] <= 0]
            x["delta_star"] = float(g[sc[0]]) if sc else ("above the scan" if f[0] > 0 and f[-1] > 0 else "below the scan")
    L += ["### Round-off against truncation at the measured conditions", "",
          "| condition | U0y | configuration | replicas | source | e_ro | e_tr (dA_tr, theta_tr) | R = e_ro / e_tr | "
          "rel. field error | N* at this omega | 2 − omega at R = 1, this N |", "|" + "---|" * 11]
    for x in B:
        ds = x["delta_star"]
        L.append(f"| {cond(x['prec'], x['N'], x['om'], x['U'])} | {x['U0y']} | {x['config']} | {x['reps']} | {x['src']} | "
                 f"{x['e_ro']:.3g} | {x['e_tr']:.3g} ({x['dA_tr']:+.3g}, {x['theta_tr']:+.3g}) | {x['R']:.3g} | "
                 f"{'' if x['erel'] is None else format(x['erel'], '.3g')} | "
                 f"{'' if x['N_star'] is None else format(x['N_star'], '.0f')} | "
                 f"{'' if ds is None else ds if isinstance(ds, str) else format(ds, '.3g')} |")
    v13c = [(p, n, o, U) for p, n, o, U, _ in sq.cells()]

    def Rof(cfg, c, u0=0.0, pref=("T", "P")):
        xs = [x for x in B if x["config"] == cfg and (x["prec"], x["N"], x["U"]) == (c[0], c[1], c[3])
              and near(x["om"], c[2]) and near(x["U0y"], u0)]
        xs.sort(key=lambda x: pref.index(x["src"]) if x["src"] in pref else 9)
        return xs[0]["R"] if xs else None

    b1 = [Rof("FP32, SR store, std/bgk", c) for c in v13c]
    b1r = [Rof("FP32, RtN store, std/bgk", c) for c in v13c]
    irr = sum(v < 1 for v in b1) >= 4 and sum(v < 1 for v in b1r) >= 4
    c2 = ("bf16", 38, m_cells()[1][3], 0.08)
    b2 = {u0: (Rof("FP32, SR store, std/bgk", c2, u0, ("B",)), Rof("FP32, RtN store, std/bgk", c2, u0, ("B",))) for u0 in B_U0}
    res["B"] = {"rows": B, "pfit": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in pfit.items()}, "B1_R": b1, "B1_R_rtn": b1r,
                "B1": sum(v >= 1 for v in b1) >= 4, "B2_irrelevant": irr,
                "B2_crossflow": {str(u0): {"R_sr": v[0], "R_rtn": v[1], "irrelevant": v[0] < 1 and v[1] < 1}
                                 for u0, v in b2.items()}}
    L += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| B1 U0y = 0, five v13 N × N conditions: R ≥ 1 for FP32 with SR store at ≥ 4/5 | {js(b1)} | "
          f"{pf(res['B']['B1'])} |",
          f"| B2 map irrelevant in practice if R < 1 at ≥ 4/5 for both FP32 configurations | SR store {js(b1)}; RtN store "
          f"{js(b1r)} | {'irrelevant (round-off below truncation)' if irr else 'not the case'} |"]
    for u0, v in b2.items():
        L.append(f"| B2 with cross-flow U0y = {u0} (BF16 38 × 38, U = 0.08): both R < 1? | SR store {v[0]:.3g}; RtN store "
                 f"{v[1]:.3g} | {'round-off below truncation' if v[0] < 1 and v[1] < 1 else 'not the case'} |")
    L += ["", "N* and the 2 − omega at R = 1 are extrapolations by scaling (e_ro ∝ N and ∝ nu^(−3/2) from the walk law, "
          "e_tr from the scan), not measurements.", "", f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v14M.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(RES, "v14M.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("\n".join(L))


# --- block U: a uniform mean flow (notes/v14-highomega-prereg.md section 9) -------------------------------------------

U_SALT = "hw14U"
U_FLOWS = ((0.0, 0.0), (0.0, 0.02), (0.0, 0.08), (0.02, 0.0), (0.08, 0.0))  # (U0x, U0y)


def u_conds():
    """(prec, N, omega): the lattices of block U, U = 0.08."""
    oa, ob = c13.om_for(0.03, 24, "bf16"), c13.om_for(0.03, 38, "bf16")
    return [("bf16", 38, ob), ("fp16", 38, ob), ("bf16", 24, oa)]


def u_specs():
    out = []

    def add(prec, n, om, flow, coll, rates, rnd, arith, **kw):
        if arith:
            kw["arith"] = arith
        if flow[0]:
            kw["U0x"] = flow[0]
        if flow[1]:
            kw["U0y"] = flow[1]
        if rnd == "rne":
            kw["ysh"] = 1  # replica r starts from the wave shifted by r / 32 of a lattice spacing along y
        out.append(c13.P("U", "shear", prec, n, n, om, 0.08, 32, coll, rates, rnd, ne=0.0, salt=U_SALT,
                         delta=2.0 - om, ndt=1.0, **kw))

    for prec, n, om in u_conds():
        main = (prec, n) == ("bf16", 38)
        for fl in U_FLOWS:
            big = 0.08 in fl
            for rnd in ("sr", "rne"):
                add(prec, n, om, fl, "std", "bgk", rnd, "fp32")
                if big or fl == (0.0, 0.0):
                    add(prec, n, om, fl, "std", "bgk", rnd, "fp32", qcorr=1, qround=rnd)
                if main and big:
                    add(prec, n, om, fl, "irb", "bgk", rnd, "fp32")
            if big or (main and any(fl)):
                add(prec, n, om, fl, "std", "bgk", "sr", None)
            if main and big:
                add(prec, n, om, fl, "irb", "bgk", "sr", None)
        if main:
            for rnd in ("sr", "rne"):
                add(prec, n, om, (0.0, 0.08), "std", "l4", rnd, "fp32")
    return out


def u_trunc_specs():
    out = []
    for prec, n, om in u_conds():
        for fl in U_FLOWS:
            kw = ({"U0x": fl[0]} if fl[0] else {}) | ({"U0y": fl[1]} if fl[1] else {})
            out.append(c13.P("UT", "shear", prec, 1, n, om, 0.08, 1, "std", "bgk", "rne", ne=0.0, salt=U_SALT,
                             delta=2.0 - om, **kw))
    return out


def analyse_U():
    """Criteria U1-U11, F_U of notes/v14-highomega-prereg.md section 9 -> results/v14U.md, results/v14U.json."""
    runs = list(c13.load(os.path.join(RES, "v14U_runs.jsonl.gz")).values())
    tr = {}
    for r in c13.load(os.path.join(RES, "v14U_trunc.jsonl.gz")).values():
        s = r["spec"]
        tr[(s["prec"], s["ny"], s.get("U0x", 0.0), s.get("U0y", 0.0))] = (r["dA"][-1], r["theta"][-1])

    def stat(v):
        v = np.array([np.nan if a is None else a for a in v], float)
        n = int(np.isfinite(v).sum())
        m, s = float(np.nanmean(v)), float(np.nanstd(v, ddof=1))
        se = s / math.sqrt(n)
        return {"mean": m, "sd": s, "se": se, "rms": float(np.sqrt(np.nanmean(v**2))),
                "drift": abs(m) >= 5 * se and abs(m) >= s, "zero": abs(m) <= 3 * se, "z": m / se if se else 0.0}

    rows = []
    for r in runs:
        s = r["spec"]
        i = M_MARKS
        th = np.unwrap(np.array(r["theta"][: i + 1], float), axis=0)[-1]
        fl = (s.get("U0x", 0.0), s.get("U0y", 0.0))
        x = {"prec": s["prec"], "N": s["ny"], "om": s["om"], "flow": fl, "coll": f"{s['coll']}/{s['rates']}",
             "arith": "FP32" if s.get("arith") else "all-16-bit", "store": "SR" if s["rounding"] == "sr" else "RtN",
             "corr": bool(s.get("qcorr")), "theta": stat(th), "dA": stat(r["dA"][i]), "dJx": stat(r["dJx"][i]),
             "dJy": stat(r["dJy"][i]), "erel": float(np.sqrt(np.mean(np.array(r["erel"][i], float)))),
             "nf": r["nf"][i], "nf_b": r["nf_b"][i]}
        x["along"] = x["dJx"] if fl[0] else x["dJy"]
        dAt, tht = tr[(s["prec"], s["ny"], fl[0], fl[1])]
        x["e_ro"] = math.hypot(x["theta"]["rms"], x["dA"]["rms"])
        x["e_tr"] = math.hypot(dAt, tht)
        x["R"] = x["e_ro"] / x["e_tr"]
        rows.append(x)
    order = {c[:2]: i for i, c in enumerate(u_conds())}
    rows.sort(key=lambda x: (order[(x["prec"], x["N"])], U_FLOWS.index(x["flow"]), x["arith"], x["coll"], x["store"],
                             x["corr"]))

    def get(prec, n, fl, store, corr=False, coll="std/bgk", arith="FP32"):
        out = [x for x in rows if (x["prec"], x["N"], x["flow"], x["store"], x["corr"], x["coll"], x["arith"])
               == (prec, n, fl, store, corr, coll, arith)]
        assert len(out) == 1, (prec, n, fl, store, corr, coll, arith, len(out))
        return out[0]

    L = [(p, n) for p, n, _ in u_conds()]
    YF, XF = ((0.0, 0.02), (0.0, 0.08)), ((0.02, 0.0), (0.08, 0.0))
    res = {"rows": rows, "core_h": sum(r["seconds"] for r in runs) / 3600}
    u1 = [get("bf16", 38, f, "RtN")["theta"] for f in YF]
    res["U1"] = {"mean": [t["mean"] for t in u1], "pass": all(t["drift"] and t["mean"] < 0 for t in u1)
                 and abs(u1[0]["mean"]) >= 0.2 and abs(u1[1]["mean"]) >= 1.0}
    u2 = [(get(p, n, f, "RtN")["theta"], get(p, n, f, "SR")["theta"]["rms"]) for p, n in L[1:] for f in YF]
    u2a = [t["drift"] and t["mean"] < 0 for t, _ in u2]
    u2b = [abs(t["mean"]) >= 2 * s for t, s in u2]
    res["U2"] = {"mean": [t["mean"] for t, _ in u2], "sr_rms": [s for _, s in u2], "drift": sum(u2a), "ge2": sum(u2b),
                 "both": sum(a and b for a, b in zip(u2a, u2b)), "pass": all(u2a) and all(u2b)}
    u3 = [get(p, n, f, "RtN")["along"] for p, n in L for f in YF + XF]
    res["U3"] = {"mean": [t["mean"] for t in u3], "n": sum(t["drift"] and t["mean"] < 0 for t in u3),
                 "pass": all(t["drift"] and t["mean"] < 0 for t in u3)}
    u4 = [get(p, n, F[1], "RtN")["along"]["mean"] / get(p, n, F[0], "RtN")["along"]["mean"] for p, n in L for F in (YF, XF)]
    res["U4"] = {"ratio": u4, "pass": all(2 <= v <= 16 for v in u4)}
    u5j = [get("fp16", 38, f, "RtN")["dJy"]["mean"] / get("bf16", 38, f, "RtN")["dJy"]["mean"] for f in YF]
    u5t = [get("fp16", 38, f, "RtN")["theta"]["mean"] / get("bf16", 38, f, "RtN")["theta"]["mean"] for f in YF]
    res["U5"] = {"dJ": u5j, "theta": u5t, "pass": all(0.25 <= v <= 4 for v in u5j) and all(1 / 32 <= v <= 0.5 for v in u5t)}
    u6 = [(abs(get(p, n, f, "RtN")["theta"]["mean"]), get(p, n, f, "SR")["theta"]["rms"]) for p, n in L for f in XF]
    res["U6"] = {"mean_abs": [a for a, _ in u6], "sr_rms": [b for _, b in u6], "pass": all(a <= b for a, b in u6)}
    u7 = [(get(p, n, YF[1], "RtN", True)["theta"], get(p, n, YF[1], "RtN")["theta"]) for p, n in L]
    res["U7"] = {"ratio": [abs(a["mean"]) / abs(b["mean"]) for a, b in u7], "drift_left": [a["drift"] for a, _ in u7],
                 "mean": [a["mean"] for a, _ in u7], "sd": [a["sd"] for a, _ in u7]}
    res["U7"]["pass"] = all(v <= 0.5 for v in res["U7"]["ratio"])
    sr = [x for x in rows if x["arith"] == "FP32" and x["store"] == "SR"]
    zs = [x[q]["z"] for x in sr for q in ("theta", "dJx", "dJy")]
    res["U8"] = {"pairs": len(zs), "zero": sum(abs(z) <= 3 for z in zs), "max_abs_z": max(abs(z) for z in zs),
                 "pass": sum(abs(z) <= 3 for z in zs) >= 0.95 * len(zs) and max(abs(z) for z in zs) <= 5}
    u9 = [get(p, n, f, "SR", True)["theta"]["rms"] / get(p, n, f, "SR")["theta"]["rms"] for p, n in L
          for f in (YF[1], XF[1])]
    res["U9"] = {"ratio": u9, "pass": all(v <= 0.3 for v in u9)}
    r1 = [get(p, n, f, st)["R"] for p, n in (L[0], L[2]) for f in U_FLOWS for st in ("SR", "RtN")]
    r2 = [get(p, n, f, "SR", True)["R"] for p, n in L for f in (U_FLOWS[0], YF[1], XF[1])]
    r3 = [(get(p, n, f, "RtN")["R"], get(p, n, f, "SR")["R"]) for p, n in L for f in YF]
    res["U10"] = {"i": r1, "i_pass": all(v >= 1 for v in r1), "ii": r2, "ii_pass": all(v <= 3 for v in r2),
                  "iii": r3, "iii_pass": all(a > b for a, b in r3),
                  "fp16": {f"{f}|{st}": get("fp16", 38, f, st)["R"] for f in U_FLOWS for st in ("SR", "RtN")}}
    u11a = [get("bf16", 38, f, "SR", coll="irb/bgk")["theta"]["rms"] / get("bf16", 38, f, "SR")["theta"]["rms"]
            for f in (YF[1], XF[1])]
    u11b = [get("bf16", 38, f, "RtN", coll="irb/bgk")["along"]["mean"] / get("bf16", 38, f, "RtN")["along"]["mean"]
            for f in (YF[1], XF[1])]
    res["U11"] = {"sr_theta": u11a, "rtn_dJ": u11b, "pass": all(0.5 <= v <= 2 for v in u11a + u11b)}
    res["F_U"] = (not res["U1"]["pass"]) or res["U2"]["both"] < 2 or (not res["U8"]["pass"])

    def ms(t, d=3):
        return f"{t['mean']:+.{d}g} ± {t['sd']:.{d}g}"

    def js(v, d=3):
        return ", ".join(f"{a:.{d}g}" for a in v)

    def pf(b):
        return "pass" if b else "fail"

    out = ["# v14 block U: a uniform mean flow (against notes/v14-highomega-prereg.md section 9)", "",
           "Flow: decaying shear wave with a uniform mean flow, u_x = U sin(k y) + U0x, u_y = U0y, k = 2π/N_y, U = 0.08, "
           "N × N, one decay time, 32 replicas. FP32 = the update in FP32 RtN, then one rounding of the populations to the "
           "16-bit format (SR store or RtN store). Entries mean ± standard deviation over the replicas; theta in rad, dJ in "
           "eps. R = e_ro / e_tr as defined in the registration.", "",
           "| lattice | 2 − omega | (U0x, U0y) | arithmetic | store | collision | correction | theta | theta_rms | dJ_x | "
           "dJ_y | dA | rel. field error | e_tr | R | non-finite |", "|" + "---|" * 16]
    for x in rows:
        out.append(f"| {x['prec'].upper()} {x['N']} × {x['N']} | {2 - x['om']:.4f} | ({x['flow'][0]}, {x['flow'][1]}) | "
                   f"{x['arith']} | {x['store']} | {x['coll']} | {'every step' if x['corr'] else 'none'} | "
                   f"{ms(x['theta'])} | {x['theta']['rms']:.3g} | {ms(x['dJx'])} | {ms(x['dJy'])} | {ms(x['dA'], 2)} | "
                   f"{x['erel']:.3g} | {x['e_tr']:.3g} | {x['R']:.3g} | {x['nf']} |")
    out += ["", "| criterion | result | verdict |", "|---|---|---|",
            f"| U1 BF16 38 × 38, RtN store, U0y = 0.02, 0.08: common negative drift of theta, ≥ 0.2 and ≥ 1.0 rad | "
            f"{js(res['U1']['mean'])} | {pf(res['U1']['pass'])} |",
            f"| U2 FP16 38 × 38 and BF16 24 × 24, U0y = 0.02, 0.08: common negative drift at 4/4 and \\|mean\\| ≥ 2 × SR "
            f"theta_rms at 4/4 | mean {js(res['U2']['mean'])}; SR rms {js(res['U2']['sr_rms'])}; drift {res['U2']['drift']}/4, "
            f"≥ 2 × {res['U2']['ge2']}/4 | {pf(res['U2']['pass'])} |",
            f"| U3 RtN store: momentum along the flow lost with a common drift at 12/12 | mean dJ {js(res['U3']['mean'])}; "
            f"{res['U3']['n']}/12 | {pf(res['U3']['pass'])} |",
            f"| U4 RtN store: loss at 0.08 / loss at 0.02 in [2, 16] at 6/6 | {js(u4)} | {pf(res['U4']['pass'])} |",
            f"| U5 38 × 38, FP16 / BF16: mean dJ_y in [1/4, 4]; mean theta in [1/32, 1/2] | dJ_y {js(u5j)}; theta {js(u5t)} | "
            f"{pf(res['U5']['pass'])} |",
            f"| U6 RtN store, flow along x: \\|mean theta\\| ≤ SR theta_rms at 6/6 | {js(res['U6']['mean_abs'])} against "
            f"{js(res['U6']['sr_rms'])} | {pf(res['U6']['pass'])} |",
            f"| U7 RtN store with the correction, U0y = 0.08: \\|mean theta\\| ≤ 0.5 × uncorrected at 3/3 | ratio "
            f"{js(res['U7']['ratio'])}; mean {js(res['U7']['mean'])}, sd {js(res['U7']['sd'])}; common drift left: "
            + ", ".join("yes" if b else "no" for b in res["U7"]["drift_left"]) + f" | {pf(res['U7']['pass'])} |",
            f"| U8 SR arms with FP32 arithmetic zero-mean in theta, dJ_x, dJ_y: ≥ 95 % within 3 se, none beyond 5 se | "
            f"{res['U8']['zero']}/{res['U8']['pairs']} within 3 se; max \\|z\\| {res['U8']['max_abs_z']:.2f} | "
            f"{pf(res['U8']['pass'])} |",
            f"| U9 SR store with the correction: theta_rms ≤ 0.3 × uncorrected at 6/6 | {js(u9)} | {pf(res['U9']['pass'])} |",
            f"| U10 (i) BF16 uncorrected, SR and RtN store: R ≥ 1 at 20/20 | {js(r1)} | {pf(res['U10']['i_pass'])} |",
            f"| U10 (ii) SR store with the correction: R ≤ 3 at 9/9 | {js(r2)} | {pf(res['U10']['ii_pass'])} |",
            f"| U10 (iii) U0y ≠ 0: R of the RtN store > R of the SR store at 6/6 | "
            + "; ".join(f"{a:.3g} > {b:.3g}" for a, b in r3) + f" | {pf(res['U10']['iii_pass'])} |",
            f"| U11 irb within [0.5, 2] of BGK: SR theta_rms; RtN mean dJ along the flow | {js(u11a)}; {js(u11b)} | "
            f"{pf(res['U11']['pass'])} |",
            f"| F_U | | {'fired' if res['F_U'] else 'not fired'} |", "",
            "R of FP16 38 × 38 without correction (no prediction): "
            + "; ".join(f"{k.replace('|', ' ')} {v:.3g}" for k, v in res["U10"]["fp16"].items()), "",
            f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v14U.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(res, open(os.path.join(RES, "v14U.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("\n".join(out))


# --- block V: all-16-bit arithmetic against the control (notes/v14-highomega-prereg.md section 10) --------------------

V_SALT = "hw14V"
V_CORR = ((0.0, 0.0), (0.0, 0.08), (0.08, 0.0))  # mean flows of the corrected arms and of the RtN BGK reference
V_D = (("fp16", 24, 0.005, 16), ("fp16", 16, 0.005, 32), ("fp16", 16, 0.0025, 32), ("bf16", 16, 0.005, 32))
V_OMD = 1.998  # part d: 2 - omega = 0.0020
V_LAMTS = (0.0, 0.2, 0.6, 1.0)


def _flow_kw(fl):
    return ({"U0x": fl[0]} if fl[0] else {}) | ({"U0y": fl[1]} if fl[1] else {})


def v_specs():
    out = []

    def add(part, prec, n, om, U, reps, fl, coll, rnd, arith, **kw):
        if arith:
            kw["arith"] = arith
        if rnd == "rne":
            kw["ysh"] = 1
        out.append(c13.P("V" + part, "shear", prec, n, n, om, U, reps, coll, "bgk", rnd, ne=0.0, salt=V_SALT,
                         delta=2.0 - om, ndt=1.0, **_flow_kw(fl), **kw))

    for prec, n, om in u_conds():
        for fl in U_FLOWS:
            add("a", prec, n, om, 0.08, 32, fl, "irb", "rne", None)
            add("b", prec, n, om, 0.08, 32, fl, "irb", "sr", None)
            if fl in V_CORR:
                add("a", prec, n, om, 0.08, 32, fl, "std", "rne", None)
                add("b", prec, n, om, 0.08, 32, fl, "irb", "sr", None, qcorr=1, qround="sr")
    for prec, n, U, reps in V_D:
        add("d", prec, n, V_OMD, U, reps, (0.0, 0.0), "irb", "sr", None)
        add("d", prec, n, V_OMD, U, reps, (0.0, 0.0), "std", "sr", "fp32")
    return out


def vc_specs():
    out = []
    for prec, n, om in u_conds():
        for coll, arith in (("irb", None), ("std", None), ("std", "fp32")):
            out.append(c13.P("Vc", "shear", prec, n, n, om, 0.08, 8, coll, "bgk", "sr", ne=0.0, salt=V_SALT,
                             delta=2.0 - om, **({"arith": arith} if arith else {})))
    return out


def vd_trunc_specs():
    return [c13.P("VT", "shear", prec, 1, n, V_OMD, U, 1, "std", "bgk", "rne", ne=0.0, salt=V_SALT, delta=2.0 - V_OMD)
            for prec, n, U, _ in V_D]


def kick_stats(c, S, prec, M, st, arith):
    """One SR step (all-16-bit, or with ``arith`` the step in FP32 RtN and the SR store) from each state of S, M draws
    each, against one fp64 step: the variance of the total J_y kick (eps^2), and the variances of the real (modulus)
    and imaginary (phase) parts of the relative kick of the wave's Fourier coefficient, in eps^2 / (N_x N_y)."""
    eps = EPS[prec]
    E = S.copy()
    c.kernel(E, 1, F64, 0, np.zeros(1, np.uint64))
    y0, c0 = tot(E)[2], _wave(c, fields(E)[3])
    F = np.ascontiguousarray(np.repeat(S, M, axis=1))
    if arith:
        c.kernel(F, 1, _FMT["fp32"], 0, st)
        _store_round(F, _FMT[prec], 1, st)
    else:
        c.kernel(F, 1, _FMT[prec], 1, st)
    R = S.shape[1]
    ky = (tot(F)[2].reshape(R, M) - y0[:, None]) / eps
    d = _wave(c, fields(F)[3]).reshape(R, M) / c0[:, None] - 1
    sc = c.nx * c.ny / eps**2
    return (float(ky.var(1, ddof=1).mean()), float(d.real.var(1, ddof=1).mean() * sc),
            float(d.imag.var(1, ddof=1).mean() * sc))


def vc_one(j):
    """Single-step kick variances at V_LAMTS decay times from the fp64 trajectory rounded once by SR (8 replicas,
    RM draws each)."""
    t0 = time.time()
    a = HWLat(j)
    b = a.companion()
    st = np.array([(a.seed * 104729 + 17) % 2**64], dtype=np.uint64)
    rows = []
    for lt in V_LAMTS:
        b.step(int(round(lt / a.lam)) - b.t)
        S1 = dither(np.ascontiguousarray(b.f), j["prec"], a.seed + b.t + 11)
        D, kre, kim = kick_stats(a, S1, j["prec"], RM, st, j.get("arith"))
        rows.append({"lamt": lt, "D": D, "kappa": kre, "kappa_phase": kim, "floor_y": floors(b.f, j["prec"])[1] / b.f.shape[1]})
    return {"key": c13.jkey(j), "spec": j, "rows": rows, "seconds": time.time() - t0}


def analyse_V():
    """Criteria of notes/v14-highomega-prereg.md section 10 (parts a-d) -> results/v14V.md, results/v14V.json."""
    runs = list(c13.load(os.path.join(RES, "v14V_runs.jsonl.gz")).values())
    kicks = list(c13.load(os.path.join(RES, "v14V_kicks.jsonl.gz")).values())
    urows = json.load(open(os.path.join(RES, "v14U.json"), encoding="utf-8"))["rows"]
    etr = {(x["prec"], x["N"], tuple(x["flow"])): x["e_tr"] for x in urows}
    ctl = {(x["prec"], x["N"], tuple(x["flow"]), x["corr"]): x for x in urows
           if x["arith"] == "FP32" and x["store"] == "SR" and x["coll"] == "std/bgk"}
    trd = {}
    for r in c13.load(os.path.join(RES, "v14V_trunc.jsonl.gz")).values():
        s = r["spec"]
        trd[(s["prec"], s["ny"], s["U"])] = math.hypot(r["dA"][-1], r["theta"][-1])

    def stat(v):
        v = np.array([np.nan if a is None else a for a in v], float)
        n = int(np.isfinite(v).sum())
        m, s = float(np.nanmean(v)), float(np.nanstd(v, ddof=1))
        se = s / math.sqrt(n)
        return {"mean": m, "sd": s, "se": se, "rms": float(np.sqrt(np.nanmean(v**2))),
                "common": abs(m) >= 5 * se and abs(m) >= s, "z": m / se if se else 0.0}

    rows = []
    for r in runs:
        s = r["spec"]
        i = M_MARKS
        th = np.unwrap(np.array(r["theta"][: i + 1], float), axis=0)[-1]
        fl = (s.get("U0x", 0.0), s.get("U0y", 0.0))
        x = {"part": s["blk"][1], "prec": s["prec"], "N": s["ny"], "U": s["U"], "om": s["om"], "flow": fl,
             "coll": s["coll"], "arith": "FP32" if s.get("arith") else "all-16-bit",
             "rnd": "SR" if s["rounding"] == "sr" else "RtN", "corr": bool(s.get("qcorr")), "reps": s["reps"],
             "theta": stat(th), "dA": stat(r["dA"][i]), "dJx": stat(r["dJx"][i]), "dJy": stat(r["dJy"][i]),
             "erel": float(np.sqrt(np.nanmean(np.array(r["erel"][i], float)))), "nf": r["nf"][i], "nf_b": r["nf_b"][i]}
        x["along"] = x["dJx"] if fl[0] else x["dJy"]
        x["e_ro"] = math.hypot(x["theta"]["rms"], x["dA"]["rms"])
        x["e_tr"] = trd[(s["prec"], s["ny"], s["U"])] if x["part"] == "d" else etr[(s["prec"], s["ny"], fl)]
        x["R"] = x["e_ro"] / x["e_tr"]
        rows.append(x)
    L = [(p, n) for p, n, _ in u_conds()]
    rows.sort(key=lambda x: (x["part"], L.index((x["prec"], x["N"])) if x["part"] != "d" else 0, x["N"], x["U"],
                             U_FLOWS.index(x["flow"]), x["coll"], x["rnd"], x["arith"], x["corr"]))

    def get(part, prec, n, fl, coll, rnd, corr=False):
        out = [x for x in rows if (x["part"], x["prec"], x["N"], x["flow"], x["coll"], x["rnd"], x["corr"])
               == (part, prec, n, fl, coll, {"rne": "RtN", "sr": "SR"}[rnd], corr)]
        assert len(out) == 1, (part, prec, n, fl, coll, rnd, corr, len(out))
        return out[0]

    res = {"rows": rows, "core_h": (sum(r["seconds"] for r in runs) + sum(r["seconds"] for r in kicks)) / 3600}
    # --- a ---
    A = []
    for p, n in L:
        for fl in U_FLOWS:
            a, b = get("a", p, n, fl, "irb", "rne"), get("b", p, n, fl, "irb", "sr")
            fa = a["dA"]["mean"] >= 0.3
            fb = a["dA"]["common"] and abs(a["dA"]["mean"]) >= 2 * b["dA"]["rms"]
            fc = any(fl) and a["along"]["common"] and abs(a["along"]["mean"]) >= 2 * b["along"]["rms"]
            fd = bool(fl[1]) and a["theta"]["common"] and abs(a["theta"]["mean"]) >= 2 * b["theta"]["rms"]
            ratio = a["e_ro"] / b["e_ro"]
            biased = fa or fb or fc or fd
            A.append({"prec": p, "N": n, "flow": fl, "A": fa, "B": fb, "C": bool(fc), "D": bool(fd), "biased": biased,
                      "ratio": ratio, "indist": (not biased) and 0.5 <= ratio <= 2,
                      "cls": "biased" if biased else "indistinguishable" if 0.5 <= ratio <= 2 else "neither"})
    fl12 = [y for y in A if any(y["flow"])]
    rest = [y for y in A if not any(y["flow"])]
    bf = [y for y in A if y["prec"] == "bf16"]
    fp = [y for y in A if y["prec"] == "fp16"]
    out_i = sum(y["biased"] for y in fl12) >= 8 or sum(y["biased"] for y in rest) == 3
    out_ii = sum(y["indist"] for y in A) >= 12 and sum(y["indist"] for y in fl12) >= 10
    res["a"] = {"cond": A, "biased_flow": sum(y["biased"] for y in fl12), "biased_rest": sum(y["biased"] for y in rest),
                "indist": sum(y["indist"] for y in A), "indist_flow": sum(y["indist"] for y in fl12),
                "biased_bf16": sum(y["biased"] for y in bf), "biased_fp16": sum(y["biased"] for y in fp),
                "stalled": sum(y["A"] for y in A),
                "outcome": "(i)" if out_i else "(ii)" if out_ii else
                ("neither; (i) in BF16" if sum(y["biased"] for y in bf) >= 7 else "neither")}
    # --- b ---
    b1t, b1a, zs, b3, b3z, b4, Rc = [], [], [], [], [], [], []
    for p, n in L:
        for fl in U_FLOWS:
            b, c = get("b", p, n, fl, "irb", "sr"), ctl[(p, n, fl, False)]
            b1t.append(b["theta"]["rms"] / c["theta"]["rms"])
            b1a.append(b["dA"]["sd"] / c["dA"]["sd"])
            zs += [b[q]["z"] for q in ("theta", "dJx", "dJy")]
            if fl in V_CORR:
                k, kc = get("b", p, n, fl, "irb", "sr", True), ctl[(p, n, fl, True)]
                zs += [k[q]["z"] for q in ("theta", "dJx", "dJy")]
                b3.append(k["theta"]["rms"] / b["theta"]["rms"])
                b3z.append((k["dA"]["mean"] - b["dA"]["mean"]) / math.hypot(k["dA"]["se"], b["dA"]["se"]))
                b4.append(k["e_ro"] / kc["e_ro"])
                Rc.append((p, n, fl, k["R"], kc["R"]))
    res["b"] = {"Vb1_theta": b1t, "Vb1_dA": b1a,
                "Vb1": sum(0.7 <= v <= 1.4 for v in b1t) >= 13 and sum(0.7 <= v <= 1.4 for v in b1a) >= 13,
                "Vb2_pairs": len(zs), "Vb2_in3": sum(abs(z) <= 3 for z in zs), "Vb2_max": max(abs(z) for z in zs),
                "Vb2": sum(abs(z) <= 3 for z in zs) >= 0.95 * len(zs) and max(abs(z) for z in zs) <= 5,
                "Vb3_ratio": b3, "Vb3_z": b3z, "Vb3": all(v <= 0.3 for v in b3) and all(abs(z) <= 3 for z in b3z),
                "Vb4_ratio": b4, "Vb4": all(0.5 <= v <= 2 for v in b4), "R_corrected": Rc}
    # --- c ---
    K = {}
    for r in kicks:
        s = r["spec"]
        K[(s["prec"], s["ny"], s["coll"], bool(s.get("arith")))] = r["rows"]
    ck, cd, ck2, cd2, crow = [], [], [], [], []
    for p, n in L:
        irb, bgk, cn = K[(p, n, "irb", False)], K[(p, n, "std", False)], K[(p, n, "std", True)]
        for a, b, c in zip(irb, bgk, cn):
            ck.append(a["kappa"] / c["kappa"])
            cd.append(a["D"] / c["D"])
            ck2.append(b["kappa"] / c["kappa"])
            cd2.append(b["D"] / c["D"])
            crow.append({"prec": p, "N": n, "lamt": a["lamt"], "kappa_irb": a["kappa"], "kappa_bgk": b["kappa"],
                         "kappa_ctl": c["kappa"], "D_irb": a["D"], "D_bgk": b["D"], "D_ctl": c["D"], "floor": c["floor_y"]})
    res["c"] = {"rows": crow, "kappa_ratio": ck, "D_ratio": cd, "kappa_bgk": ck2, "D_bgk": cd2,
                "Vc1": sum(0.7 <= v <= 1.4 for v in ck) >= 10 and sum(0.7 <= v <= 1.4 for v in cd) >= 10,
                "Vc2": all(v >= 5 for v in ck2) and all(v >= 5 for v in cd2)}
    # --- d ---
    dr = []
    for p, n, U, _ in V_D:
        a = [x for x in rows if x["part"] == "d" and (x["prec"], x["N"], x["U"], x["arith"]) == (p, n, U, "all-16-bit")][0]
        c = [x for x in rows if x["part"] == "d" and (x["prec"], x["N"], x["U"], x["arith"]) == (p, n, U, "FP32")][0]
        dr.append({"prec": p, "N": n, "U": U, "ratio": a["theta"]["rms"] / c["theta"]["rms"], "theta_16": a["theta"]["rms"],
                   "theta_ctl": c["theta"]["rms"], "R_16": a["R"], "R_ctl": c["R"], "nf": a["nf"] + c["nf"]})
    dv = [y["ratio"] for y in dr]
    res["d"] = {"rows": dr, "verdict": "general" if sum(v >= 1.3 for v in dv) >= 3 else
                "not general" if sum(0.7 <= v <= 1.3 for v in dv) >= 3 else "mixed"}

    def ms(t, d=3):
        return f"{t['mean']:+.{d}g} ± {t['sd']:.{d}g}"

    def js(v, d=3):
        return ", ".join(f"{a:.{d}g}" for a in v)

    def pf(b):
        return "pass" if b else "fail"

    def lat(x):
        return f"{x['prec'].upper()} {x['N']} × {x['N']}"

    o = ["# v14 block V: all-16-bit arithmetic against the control (against notes/v14-highomega-prereg.md section 10)", "",
         "Flow: decaying shear wave with a uniform mean flow, u_x = U sin(k y) + U0x, u_y = U0y, k = 2π/N_y, N × N, one "
         "decay time. Entries mean ± standard deviation over the replicas; theta in rad, dJ in eps. The control (FP32 "
         "arithmetic, SR store, BGK) is block U at the same condition.", "",
         "| part | lattice | U | 2 − omega | (U0x, U0y) | arithmetic | rounding | collision | correction | theta | theta_rms | "
         "dJ_x | dJ_y | dA | rel. field error | e_tr | R | non-finite |", "|" + "---|" * 18]
    for x in rows:
        o.append(f"| {x['part']} | {lat(x)} | {x['U']} | {2 - x['om']:.4f} | ({x['flow'][0]}, {x['flow'][1]}) | {x['arith']} | "
                 f"{x['rnd']} | {x['coll']}/bgk | {'every step' if x['corr'] else 'none'} | {ms(x['theta'])} | "
                 f"{x['theta']['rms']:.3g} | {ms(x['dJx'])} | {ms(x['dJy'])} | {ms(x['dA'], 2)} | {x['erel']:.3g} | "
                 f"{x['e_tr']:.3g} | {x['R']:.3g} | {x['nf']} |")
    o += ["", "## a — all-16-bit RtN with the increment collision, classified against all-16-bit SR", "",
          "| lattice | (U0x, U0y) | stalled (A) | amplitude bias (B) | momentum loss (C) | phase lag (D) | e_ro RtN / SR | class |",
          "|" + "---|" * 8]
    for y in A:
        o.append(f"| {lat(y)} | ({y['flow'][0]}, {y['flow'][1]}) | " + " | ".join("yes" if y[q] else "no" for q in "ABCD")
                 + f" | {y['ratio']:.3g} | {y['cls']} |")
    ra = res["a"]
    o += ["", f"Biased at {ra['biased_flow']} of 12 conditions with a mean flow and {ra['biased_rest']} of 3 at rest "
          f"(BF16 {ra['biased_bf16']} of 10, FP16 {ra['biased_fp16']} of 5); indistinguishable at {ra['indist']} of 15 "
          f"({ra['indist_flow']} of 12 with a mean flow); stalled at {ra['stalled']}. **Registered outcome: {ra['outcome']}.**",
          "", "## b, c, d", "", "| criterion | result | verdict |", "|---|---|---|",
          f"| Vb1 all-16-bit SR irb / control: theta_rms and sd of dA in [0.7, 1.4] at ≥ 13/15 each | theta {js(b1t)}; "
          f"dA {js(b1a)} | {pf(res['b']['Vb1'])} |",
          f"| Vb2 zero-mean: ≥ 95 % within 3 se, none beyond 5 se | {res['b']['Vb2_in3']}/{res['b']['Vb2_pairs']}; max \\|z\\| "
          f"{res['b']['Vb2_max']:.2f} | {pf(res['b']['Vb2'])} |",
          f"| Vb3 correction: theta_rms ≤ 0.3 × uncorrected at 9/9; mean dA within 3 se | ratio {js(b3)}; dA z {js(b3z, 2)} | "
          f"{pf(res['b']['Vb3'])} |",
          f"| Vb4 corrected all-16-bit / corrected control, e_ro in [0.5, 2] at 9/9 | {js(b4)} | {pf(res['b']['Vb4'])} |",
          f"| Vc1 single step, all-16-bit irb / control: kappa and D in [0.7, 1.4] at ≥ 10/12 each | kappa {js(ck)}; D {js(cd)} | "
          f"{pf(res['c']['Vc1'])} |",
          f"| Vc2 (expectation) all-16-bit BGK / control ≥ 5 in kappa and D | kappa {js(ck2)}; D {js(cd2)} | "
          f"{'as expected' if res['c']['Vc2'] else 'not as expected'} |",
          f"| Vd1 2 − omega = 0.0020: theta_rms all-16-bit irb / control; general if ≥ 1.3 at ≥ 3/4, not general if in "
          f"[0.7, 1.3] at ≥ 3/4 | {js(dv)} | {res['d']['verdict']} |", "",
          "R with the correction, all-16-bit SR irb against the control: "
          + "; ".join(f"{p.upper()} {n} × {n} ({f[0]}, {f[1]}): {a:.3g} / {c:.3g}" for p, n, f, a, c in Rc), "",
          "Part d: " + "; ".join(f"{y['prec'].upper()} {y['N']} × {y['N']}, U = {y['U']}: theta_rms {y['theta_16']:.3g} / "
                                 f"{y['theta_ctl']:.3g}, R {y['R_16']:.3g} / {y['R_ctl']:.3g}, non-finite {y['nf']}" for y in dr),
          "", "Single-step variances (part c):", "",
          "| lattice | decay time | kappa irb | kappa BGK | kappa control | D irb | D BGK | D control | store floor |",
          "|" + "---|" * 9]
    for y in crow:
        o.append(f"| {lat(y)} | {y['lamt']} | {y['kappa_irb']:.3g} | {y['kappa_bgk']:.3g} | {y['kappa_ctl']:.3g} | "
                 f"{y['D_irb']:.4g} | {y['D_bgk']:.4g} | {y['D_ctl']:.4g} | {y['floor']:.4g} |")
    o += ["", f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v14V.md"), "w", encoding="utf-8").write("\n".join(o) + "\n")
    json.dump(res, open(os.path.join(RES, "v14V.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("\n".join(o))


# --- block W: TRT at Lambda = 1/4 with the odd rate stored as the small number (prereg section 11) --------------------
# rates "l4": the form run so far, sigma_m = fl(omega), odd part fl(fl(sigma_m g) - g) (effective omega_- = 2 - fl(omega));
# rates "l4w": som = fl(omega_-) = fl(2 - omega), odd part fl(g - fl(som g)).

W_SALT = "hw14W"
W_OMS = (1.5, 1.7, 1.9, 1.95, 1.98)
W_SQ = (("bf16", 24, 0.08), ("bf16", 38, 0.08), ("bf16", 38, 0.02))  # v13 N x N conditions with TRT
W_STAB_U = (0.005, 0.01)


def w_specs():
    out = []

    def add(part, prec, nx, ny, om, U, rates, rnd, arith, coll="std", **kw):
        if arith:
            kw["arith"] = arith
        if rnd == "rne" and nx > 1 and (kw.get("U0x") or kw.get("U0y")):
            kw["ysh"] = 1
        out.append(c13.P("W" + part, "shear", prec, nx, ny, om, U, 32, coll, rates, rnd, ne=0.0, salt=W_SALT,
                         delta=2.0 - om, ndt=1.0, **kw))

    for prec, n, U in W_SQ:  # b: phase error against the store floor, fully 16-bit SR and the control
        om = c13.om_for(0.03, n, "bf16")
        for rates in ("l4", "l4w"):
            add("b", prec, n, n, om, U, rates, "sr", None)
            add("b", prec, n, n, om, U, rates, "sr", "fp32")
    for _, prec, n, om, U in m_cells():  # c: the control with a RtN store, N x N
        add("c", prec, n, n, om, U, "l4w", "rne", "fp32")
    for prec, cl in T_COLS.items():  # c: the same on 1 x N_y
        for chi, n in cl:
            add("c", prec, 1, n, c13.om_for(chi, n, prec), 0.01, "l4w", "rne", "fp32")
    prec, n, om = u_conds()[0]  # d: a mean flow of 0.08 across the wave, control
    for rnd in ("sr", "rne"):
        add("d", prec, n, n, om, 0.08, "l4w", rnd, "fp32", U0y=0.08)
    for rates in ("l4", "l4w"):  # e: 2 - omega = 0.0020, fully 16-bit SR
        add("e", "fp16", 16, 16, V_OMD, 0.005, rates, "sr", None)
    return out


def wa_specs():
    """a: single SR steps on 1 x 32, U = 0.01 (the setting of v13's momentum and kappa per step)."""
    out = []
    for prec in ("bf16", "fp16"):
        for om in W_OMS:
            for coll, rates in (("std", "bgk"), ("std", "l4"), ("std", "l4w"), ("irb", "bgk")):
                out.append(c13.P("Wa", "shear", prec, 1, 32, om, 0.01, 16, coll, rates, "sr", ne=0.0, salt=W_SALT,
                                 delta=2.0 - om))
    return out


def we_specs():
    """e: the scheme in fp64 with the constants of the format, N x N = 24 x 24, 2 - omega = 0.0020 and 0.0002."""
    out = []
    for prec in ("bf16", "fp16"):
        for d in (2e-3, 2e-4):
            for U in W_STAB_U:
                for rates in ("bgk", "l4", "l4w"):
                    out.append(c13.P("We", "shear", prec, 24, 24, 2.0 - d, U, 2, "std", rates, "sr", ne=0.0,
                                     salt=W_SALT, delta=d, nta=30.0))
    return out


def wa_one(j):
    """One fully 16-bit SR step from each of the dithered initial states (16 states, 128 draws each) against one fp64
    step: rms changes of the total mass and of the total momentum components (eps), and kappa."""
    t0 = time.time()
    a = HWLat(j)
    S = np.ascontiguousarray(a.f)
    prec, M_ = j["prec"], 128
    eps = EPS[prec]
    st = np.array([(a.seed * 104729 + 19) % 2**64], dtype=np.uint64)
    E = S.copy()
    a.kernel(E, 1, F64, 0, np.zeros(1, np.uint64))
    m0, x0, y0 = tot(E)
    c0 = _wave(a, fields(E)[3])
    F = np.ascontiguousarray(np.repeat(S, M_, axis=1))
    a.kernel(F, 1, _FMT[prec], 1, st)
    m1, x1, y1 = tot(F)
    R = S.shape[1]
    d = _wave(a, fields(F)[3]).reshape(R, M_) / c0[:, None] - 1

    def rms(u, v):
        return float(np.sqrt((((u.reshape(R, M_) - v[:, None]) / eps) ** 2).mean()))

    return {"key": c13.jkey(j), "spec": j, "dM": rms(m1, m0), "dJx": rms(x1, x0), "dJy": rms(y1, y0),
            "kappa": float(d.real.var(1, ddof=1).mean() * a.nx * a.ny / eps**2), "sigma": a.sigma,
            "sigma_m": a.sigma_m, "seconds": time.time() - t0}


def we_one(j):
    """fp64 from the dithered state for ``nta`` flow-through times: finiteness and the energy in parts that depend on x
    relative to the wave, at 10 marks."""
    t0 = time.time()
    b = HWLat(j).companion()
    steps = int(round(j["nta"] * j["ny"] / j["U"]))
    rows = []
    for i in range(1, 11):
        b.step(int(round(i * steps / 10)) - b.t)
        with np.errstate(all="ignore"):
            m, jx, jy, u, v = fields(b.f)
            c = _wave(b, u)
            e2d = ((u - u.mean(1, keepdims=True)) ** 2 + (v - v.mean(1, keepdims=True)) ** 2).mean((-2, -1)) / \
                (np.abs(c) ** 2 / 2)
        fin = bool(np.isfinite(b.f).all())
        rows.append({"t": b.t, "finite": fin, "E2D": float(np.nanmax(e2d)) if fin else None})
        if not fin:
            break
    return {"key": c13.jkey(j), "spec": j, "rows": rows, "sigma": b.sigma, "sigma_m": b.sigma_m,
            "seconds": time.time() - t0}


def analyse_W():
    """Criteria of notes/v14-highomega-prereg.md section 11 -> results/v14W.md, results/v14W.json."""
    runs = list(c13.load(os.path.join(RES, "v14W_runs.jsonl.gz")).values())
    single = list(c13.load(os.path.join(RES, "v14W_single.jsonl.gz")).values())
    stab = list(c13.load(os.path.join(RES, "v14W_stab.jsonl.gz")).values())
    v13 = json.load(open(os.path.join(RES, "v13s.json"), encoding="utf-8"))["rows"]
    MJ = json.load(open(os.path.join(RES, "v14M.json"), encoding="utf-8"))
    UJ = json.load(open(os.path.join(RES, "v14U.json"), encoding="utf-8"))["rows"]

    def arr(x):
        return np.array([np.nan if v is None else v for v in x], float)

    def st1(r):
        i = M_MARKS
        th = np.unwrap(np.array(r["theta"][: i + 1], float), axis=0)[-1]
        dA = arr(r["dA"][i])
        return {"theta_rms": float(np.sqrt(np.nanmean(th**2))), "theta_mean": float(np.nanmean(th)),
                "theta_sd": float(np.nanstd(th, ddof=1)), "dA_mean": float(np.nanmean(dA)), "nf": r["nf"][i]}

    def run(part, prec, nx, ny, U, rates, rnd, arith, **kw):
        out = [r for r in runs if (s := r["spec"])["blk"] == "W" + part and (s["prec"], s["nx"], s["ny"], s["rates"],
               s["rounding"], s.get("arith")) == (prec, nx, ny, rates, rnd, arith) and abs(s["U"] - U) < 1e-12
               and all(s.get(k) == v for k, v in kw.items())]
        assert len(out) == 1, (part, prec, nx, ny, U, rates, rnd, arith, len(out))
        return st1(out[0])

    res = {"core_h": sum(r["seconds"] for r in runs + single + stab) / 3600}
    # a
    S = {(r["spec"]["prec"], r["spec"]["om"], r["spec"]["coll"], r["spec"]["rates"]): r for r in single}
    A = []
    for prec in ("bf16", "fp16"):
        for om in W_OMS:
            o, n, b, i = (S[(prec, om, "std", "l4")], S[(prec, om, "std", "l4w")], S[(prec, om, "std", "bgk")],
                          S[(prec, om, "irb", "bgk")])
            A.append({"prec": prec, "om": om, "old": {k: o[k] for k in ("dM", "dJx", "dJy", "kappa")},
                      "new": {k: n[k] for k in ("dM", "dJx", "dJy", "kappa")},
                      "bgk": {k: b[k] for k in ("dM", "dJx", "dJy", "kappa")},
                      "irb": {k: i[k] for k in ("dM", "dJx", "dJy", "kappa")},
                      "r_dM": n["dM"] / o["dM"], "r_dJy": n["dJy"] / o["dJy"], "r_kappa": n["kappa"] / o["kappa"],
                      "new_dM_over_bgk": n["dM"] / b["dM"], "sigma_m_old": o["sigma_m"], "som_new": n["sigma_m"] - 4.0})

    def cnt(vals):
        return sum(0.7 <= v <= 1.4 for v in vals)

    hi = [x for x in A if x["om"] >= 1.9]
    res["a"] = {"rows": A, "Wa1": all(cnt([x[k] for x in A]) >= 9 for k in ("r_dM", "r_dJy", "r_kappa")),
                "Wa1_counts": {k: cnt([x[k] for x in A]) for k in ("r_dM", "r_dJy", "r_kappa")},
                "Wa2": cnt([x["new_dM_over_bgk"] for x in hi]) == len(hi) == 6}
    # b
    B = []
    for prec, n, U in W_SQ:
        fl = next(x for x in v13 if x["prec"] == prec and x["N"] == n and x["U"] == U and x["coll"] == "std/l4")["floor"]
        y = {"prec": prec, "N": n, "U": U, "floor": fl}
        for arith, name in ((None, "16"), ("fp32", "ctl")):
            o, w = run("b", prec, n, n, U, "l4", "sr", arith), run("b", prec, n, n, U, "l4w", "sr", arith)
            y |= {f"old_{name}": o["theta_rms"], f"new_{name}": w["theta_rms"], f"r_{name}": w["theta_rms"] / o["theta_rms"],
                  f"new_{name}_floor": w["theta_rms"] / fl, f"old_{name}_floor": o["theta_rms"] / fl}
        B.append(y)
    res["b"] = {"rows": B, "Wb1": cnt([y["r_16"] for y in B]) == 3 and cnt([y["r_ctl"] for y in B]) == 3,
                "Wb2_16": next(y for y in B if y["N"] == 24)["new_16_floor"] >= 1.5,
                "Wb2_ctl": cnt([y["new_ctl_floor"] for y in B]) == 3}
    # c
    Told = {x["cond"]: x["dA_mean"] for x in MJ["T"]["rows"] if x["store"] == "rne" and x["coll"] == "std/l4"}
    Cn = []
    for name, prec, n, om, U in m_cells():
        Cn.append({"prec": prec, "N": n, "U": U, "new": run("c", prec, n, n, U, "l4w", "rne", "fp32")["dA_mean"],
                   "old": Told[name]})
    Cold = {(x["prec"], x["N"]): x["dA_mean"] for x in MJ["TC"]["rows"] if x["arith"] != "16-bit" and x["coll"] == "std/l4"}
    Cc = []
    for prec, cl in T_COLS.items():
        for chi, n in cl:
            w = run("c", prec, 1, n, 0.01, "l4w", "rne", "fp32")
            Cc.append({"prec": prec, "N": n, "chi": chi, "new": w["dA_mean"], "old": Cold[(prec, n)],
                       "stalled_new": w["dA_mean"] >= 0.3, "stalled_old": Cold[(prec, n)] >= 0.3})
    res["c"] = {"sq": Cn, "col": Cc, "Wc1": all(-0.10 <= y["new"] <= 0.05 for y in Cn),
                "Wc2": all(y["stalled_new"] == y["stalled_old"] for y in Cc) and sum(y["stalled_new"] for y in Cc) == 4,
                "stalled_new": sum(y["stalled_new"] for y in Cc), "stalled_old": sum(y["stalled_old"] for y in Cc)}
    # d
    uo = {x["store"]: x for x in UJ if x["coll"] == "std/l4" and x["arith"] == "FP32"}
    ws, wr = (run("d", "bf16", 38, 38, 0.08, "l4w", rnd, "fp32") for rnd in ("sr", "rne"))
    res["d"] = {"rtn_new": wr["theta_mean"], "rtn_old": uo["RtN"]["theta"]["mean"], "sr_new": ws["theta_rms"],
                "sr_old": uo["SR"]["theta"]["rms"]}
    res["d"]["r_rtn"] = res["d"]["rtn_new"] / res["d"]["rtn_old"]
    res["d"]["r_sr"] = res["d"]["sr_new"] / res["d"]["sr_old"]
    res["d"]["Wd1"] = 0.7 <= res["d"]["r_rtn"] <= 1.4 and 0.7 <= res["d"]["r_sr"] <= 1.4
    # e
    E = []
    for r in stab:
        s, last = r["spec"], r["rows"][-1]
        E.append({"prec": s["prec"], "delta": s["delta"], "U": s["U"], "rates": s["rates"], "finite": last["finite"],
                  "E2D": last["E2D"], "t_Ta": last["t"] * s["U"] / s["ny"],
                  "stable": bool(last["finite"] and last["E2D"] is not None and last["E2D"] < 1e-2)})
    E.sort(key=lambda x: (x["delta"] < 1e-3, x["prec"], x["U"], x["rates"]))

    def stb(prec, d, U, rates):
        return next(x for x in E if (x["prec"], x["U"], x["rates"]) == (prec, U, rates) and abs(x["delta"] - d) < 1e-9)["stable"]

    new_ok = [stb(p, 2e-3, U, "l4w") for p in ("bf16", "fp16") for U in W_STAB_U]
    old_bf = [stb("bf16", 2e-3, U, "l4") for U in W_STAB_U]
    o16, n16 = run("e", "fp16", 16, 16, 0.005, "l4", "sr", None), run("e", "fp16", 16, 16, 0.005, "l4w", "sr", None)
    res["e"] = {"rows": E, "We1": all(new_ok) and not all(old_bf), "new_stable": sum(new_ok), "old_bf16_stable": sum(old_bf),
                "theta_old": o16["theta_rms"], "theta_new": n16["theta_rms"], "r": n16["theta_rms"] / o16["theta_rms"],
                "nf": o16["nf"] + n16["nf"]}
    res["e"]["We2"] = 0.7 <= res["e"]["r"] <= 1.4 and res["e"]["nf"] == 0

    def js(v, d=3):
        return ", ".join(f"{a:.{d}g}" for a in v)

    def pf(b):
        return "pass" if b else "fail"

    o = ["# v14 block W: TRT at Lambda = 1/4, old and well-conditioned form of the odd part (prereg section 11)", "",
         "old: sigma_m = fl(omega), odd part fl(fl(sigma_m g) − g). new: som = fl(2 − omega), odd part fl(g − fl(som g)). "
         "Effective rates: `results/v14W_consts.md`.", "",
         "## a — one fully 16-bit SR step, 1 × 32, U = 0.01 (rms change in eps; kappa in eps²/(N_x N_y))", "",
         "| format | omega | old omega_- | new omega_- | dM old | dM new | dM BGK | dJ_y old | dJ_y new | dJ_y BGK | dJ_y incr. MRT | "
         "kappa old | kappa new | kappa BGK | kappa incr. MRT |", "|" + "---|" * 15]
    for x in A:
        o.append(f"| {x['prec'].upper()} | {x['om']} | {2 - x['sigma_m_old']:.5f} | {x['som_new']:.5f} | {x['old']['dM']:.3g} | "
                 f"{x['new']['dM']:.3g} | {x['bgk']['dM']:.3g} | {x['old']['dJy']:.3g} | {x['new']['dJy']:.3g} | "
                 f"{x['bgk']['dJy']:.3g} | {x['irb']['dJy']:.3g} | {x['old']['kappa']:.3g} | {x['new']['kappa']:.3g} | "
                 f"{x['bgk']['kappa']:.3g} | {x['irb']['kappa']:.3g} |")
    o += ["", "## b — theta_rms after one decay time against the store floor of TRT (v13), BF16", "",
          "| lattice | U | floor | fully 16-bit old | new | new / old | new / floor | control old | new | new / old | new / floor |",
          "|" + "---|" * 11]
    for y in B:
        o.append(f"| {y['N']} × {y['N']} | {y['U']} | {y['floor']:.4g} | {y['old_16']:.4g} | {y['new_16']:.4g} | {y['r_16']:.3g} | "
                 f"{y['new_16_floor']:.3g} | {y['old_ctl']:.4g} | {y['new_ctl']:.4g} | {y['r_ctl']:.3g} | {y['new_ctl_floor']:.3g} |")
    o += ["", "## c — the control with a RtN store: mean amplitude error after one decay time", "",
          "N × N: " + "; ".join(f"{y['prec'].upper()} {y['N']} × {y['N']}, U = {y['U']}: old {y['old']:+.4f}, new {y['new']:+.4f}"
                               for y in Cn), "",
          "1 × N_y (U = 0.01, omega ≈ 1.9): " + "; ".join(
              f"{y['prec'].upper()} 1 × {y['N']} (chi {y['chi']}): old {y['old']:+.3f}, new {y['new']:+.3f}" for y in Cc),
          "", "## d — mean flow of 0.08 across the wave, BF16 38 × 38, control", "",
          f"RtN store, mean theta: old {res['d']['rtn_old']:+.3f}, new {res['d']['rtn_new']:+.3f} rad; SR store, theta_rms: "
          f"old {res['d']['sr_old']:.3g}, new {res['d']['sr_new']:.3g} rad.", "",
          "## e — the scheme in fp64, 24 × 24, 30 flow-through times (energy in x-dependent parts over the wave at the end)",
          "", "| constants | 2 − omega | U | collision | finite | E2D / wave | flow-through times reached | stable |",
          "|" + "---|" * 8]
    for x in E:
        o.append(f"| {x['prec'].upper()} | {x['delta']:g} | {x['U']} | {x['rates']} | {'yes' if x['finite'] else 'no'} | "
                 f"{'' if x['E2D'] is None else format(x['E2D'], '.2g')} | {x['t_Ta']:.0f} | {'yes' if x['stable'] else 'no'} |")
    o += ["", f"Fully 16-bit SR, FP16 16 × 16, U = 0.005, 2 − omega = 0.002: theta_rms old {res['e']['theta_old']:.4g}, new "
          f"{res['e']['theta_new']:.4g} rad, non-finite {res['e']['nf']}.", "",
          "| criterion | result | verdict |", "|---|---|---|",
          f"| Wa1 new / old in [0.7, 1.4] at ≥ 9/10: mass, J_y, kappa | in band {res['a']['Wa1_counts']}; mass "
          f"{js([x['r_dM'] for x in A])}; J_y {js([x['r_dJy'] for x in A])}; kappa {js([x['r_kappa'] for x in A])} | "
          f"{pf(res['a']['Wa1'])} |",
          f"| Wa2 new form, omega ≥ 1.9: mass change within [0.7, 1.4] of BGK at 6/6 | "
          f"{js([x['new_dM_over_bgk'] for x in hi])} | {pf(res['a']['Wa2'])} |",
          f"| Wb1 theta_rms new / old in [0.7, 1.4] at 3/3, fully 16-bit and control | {js([y['r_16'] for y in B])}; "
          f"{js([y['r_ctl'] for y in B])} | {pf(res['b']['Wb1'])} |",
          f"| Wb2 new form: fully 16-bit theta / floor ≥ 1.5 at 24 × 24; control theta / floor in [0.7, 1.4] at 3/3 | "
          f"{js([y['new_16_floor'] for y in B])}; {js([y['new_ctl_floor'] for y in B])} | "
          f"{pf(res['b']['Wb2_16'])}, {pf(res['b']['Wb2_ctl'])} |",
          f"| Wc1 new form, RtN store, N × N: mean dA in [−0.10, +0.05] at 4/4 | {js([y['new'] for y in Cn])} | "
          f"{pf(res['c']['Wc1'])} |",
          f"| Wc2 new form, RtN store, 1 × N_y: stalled at the same four lattices as the old form | stalled new "
          f"{res['c']['stalled_new']}/6, old {res['c']['stalled_old']}/6 | {pf(res['c']['Wc2'])} |",
          f"| Wd1 mean flow: RtN-store lag and SR-store theta_rms, new / old in [0.7, 1.4] | {res['d']['r_rtn']:.3g}; "
          f"{res['d']['r_sr']:.3g} | {pf(res['d']['Wd1'])} |",
          f"| We1 fp64, 2 − omega = 0.002: new form stable at 4/4; old form with BF16 constants unstable at ≥ 1 of 2 | new "
          f"stable {res['e']['new_stable']}/4; old BF16 stable {res['e']['old_bf16_stable']}/2 | {pf(res['e']['We1'])} |",
          f"| We2 fully 16-bit SR at 2 − omega = 0.002: theta_rms new / old in [0.7, 1.4], no non-finite | "
          f"{res['e']['r']:.3g}; {res['e']['nf']} | {pf(res['e']['We2'])} |", "",
          f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v14W.md"), "w", encoding="utf-8").write("\n".join(o) + "\n")
    json.dump(res, open(os.path.join(RES, "v14W.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("\n".join(o))


def stab_specs():
    out = []
    for d in DELTAS:
        for U in (0.08, 0.04, 0.02, 0.01):
            for N in (16, 24, 48):
                for coll, rates in (("std", "bgk"), ("std", "l4")):
                    for seed, prec in (("dither", "bf16"), ("dither", "fp16"), ("exact", "bf16")):
                        out.append(c13.P("STAB", "shear", prec, N, N, om_of(d), U, 1, coll, rates, "fp64", ne=0.0,
                                         nta=100 if U >= 0.04 else 30, salt="hw14stab", delta=d, seed=seed))
    return out


def colprobe_specs():
    """N_x = 1 columns (N_y = 24, U = 0.08, BF16): fp64 alone for 100 T_a and 16-bit SR / RtN (8 replicas) for 30 T_a."""
    out = []
    for d in DELTAS:
        for coll, rates in (("std", "bgk"), ("irb", "bgk"), ("std", "l4")):
            out.append(c13.P("COLP", "shear", "bf16", 1, 24, om_of(d), 0.08, 1, coll, rates, "fp64", ne=0.0, nta=100,
                             salt="hw14col", delta=d, seed="dither"))
            for rnd in ("sr", "rne"):
                out.append(c13.P("COLP", "shear", "bf16", 1, 24, om_of(d), 0.08, 8, coll, rates, rnd, ne=0.0, nta=30,
                                 salt="hw14col", delta=d))
    return out


def _colprobe_one(j):
    return stab64(j) if j["rounding"] == "fp64" else work14(j)


# --- block Q: a realizable correction of the total momentum -----------------------------------------------------------

Q_CELLS = (("bf16", 24, 1.9797), ("bf16", 38, 1.9499))  # the v13 square cells c and a/b (2 - omega 2e-2, 5e-2)
Q_ARMS = ((0, None), (1, "sr"), (16, "sr"), (256, "sr"), (1, "rne"), (256, "rne"))


def q_specs():
    out = []
    for prec, n, om in Q_CELLS:
        lam = c13.nu_of(om) * (2 * math.pi / n) ** 2
        nta = math.ceil(1.0 / lam) / (n / 0.08)  # one decay time, in flow-through times
        for coll in ("proj", "std"):
            for q, qr in Q_ARMS:
                kw = {"qcorr": q, "qround": qr} if q else {}
                out.append(c13.P("Q", "shear", prec, n, n, om, 0.08, 32, coll, "bgk", "sr", ne=0.0, nta=nta,
                                 salt="hw14Q", delta=2.0 - om, **kw))
    return out


def prelim():
    """Tables of the preliminary probes (smoke, fp64 stability map, column probe) -> results/v14hw_prelim.md."""
    def arr(x):
        return np.array([np.nan if v is None else v for v in x], float)

    L = ["# v14 preliminary probes (before the registration of the main design)", ""]
    sm = list(c13.load(os.path.join(RES, "v14hw_smoke.jsonl.gz")).values())
    L += ["## Smoke: N = 16 squares, U = 0.08, 20 flow-through times, salt hw14smoke (2 - omega series of the first brief:"
          " 2e-2, 2e-3, 2e-4, 2e-5, 1e-6)", "",
          "| format | rounding | collision | 2 - omega | first non-finite (T_a) | replicas non-finite | Eoth_b / Esig at end "
          "| s per node-step-replica (us) |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(sm, key=lambda r: (r["prec"], r["rounding"], r["coll"], r["rates"], -r["delta"])):
        fn = next((t / r["Ta"] for t, n in zip(r["t"], r["nf_a"]) if n), None)
        eb = np.nanmean(arr(r["Eoth_b"][-1])) / np.nanmean(arr(r["Esig"][-1]))
        L.append(f"| {r['prec']} | {r['rounding']} | {r['coll']}/{r['rates']} | {r['delta']:.0e} | "
                 f"{'-' if fn is None else f'{fn:.2f}'} | {r['nf_a'][-1]}/{r['reps']} | {eb:.2g} | "
                 f"{r['seconds'] * 1e6 / (r['t'][-1] * r['nx'] * r['ny'] * r['reps']):.2f} |")
    st = list(c13.load(os.path.join(RES, "v14hw_stab.jsonl.gz")).values())
    L += ["", "## fp64 alone on N x N squares (seed: the dither of the format, or the exact x-invariant state)", "",
          "Onset: first snapshot with Eoth (energy outside the wave mode and the mean flow, over U^2/2) above 10 times "
          "its initial value; blow-up: Eoth > 200 or non-finite; growth: e-folds of Eoth per flow-through time from "
          "the onset to the last snapshot.", "",
          "| collision | seed | 2 - omega | U | N | Eoth(0) | onset (T_a) | blow-up (T_a) | growth per T_a | A_end |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(st, key=lambda r: (r["rates"], r["seed"], r["prec"], -r["delta"], -r["U"], r["ny"])):
        E = r["Eoth"]
        e0 = abs(E[0]) if E[0] is not None else None
        t10 = next((t for t, x in zip(r["t"], E) if x is not None and t > 0 and e0 and x > 10 * max(e0, 1e-30)), None)
        pts = [(t, x) for t, x in zip(r["t"], E) if x is not None and x > 0 and t10 is not None and t >= t10]
        gr = math.log(pts[-1][1] / pts[0][1]) / ((pts[-1][0] - pts[0][0]) / r["Ta"]) if len(pts) >= 2 and \
            pts[-1][0] > pts[0][0] else None
        A = r["A"][-1]
        L.append(f"| {r['coll']}/{r['rates']} | {r['seed']} {r['prec']} | {r['delta']:.0e} | {r['U']} | {r['ny']} | "
                 f"{e0:.1g} | {'-' if t10 is None else f'{t10 / r['Ta']:.2f}'} | "
                 f"{'-' if r['stopped'] is None else f'{r['stopped'] / r['Ta']:.2f}'} | "
                 f"{'-' if gr is None else f'{gr:.1f}'} | {'-' if A is None else f'{A:.3g}'} |")
    cp = list(c13.load(os.path.join(RES, "v14hw_colprobe.jsonl.gz")).values())
    L += ["", "## N_x = 1 columns, N_y = 24, U = 0.08, BF16 (fp64 alone 100 T_a; 16-bit 8 replicas 30 T_a)", "",
          "| collision | 2 - omega | rounding | first non-finite (T_a) | replicas non-finite | A_end (fp64) or "
          "theta_rms (16-bit, finite replicas) | Eoth / Esig at end |", "|---|---|---|---|---|---|---|"]
    for r in sorted(cp, key=lambda r: (r["rates"], r["coll"], -r["delta"], r["rounding"])):
        if r["rounding"] == "fp64":
            L.append(f"| {r['coll']}/{r['rates']} | {r['delta']:.0e} | fp64 | "
                     f"{'-' if r['stopped'] is None else f'{r['stopped'] / r['Ta']:.2f}'} | - | "
                     f"A = {r['A'][-1]:.3g} | {r['Eoth'][-1]:.2g} |")
        else:
            fn = next((t / r["Ta"] for t, n in zip(r["t"], r["nf_a"]) if n), None)
            th = arr(r["theta"][-1])
            eo = np.nanmean(arr(r["Eoth_a"][-1])) / np.nanmean(arr(r["Esig"][-1]))
            L.append(f"| {r['coll']}/{r['rates']} | {r['delta']:.0e} | {r['rounding']} | "
                     f"{'-' if fn is None else f'{fn:.2f}'} | {r['nf_a'][-1]}/{r['reps']} | "
                     f"theta = {np.sqrt(np.nanmean(th**2)):.3g} | {eo:.2g} |")
    open(os.path.join(RES, "v14hw_prelim.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def smoke_summary(path):
    rows = list(c13.load(path).values())
    rows.sort(key=lambda r: (r["prec"], r["rounding"], r["coll"], r["rates"], -r["delta"]))
    print("prec rnd coll rates delta | steps s ns/node-step-rep | stopped nf_a nf_b | theta_rms dA_mean "
          "Etot/Esig Eoth_a/Esig Eoth_b/Esig dM_rms dJy_rms")
    for r in rows:
        i = -1
        th = np.array([np.nan if v is None else v for v in r["theta"][i]], float)
        f = lambda key: np.array([np.nan if v is None else v for v in r[key][i]], float)  # noqa: E731
        es = np.nanmean(f("Esig"))
        print(r["prec"], r["rounding"], r["coll"], r["rates"], f"{r['delta']:.0e}", "|", r["t"][i],
              f"{r['seconds']:.0f}", f"{r['seconds'] * 1e9 / (r['t'][i] * r['nx'] * r['ny'] * r['reps']):.0f}", "|",
              r["stopped"], r["nf_a"][i], r["nf_b"][i], "|", f"{np.sqrt(np.nanmean(th**2)):.3g}",
              f"{np.nanmean(f('dA')):.3g}", f"{np.nanmean(f('Etot')) / es:.3g}", f"{np.nanmean(f('Eoth_a')) / es:.3g}",
              f"{np.nanmean(f('Eoth_b')) / es:.3g}", f"{np.sqrt(np.nanmean(f('dM') ** 2)):.3g}",
              f"{np.sqrt(np.nanmean(f('dJy') ** 2)):.3g}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "consts", "smoke", "smoke-summary", "stab", "colprobe", "prelim", "traj", "qrun", "prun", "mrun", "trunc", "estimate-M", "urun", "estimate-U", "vrun", "estimate-V", "wrun", "estimate-W", "analyse-W", "analyse-V", "analyse-U", "analyse-M", "analyse-Q", "analyse-P",
                                    "estimate-P",
                                    "repcheck", "main", "predict-main", "estimate-main", "analyse-R",
                                    "estimate", "predict",
                                    "run", "compact", "analyse"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw"))
    ap.add_argument("--block", default="")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    elif a.cmd == "consts":
        for r in consts():
            print(json.dumps(r))
    elif a.cmd == "smoke":
        run(a.raw, a.jobs, smoke_specs(), "v14hw_smoke")
        smoke_summary(os.path.join(a.raw, "v14hw_smoke.jsonl"))
    elif a.cmd == "smoke-summary":
        smoke_summary(os.path.join(a.raw, "v14hw_smoke.jsonl"))
    elif a.cmd == "stab":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14hw_stab.jsonl")
        done = c13.load(path)
        _pool(stab64, [j for j in stab_specs() if c13.jkey(j) not in done], path, a.jobs, "stab")
    elif a.cmd == "colprobe":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14hw_colprobe.jsonl")
        done = c13.load(path)
        _pool(_colprobe_one, [j for j in colprobe_specs() if c13.jkey(j) not in done], path, a.jobs, "col")
    elif a.cmd == "repcheck":
        repcheck()
    elif a.cmd == "main":
        js = main_specs()
        if a.block:
            js = [j for j in js if j["blk"] in a.block.split(",")]
        run(a.raw, a.jobs, js, "v14hw_main")
    elif a.cmd == "predict-main":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14hw_mainpred.jsonl")
        done = c13.load(path)
        _pool(predict_one, [j for j in pred_specs() if c13.jkey(j) not in done], path, a.jobs, "pred")
    elif a.cmd == "estimate-main":
        by = {}
        for j in main_specs():
            by.setdefault(j["blk"], [0, 0.0])
            by[j["blk"]][0] += 1
            by[j["blk"]][1] += cost(j)
        for k, (n, c) in sorted(by.items()):
            print(k, n, f"{c / 3600:.2f} core-h (upper bound: full length)")
        print("total", f"{sum(cost(j) for j in main_specs()) / 3600:.2f}")
    elif a.cmd == "analyse-Q":
        analyse_Q()
    elif a.cmd == "analyse-P":
        analyse_P()
    elif a.cmd == "analyse-M":
        analyse_M()
    elif a.cmd == "analyse-U":
        analyse_U()
    elif a.cmd == "analyse-V":
        analyse_V()
    elif a.cmd == "analyse-W":
        analyse_W()
    elif a.cmd == "analyse-R":
        analyse_R()
    elif a.cmd == "prelim":
        prelim()
    elif a.cmd == "qrun":
        run(a.raw, a.jobs, q_specs(), "v14Q_runs")
    elif a.cmd == "prun":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14P_runs.jsonl")
        done = c13.load(path)
        js = sorted([j for j in p_specs() if c13.jkey(j) not in done], key=lambda j: -p_cost(j))
        _pool(p_one, js, path, a.jobs, "P")
    elif a.cmd == "mrun":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14M_runs.jsonl")
        done = c13.load(path)
        js = [j for j in m_specs() if c13.jkey(j) not in done and (not a.block or j["blk"] in a.block.split(","))]
        _pool(m_one, sorted(js, key=lambda j: -m_cost(j)), path, a.jobs, "M")
    elif a.cmd == "trunc":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14M_trunc.jsonl")
        done = c13.load(path)
        _pool(trunc_one, [j for j in trunc_specs() if c13.jkey(j) not in done], path, a.jobs, "BT")
    elif a.cmd == "estimate-M":
        by = {}
        for j in m_specs():
            by.setdefault(j["blk"], [0, 0.0])
            by[j["blk"]][0] += 1
            by[j["blk"]][1] += m_cost(j)
        for k, (n, c) in sorted(by.items()):
            print(k, n, f"{c / 3600:.2f} core-h")
        print("total", len(m_specs()), f"{sum(m_cost(j) for j in m_specs()) / 3600:.2f} core-h; trunc", len(trunc_specs()))
    elif a.cmd == "urun":
        os.makedirs(a.raw, exist_ok=True)
        path = os.path.join(a.raw, "v14U_trunc.jsonl")
        done = c13.load(path)
        _pool(trunc_one, [j for j in u_trunc_specs() if c13.jkey(j) not in done], path, a.jobs, "UT")
        path = os.path.join(a.raw, "v14U_runs.jsonl")
        done = c13.load(path)
        js = [j for j in u_specs() if c13.jkey(j) not in done]
        _pool(m_one, sorted(js, key=lambda j: -m_cost(j)), path, a.jobs, "U")
    elif a.cmd == "estimate-U":
        print(len(u_specs()), f"{sum(m_cost(j) for j in u_specs()) / 3600:.2f} core-h; trunc", len(u_trunc_specs()))
    elif a.cmd == "vrun":
        os.makedirs(a.raw, exist_ok=True)
        for name, fn, js in (("v14V_trunc", trunc_one, vd_trunc_specs()), ("v14V_kicks", vc_one, vc_specs())):
            path = os.path.join(a.raw, name + ".jsonl")
            done = c13.load(path)
            _pool(fn, [j for j in js if c13.jkey(j) not in done], path, a.jobs, name)
        path = os.path.join(a.raw, "v14V_runs.jsonl")
        done = c13.load(path)
        js = [j for j in v_specs() if c13.jkey(j) not in done]
        _pool(m_one, sorted(js, key=lambda j: -m_cost(j)), path, a.jobs, "V")
    elif a.cmd == "estimate-V":
        by = {}
        for j in v_specs():
            by.setdefault(j["blk"], [0, 0.0])
            by[j["blk"]][0] += 1
            by[j["blk"]][1] += m_cost(j)
        for k, (n, c) in sorted(by.items()):
            print(k, n, f"{c / 3600:.2f} core-h")
        print("total", len(v_specs()), f"{sum(m_cost(j) for j in v_specs()) / 3600:.2f} core-h; kicks", len(vc_specs()),
              "trunc", len(vd_trunc_specs()))
    elif a.cmd == "wrun":
        os.makedirs(a.raw, exist_ok=True)
        for name, fn, js in (("v14W_single", wa_one, wa_specs()), ("v14W_stab", we_one, we_specs())):
            path = os.path.join(a.raw, name + ".jsonl")
            done = c13.load(path)
            _pool(fn, [j for j in js if c13.jkey(j) not in done], path, a.jobs, name)
        path = os.path.join(a.raw, "v14W_runs.jsonl")
        done = c13.load(path)
        js = [j for j in w_specs() if c13.jkey(j) not in done]
        _pool(m_one, sorted(js, key=lambda j: -m_cost(j)), path, a.jobs, "W")
    elif a.cmd == "estimate-W":
        by = {}
        for j in w_specs():
            by.setdefault(j["blk"], [0, 0.0])
            by[j["blk"]][0] += 1
            by[j["blk"]][1] += m_cost(j)
        for k, (n, c) in sorted(by.items()):
            print(k, n, f"{c / 3600:.2f} core-h")
        print("total", len(w_specs()), f"{sum(m_cost(j) for j in w_specs()) / 3600:.2f} core-h; single", len(wa_specs()),
              "stab", len(we_specs()))
    elif a.cmd == "estimate-P":
        for j in p_specs():
            print(j["prec"], j["ny"], j["U"], round(j["delta"], 4), j["coll"], j["rates"], j["rounding"], j.get("arith"),
                  j["reps"], f"{p_cost(j) / 3600:.2f}")
        print("total", f"{sum(p_cost(j) for j in p_specs()) / 3600:.2f} core-h")
    elif a.cmd == "traj":
        path = os.path.join(RES, "v14R_traj.jsonl")
        done = c13.load(path)
        _pool(traj_one, [j for j in traj_specs() if c13.jkey(j) not in done], path, a.jobs, "traj")
    elif a.cmd == "estimate":
        by = {}
        for j in specs():
            key = (j["prec"], j["ny"], j["U"], j["rounding"], j["nta"])
            by.setdefault(key, [0, 0.0])
            by[key][0] += 1
            by[key][1] += cost(j)
        for key, (n, c) in sorted(by.items()):
            print(key, n, f"{c / 3600:.2f} core-h")
        print("total", f"{sum(cost(j) for j in specs()) / 3600:.2f} core-h")
    elif a.cmd == "predict":
        predict(a.jobs)
    elif a.cmd == "run":
        run(a.raw, a.jobs, specs(), "v14hw_runs")
    elif a.cmd == "compact":
        rows = c13.load(os.path.join(a.raw, "v14hw_runs.jsonl"))
        with gzip.open(os.path.join(RES, "v14hw_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
            for key in sorted(rows):
                fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
        print(len(rows))
    elif a.cmd == "analyse":
        raise SystemExit("analyse: written after the registration")


if __name__ == "__main__":
    main()
