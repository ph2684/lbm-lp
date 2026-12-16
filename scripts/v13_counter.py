"""v13 counter: attacks on H3 (round-off makes the conserved mean flow random-walk and advect the flow; the dominant
low-viscosity failure at finite amplitude is a phase diffusion ~ t^{3/2}).  Registration: notes/v13-drift-counter-prereg.md.

    uv run python scripts/v13_counter.py selftest                         # _lat vs _colx (N_x = 1) and lbmlp.fast (2D RNE)
    uv run python scripts/v13_counter.py time                             # seconds per node-step of _lat
    uv run python scripts/v13_counter.py estimate --block E,C,A,...       # core-hours
    uv run python scripts/v13_counter.py kicks [--jobs 6]                 # block D: single-step J_y kick attribution -> raw
    uv run python scripts/v13_counter.py run --block E [--jobs 6] [--raw DIR]   # -> DIR/v13c_runs.jsonl
    uv run python scripts/v13_counter.py compact [--raw DIR]              # -> results/v13c_runs.jsonl.gz, v13c_kicks.jsonl.gz

Kernel ``_lat``: the std / proj BGK / TRT collisions of ``v11_controls._colx`` (qmode 0, mask 7) operation for operation,
on N_x x N_y nodes (loops r, x, y; streaming in x and y), with optional half-way bounce-back walls at y = -1/2 and
N_y - 1/2 (as ``lbmlp.fast``) and an optional body force added to the post-collision population before the store
(G_i += fl(3 K_i c_ix F(y)), one extra rounding; forced flows only).  For N_x = 1, no walls, no force it reproduces
``_colx`` bit for bit under SR, RNE and RZ (``selftest``).
"""
from __future__ import annotations

import argparse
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
from lbmlp.fast import _FMT  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

import sr_law as sl  # noqa: E402
import v11_controls as vc  # noqa: E402
from lbmlp.fast import _radd, _round  # noqa: E402


@nb.njit(inline="always")
def _r(y, fm, sr, st, on):  # = v11_controls._r, inlined
    return _round(y, fm, sr, st) if on else y


@nb.njit(inline="always")
def _ra(a, b, fm, sr, st, on):  # = v11_controls._ra, inlined
    return _radd(a, b, fm, sr, st) if on else a + b

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24}
F64 = _FMT["fp64"]
RES = os.path.join(ROOT, "results")
TAG = "V14C"  # seed tag (kept from the first name of this work: it sets the random streams of the runs)
SPD = 100
WIN = (0.2, 1.0)
REPORT = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0)  # decay times at which the error energies are recorded
NCOARSE = 40  # theta / J samples per decay time


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


# --- kernel -----------------------------------------------------------------------------------------------------------

def _make_lat(_r, _ra):
    @nb.njit(error_model="numpy")
    def _lat(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, coll, walls, has_force, FK):
        """f, g (9, R, NX, NY).  coll 0 std, 2 proj; sigma_m < 0 BGK, else TRT odd rate."""
        nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
        cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
        cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
        opp = (0, 3, 4, 1, 2, 7, 8, 5, 6)
        c3 = 3.0
        fi = np.empty(9)
        feq = np.empty(9)
        neq = np.empty(9)
        mom = np.empty(9)
        trt = sigma_m >= 0.0
        kb = 2.0 if coll == 2 else 1.0
        for t in range(nsteps):
            for r in range(nR):
                for x in range(NX):
                    for y in range(NY):
                        for i in range(9):
                            fi[i] = f[i, r, x, y]
                        m = fi[0]
                        for i in range(1, 9):
                            m = _ra(m, fi[i], fm, sr, st, 1)
                        jx = fi[1]
                        jx = _ra(jx, -fi[3], fm, sr, st, 1)
                        jx = _ra(jx, fi[5], fm, sr, st, 1)
                        jx = _ra(jx, -fi[6], fm, sr, st, 1)
                        jx = _ra(jx, -fi[7], fm, sr, st, 1)
                        jx = _ra(jx, fi[8], fm, sr, st, 1)
                        jy = fi[2]
                        jy = _ra(jy, -fi[4], fm, sr, st, 1)
                        jy = _ra(jy, fi[5], fm, sr, st, 1)
                        jy = _ra(jy, fi[6], fm, sr, st, 1)
                        jy = _ra(jy, -fi[7], fm, sr, st, 1)
                        jy = _ra(jy, -fi[8], fm, sr, st, 1)
                        R = _ra(36.0, m, fm, sr, st, 1)
                        drho = _r(m / 36.0, fm, sr, st, 1)
                        rho = _r(R / 36.0, fm, sr, st, 1)
                        ux = _r(jx / R, fm, sr, st, 1)
                        uy = _r(jy / R, fm, sr, st, 1)
                        usq = _ra(_r(ux * ux, fm, sr, st, 1), _r(uy * uy, fm, sr, st, 1), fm, sr, st, 1)
                        b = _r(c15 * usq, fm, sr, st, 1)
                        for i in range(9):
                            if cx[i] == 0:
                                c = cy[i] * uy
                            elif cy[i] == 0:
                                c = cx[i] * ux
                            else:
                                c = _ra(cx[i] * ux, cy[i] * uy, fm, sr, st, 1)
                            a = _ra(_r(c45 * c, fm, sr, st, 1), c3, fm, sr, st, 1)
                            a = _r(a * c, fm, sr, st, 1)
                            P = _ra(a, -b, fm, sr, st, 1)
                            feq[i] = _r(K[i] * _ra(drho, _r(rho * P, fm, sr, st, 1), fm, sr, st, 1), fm, sr, st, 1)
                        for i in range(9):
                            neq[i] = _ra(fi[i], -feq[i], fm, sr, st, 1)
                        if coll == 2:
                            dm = neq[0]
                            for i in range(1, 9):
                                dm = _ra(dm, neq[i], fm, sr, st, 1)
                            dx = neq[1]
                            dx = _ra(dx, -neq[3], fm, sr, st, 1)
                            dx = _ra(dx, neq[5], fm, sr, st, 1)
                            dx = _ra(dx, -neq[6], fm, sr, st, 1)
                            dx = _ra(dx, -neq[7], fm, sr, st, 1)
                            dx = _ra(dx, neq[8], fm, sr, st, 1)
                            dy = neq[2]
                            dy = _ra(dy, -neq[4], fm, sr, st, 1)
                            dy = _ra(dy, neq[5], fm, sr, st, 1)
                            dy = _ra(dy, neq[6], fm, sr, st, 1)
                            dy = _ra(dy, -neq[7], fm, sr, st, 1)
                            dy = _ra(dy, -neq[8], fm, sr, st, 1)
                            pm = _r(dm / 36.0, fm, sr, st, 1)
                            px = _r(dx / 12.0, fm, sr, st, 1)
                            py = _r(dy / 12.0, fm, sr, st, 1)
                            for i in range(9):
                                if cx[i] == 0:
                                    cp = cy[i] * py
                                elif cy[i] == 0:
                                    cp = cx[i] * px
                                else:
                                    cp = _ra(cx[i] * px, cy[i] * py, fm, sr, st, 1)
                                mom[i] = _ra(neq[i], -_r(K[i] * _ra(pm, cp, fm, sr, st, 1), fm, sr, st, 1), fm, sr,
                                             st, 1)
                            for i in range(9):
                                neq[i] = mom[i]
                                feq[i] = fi[i]
                        for i in range(9):
                            if trt:
                                sp = _r(0.5 * _ra(neq[i], neq[opp[i]], fm, sr, st, 1), fm, sr, st, 1)
                                am = _r(0.5 * _ra(neq[i], -neq[opp[i]], fm, sr, st, 1), fm, sr, st, 1)
                                vs = _ra(_r(sigma * sp, fm, sr, st, 1), -kb * sp, fm, sr, st, 1)
                                va = _ra(_r(sigma_m * am, fm, sr, st, 1), -kb * am, fm, sr, st, 1)
                                v = _ra(feq[i], _ra(vs, va, fm, sr, st, 1), fm, sr, st, 1)
                            else:
                                v = _ra(_r(sigma * neq[i], fm, sr, st, 1), -kb * neq[i], fm, sr, st, 1)
                                v = _ra(feq[i], v, fm, sr, st, 1)
                            if has_force:
                                v = _ra(v, FK[i, x, y], fm, sr, st, 1)
                            yd = y + cy[i]
                            if walls and (yd < 0 or yd >= NY):
                                g[opp[i], r, x, y] = v
                            else:
                                g[i, r, (x + cx[i]) % NX, yd % NY] = v
            for i in range(9):
                for r in range(nR):
                    for x in range(NX):
                        for y in range(NY):
                            f[i, r, x, y] = g[i, r, x, y]
        return nsteps
    return _lat


@nb.njit(inline="always")
def _r64(y, fm, sr, st, on):
    return y


@nb.njit(inline="always")
def _ra64(a, b, fm, sr, st, on):
    return a + b


_lat = _make_lat(_r, _ra)
_lat64 = _make_lat(_r64, _ra64)  # fp64 companion: bit-identical to _lat with fm = fp64 (_round returns y, _radd a + b)


@nb.njit(cache=True)
def _rne_arr(x, fm):
    out = np.empty_like(x)
    st = np.zeros(1, np.uint64)
    for i in range(x.size):
        out.flat[i] = _r(x.flat[i], fm, 0, st, 1)
    return out


# --- lattice runner ---------------------------------------------------------------------------------------------------

class Lat:
    """flow: shear (u_x = U sin(k y) + U0x, u_y = U0y; periodic), channel (u_x = U sin(pi (y + 1/2) / N_y), walls at
    y = -1/2, N_y - 1/2), kolm (shear + body force F_x = nu k^2 U sin(k y)), tgv (u = U (sin kx cos ky, -cos kx sin ky)
    on N_x = N_y).  Initial state: exact fp64 equilibrium, every node dithered independently.  The seed depends on the
    state (flow, prec, nx, ny, om, U, U0, reps, salt) only, so collisions and roundings are paired."""

    def __init__(self, j, rounding=None, reps=None, init="dither"):
        self.j = j
        prec, nx, ny, om, U = j["prec"], j["nx"], j["ny"], j["om"], j["U"]
        self.rounding = rounding or j["rounding"]
        R = reps or j["reps"]
        self.prec, self.nx, self.ny, self.U, self.flow = prec, nx, ny, U, j["flow"]
        self.nu = nu_of(om)
        U0x, U0y = j.get("U0x", 0.0), j.get("U0y", 0.0)
        self.seed = zlib.crc32(f"{TAG}|{j['flow']}|{prec}|{nx}|{ny}|{om!r}|{U!r}|{U0x!r}|{U0y!r}|{R}|{j.get('salt', '')}"
                               .encode())
        X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        k = 2 * math.pi / ny
        self.k = k
        if self.flow == "channel":
            ux = U * np.sin(math.pi * (Y + 0.5) / ny)
            uy = 0.0 * ux
            self.lam = self.nu * (math.pi / ny) ** 2
        elif self.flow == "tgv":
            assert nx == ny
            ux = U * np.sin(k * X) * np.cos(k * Y)
            uy = -U * np.cos(k * X) * np.sin(k * Y)
            self.lam = 2 * self.nu * k * k
        else:
            ux = U * np.sin(k * Y) + U0x
            uy = 0.0 * ux + U0y
            self.lam = self.nu * k * k
        sh = (R, nx, ny)
        ux, uy = np.broadcast_to(ux, sh).copy(), np.broadcast_to(uy, sh).copy()
        rho = np.ones(sh)
        cp = "fp16" if prec == "fp64" else prec
        s = D2Q9(Config(cp, True, "sigma", "int36", 0, "rne", seed=self.seed), self.nu, rho, ux, uy)
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, rho, ux, uy).f.astype(np.float64)
        f = dither(ex, prec, self.seed) if init == "dither" and prec != "fp64" else ex
        self.f = np.ascontiguousarray(f.reshape(9, R, nx, ny))
        self.g = np.empty_like(self.f)
        self.fm = F64 if self.rounding == "fp64" else _FMT[prec]
        self.sr = {"sr": 1, "rz": 2}.get(self.rounding, 0)
        self.K = np.array([float(x) for x in s.K])
        self.sigma = float(s.sigma)
        rates = j.get("rates", "bgk")
        self.sigma_m = float(s.ar.const(om)) if rates == "l4" else -1.0  # sigma_m = 2 - omega_- = omega for Lambda 1/4
        self.c45, self.c15 = float(s.c45), float(s.c15)
        self.coll = {"std": 0, "proj": 2}[j.get("coll", "std")]
        self.walls = self.flow == "channel"
        self.has_force = self.flow == "kolm"
        self.FK = np.zeros((9, nx, ny))
        if self.has_force:
            F = self.nu * k * k * U * np.sin(k * Y)
            cxv = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)
            raw = 3.0 * self.K[:, None, None] * cxv[:, None, None] * F[None]
            self.FK = np.ascontiguousarray(_rne_arr(raw, _FMT[prec]))  # stored coefficients: identical in the companion
        self.st = np.array([(self.seed * 1000003 + 12345 + 7 * self.sr) % 2**64], dtype=np.uint64)
        self.t = 0

    def step(self, n):
        if n > 0:
            kern = _lat64 if self.fm[0] == 0 else _lat
            kern(self.f, self.g, n, self.fm, self.sr, self.st, self.K, self.sigma, self.sigma_m, self.c45, self.c15,
                 self.coll, self.walls, self.has_force, self.FK)
            self.t += n

    def companion(self):
        import copy
        c = copy.copy(self)
        c.f, c.g, c.st = self.f.copy(), np.empty_like(self.g), self.st.copy()
        c.fm, c.sr, c.rounding = F64, 0, "fp64"
        return c


def moments(G):
    m = G.sum(axis=0)
    jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
    jy = G[2] - G[4] + G[5] + G[6] - G[7] - G[8]
    return m, jx, jy


def vel(G):
    m, jx, jy = moments(G)
    return jx / (36.0 + m), jy / (36.0 + m)


def coefs(lat, ux):
    """Complex coefficients of the tracked modes of u_x (R, n_modes) and the fixed-shape projection amplitude (R,)."""
    nx, ny = lat.nx, lat.ny
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    k = lat.k
    N = nx * ny
    if lat.flow == "channel":
        s = np.sin(math.pi * (Y + 0.5) / ny)
        a = (ux * s).sum((-2, -1)) / (s * s).sum()
        return a[:, None].astype(complex), a
    if lat.flow == "tgv":
        e1, e2 = np.exp(-1j * k * (X + Y)), np.exp(-1j * k * (X - Y))
        c = np.stack([(ux * e1).sum((-2, -1)), (ux * e2).sum((-2, -1))], axis=-1) * (2.0 / N)
        s = np.sin(k * X) * np.cos(k * Y)
        return c, (ux * s).sum((-2, -1)) / (s * s).sum()
    e = np.exp(-1j * k * Y)
    c = ((ux * e).sum((-2, -1)) * (2.0 / N))[:, None]
    s = np.sin(k * Y)
    return c, (ux * s).sum((-2, -1)) / (s * s).sum()


def _f(x, d=6):
    return [None if not math.isfinite(v) else float(f"{v:.{d}g}") for v in np.asarray(x, float).ravel()]


def work(j):
    """Step SR (or RNE / RZ) and the fp64 companion from the identical state for ``ne`` decay times."""
    t0 = time.time()
    ctrl = j.get("ctrl")  # S: "seed" = fp64 from the dithered state vs fp64 from the exact state; "exact" = no dither
    a = Lat(j, init="exact" if ctrl == "exact" else "dither")
    b = Lat(j, init="exact").companion() if ctrl == "seed" else a.companion()
    lam = a.lam
    ne = j.get("ne", 1.0)
    steps = math.ceil(ne / lam)
    eps = EPS[j["prec"]]
    N = a.nx * a.ny
    fine = max(1, int(1 / (lam * SPD)))
    coarse = max(1, int(1 / (lam * NCOARSE)))
    rep = {min(steps, int(round(x / lam))): x for x in REPORT if x <= ne + 1e-9}
    marks = sorted(set(range(0, steps + 1, fine)) | set(range(0, steps + 1, coarse)) | set(rep) | {steps})
    m0a = moments(a.f)
    J0x, J0y = m0a[1].sum((-2, -1)), m0a[2].sum((-2, -1))
    ts, SA, SB, MA, MB = [], [], [], [], []
    ct, th, thw, jxs, jys, en = [], [], [], [], [], {}
    Yint = np.zeros(a.f.shape[1])  # integral of (u_y mean SR - companion), lattice units
    prev_t, prev_du = 0, np.zeros(a.f.shape[1])
    for mk in marks:
        a.step(mk - a.t)
        b.step(mk - b.t)
        ua, va = vel(a.f)
        ub, vb = vel(b.f)
        ca, sa = coefs(a, ua)
        cb, sb = coefs(b, ub)
        _, jxa, jya = moments(a.f)
        _, jxb, jyb = moments(b.f)
        dJx = (jxa.sum((-2, -1)) - jxb.sum((-2, -1))) / eps
        dJy = (jya.sum((-2, -1)) - jyb.sum((-2, -1))) / eps
        du = (va - vb).mean((-2, -1))
        Yint += 0.5 * (du + prev_du) * (mk - prev_t)
        prev_t, prev_du = mk, du
        ts.append(mk)
        SA.append(sa)
        SB.append(sb)
        MA.append(np.sqrt((np.abs(ca) ** 2).sum(-1)))
        MB.append(np.sqrt((np.abs(cb) ** 2).sum(-1)))
        dph = np.angle(ca * np.conj(cb))  # (R, modes)
        if mk % coarse == 0 or mk == steps:
            ct.append(mk)
            if a.flow == "tgv":
                th.append(_f(-(dph[:, 0] - dph[:, 1]) / 2))  # theta_y = k Y
            else:
                th.append(_f(-dph[:, 0]))  # theta = k Y for u_x(y - Y)
            thw.append(_f(a.k * Yint))
            jxs.append(_f(dJx))
            jys.append(_f(dJy))
        if mk in rep:
            dux, duy = ua - ub, va - vb
            Etot = (dux**2 + duy**2).mean((-2, -1))
            Ek0 = dux.mean((-2, -1)) ** 2 + duy.mean((-2, -1)) ** 2
            A, B = np.abs(ca), np.abs(cb)
            Eamp = ((A - B) ** 2).sum(-1) / 2
            Eph = (A * B * (1 - np.cos(dph))).sum(-1)
            Esig = (B**2).sum(-1) / 2
            en[str(rep[mk])] = {"t": mk, "Etot": _f(Etot), "Ek0": _f(Ek0), "Eamp": _f(Eamp), "Eph": _f(Eph),
                                "Esig": _f(Esig)}
    t = np.array(ts, float)
    SA, SB, MA, MB = map(np.array, (SA, SB, MA, MB))
    res = {**j, "key": jkey(j), "lam": lam, "steps": steps, "chi": lam / eps, "N": N, "sigma": a.sigma,
           "ct": ct, "theta": th, "theta_walk": thw, "dJx": jxs, "dJy": jys, "energy": en,
           "nonfinite": int(np.sum(~np.isfinite(a.f))), "J0y": _f(J0y / eps), "J0x": _f(J0x / eps)}
    if a.flow != "kolm" and ne >= WIN[1]:
        r64 = sl._rates(t, SB, lam)
        res["beta_sin"] = _f(sl._rates(t, SA, lam) / r64 - 1)
        res["beta_mod"] = _f(sl._rates(t, MA, lam) / sl._rates(t, MB, lam) - 1)
        res["r64"] = _f(r64)
    i1 = int(np.argmin(np.abs(lam * t - min(ne, 1.0))))
    res["dA_sin_1"] = _f(SA[i1] / SB[i1] - 1)
    res["dA_mod_1"] = _f(MA[i1] / MB[i1] - 1)
    res["dA_mod_end"] = _f(MA[-1] / MB[-1] - 1)
    res["seconds"] = time.time() - t0
    return res


def jkey(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


# --- block D: single-step kicks (N_x = 1, ``_colx`` with operation-group masks) ----------------------------------------

def kick_one(j):
    """Variance per step of the total J_x, J_y kick of one rounded step from a dithered state on the fp64 trajectory at
    ``lt`` decay times, M draws, for the operation-group masks; plus the store-quantisation floor sum c_iy^2 ulp^2 / 6."""
    t0 = time.time()
    prec, n, om, U, coll, rates = j["prec"], j["n"], j["om"], j["U"], j["coll"], j["rates"]
    x = vc.XCol(prec, n, om, U, 1, "fp64", coll=coll, om_m=(2.0 - om) if rates == "l4" else None,
                salt="v14c", init="exact")
    if coll == "irb":
        pass
    extra = j.get("U0y", 0.0)
    if extra:  # cross-flow background: rebuild the exact state with u_y = U0y
        rho, ux, uy, _ = vc.cx._fields_col(n, U, 1, {"U0y": extra})
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), x.nu, rho, ux, uy).f.astype(np.float64)
        x.f = np.ascontiguousarray(ex[:, :, 0, :])
    x.step(int(round(j["lt"] / x.lam)))
    S = dither(x.f.copy(), prec, x.seed + 17)
    M = j["M"]
    out = {**j, "key": jkey(j)}
    F64s = np.ascontiguousarray(np.repeat(S, 1, axis=1))
    G64 = F64s.copy()
    x._go(G64, 1, F64, 0, np.zeros(1, np.uint64), 7)
    _, jx0, jy0 = moments(G64[:, :, None, :])
    eps = EPS[prec]
    for mask in (7, 4, 3, 1, 2):
        F = np.ascontiguousarray(np.repeat(S, M, axis=1))
        st = np.array([(x.seed * 7919 + 99991 + mask) % 2**64], dtype=np.uint64)
        x._go(F, 1, _FMT[prec], j.get("sr", 1), st, mask)
        _, jx, jy = moments(F[:, :, None, :])
        dX = (jx.sum((-2, -1)) - jx0.sum()) / eps
        dY = (jy.sum((-2, -1)) - jy0.sum()) / eps
        out[f"Dx_{mask}"] = float(np.mean(dX**2))
        out[f"Dy_{mask}"] = float(np.mean(dY**2))
        out[f"my_{mask}"] = float(np.mean(dY))
    # store floor: SR of a value uniformly placed in its ulp: variance ulp^2 / 6 (populations of the fp64 step)
    ulp = np.zeros_like(G64)
    nz = G64 != 0
    e = np.floor(np.log2(np.abs(G64[nz])))
    p = _FMT[prec][0]
    ulp[nz] = 2.0 ** (np.maximum(e, _FMT[prec][1]) - (p - 1))
    cyv = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)
    cxv = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)
    out["floor_y"] = float((cyv[:, None, None] ** 2 * ulp**2 / 6).sum() / eps**2)
    out["floor_x"] = float((cxv[:, None, None] ** 2 * ulp**2 / 6).sum() / eps**2)
    out["seconds"] = time.time() - t0
    return out


def kick_specs():
    out = []
    for prec in ("fp16", "bf16", "fp32"):
        for U in (0.01, 0.04, 0.08):
            for coll, rates in (("std", "bgk"), ("proj", "bgk"), ("irb", "bgk"), ("std", "l4")):
                for om, n in ((1.95, 66), (1.7, 66)):
                    out.append({"blk": "D", "prec": prec, "n": n, "om": om, "U": U, "coll": coll, "rates": rates,
                                "lt": 0.2, "M": 2048})
    # fixed U / eps (r = 20.48) in each format
    for prec in ("fp16", "fp32"):
        U = 20.48 * EPS[prec]
        for coll, rates in (("std", "bgk"), ("proj", "bgk"), ("irb", "bgk"), ("std", "l4")):
            out.append({"blk": "D", "prec": prec, "n": 66, "om": 1.95, "U": U, "coll": coll, "rates": rates,
                        "lt": 0.2, "M": 2048})
    # state dependence: cross-flow background (F) and RNE / RZ single steps (E: mean kick)
    for U0 in (0.02, 0.08):
        for coll, rates in (("std", "bgk"), ("proj", "bgk")):
            out.append({"blk": "D", "prec": "bf16", "n": 66, "om": 1.95, "U": 0.08, "U0y": U0, "coll": coll,
                        "rates": rates, "lt": 0.2, "M": 2048})
    return out


# --- designs ----------------------------------------------------------------------------------------------------------

def P(blk, flow, prec, nx, ny, om, U, reps, coll="std", rates="bgk", rounding="sr", ne=1.0, **kw):
    return {"blk": blk, "flow": flow, "prec": prec, "nx": nx, "ny": ny, "om": om, "U": U, "reps": reps, "coll": coll,
            "rates": rates, "rounding": rounding, "ne": ne, **kw}


# corner points: (chi, N_y, omega) of the M5 failing cell, BF16, U = 0.08 (r = 20.48)
CORNER = ((0.01, 66, 1.95), (0.03, 38, 1.95), (0.1, 13, 1.98), (0.03, 54, 1.9))


def om_for(chi, n, prec, kk=1.0):
    nu = chi * EPS[prec] * n * n / (4 * math.pi**2 * kk)
    return 1.0 / (3 * nu + 0.5)


def specs(blocks):
    out = []
    U = 0.08
    if "E" in blocks:  # rounding modes at the corner, N_x = 1
        for chi, n, _ in CORNER[:3]:
            om = om_for(chi, n, "bf16")
            for rnd in ("rne", "rz", "sr"):
                for coll in ("std", "proj"):
                    out.append(P("E", "shear", "bf16", 1, n, om, U, 32, coll, rounding=rnd))
    if "E2" in blocks:  # added after E (post hoc): does the RtN walk average over N_x like the SR walk?
        for chi, n, _ in CORNER[1:3]:
            om = om_for(chi, n, "bf16")
            for nx in (1, 4, 16):
                for coll in ("std", "proj"):
                    out.append(P("E2", "shear", "bf16", nx, n, om, U, 32, coll, rounding="rne"))
    if "C" in blocks:  # walls (channel: same omega and decay rate, N_ch = N / 2) and Kolmogorov forcing
        for chi, n, _ in CORNER[:3]:
            om = om_for(chi, n, "bf16")
            for r in (20.48, 2.56):
                Ur = r * EPS["bf16"]
                for coll in ("std", "proj"):
                    out.append(P("C", "channel", "bf16", 1, n // 2, om_for(chi, n // 2, "bf16", 0.25), Ur, 64, coll))
                    out.append(P("C", "shear", "bf16", 1, n, om, Ur, 64, coll))
            for coll in ("std", "proj"):
                out.append(P("C", "kolm", "bf16", 1, n, om, U, 64, coll, ne=3.0))
                out.append(P("C", "shear", "bf16", 1, n, om, U, 64, coll, ne=3.0, salt="long"))
    if "A" in blocks:  # lattice width N_x at fixed N_y
        for chi, n, _ in CORNER[:3]:
            om = om_for(chi, n, "bf16")
            for nx in sorted({1, 4, 16, n}):
                reps = 64 if nx <= 4 else 32
                for coll in ("std", "proj"):
                    out.append(P("A", "shear", "bf16", nx, n, om, U, reps, coll))
        for coll in ("std", "proj"):  # a larger square lattice: chi 0.01, omega 1.9 (M5: N_y 94)
            out.append(P("A", "shear", "bf16", 94, 94, om_for(0.01, 94, "bf16"), U, 16, coll))
    if "A16" in blocks:  # square lattice in FP16 at the same r (fixed U / eps) and at the same U (chi 0.03 only: cost)
        for chi, n, _ in CORNER[1:2]:
            for prec, Ux in (("fp16", 20.48 * EPS["fp16"]), ("fp16", U)):
                nn = int(round(n * math.sqrt(EPS["bf16"] / EPS[prec])))
                om = om_for(chi, nn, prec)
                if 0.55 <= om <= 1.985:
                    out.append(P("A16", "shear", prec, nn, nn, om, Ux, 16, "std"))
    if "F" in blocks:  # Taylor-Green vortex, N x N
        for chi, n in ((0.03, 38), (0.1, 21)):
            om = om_for(chi, n, "bf16", 2.0)
            if om <= 1.985:
                for coll in ("std", "proj"):
                    out.append(P("F", "tgv", "bf16", n, n, om, U, 32, coll))
        # oblique: cross-flow background present (the walk on top of a deterministic advection)
        for chi, n, _ in CORNER[1:2]:
            om = om_for(chi, n, "bf16")
            for U0 in (0.02, 0.08):
                out.append(P("F", "shear", "bf16", 1, n, om, U, 64, "std", U0y=U0))
    if "G" in blocks:  # long runs: t^{3/2} or saturation
        for chi, n, _ in CORNER[:3]:
            om = om_for(chi, n, "bf16")
            for coll, rates in (("std", "bgk"), ("proj", "bgk"), ("std", "l4")):
                out.append(P("G", "shear", "bf16", 1, n, om, U, 64, coll, rates, ne=3.0))
            out.append(P("G", "shear", "bf16", 16, n, om, U, 32, "std", ne=3.0))
    if "S" in blocks:  # added after F and G (post hoc): is the exponential error growth a seeded flow instability?
        for chi, n in ((0.03, 38), (0.1, 21)):
            om = om_for(chi, n, "bf16", 2.0)
            for coll in ("std", "proj"):
                out.append(P("S", "tgv", "bf16", n, n, om, U, 32, coll, rounding="fp64", ctrl="seed"))
                out.append(P("S", "tgv", "bf16", n, n, om, U, 32, coll, ctrl="exact"))
        for chi, n, _ in CORNER[:3]:
            om = om_for(chi, n, "bf16")
            out.append(P("S", "shear", "bf16", 16, n, om, U, 32, "std", rounding="fp64", ctrl="seed"))
            out.append(P("S", "shear", "bf16", 16, n, om, U, 32, "std", ctrl="exact"))
    return out


NS = {"sr": 1.7e-6, "rne": 1.65e-6, "rz": 1.7e-6, "fp64": 0.06e-6}  # seconds per node-step on host B (``time``)


def cost(j):
    nu = nu_of(j["om"])
    if j["flow"] == "channel":
        lr = nu * (math.pi / j["ny"]) ** 2
    elif j["flow"] == "tgv":
        lr = 2 * nu * (2 * math.pi / j["ny"]) ** 2
    else:
        lr = nu * (2 * math.pi / j["ny"]) ** 2
    steps = math.ceil(j["ne"] / lr)
    f = 1.5 if j["coll"] == "proj" else 1.0
    return steps * j["nx"] * j["ny"] * j["reps"] * (NS[j["rounding"]] + NS["fp64"]) * f * 1.1


# --- driver -----------------------------------------------------------------------------------------------------------

def load(path):
    done = {}
    if os.path.exists(path):
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done[r["key"]] = r
    return done


def run(raw, blocks, njobs, fn=work, name="v13c_runs", js=None):
    path = os.path.join(raw, name + ".jsonl")
    js = js if js is not None else specs(blocks)
    done = load(path)
    todo = [j for j in js if jkey(j) not in done]
    if fn is work:
        print(f"{len(js)} jobs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h", flush=True)
        todo.sort(key=lambda j: -cost(j))
    if todo:  # compile once in the parent; the forked workers inherit it (6 parallel compiles ran out of memory)
        w = Lat(P("W", "shear", "bf16", 1, 8, 1.9, 0.08, 1))
        w.step(1)
        w.companion().step(1)
    import multiprocessing as mp
    with ProcessPoolExecutor(njobs, mp_context=mp.get_context("fork")) as ex, open(path, "a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(fn, j) for j in todo]):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            print(json.dumps({k: r.get(k) for k in ("blk", "flow", "prec", "nx", "ny", "coll", "rates", "rounding",
                                                     "U", "mask")} | {"s": round(r["seconds"], 1)}), flush=True)


def selftest():
    ok = True
    # (1) N_x = 1: _lat == _colx bit for bit, SR / RNE / RZ, std / proj, BGK / TRT
    for prec in ("bf16", "fp16"):
        for rnd in ("sr", "rne", "rz"):
            for coll in ("std", "proj"):
                for om_m in (None, 0.05):
                    x = vc.XCol(prec, 12, 1.95, 0.08, 3, rnd, coll=coll, om_m=om_m, salt="st")
                    F = x.f.copy()
                    st = x.st.copy()
                    x.step(40)
                    G = np.ascontiguousarray(F[:, :, None, :])
                    _lat(G, np.empty_like(G), 40, x.fm, x.sr, st, x.K, x.sigma, x.sigma_m, x.c45, x.c15,
                         vc.COLL[coll], False, False, np.zeros((9, 1, 12)))
                    same = np.array_equal(G[:, :, 0, :], x.f)
                    ok &= same
                    print(f"colx {prec} {rnd} {coll} om_m={om_m}: {'bit-identical' if same else 'DIFFERENT'}")
    # (2) 2D RNE std (with and without walls) == lbmlp.fast
    from lbmlp.fast import Fast, _run
    for walls in (False, True):
        j = P("T", "channel" if walls else "shear", "bf16", 5, 12, 1.95, 0.08, 2, rounding="rne")
        a = Lat(j)
        s = D2Q9(Config("bf16", True, "sigma", "int36", 0, "rne", seed=1), a.nu, np.ones((2, 5, 12)),
                 np.zeros((2, 5, 12)), np.zeros((2, 5, 12)), walls=walls) if walls else \
            D2Q9(Config("bf16", True, "sigma", "int36", 0, "rne", seed=1), a.nu, np.ones((2, 5, 12)),
                 np.zeros((2, 5, 12)), np.zeros((2, 5, 12)))
        fa = Fast(s)
        F = a.f.copy()
        D, K, omega, sigma, R_ref = fa.args
        _run(F, np.empty_like(F), 30, fa.fmt, 0, F64, 0, F64, 0, True, D, K, omega, sigma, R_ref, False, fa.F_half,
             fa.KA, walls, False, np.zeros(30, np.int64), fa.st, float(s.c45), float(s.c15))
        a.step(30)
        same = np.array_equal(F, a.f)
        ok &= same
        print(f"fast 2D rne walls={walls}: {'bit-identical' if same else 'DIFFERENT'}")
    # (2b) the fp64 kernel equals the generic kernel with fm = fp64
    for coll in ("std", "proj"):
        a = Lat(P("T", "kolm", "bf16", 3, 12, 1.95, 0.08, 2, coll, rates="l4"))
        G = a.f.copy()
        _lat(G, np.empty_like(G), 25, F64, 0, a.st.copy(), a.K, a.sigma, a.sigma_m, a.c45, a.c15, a.coll, False, True,
             a.FK)
        b = a.companion()
        b.step(25)
        same = np.array_equal(G, b.f)
        ok &= same
        print(f"_lat64 {coll}: {'bit-identical' if same else 'DIFFERENT'}")
    # (3) companion is fp64 and conserves total J_y to round-off; channel kills J_y
    a = Lat(P("T", "shear", "bf16", 3, 16, 1.95, 0.08, 2))
    b = a.companion()
    j0 = moments(b.f)[2].sum()
    b.step(200)
    print("companion dJy (fp64):", moments(b.f)[2].sum() - j0)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def timing():
    for coll in ("std", "proj"):
        for rnd in ("sr", "rne", "fp64"):
            a = Lat(P("T", "shear", "bf16", 16, 64, 1.95, 0.08, 4, coll, rounding=rnd))
            a.step(2)
            t0 = time.time()
            a.step(40)
            dt = (time.time() - t0) / (40 * a.f[0].size)
            print(f"{coll} {rnd}: {dt * 1e9:.0f} ns per node-step")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "time", "estimate", "kicks", "run", "compact"))
    ap.add_argument("--block", default="E")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw"))
    a = ap.parse_args()
    blocks = set(a.block.split(","))
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    elif a.cmd == "time":
        timing()
    elif a.cmd == "estimate":
        by = {}
        for j in specs(blocks):
            by.setdefault(j["blk"], [0, 0.0])
            by[j["blk"]][0] += 1
            by[j["blk"]][1] += cost(j)
        for k, (n, c) in sorted(by.items()):
            print(k, n, f"{c / 3600:.2f} core-h")
    elif a.cmd == "kicks":
        os.makedirs(a.raw, exist_ok=True)
        run(a.raw, blocks, a.jobs, fn=kick_one, name="v13c_kicks", js=kick_specs())
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        run(a.raw, blocks, a.jobs)
    elif a.cmd == "compact":
        for name in ("v13c_runs", "v13c_kicks"):
            p = os.path.join(a.raw, name + ".jsonl")
            if os.path.exists(p):
                rows = load(p)
                with gzip.open(os.path.join(RES, name + ".jsonl.gz"), "wt", encoding="utf-8") as fh:
                    for k in sorted(rows):
                        fh.write(json.dumps(rows[k], separators=(",", ":")) + "\n")
                print(name, len(rows))


if __name__ == "__main__":
    main()
