"""v13 square: registered confirmation of the walk law on N x N lattices (notes/v13-square-prereg.md).

    uv run python scripts/v13_square.py selftest                 # kernel checks (bit-identity, fp64 equivalence)
    uv run python scripts/v13_square.py estimate                 # core-hours from the measured A-block rates
    uv run python scripts/v13_square.py predict [--jobs 8]       # sampled D per collision -> results/v13s_pred.jsonl
    uv run python scripts/v13_square.py run [--jobs 8] [--raw D] # -> D/v13s_runs.jsonl
    uv run python scripts/v13_square.py compact [--raw D]        # -> results/v13s_runs.jsonl.gz
    uv run python scripts/v13_square.py analyse                  # -> results/v13s.md, v13s.json

Kernel ``_sq``: ``v13_counter._lat`` (std, proj; BGK, TRT) plus the increment-form MRT ``irb`` of
``v11_controls._colx`` (coll 4: relax the six non-conserved Lallemand-Luo moments, divide by the norms, apply M^T, add
to the stored population) operation for operation, on N_x x N_y periodic nodes.  The runner, the seeds and the run
records are those of ``v13_counter`` (``Lat`` and ``work``), with the collision code extended to irb.

The law (``v13_drift``): Var theta(t) = (k eps / 36 N_x N_y)^2 sum_{s<=t} D(s) (t - s + 1)^2, D(s) the single-step
variance of the SR kick of the total cross-momentum J_y (eps^2), sampled on states of the fp64 trajectory of the
square lattice, interpolated linearly in decay time.  No fitted parameter.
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
from lbmlp.steady import dither  # noqa: E402

import v11_controls as vc  # noqa: E402
import v13_counter as c13  # noqa: E402

RES = os.path.join(ROOT, "results")
EPS = c13.EPS
F64 = c13.F64
SALT = "sq13"
LAMTS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
MDRAW = 256
COLLS = (("std", "bgk"), ("proj", "bgk"), ("irb", "bgk"), ("std", "l4"))
COLL_ID = {"std": 0, "proj": 2, "irb": 4}
NS = {"std": 2.3e-6, "proj": 3.0e-6, "irb": 3.6e-6}  # s per node-step-replica, SR + fp64 companion (A block, host B)


@nb.njit(inline="always")
def _r(y, fm, sr, st, on):
    return _round(y, fm, sr, st) if on else y


@nb.njit(inline="always")
def _ra(a, b, fm, sr, st, on):
    return _radd(a, b, fm, sr, st) if on else a + b


@nb.njit(inline="always")
def _r64(y, fm, sr, st, on):
    return y


@nb.njit(inline="always")
def _ra64(a, b, fm, sr, st, on):
    return a + b


def _make_sq(_r, _ra):
    @nb.njit(error_model="numpy")
    def _sq(f, g, nsteps, fm, sr, st, K, sigma, sigma_m, c45, c15, coll, M, NM, ODD):
        """f, g (9, R, NX, NY).  coll 0 std, 2 proj, 4 irb; sigma_m < 0 BGK, else TRT odd rate."""
        nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
        cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
        cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
        opp = (0, 3, 4, 1, 2, 7, 8, 5, 6)
        c3 = 3.0
        fi = np.empty(9)
        feq = np.empty(9)
        neq = np.empty(9)
        mom = np.empty(9)
        meq = np.empty(9)
        bk = np.empty(9)
        trt = sigma_m >= 0.0
        # sigma_m >= 3: the odd rate stored as the small number itself, som = fl(omega_-) (rates "l4w"): the odd part is
        # relaxed as g - som g (increment forms: -som g) instead of sigma_m g - g with sigma_m = fl(2 - omega_-)
        wc = sigma_m >= 3.0
        som = sigma_m - 4.0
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
                        if coll == 4:  # = v11_controls._colx coll 4, mask 7
                            for k in (1, 2, 4, 6, 7, 8):
                                acc = 0.0
                                first = True
                                for i in range(9):
                                    if M[k, i] != 0.0:
                                        if first:
                                            acc = M[k, i] * fi[i]
                                            first = False
                                        else:
                                            acc = _ra(acc, M[k, i] * fi[i], fm, sr, st, 1)
                                mom[k] = acc
                            R = _ra(36.0, m, fm, sr, st, 1)
                            ux = _r(jx / R, fm, sr, st, 1)
                            uy = _r(jy / R, fm, sr, st, 1)
                            uxx = _r(ux * ux, fm, sr, st, 1)
                            uyy = _r(uy * uy, fm, sr, st, 1)
                            usq = _ra(uxx, uyy, fm, sr, st, 1)
                            t3 = _r(3.0 * _r(R * usq, fm, sr, st, 1), fm, sr, st, 1)
                            meq[1] = _ra(t3, -2.0 * m, fm, sr, st, 1)
                            meq[2] = _ra(m, -t3, fm, sr, st, 1)
                            meq[7] = _r(R * _ra(uxx, -uyy, fm, sr, st, 1), fm, sr, st, 1)
                            meq[8] = _r(R * _r(ux * uy, fm, sr, st, 1), fm, sr, st, 1)
                            meq[4], meq[6] = -jx, -jy
                            for k in (1, 2, 4, 6, 7, 8):
                                s = sigma_m if (trt and ODD[k] == 1) else sigma
                                nk = _ra(mom[k], -meq[k], fm, sr, st, 1)
                                if wc and ODD[k] == 1:
                                    mom[k] = -_r(som * nk, fm, sr, st, 1)
                                else:
                                    mom[k] = _ra(_r(s * nk, fm, sr, st, 1), -2.0 * nk, fm, sr, st, 1)
                                bk[k] = _r(mom[k] / NM[k], fm, sr, st, 1)
                            for i in range(9):
                                acc = 0.0
                                first = True
                                for k in (1, 2, 4, 6, 7, 8):
                                    if M[k, i] != 0.0:
                                        term = M[k, i] * bk[k]
                                        if first:
                                            acc = term
                                            first = False
                                        else:
                                            acc = _ra(acc, term, fm, sr, st, 1)
                                g[i, r, (x + cx[i]) % NX, (y + cy[i]) % NY] = _ra(fi[i], acc, fm, sr, st, 1)
                            continue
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
                                if wc and coll == 2:
                                    va = -_r(som * am, fm, sr, st, 1)
                                elif wc:
                                    va = _ra(am, -_r(som * am, fm, sr, st, 1), fm, sr, st, 1)
                                else:
                                    va = _ra(_r(sigma_m * am, fm, sr, st, 1), -kb * am, fm, sr, st, 1)
                                v = _ra(feq[i], _ra(vs, va, fm, sr, st, 1), fm, sr, st, 1)
                            else:
                                v = _ra(_r(sigma * neq[i], fm, sr, st, 1), -kb * neq[i], fm, sr, st, 1)
                                v = _ra(feq[i], v, fm, sr, st, 1)
                            g[i, r, (x + cx[i]) % NX, (y + cy[i]) % NY] = v
            for i in range(9):
                for r in range(nR):
                    for x in range(NX):
                        for y in range(NY):
                            f[i, r, x, y] = g[i, r, x, y]
        return nsteps
    return _sq


_sq = _make_sq(_r, _ra)
_sq64 = _make_sq(_r64, _ra64)


class SqLat(c13.Lat):
    """``v13_counter.Lat`` (same state, seeds and companion) stepped by ``_sq``, collisions std, proj, irb."""

    def __init__(self, j, rounding=None, reps=None, init="dither"):
        wc = j.get("rates") == "l4w"  # Lambda = 1/4 with the odd rate stored as fl(omega_-) = fl(2 - omega) = sigma
        super().__init__(dict(j, coll="std", rates="l4") if wc else dict(j, coll="std"), rounding, reps, init)
        self.j = j
        self.coll = COLL_ID[j.get("coll", "std")]
        if wc:
            self.sigma_m = 4.0 + self.sigma

    def kernel(self, F, n, fm, sr, st):
        kern = _sq64 if fm[0] == 0 else _sq
        kern(F, np.empty_like(F) if F is not self.f else self.g, n, fm, sr, st, self.K, self.sigma, self.sigma_m,
             self.c45, self.c15, self.coll, vc.MLL, vc.NLL, vc.ODDK)

    def step(self, n):
        if n > 0:
            self.kernel(self.f, n, self.fm, self.sr, self.st)
            self.t += n


c13.Lat = SqLat  # ``c13.work`` builds its runners through the module global: the records keep its format


# --- design -------------------------------------------------------------------------------------------------------

def cells():
    """(prec, N, chi or omega, U, replicas).  The 38 and 66 lattices repeat the A-block states with a new salt."""
    om = c13.om_for
    return [("bf16", 38, om(0.03, 38, "bf16"), 0.02, 32),
            ("bf16", 38, om(0.03, 38, "bf16"), 0.08, 32),
            ("bf16", 24, om(0.03, 24, "bf16"), 0.08, 32),
            ("bf16", 66, om(0.01, 66, "bf16"), 0.08, 16),
            ("fp16", 66, om(0.01, 66, "bf16"), 0.08, 16)]


def specs():
    out = []
    for prec, n, o, U, reps in cells():
        for coll, rates in COLLS:
            out.append(c13.P("SQ", "shear", prec, n, n, o, U, reps, coll, rates, salt=SALT))
    return out


def cost(j):
    lam = c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    return math.ceil(1.0 / lam) * j["nx"] * j["ny"] * j["reps"] * NS[j["coll"]]


# --- prediction -----------------------------------------------------------------------------------------------------

def jy_tot(F):
    return (F[2] - F[4] + F[5] + F[6] - F[7] - F[8]).sum((-2, -1))


def store_floor_y(G, prec):
    """sum over nodes of sum_i c_iy^2 ulp(G_i)^2 / 6 (eps^2): the SR rounding of the nine stored populations."""
    ulp = np.zeros_like(G)
    nz = G != 0
    e = np.floor(np.log2(np.abs(G[nz])))
    p = _FMT[prec][0]
    ulp[nz] = 2.0 ** (np.maximum(e, _FMT[prec][1]) - (p - 1))
    cyv = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)
    return float((cyv[:, None, None, None] ** 2 * ulp**2 / 6).sum() / EPS[prec] ** 2)


def sample_D(j, M=MDRAW):
    """D (eps^2) at LAMTS: states of the fp64 trajectory (exact initial state), rounded to the format by SR
    (``dither``); kick = (one SR step of the collision) - (one fp64 step), total J_y, M draws."""
    prec = j["prec"]
    eps = EPS[prec]
    c = SqLat(j, rounding="fp64", reps=1, init="exact")
    st = np.array([(c.seed * 7919 + 99991) % 2**64], dtype=np.uint64)
    out = []
    for lt in LAMTS:
        c.step(max(0, int(round(lt / c.lam)) - c.t))
        S = dither(c.f.copy(), prec, c.seed + c.t + 1)
        E = S.copy()
        c.kernel(E, 1, F64, 0, np.zeros(1, np.uint64))
        F = np.ascontiguousarray(np.repeat(S, M, axis=1))
        c.kernel(F, 1, _FMT[prec], 1, st)
        k = (jy_tot(F) - jy_tot(E)[0]) / eps
        out.append({"lamt": lt, "t": c.t, "D": float(np.var(k, ddof=1)), "mean": float(np.mean(k)),
                    "floor": store_floor_y(E, prec)})
    return out


def var_theta(j, lamts, D, T):
    """Var theta at step T: (k eps / 36 N_x N_y)^2 sum_{s<=T} D(s) (T - s + 1)^2."""
    k = 2 * math.pi / j["ny"]
    lam = c13.nu_of(j["om"]) * k * k
    s = np.arange(1, T + 1, dtype=float)
    ds = np.interp(lam * s, lamts, D)
    kc = k * EPS[j["prec"]] / (36.0 * j["nx"] * j["ny"])
    return float(kc * kc * np.sum(ds * (T - s + 1) ** 2))


def predict_one(j):
    t0 = time.time()
    d = sample_D(j)
    lam = c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    T = math.ceil(1.0 / lam)
    vt = var_theta(j, [x["lamt"] for x in d], [x["D"] for x in d], T)
    vf = var_theta(j, [x["lamt"] for x in d], [x["floor"] for x in d], T)
    return {"key": c13.jkey(j), "spec": j, "steps": T, "D": d, "theta_pred": math.sqrt(vt),
            "theta_floor": math.sqrt(vf), "seconds": time.time() - t0}


def _pjob(j):
    return predict_one(j)


def predict(njobs, out=os.path.join(RES, "v13s_pred.jsonl")):
    js = specs()
    import multiprocessing as mp
    w = SqLat(c13.P("W", "shear", "bf16", 2, 8, 1.9, 0.08, 1, "irb"))
    w.step(1)
    w.companion().step(1)
    rows = []
    with ProcessPoolExecutor(njobs, mp_context=mp.get_context("fork")) as ex:
        for fu in as_completed([ex.submit(_pjob, j) for j in js]):
            r = fu.result()
            rows.append(r)
            print(r["spec"]["prec"], r["spec"]["ny"], r["spec"]["U"], r["spec"]["coll"], r["spec"]["rates"],
                  f"{r['theta_pred']:.4g}", f"{r['seconds']:.0f}s", flush=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in sorted(rows, key=lambda r: r["key"]):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


# --- checks ---------------------------------------------------------------------------------------------------------

def selftest():
    ok = True
    # (1) _sq == v13_counter._lat on a 2D lattice, std / proj, BGK / TRT, SR / RNE / RZ
    for coll in ("std", "proj"):
        for rates in ("bgk", "l4"):
            for rnd in ("sr", "rne", "rz"):
                j = c13.P("T", "shear", "bf16", 5, 12, 1.95, 0.08, 2, coll, rates, rnd)
                a = SqLat(j)
                G = a.f.copy()
                st = a.st.copy()
                c13._lat(G, np.empty_like(G), 30, a.fm, a.sr, st, a.K, a.sigma, a.sigma_m, a.c45, a.c15,
                         COLL_ID[coll], False, False, np.zeros((9, 5, 12)))
                a.step(30)
                same = np.array_equal(G, a.f)
                ok &= same
                print(f"_lat 2D {coll}/{rates} {rnd}: {'bit-identical' if same else 'DIFFERENT'}")
    # (2) N_x = 1: _sq irb == v11_controls._colx coll 4, BGK / TRT (Lambda 1/4), SR / RNE / RZ, both formats
    for prec in ("bf16", "fp16"):
        for rnd in ("sr", "rne", "rz"):
            for om_m in (None, 0.05):
                x = vc.XCol(prec, 12, 1.95, 0.08, 3, rnd, coll="irb", om_m=om_m, salt="st")
                F = np.ascontiguousarray(x.f[:, :, None, :])
                st = x.st.copy()
                x.step(40)
                _sq(F, np.empty_like(F), 40, x.fm, x.sr, st, x.K, x.sigma, x.sigma_m, x.c45, x.c15, 4, vc.MLL,
                    vc.NLL, vc.ODDK)
                same = np.array_equal(F[:, :, 0, :], x.f)
                ok &= same
                print(f"colx irb {prec} {rnd} om_m={om_m}: {'bit-identical' if same else 'DIFFERENT'}")
    # (3) fp64: irb equals std (the same scheme in exact arithmetic) on a 2D lattice, BGK and Lambda 1/4
    for rates in ("bgk", "l4"):
        a = SqLat(c13.P("T", "shear", "bf16", 6, 16, 1.95, 0.08, 2, "irb", rates, "fp64"))
        b = SqLat(c13.P("T", "shear", "bf16", 6, 16, 1.95, 0.08, 2, "std", rates, "fp64"))
        a.step(500)
        b.step(500)
        d = float(np.max(np.abs(a.f - b.f)))
        good = d < 1e-11
        ok &= good
        print(f"fp64 irb vs std {rates}, 500 steps: max |diff| {d:.2e} {'ok' if good else 'TOO LARGE'}")
    # (4) the companion of an irb run is fp64 and keeps total J_y
    a = SqLat(c13.P("T", "shear", "bf16", 4, 16, 1.95, 0.08, 2, "irb"))
    b = a.companion()
    j0 = jy_tot(b.f)
    b.step(200)
    print("irb companion dJy (fp64):", float(np.max(np.abs(jy_tot(b.f) - j0))))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def smoke(raw):
    """A small square run of each collision and one prediction (verification job)."""
    os.makedirs(raw, exist_ok=True)
    js = [c13.P("SMOKE", "shear", "bf16", 13, 13, c13.om_for(0.1, 13, "bf16"), 0.08, 8, c, r, salt=SALT)
          for c, r in COLLS]
    for j in js:
        t0 = time.time()
        r = c13.work(j)
        th = np.array([np.nan if v is None else v for v in r["theta"][-1]])
        p = predict_one(j)
        print(j["coll"], j["rates"], f"theta_rms {np.sqrt(np.nanmean(th**2)):.4f} pred {p['theta_pred']:.4f}",
              f"floor {p['theta_floor']:.4f} D0 {p['D'][0]['D']:.1f} floor0 {p['D'][0]['floor']:.1f}",
              f"run {r['seconds']:.1f}s pred {p['seconds']:.1f}s, ns/node-step-rep "
              f"{r['seconds'] * 1e9 / (r['steps'] * 169 * 8):.0f}", flush=True)


# --- analysis -------------------------------------------------------------------------------------------------------

def analyse():
    """Criteria S1-S4 and F of notes/v13-square-prereg.md -> results/v13s.md, results/v13s.json."""
    pred = {}
    with open(os.path.join(RES, "v13s_pred.jsonl"), encoding="utf-8") as fh:
        for ln in fh:
            p = json.loads(ln)
            pred[p["key"]] = p
    runs = list(c13.load(os.path.join(RES, "v13s_runs.jsonl.gz")).values())

    def rmsv(x):
        x = np.array([np.nan if v is None else v for v in x], float)
        return float(np.sqrt(np.nanmean(x**2)))

    rows = []
    for r in runs:
        p = pred[r["key"]]
        th = rmsv(r["theta"][-1])
        tw = rmsv(r["theta_walk"][-1])
        e = r["energy"]["1.0"]
        tot = float(np.nanmean(np.array(e["Etot"], float)))
        sig = float(np.nanmean(np.array(e["Esig"], float)))
        eph = float(np.nanmean(np.array(e["Eph"], float)))
        bm = np.array([np.nan if v is None else v for v in r["beta_mod"]], float)
        rows.append({"prec": r["prec"], "N": r["ny"], "U": r["U"], "om": r["om"], "chi": r["chi"], "reps": r["reps"],
                     "coll": f"{r['coll']}/{r['rates']}", "theta": th, "theta_walk": tw, "pred": p["theta_pred"],
                     "floor": p["theta_floor"], "ratio": th / p["theta_pred"], "Y": th * r["ny"] / (2 * math.pi),
                     "err": math.sqrt(tot / sig), "Eph": eph / tot, "beta_mod_mean": float(np.nanmean(bm)),
                     "beta_mod_sd": float(np.nanstd(bm, ddof=1)), "nonfinite": r["nonfinite"],
                     "seconds": r["seconds"]})
    rows.sort(key=lambda x: (x["prec"], x["N"], x["U"], x["coll"]))
    res = {"rows": rows, "core_h": sum(x["seconds"] for x in rows) / 3600}
    S = {}
    for c in ("proj/bgk", "irb/bgk", "std/l4", "std/bgk"):
        rr = [x["ratio"] for x in rows if x["coll"] == c]
        hi = 1.6 if c == "std/bgk" else 1.5
        nin = sum(1 / 1.5 <= v <= hi for v in rr)
        S[c] = {"in": nin, "n": len(rr), "pass": nin >= 4, "out_2x": sum(not 0.5 <= v <= 2 for v in rr),
                "gm": float(np.exp(np.mean(np.log(rr)))), "range": [min(rr), max(rr)]}
    res["S1"] = all(S[c]["pass"] for c in ("proj/bgk", "irb/bgk", "std/l4"))
    res["S2"] = S["std/bgk"]["pass"]
    res["F"] = [c for c in ("proj/bgk", "irb/bgk", "std/l4") if S[c]["out_2x"] >= 3]
    res["by_coll"] = S
    s3 = {}
    for c in ("proj", "irb"):
        q = [d["D"] / d["floor"] for p in pred.values() if p["spec"]["coll"] == c for d in p["D"]]
        s3[c] = {"in": sum(0.6 <= v <= 1.6 for v in q), "n": len(q), "range": [min(q), max(q)]}
    res["S3"] = {c: v | {"pass": v["in"] >= 0.8 * v["n"]} for c, v in s3.items()}
    tp = {(p["spec"]["prec"], p["spec"]["ny"], p["spec"]["U"], f"{p['spec']['coll']}/{p['spec']['rates']}"):
          p["theta_pred"] for p in pred.values()}
    s4 = {}
    for c in ("proj/bgk", "irb/bgk"):
        a = tp[("bf16", 38, 0.08, c)] / tp[("bf16", 38, 0.02, c)]
        b = tp[("fp16", 66, 0.08, c)] / tp[("bf16", 66, 0.08, c)]
        s4[c] = {"U_ratio": a, "U_ok": abs(a / 4 - 1) <= 0.25, "eps_ratio": b, "eps_ok": abs(b * 8 - 1) <= 0.25}
    res["S4"] = s4
    L = ["# v13 square: results against notes/v13-square-prereg.md", "",
         "| format | N | U | omega | chi | coll | reps | theta_rms | theta_walk | predicted | ratio | floor theta | Y (spacings) "
         "| rms err / amp | E_ph/E | mean beta_mod (sd) |", "|" + "---|" * 16]
    for x in rows:
        L.append(f"| {x['prec']} | {x['N']} | {x['U']} | {x['om']:.4f} | {x['chi']:.3f} | {x['coll']} | {x['reps']} | "
                 f"{x['theta']:.4g} | {x['theta_walk']:.4g} | {x['pred']:.4g} | {x['ratio']:.3f} | {x['floor']:.4g} | "
                 f"{x['Y']:.3g} | {x['err']:.3g} | {x['Eph']:.2f} | {x['beta_mod_mean']:.4f} ({x['beta_mod_sd']:.4f}) |")
    L += ["", "| collision | in band | outside 2x | gm ratio | range |", "|---|---|---|---|---|"]
    for c, v in S.items():
        L.append(f"| {c} | {v['in']}/{v['n']} | {v['out_2x']} | {v['gm']:.3f} | {v['range'][0]:.3f}–{v['range'][1]:.3f} |")
    L += ["", f"S1 {'pass' if res['S1'] else 'fail'}; S2 {'pass' if res['S2'] else 'fail'}; F fired for: "
          f"{', '.join(res['F']) or 'none'}",
          "S3: " + "; ".join(f"{c} {v['in']}/{v['n']} in [0.6, 1.6] ({v['range'][0]:.2f}–{v['range'][1]:.2f})"
                             for c, v in res["S3"].items()),
          "S4: " + "; ".join(f"{c} U-ratio {v['U_ratio']:.2f} ({'ok' if v['U_ok'] else 'off'}), eps-ratio "
                             f"{v['eps_ratio']:.3f} ({'ok' if v['eps_ok'] else 'off'})" for c, v in s4.items()),
          f"core-hours (run seconds): {res['core_h']:.2f}"]
    open(os.path.join(RES, "v13s.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(RES, "v13s.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(L))


# --- driver ---------------------------------------------------------------------------------------------------------

def run(raw, njobs):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, "v13s_runs.jsonl")
    done = c13.load(path)
    todo = [j for j in specs() if c13.jkey(j) not in done]
    print(f"{len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h (measured rates)", flush=True)
    todo.sort(key=lambda j: -cost(j))
    if todo:
        w = SqLat(c13.P("W", "shear", "bf16", 2, 8, 1.9, 0.08, 1, "irb"))
        w.step(1)
        w.companion().step(1)
    import multiprocessing as mp
    with ProcessPoolExecutor(njobs, mp_context=mp.get_context("fork")) as ex, open(path, "a", encoding="utf-8") as fh:
        for fu in as_completed([ex.submit(c13.work, j) for j in todo]):
            r = fu.result()
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            fh.flush()
            print(json.dumps({k: r.get(k) for k in ("prec", "ny", "U", "coll", "rates")} | {"s": round(r["seconds"])}),
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "estimate", "smoke", "predict", "run", "compact", "analyse"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    elif a.cmd == "estimate":
        for j in specs():
            print(j["prec"], j["ny"], j["U"], j["coll"], j["rates"], j["reps"], f"{cost(j) / 3600:.2f} core-h")
        print("total", f"{sum(cost(j) for j in specs()) / 3600:.2f} core-h")
    elif a.cmd == "smoke":
        smoke(a.raw)
    elif a.cmd == "predict":
        predict(a.jobs)
    elif a.cmd == "run":
        run(a.raw, a.jobs)
    elif a.cmd == "analyse":
        analyse()
    elif a.cmd == "compact":
        rows = c13.load(os.path.join(a.raw, "v13s_runs.jsonl"))
        with gzip.open(os.path.join(RES, "v13s_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
            for k in sorted(rows):
                fh.write(json.dumps(rows[k], separators=(",", ":")) + "\n")
        print(len(rows))


if __name__ == "__main__":
    main()
