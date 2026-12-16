"""Cause of the late lock (J1c of notes/mechanism-runs.md), column shear wave, RNE, BGK, shifted storage.

    uv run python scripts/lock_cause.py --selftest
    uv run python scripts/lock_cause.py [--jobs 18] [--raw DIR]      # runs -> DIR/lock_cause.jsonl
    uv run python scripts/lock_cause.py --compact [--raw DIR]        # -> results/lock_cause.json

Kernel ``run_lc``: the BGK operation sequence of ``theory_lab.run_col`` (bit-identical with the
default switches, ``--selftest``) with the interventions

* ``quad``: 0 = as the kernel (u^2 terms rounded op by op), 1 = linear equilibrium (no u^2 terms),
  2 = u^2 terms in fp64 from the rounded c, ux, uy, one rounding of P = 3c + 4.5c^2 - 1.5u^2;
* ``pifix``: Pi-only noise (+xi, -xi, +xi, -xi on f5..f8, as ``pimode``) of *fixed absolute* std
  ``pifix`` ulp of the crest diagonal at the reference amplitude U_REF (independent of the state);
* ``demass``: after each step, subtract K_i <m> / 36 from every population (rounded), so that the
  mean mass offset left by the non-conserving rounding of the mass stays at one step's error;
* ``wide``: fp16 significand with the bf16 exponent range (no subnormal velocities; fp16 only).

Diagnostics at every amplitude sample (pairs of consecutive steps), in ulp of the crest diagonal
(2 eps max|J| / 12): g (half rms step change of Pi, Q about the replica mean), the effect of the
u^2 terms on f_eq for the current state (feq(quad=0) - feq(quad=1): rms and nonzero fraction) and
their rounding noise (feq(quad=0) - feq(quad=2)), the mean mass offset |<m>| / 36 and the rms of the
local mass deviation, and the fraction of nodes with a subnormal |u_x| (fp16).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(__file__))
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, WIDE16, _next, _round  # noqa: E402
from theory_lab import Col, _gauss  # noqa: E402
from theory_runs import nu_of, om_of  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
U_REF = 2.5e-5
SAMPLES = 100  # amplitude samples per e-fold
TINY16 = 2.0**-14
# the four J1b configurations (prec, omega, N)
CONFIGS = [("bf16", 1.5, 16), ("fp16", 1.5, 46), ("bf16", 1.9, 10), ("fp16", 1.8, 43)]


@nb.njit(inline="always")
def _eq(fi, feq, fm, K, c45, c15, quad, R_ref, st):
    """Moments and equilibrium of one node (shifted storage), the sequence of theory_lab.run_col."""
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    m = fi[0]
    for i in range(1, 9):
        m = _round(m + fi[i], fm, False, st)
    jx = fi[1]
    jx = _round(jx - fi[3], fm, False, st)
    jx = _round(jx + fi[5], fm, False, st)
    jx = _round(jx - fi[6], fm, False, st)
    jx = _round(jx - fi[7], fm, False, st)
    jx = _round(jx + fi[8], fm, False, st)
    jy = fi[2]
    jy = _round(jy - fi[4], fm, False, st)
    jy = _round(jy + fi[5], fm, False, st)
    jy = _round(jy + fi[6], fm, False, st)
    jy = _round(jy - fi[7], fm, False, st)
    jy = _round(jy - fi[8], fm, False, st)
    R = _round(R_ref + m, fm, False, st)
    drho = _round(m / 36.0, fm, False, st)
    rho = _round(R / 36.0, fm, False, st)
    ux = _round(jx / R, fm, False, st)
    uy = _round(jy / R, fm, False, st)
    b = 0.0
    if quad == 0:
        usq = _round(_round(ux * ux, fm, False, st) + _round(uy * uy, fm, False, st), fm, False, st)
        b = _round(c15 * usq, fm, False, st)
    for i in range(9):
        if cx[i] == 0:
            c = cy[i] * uy
        elif cy[i] == 0:
            c = cx[i] * ux
        else:
            c = _round(cx[i] * ux + cy[i] * uy, fm, False, st)
        if quad == 0:
            a = _round(_round(c45 * c, fm, False, st) + 3.0, fm, False, st)
            a = _round(a * c, fm, False, st)
            P = _round(a - b, fm, False, st)
        elif quad == 1:
            P = _round(3.0 * c, fm, False, st)
        else:
            P = _round(3.0 * c + c45 * c * c - c15 * (ux * ux + uy * uy), fm, False, st)
        feq[i] = _round(K[i] * _round(drho + _round(rho * P, fm, False, st), fm, False, st), fm, False, st)
    return ux


@nb.njit(cache=True, error_model="numpy")
def run_lc(f, g, nsteps, fm, K, sigma, c45, c15, quad, R_ref, st, pifix_std, demass):
    """f, g: (9, R, NY) shifted populations (fp64 holding format values); BGK."""
    nR, NY = f.shape[1], f.shape[2]
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    pat = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0)
    fi = np.empty(9)
    feq = np.empty(9)
    post = np.empty(9)
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                for i in range(9):
                    fi[i] = f[i, r, y]
                _eq(fi, feq, fm, K, c45, c15, quad, R_ref, st)
                for i in range(9):
                    nq = _round(fi[i] - feq[i], fm, False, st)
                    v = _round(_round(sigma * nq, fm, False, st) - nq, fm, False, st)
                    post[i] = _round(feq[i] + v, fm, False, st)
                if pifix_std > 0.0:
                    xi = pifix_std * _gauss(st)
                    for i in range(5, 9):
                        post[i] = _round(post[i] + pat[i] * xi, fm, False, st)
                for i in range(9):
                    g[i, r, (y + cy[i]) % NY] = post[i]
        for r in range(nR):
            if demass:
                M = 0.0
                for i in range(9):
                    for y in range(NY):
                        M += g[i, r, y]
                M /= NY * 36.0
            for i in range(9):
                for y in range(NY):
                    if demass:
                        f[i, r, y] = _round(g[i, r, y] - K[i] * M, fm, False, st)
                    else:
                        f[i, r, y] = g[i, r, y]
    return nsteps


@nb.njit(cache=True, error_model="numpy")
def eq_field(f, fm, K, c45, c15, quad, R_ref, st):
    """f_eq (9, R, NY) and u_x (R, NY) of the current state."""
    nR, NY = f.shape[1], f.shape[2]
    out = np.empty_like(f)
    ux = np.empty((nR, NY))
    fi = np.empty(9)
    feq = np.empty(9)
    for r in range(nR):
        for y in range(NY):
            for i in range(9):
                fi[i] = f[i, r, y]
            ux[r, y] = _eq(fi, feq, fm, K, c45, c15, quad, R_ref, st)
            for i in range(9):
                out[i, r, y] = feq[i]
    return out, ux


class LC(Col):
    def __init__(self, prec, n, nu, U=0.01, quad=0, pifix=0.0, demass=False, wide=False, scale=0, tag="K",
                 reps=16):
        super().__init__(prec, n, nu, U=U, tag=tag, scale=scale, reps=reps)
        self.quad, self.demass = quad, demass
        if wide:
            assert prec == "fp16"
            self.fm = WIDE16
        self.ulp_ref = 2 * self.eps * 3 * U_REF * 2.0**scale  # ulp of the crest diagonal at U_REF
        self.pifix_std = 0.5 * pifix * self.ulp_ref  # Pi = f5 - f6 + f7 - f8 gets std 2 xi = pifix ulp
        self.c45s, self.c15s = float(self.s.c45), float(self.s.c15)

    def step(self, n):
        run_lc(self.f, self.g, n, self.fm, self.K, self.sigma, self.c45s, self.c15s, self.quad, self.R_ref,
               self.st, self.pifix_std, self.demass)
        self.t += n

    def feq(self, quad):
        st = np.zeros(1, np.uint64)
        return eq_field(self.f, self.fm, self.K, self.c45s, self.c15s, quad, self.R_ref, st)


# --- jobs ---------------------------------------------------------------------------------------------------

def jobs():
    out = []
    for prec, om, n in CONFIGS:
        base = {"prec": prec, "omega": om, "n": n, "nu": nu_of(om), "scale": 10 if prec == "fp16" else 0,
                "ne": 14.0}
        V = [("base", {}, (0.000625, 0.0025, 0.01, 0.04)), ("linear", {"quad": 1}, (0.01, 0.04)),
             ("quad64", {"quad": 2}, (0.01, 0.04)), ("pifix1", {"pifix": 1.0}, (0.01,)),
             ("pifix4", {"pifix": 4.0}, (0.01,)), ("demass", {"demass": True}, (0.000625, 0.0025, 0.01, 0.04))]
        if prec == "fp16":
            V += [("wide", {"wide": True}, (0.000625, 0.0025, 0.01, 0.04)),
                  ("wide_demass", {"wide": True, "demass": True}, (0.0025, 0.01, 0.04))]
        for name, kw, Us in V:
            for U in Us:
                out.append({**base, "variant": name, "U": U, **kw})
        # late switches (U0 = 0.01): linear equilibrium from e-fold e; exact rescaling of the state by 2^-2 / 2^2
        W = [("lin@%g" % e, {"switch": "lin", "switch_ef": e}) for e in (2.0, 3.0, 4.0, 5.0)]
        W += [("x0.25@%g" % e, {"switch": "x0.25", "switch_ef": e}) for e in (2.0, 4.0)]
        W += [("x4@4", {"switch": "x4", "switch_ef": 4.0})]
        if prec == "fp16":
            W += [("wide_" + n_, {**kw, "wide": True}) for n_, kw in W if n_[0] == "x"]
        # exact-cycle check of the final state
        W += [("base_cyc", {"cycle": True}), ("linear_cyc", {"quad": 1, "cycle": True}),
              ("demass_cyc", {"demass": True, "cycle": True})]
        if prec == "fp16":
            W += [("wide_cyc", {"wide": True, "cycle": True})]
        for name, kw in W:
            out.append({**base, "variant": name, "U": 0.01, **kw})
    return out


def key(j):
    return "|".join(str(j.get(k)) for k in ("prec", "omega", "n", "U", "variant", "ne"))


# --- one row ------------------------------------------------------------------------------------------------

def _ghd_rep(d):
    d = d[np.isfinite(d).all(-1)]
    if len(d) < 2:
        return float("nan")
    return float(0.5 * np.sqrt(np.mean((d - d.mean(0)) ** 2) * len(d) / (len(d) - 1)))


def _diag(c, A0, A1):
    """Diagnostics of one step pair (A: a0, a+, a- before / after), crest-diagonal ulp of the state."""
    J1 = A1.sum(0)
    ulp = 2 * c.eps * np.abs(J1).max(-1, keepdims=True) / 12
    P0, P1 = A0[1] - A0[2], A1[1] - A1[2]
    Q0, Q1 = A0[1] + A0[2] - A0.sum(0) / 3, A1[1] + A1[2] - J1 / 3
    f0, ux = c.feq(0)
    f1, _ = c.feq(1)
    f2, _ = c.feq(2)
    u9 = ulp[None]
    d1, d2 = (f0 - f1) / u9, (f0 - f2) / u9
    m = c.f.sum(0)
    crest = np.abs(J1).max(-1) / 12
    mm = m.mean(-1)
    return [float(np.nanmedian(np.abs(mm) / 36 / crest)),                                   # drho (mean)
            float(np.nanmedian(np.sqrt(((m - mm[:, None]) ** 2).mean(-1)) / 36 / crest)),   # local mass rms
            _ghd_rep((P1 - P0) / ulp), _ghd_rep((Q1 - Q0) / ulp),
            float(np.sqrt(np.nanmean(d1**2))), float(np.mean(d1 != 0)),
            float(np.sqrt(np.nanmean(d2**2))), float(np.mean(d2 != 0)),
            float(np.mean((np.abs(ux) < TINY16) & (ux != 0))),
            float(np.nanmedian(np.abs(ux).max(-1)))]


DIAG = ("drho", "mloc", "gP", "gQ", "q_rms", "q_frac", "q64_rms", "q64_frac", "sub", "umax")


def _amom(c):
    G = c.f
    return np.stack([G[1] - G[3], G[5] - G[6], G[8] - G[7]])


def run(j):
    t0 = time.time()
    kw = {k: j[k] for k in ("quad", "pifix", "demass", "wide", "scale") if k in j}
    c = LC(j["prec"], j["n"], j["nu"], U=j["U"], **kw)
    lam = c.lam
    steps = math.ceil(j["ne"] / lam)
    every = max(2, math.ceil(1 / lam) // SAMPLES)
    ts, amps, diag = [0], [c.amp().tolist()], []
    s_sw = math.ceil(j["switch_ef"] / lam) if "switch" in j else None
    while c.t < steps:
        if s_sw is not None and c.t >= s_sw:
            if j["switch"] == "lin":
                c.quad = 1
            else:
                c.f *= 0.25 if j["switch"] == "x0.25" else 4.0
            s_sw = None
        k = min(every, steps - c.t, (s_sw - c.t) if s_sw is not None and s_sw > c.t else every)
        if k > 1:
            c.step(k - 1)
        A0 = _amom(c)
        c.step(1)
        ts.append(c.t)
        amps.append(c.amp().tolist())
        diag.append([c.t] + _diag(c, A0, _amom(c)))
    cyc = cycles(c, 4096) if j.get("cycle") else None
    r64 = ref64(j)
    return {**j, "key": key(j), "lam": lam, "r64": r64, "cyc": cyc, "steps": steps, "t": ts, "amp": amps, "diag": diag,
            "chi_h": j["nu"] * 4 * math.sin(math.pi / j["n"]) ** 2 / EPS[j["prec"]], "seconds": time.time() - t0}


def cycles(c, T):
    """Per replica: (entry step, period) of an exact cycle of the state within T further steps, or None."""
    import hashlib
    R = c.f.shape[1]
    seen, per = [{} for _ in range(R)], [None] * R
    for t in range(T + 1):
        for r in range(R):
            if per[r] is None:
                h = hashlib.md5(np.ascontiguousarray(c.f[:, r]).tobytes()).digest()
                if h in seen[r]:
                    per[r] = [seen[r][h], t - seen[r][h]]
                else:
                    seen[r][h] = t
        if all(p is not None for p in per):
            break
        c.step(1)
    return per


def ref64(j):
    c = Col("fp64", j["n"], j["nu"], U=j["U"], reps=1, tag="K", scale=j.get("scale", 0))
    steps = math.ceil(1 / c.lam)
    ts, a = [0], [c.amp()[0]]
    while c.t < steps:
        c.step(min(20, steps - c.t))
        ts.append(c.t)
        a.append(c.amp()[0])
    t, a = np.array(ts, float), np.array(a)
    sel = (c.lam * t >= 0.2) & (c.lam * t <= 1)
    return float(-np.polyfit(t[sel], np.log(a[sel]), 1)[0])


# --- reduction ----------------------------------------------------------------------------------------------

HALF = 0.5  # e-fold window of the local rate


def local_beta(t, a, lam, r64):
    """beta in windows of HALF e-fold (lam t in [k HALF, (k + 1) HALF]), per replica: (W, R)."""
    lt = lam * np.asarray(t, float)
    nw = int(math.floor(lt[-1] / HALF + 1e-9))
    out = np.full((nw, a.shape[1]), np.nan)
    for w in range(nw):
        sel = (lt >= w * HALF) & (lt <= (w + 1) * HALF)
        for r in range(a.shape[1]):
            ar = a[sel, r]
            if sel.sum() > 2 and np.all(ar > 0):
                out[w, r] = -np.polyfit(np.asarray(t, float)[sel], np.log(ar), 1)[0] / r64 - 1
            elif sel.sum() > 2:
                out[w, r] = -1.0  # sign change: no decay left in this window
    return out


def onset(b):
    """Per replica: first window w with beta < -0.5 whose mean beta over w and all later windows < -0.5."""
    on = []
    for r in range(b.shape[1]):
        x = b[:, r]
        o = None
        for w in range(1, len(x)):  # the first half e-fold carries the initial transient
            if np.isfinite(x[w]) and x[w] < -0.5 and np.nanmean(x[w:]) < -0.5:
                o = w
                break
        on.append(o)
    return on


def compact(r):
    t = np.asarray(r["t"], float)
    a = np.asarray(r["amp"], float)
    lam = r["lam"]
    ab = a.copy()  # amplitude for the local rates: the exact rescaling of x0.25@e / x4@e undone
    if r.get("switch") in ("x0.25", "x4"):
        ab[t > math.ceil(r["switch_ef"] / lam)] /= 0.25 if r["switch"] == "x0.25" else 4.0
    b = local_beta(t, ab, lam, r["r64"])
    on = onset(b)
    lt = lam * t
    ulock, eon = [], []
    for rr, w in enumerate(on):
        if w is None:
            continue
        i = int(np.argmin(np.abs(lt - w * HALF)))
        ulock.append(float(np.median(np.abs(a[max(0, i - 2):i + 3, rr]))))
        eon.append(w * HALF)
    D = np.asarray(r["diag"], float)
    dl = lam * D[:, 0]
    bins = []
    for w in range(b.shape[0]):
        sel = (dl >= w * HALF) & (dl < (w + 1) * HALF)
        bins.append({k: (float(np.nanmedian(D[sel, i + 1])) if sel.any() and np.isfinite(D[sel, i + 1]).any()
                         else None) for i, k in enumerate(DIAG)})
        bins[-1]["beta"] = float(np.nanmean(b[w])) if np.isfinite(b[w]).any() else None
        bins[-1]["locked"] = float(np.mean(b[w][np.isfinite(b[w])] < -0.5)) if np.isfinite(b[w]).any() else None
    nf = len(on)
    out = {k: v for k, v in r.items() if k not in ("t", "amp", "diag")}
    out.update({"n_lock": len(ulock), "reps": nf, "onset_ef": eon, "u_lock": ulock,
                "u_lock_med": float(np.median(ulock)) if ulock else None,
                "onset_med": float(np.median(eon)) if eon else None,
                "u_end_med": float(np.median(np.abs(a[-1]))), "bins": bins})
    return out


def _round_floats(x, sig=4):
    if isinstance(x, float):
        return float(f"{x:.{sig}g}") if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _round_floats(v, sig) for k, v in x.items()}
    if isinstance(x, list):
        return [_round_floats(v, sig) for v in x]
    return x


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            q = json.loads(line)
            done[q["key"]] = q
    return done


def selftest():
    for prec, sc in (("fp16", 10), ("bf16", 0)):
        a, b = Col(prec, 16, 0.02, tag="K", scale=sc, reps=2), LC(prec, 16, 0.02, tag="K", scale=sc, reps=2)
        a.step(300)
        b.step(300)
        assert np.array_equal(a.f, b.f), prec
        a, b = Col(prec, 16, 0.02, tag="K", scale=sc, reps=2, linear=True), LC(prec, 16, 0.02, tag="K", scale=sc,
                                                                               reps=2, quad=1)
        a.step(300)
        b.step(300)
        assert np.array_equal(a.f, b.f), prec + " linear"
        c = LC(prec, 16, 0.02, scale=sc, reps=2)
        f0, _ = c.feq(0)
        c2 = Col(prec, 16, 0.02, scale=sc, reps=2, tag="K")
        assert np.array_equal(c.f, c2.f)
        d = LC(prec, 16, 0.02, scale=sc, reps=2, demass=True)
        d.step(200)
        e = LC(prec, 16, 0.02, scale=sc, reps=2)
        e.step(200)
        md, me = np.abs(d.f.sum((0, 2))).max(), np.abs(e.f.sum((0, 2))).max()
        assert md < me, (md, me)
    print("selftest: run_lc bit-identical to theory_lab.run_col (BGK, shifted; full and linear eq); demass ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--raw", default="results")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="", help="comma list of variants")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        sys.exit()
    raw = os.path.join(args.raw, "lock_cause.jsonl")
    if args.compact:
        rows = [_round_floats(compact(q)) for q in load(raw).values()]
        json.dump(rows, open("results/lock_cause.json", "w"), separators=(",", ":"))
        print(f"{len(rows)} rows -> results/lock_cause.json")
        sys.exit()
    js = jobs()
    if args.only:
        js = [j for j in js if j["variant"] in args.only.split(",")]
    done = load(raw)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(run, j) for j in sorted(todo, key=lambda j: -j["n"])]
        for fu in as_completed(futs):
            q = fu.result()
            fh.write(json.dumps(q) + "\n")
            fh.flush()
            cq = compact(q)
            print(json.dumps({k: cq[k] for k in ("prec", "omega", "n", "U", "variant", "n_lock", "onset_med",
                                                 "u_lock_med", "u_end_med", "seconds")}), flush=True)
