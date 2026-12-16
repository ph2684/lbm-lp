"""Mechanism runs for the objections of the v6 Letter (E1, A1, J1, I1), column shear wave, RNE.

    uv run python scripts/mechanism_runs.py [--jobs 18] [--only pinoise,noise,base,series,trt,long,unshift]

Kernel: scripts/theory_lab.py (bit-identical to lbmlp.fast / D2Q9).  Every row
measures beta over lambda_64 t in [0.2, 1] (16 i.i.d. replicas, dithered
initial state) against the fp64 run, the half-difference amplitudes gP, gQ of
theory_lab.decay (medians over sampled step pairs in the same window), and
the statistics of consecutive-step series of the free parts in an *early*
window (from t = 2 / sigma_min, after the free parts have reached their
stationary level, to lambda t = 0.2) and a *mid* window (from lambda t = 0.5).
Series are reduced on the fly (``window_stats``); only the amplitude history
goes to the raw file.

Blocks (tag = seed of the initial state and of the noise stream):

* ``pinoise`` (E1, tag T): Pi-only injection (``pimode``) at the 8 points of
  theory_runs.py, a = 0.25 ... 8 ulp; same initial states as the old rows;
* ``noise`` (tag T): the old per-population injection again, with series
  (reproduces the old beta bit for bit, and resolves its g factor);
* ``base`` (tag T): the 8 points without injection (= old base rows);
* ``series`` (A1, tag M): every base row of theory_runs.py with new i.i.d.
  replicas (early-window g for the collapse);
* ``trt`` (A1/E2, tag M): TRT at four of the points, sigma_m in {sigma, 0.02,
  0.1, 0.5, 1, 1.5};
* ``long`` (J1, tag L): 10 e-folds near the threshold, chi_h / sqrt(nu) in
  {3, 4.5, 6, 9}; fp16 with populations scaled by 2^10 (subnormals only
  after ~13 e-folds), bf16 unscaled; beta and locked fraction per e-fold;
* ``longU`` (J1b, tag L): four of the long configurations, U = 0.0025, 0.01, 0.04, 12 e-folds, with the
  mean mass offset |<m>| / 36 per crest diagonal recorded per e-fold;
* ``unshift`` (I1, tag U): no DDF shift, fp16 / bf16, N = 16, 32, 64,
  omega = 1.5, 1.8, 1.9, 1.99, with the shifted run of the same tag.

Raw rows (amplitude histories) go to ``<raw>/mechanism_runs.jsonl``; compact
rows to ``results/mechanism_runs.json`` (``--compact``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402

from theory_lab import Col  # noqa: E402
from theory_runs import POINTS, jobs as theory_jobs, key, kh2, nu_of, om_of  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
AMPS = (0.25, 0.5, 1, 2, 4, 8)
TRT_POINTS = [("fp16", 64, 1.5), ("fp16", 32, 1.9), ("bf16", 32, 1.5), ("bf16", 16, 1.9)]
SAMPLES = 200  # amplitude samples per e-fold


def jobs(only):
    out = []
    for prec, n, om in POINTS:
        nu = nu_of(om)
        if "pinoise" in only:
            out += [{"block": "pinoise", "tag": "T", "prec": prec, "n": n, "nu": nu, "noise": a, "pimode": True}
                    for a in AMPS]
        if "noise" in only:
            out += [{"block": "noise", "tag": "T", "prec": prec, "n": n, "nu": nu, "noise": a} for a in AMPS]
        if "base" in only:
            out.append({"block": "base", "tag": "T", "prec": prec, "n": n, "nu": nu})
    if "series" in only:
        for j in theory_jobs({"base"}):
            out.append({"block": "series", "tag": "M", "prec": j["prec"], "n": j["n"], "nu": j["nu"]})
    if "trt" in only:
        for prec, n, om in TRT_POINTS:
            for sm in (2 - om, 0.02, 0.1, 0.5, 1.0, 1.5):
                out.append({"block": "trt", "tag": "M", "prec": prec, "n": n, "nu": nu_of(om), "sigma_m": sm})
    if "long" in only:
        sets = [("bf16", om, x) for om in (1.5, 1.8, 1.9, 1.95) for x in (3.0, 4.5, 6.0)]
        sets += [("fp16", om, x) for om in (1.5, 1.8, 1.9) for x in (3.0, 4.5, 6.0)]
        sets += [("bf16", 1.5, 9.0), ("bf16", 1.9, 9.0), ("fp16", 1.5, 9.0)]
        for prec, om, x in sets:
            nu = nu_of(om)
            k2 = x * EPS[prec] / math.sqrt(nu)  # kh^2 = 4 sin^2(pi / N)
            n = max(8, round(math.pi / math.asin(math.sqrt(k2) / 2)))
            out.append({"block": "long", "tag": "L", "prec": prec, "n": n, "nu": nu, "ne": 10.0,
                        "scale": 10 if prec == "fp16" else 0, "x_target": x})
    if "longU" in only:  # J1b: is the late lock set by the amplitude (u^2 terms) or by the mass offset?
        for prec, om, n in (("bf16", 1.5, 16), ("fp16", 1.5, 46), ("bf16", 1.9, 10), ("fp16", 1.8, 43)):
            for U in (0.0025, 0.01, 0.04):
                out.append({"block": "longU", "tag": "L", "prec": prec, "n": n, "nu": nu_of(om), "ne": 12.0,
                            "scale": 10 if prec == "fp16" else 0, "U": U})
    if "unshift" in only:
        for prec in ("fp16", "bf16"):
            for n in (16, 32, 64):
                for om in (1.5, 1.8, 1.9, 1.99):
                    for sh in (False, True):
                        out.append({"block": "unshift", "tag": "U", "prec": prec, "n": n, "nu": nu_of(om),
                                    "shift": sh})
    return out


# --- series statistics ---------------------------------------------------------------------------------------

def _detrend(X):
    """Remove a quadratic in t per (replica, node): X (L, R, N) -> residual."""
    L = X.shape[0]
    t = np.linspace(-1, 1, L)
    V = np.stack([np.ones(L), t, t * t], 1)
    c, *_ = np.linalg.lstsq(V, X.reshape(L, -1), rcond=None)
    return (X.reshape(L, -1) - V @ c).reshape(X.shape)


def _corr(x, lag, shift):
    """Pooled lag correlation of x (L, R, N) at time lag ``lag`` and node shift ``shift`` (periodic)."""
    a = x[:-lag]
    b = np.roll(x[lag:], -shift, axis=-1) if shift else x[lag:]
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


W3 = np.array([2 / 3, 1 / 6, 1 / 6])  # x-momentum equilibrium share of the levels c_y = 0, +1, -1
PV = {"Pi": np.array([0.0, 1.0, -1.0]), "Q": np.array([-1 / 3, 2 / 3, 2 / 3])}


def lin_step(a, ge, go):
    """Exact-arithmetic collide-stream of the level moments a = (a0, a+, a-) (axis -3), shear wave.

    The odd part of G_eq is K rho 3 c_x u_x = K 3 c_x J / 36, so the map is linear in a: the neq part
    n = a - w J relaxes with ge (Pi = n+ - n-, even) and go (n0 and n+ + n-, odd; ge = go for BGK);
    then a+ moves to y + 1 and a- to y - 1.  The fp64 kernel follows it to round-off."""
    J = a.sum(-3)
    n0 = a[..., 0, :, :] - W3[0] * J
    npl = a[..., 1, :, :] - W3[1] * J
    nm = a[..., 2, :, :] - W3[2] * J
    P, S = ge * (npl - nm), go * (npl + nm)
    out = np.empty_like(a)
    out[..., 0, :, :] = W3[0] * J + go * n0
    out[..., 1, :, :] = np.roll(W3[1] * J + (P + S) / 2, 1, axis=-1)
    out[..., 2, :, :] = np.roll(W3[2] * J + (S - P) / 2, -1, axis=-1)
    return out


def mq(q, ge, go):
    """Fourier symbol of lin_step at wavenumber q (a_hat' = M a_hat, numpy fft convention)."""
    Cn = np.array([[go, 0, 0], [0, (ge + go) / 2, (go - ge) / 2], [0, (go - ge) / 2, (ge + go) / 2]])
    C = np.outer(W3, np.ones(3)) + Cn @ (np.eye(3) - np.outer(W3, np.ones(3)))
    return np.diag([1, np.exp(-1j * q), np.exp(1j * q)]) @ C


def _hydro(lam):
    return int(np.argmax(lam.real - np.abs(lam.imag)))


def lin_g(Se, n, ge, go):
    """Per-node half rms step change (gP, gQ) and stationary rms (mP, mQ) of the free parts driven by
    kicks white in space and time with per-node covariance Se (3x3), from the linear model (ghost
    modes only: the hydrodynamic mode of each q is excluded).  n = number of wavenumbers."""
    ms = [m for m in range(n) if m not in (0, 1, n - 1)]
    acc = {k: [0.0, 0.0] for k in PV}
    for m in ms:
        M = mq(2 * math.pi * m / n, ge, go)
        lam, V = np.linalg.eig(M)
        gi = [j for j in range(3) if j != _hydro(lam)]
        Vi = np.linalg.inv(V)
        K = Vi @ Se @ Vi.conj().T
        X = np.zeros((3, 3), complex)
        for j in gi:
            for k in gi:
                X[j, k] = K[j, k] / (1 - lam[j] * np.conj(lam[k]))
        Xa = V @ X @ V.conj().T
        D = (M - np.eye(3)) @ Xa @ (M - np.eye(3)).conj().T + Se
        for name, p in PV.items():
            acc[name][0] += float(np.real(p @ Xa @ p))
            acc[name][1] += float(np.real(p @ D @ p))
    out = {}
    for name in PV:
        out["m" + name[0]] = math.sqrt(acc[name][0] / len(ms))
        out["g" + name[0]] = 0.5 * math.sqrt(acc[name][1] / len(ms))
    return out


def window_stats(A, U, sig, sig_m):
    """A: (L+1, 3, R, N) float32 level moments a0, a+, a- in ulp (crest diagonal) at the window start;
    U: (L+1, R) ulp(t) / ulp(start).

    * kicks e = A' - lin_step(A): the round-off of one step, exactly (rms per level, correlations,
      lag-1 in time and space);
    * per node, AR(1) with gamma = rate - 1 (rate sigma for Pi, sigma_m for Q), s = rms of the exact
      Pi (Q) kick, on the fluctuation about the replica mean: lag-1/2 autocorrelation, stationary
      variance against s^2 / (rate (2 - rate)), step-change variance against 2 s^2 / rate, g_hd = rms
      step change / 2 and m = stationary rms; g_hd_raw = the theory_lab estimator (raw series);
    * per Fourier eigenmode of lin_step (q != 0, +-k; hydrodynamic mode excluded): AR(1) with the
      complex eigenvalue lambda(q): complex lag-1 autocorrelation against lambda, variance against
      <|kick|^2> / (1 - |lambda|^2), and the correlation kz of the kick with the deterministic update
      lambda z (0 for kicks independent of the state; < 0: the round-off damps the mode further);
    * g, m predicted by the linear model from the measured kick covariance (lin_g).
    """
    ge, go = sig - 1, sig_m - 1
    A = A.astype(np.float64)
    u = U[:, None, :, None]
    n = A.shape[-1]
    e = (A[1:] - lin_step(A[:-1], ge, go)) / u[1:]
    E = e.transpose(1, 0, 2, 3).reshape(3, -1)
    Se = E @ E.T / E.shape[1]
    res = {"kick": {"rms": [float(math.sqrt(Se[i, i])) for i in range(3)],
                    "corr": (Se / np.sqrt(np.outer(np.diag(Se), np.diag(Se)))).round(4).tolist(),
                    "r1_time": [_corr(e[:, i], 1, 0) for i in range(3)],
                    "r1_space": [float((e[:, i] * np.roll(e[:, i], 1, -1)).sum() / (e[:, i] ** 2).sum())
                                 for i in range(3)]}}
    Au = A / u
    J = Au.sum(1)
    raw = {"Pi": Au[:, 1] - Au[:, 2], "Q": Au[:, 1] + Au[:, 2] - J / 3}
    nr = A.shape[2]
    for name, X in raw.items():
        rate = sig if name == "Pi" else sig_m
        k = np.tensordot(PV[name], e, axes=(0, 1))
        s2 = float(np.mean(k * k))
        # fluctuation about the replica mean: removes the slaved part and the deterministic ghost
        # transient of the equilibrium initial state (common to all replicas)
        Xf = (X - X.mean(axis=1, keepdims=True)) * math.sqrt(nr / (nr - 1))
        x = _detrend(Xf)
        d = np.diff(Xf, axis=0)
        var, vd = float(np.mean(x * x)), float(np.mean(d * d))
        res[name] = {"gamma": rate - 1, "s": math.sqrt(s2), "r1": _corr(x, 1, 0), "r2": _corr(x, 2, 0),
                     "var": var, "var_d": vd, "g_hd": 0.5 * math.sqrt(vd), "m": math.sqrt(var),
                     "g_hd_raw": 0.5 * float(np.sqrt(np.mean(np.diff(X, axis=0) ** 2))),
                     "var_ratio": var / (s2 / (rate * (2 - rate))), "vd_ratio": vd / (2 * s2 / rate),
                     "k_r1": _corr(k, 1, 0), "k_kurt": float(np.mean(k**4) / s2**2)}
    res["dJ"] = float(np.sqrt(np.mean(np.diff(J, axis=0) ** 2)))
    Ah = np.fft.fft(Au, axis=-1)
    L = A.shape[0] - 1
    dl, vr, la, kz = [], [], [], []
    for m in range(n):
        if m in (0, 1, n - 1):
            continue
        lam, V = np.linalg.eig(mq(2 * math.pi * m / n, ge, go))
        h = _hydro(lam)
        Z = np.einsum("jk,tkr->tjr", np.linalg.inv(V), Ah[:, :, :, m])
        kap = Z[1:] - lam[None, :, None] * Z[:-1]
        for j in range(3):
            if j == h or abs(lam[j]) > 1 - 5 / L:
                continue
            r1 = (Z[1:, j] * np.conj(Z[:-1, j])).sum() / (np.abs(Z[:-1, j]) ** 2).sum()
            dl.append(abs(r1 - lam[j]))
            pz = lam[j] * Z[:-1, j]  # deterministic part of the update
            kz.append(float(np.real((kap[:, j] * np.conj(pz)).sum()) /
                            math.sqrt((np.abs(kap[:, j]) ** 2).sum() * (np.abs(pz) ** 2).sum())))
            vr.append((np.abs(Z[:, j]) ** 2).mean() * (1 - abs(lam[j]) ** 2) / (np.abs(kap[:, j]) ** 2).mean())
            la.append(abs(lam[j]))
    if dl:
        res["modes"] = {"n": len(dl), "dlam_med": float(np.median(dl)), "dlam_p84": float(np.percentile(dl, 84)),
                        "var_ratio_med": float(np.median(vr)), "var_ratio_p16": float(np.percentile(vr, 16)),
                        "var_ratio_p84": float(np.percentile(vr, 84)), "lam_abs_med": float(np.median(la)),
                        "kz_med": float(np.median(kz))}
    if n > 3:
        res["lin"] = lin_g(Se, n, ge, go)
    return res


# --- one row ------------------------------------------------------------------------------------------------

def _amom(c):
    G = c.f
    return np.stack([G[1] - G[3], G[5] - G[6], G[8] - G[7]])  # a0, a+, a-


def _ghd_rep(d):
    """Half rms of a step change d (R, N) about its replica mean (finite replicas only)."""
    d = d[np.isfinite(d).all(-1)]
    if len(d) < 2:
        return float("nan")
    return float(0.5 * np.sqrt(np.mean((d - d.mean(0)) ** 2) * len(d) / (len(d) - 1)))


def windows(n, lam, sig, sig_m, steps):
    """Series windows {name: (start, length)}: early from 2 / sigma_min to lambda t = 0.2 (at least 16
    steps, ending before the mid window), mid from lambda t = 0.5 over 0.3 / lambda steps."""
    Lmax = min(4096, 2**19 // n)
    wm = math.ceil(0.5 / lam)
    tb = math.ceil(2 / min(sig, sig_m))
    te = min(max(tb + 16, math.floor(0.2 / lam)), wm - 1)
    wins = {"early": (tb, min(te - tb, Lmax)), "mid": (wm, min(Lmax, max(16, math.floor(0.3 / lam))))}
    return {k: (a, L) for k, (a, L) in wins.items() if L >= 16 and a + L <= steps}


def run(j):
    t0 = time.time()
    kw = {k: j[k] for k in ("noise", "sigma_m", "pimode", "shift", "scale", "U", "wide") if k in j}
    ne = j.get("ne", 1.0)
    c = Col(j["prec"], j["n"], j["nu"], tag=j["tag"], **kw)
    lam, sig = c.lam, c.sigma
    sig_m = j.get("sigma_m", sig)
    steps = math.ceil(ne / lam)
    every = max(2, math.ceil(1 / lam) // SAMPLES)
    samp = list(range(every, steps + 1, every))
    if samp[-1] != steps:
        samp.append(steps)
    wins = windows(j["n"], lam, sig, sig_m, steps)
    wtimes = {}
    for k, (a, L) in wins.items():
        for t in range(a, a + L + 1):
            wtimes[t] = k
    targets = sorted(set(samp) | set(wtimes))
    buf = {k: np.empty((L + 1, 3) + c.f.shape[1:], np.float32) for k, (a, L) in wins.items()}
    ubuf = {k: np.empty((L + 1, c.f.shape[1])) for k, (a, L) in wins.items()}
    ulp0 = {}
    ulp_of = lambda J: 2 * c.eps * np.abs(J).max(axis=-1, keepdims=True) / 12  # noqa: E731
    ts, amps, pairs = [0], [c.amp()], []
    m0 = c.f.sum(axis=(0, 2))
    prev = None  # (t, a-moments)
    for tt in targets:
        if prev is None or prev[0] != tt - 1:
            if c.t < tt - 1:
                c.step(tt - 1 - c.t)
            prev = (c.t, _amom(c))
        c.step(1)
        A = _amom(c)
        J1 = A.sum(0)
        ulp = ulp_of(J1)
        if tt in wtimes:
            k = wtimes[tt]
            if tt == wins[k][0]:
                ulp0[k] = ulp
            buf[k][tt - wins[k][0]] = (A / ulp0[k]).astype(np.float32)
            ubuf[k][tt - wins[k][0]] = (ulp / ulp0[k])[:, 0]
        if tt in samp:
            A0 = prev[1]
            P0, P1 = A0[1] - A0[2], A[1] - A[2]
            Q0, Q1 = A0[1] + A0[2] - A0.sum(0) / 3, A[1] + A[2] - J1 / 3
            pairs.append([tt, float(np.sqrt(np.nanmean(((P1 - P0) / 2 / ulp) ** 2))),
                          float(np.sqrt(np.nanmean(((Q1 - Q0) / 2 / ulp) ** 2))),
                          float(np.sqrt(np.nanmean(((J1 - A0.sum(0)) / ulp) ** 2))),
                          float(np.nanmedian(np.abs(c.f.sum(0).mean(-1) - (0.0 if c.shift else c.R_ref)) / 36.0
                                             / (np.abs(J1).max(-1) / 12))),
                          _ghd_rep((P1 - P0) / ulp), _ghd_rep((Q1 - Q0) / ulp)])
            ts.append(tt)
            amps.append(c.amp())
        prev = (tt, A)
    mass_drift = (c.f.sum(axis=(0, 2)) - m0) / (36.0 * j["n"]) / steps / c.eps
    stats = {}
    for k, (a, L) in wins.items():
        B = buf[k]
        ok = np.isfinite(B).all(axis=(0, 1, 3))
        if ok.sum() >= 2:
            st = window_stats(B[:, :, ok], ubuf[k][:, ok], sig, sig_m)
            st.update({"t0": a, "L": L, "lt0": a * lam, "lt1": (a + L) * lam, "reps": int(ok.sum())})
            stats[k] = st
    r64 = ref64(j)
    return {**j, "key": key(j), "omega": om_of(j["nu"]), "sigma": 2 - om_of(j["nu"]), "sigma_q": sig_m,
            "chi": j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[j["prec"]],
            "chi_h": j["nu"] * kh2(j["n"]) / EPS[j["prec"]], "lam": lam, "steps": steps, "r64": r64,
            "t": ts, "amp": np.array(amps).tolist(), "pairs": pairs, "windows": stats,
            "mass_drift": mass_drift.tolist(), "seconds": time.time() - t0}


def ref64(j):
    """fp64 decay rate over lambda t in [0.2, 1] (deterministic, one replica)."""
    c = Col("fp64", j["n"], j["nu"], reps=1, tag=j["tag"],
            **{k: j[k] for k in ("sigma_m", "shift", "scale") if k in j})
    steps = math.ceil(1 / c.lam)
    every = max(2, steps // SAMPLES)
    ts, a = [0], [c.amp()[0]]
    while c.t < steps:
        c.step(min(every, steps - c.t))
        ts.append(c.t)
        a.append(c.amp()[0])
    t, a = np.array(ts, float), np.array(a)
    sel = (c.lam * t >= 0.2) & (c.lam * t <= 1)
    return float(-np.polyfit(t[sel], np.log(a[sel]), 1)[0])


# --- reduction ----------------------------------------------------------------------------------------------

def rates(t, a, lo, hi, lam):
    t = np.asarray(t, float)
    sel = (lam * t >= lo) & (lam * t <= hi)
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if sel.sum() > 2 and np.all(np.isfinite(ar)) and np.all(ar > 0)
                   else np.nan)
    return np.array(out)


def compact(r):
    """Row without histories: beta per window, g medians, series statistics."""
    a = np.array(r["amp"], float)
    lam, r64 = r["lam"], r["r64"]
    ne = r.get("ne", 1.0)
    edges = [(0.2, 1.0)] + [(k, k + 1.0) for k in range(1, int(ne))]
    win = []
    for lo, hi in edges:
        b = rates(r["t"], a, lo, hi, lam) / r64 - 1
        f = b[np.isfinite(b)]
        sub = []  # locked fraction: quarter e-fold sub-windows with beta < -0.5
        for q in range(4):
            bq = rates(r["t"], a, lo + q * (hi - lo) / 4, lo + (q + 1) * (hi - lo) / 4, lam) / r64 - 1
            sub.append(bq)
        sub = np.array(sub)
        fin = np.isfinite(sub)
        win.append({"w": [lo, hi], "beta": float(f.mean()) if len(f) else None,
                    "se": float(f.std(ddof=1) / math.sqrt(len(f))) if len(f) > 1 else None,
                    "sd": float(f.std(ddof=1)) if len(f) > 1 else None, "finite": int(len(f)),
                    "locked": float((sub[fin] < -0.5).mean()) if fin.any() else None})
    P = np.array(r["pairs"], float)
    out = {k: v for k, v in r.items() if k not in ("t", "amp", "pairs", "mass_drift")}
    out["windows_beta"] = win
    out["beta"], out["se"], out["finite"] = win[0]["beta"], win[0]["se"], win[0]["finite"]
    for lo, hi, tag in ((0.2, 1.0, ""), (0.0, 0.2, "_pre")):
        sel = (lam * P[:, 0] >= lo) & (lam * P[:, 0] <= hi) if len(P) else []
        for i, nm in ((1, "gP"), (2, "gQ"), (3, "dJ"), (5, "gP_rep"), (6, "gQ_rep")):
            ok = len(P) and P.shape[1] > i and np.any(sel) and np.isfinite(P[sel, i]).any()
            out[nm + tag] = float(np.nanmedian(P[sel, i])) if ok else None
    if ne > 1:  # g per e-fold (about the replica mean)
        out["g_efold"] = []
        for lo, hi in edges:
            sel = (lam * P[:, 0] >= lo) & (lam * P[:, 0] <= hi)
            out["g_efold"].append(float(np.nanmedian(np.hypot(P[sel, 5], P[sel, 6]))) if sel.any() else None)
            if P.shape[1] > 4:
                out.setdefault("drho_efold", []).append(float(np.nanmedian(P[sel, 4])) if sel.any() else None)
    md = np.array(r["mass_drift"], float)
    out["mass_drift"] = float(np.nanmedian(md)) if np.isfinite(md).any() else None
    return out


def _round_floats(x, sig=5):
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
            r = json.loads(line)
            done[r["key"]] = r
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--only", default="pinoise,noise,base,series,trt,long,longU,unshift")
    ap.add_argument("--raw", default="results")
    ap.add_argument("--compact", action="store_true", help="reduce <raw>/mechanism_runs.jsonl only")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "mechanism_runs.jsonl")
    if args.compact:
        rows = [compact(r) for r in load(raw).values()]
        for r in rows:  # series statistics to 5 digits; identifying fields and beta exact
            r["windows"] = _round_floats(r["windows"])
        json.dump(rows, open("results/mechanism_runs.json", "w"), separators=(",", ":"))
        print(f"{len(rows)} rows -> results/mechanism_runs.json")
        sys.exit()
    js = jobs(set(args.only.split(",")))
    done = load(raw)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(run, j) for j in sorted(todo, key=lambda j: -j.get("ne", 1) * j["n"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            c = compact(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                              if k in ("block", "prec", "n", "omega", "noise", "sigma_m", "shift", "beta", "gP",
                                       "gQ", "gP_pre", "seconds")}), flush=True)
