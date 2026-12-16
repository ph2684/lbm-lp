"""D1Q3 probe: do the write-back, the walk and the correction of the D2Q9 paper appear in one dimension?

Registration: notes/d1q3-probe-prereg.md.  Note: notes/d1q3-probe.md.

D1Q3, c = (0, +1, -1), w = (2/3, 1/6, 1/6), periodic, N nodes.  Stored populations F_i = s (f_i - w_i) with
s = 6 * 2**10, so that W_i = s w_i = (4096, 1024, 1024) are powers of two (exact in every format); a power-of-two
factor in s is an exact change of exponent, chosen so that the populations of the small-amplitude wave lie in the
normal range of FP16.  Rounding: ``lbmlp.fast._round`` / ``_radd`` (every operation in fp64, rounded once; SR, RtN).

Collisions (same scheme in exact arithmetic):
  BGK (coll 0): F* = F^eq + (sig F^neq - F^neq), F^eq = W_i {drho + rho [(9/2 c u + 3) c u - 3/2 u^2]}, sig = fl(2-omega)
  increment (coll 1): the one nonconserved moment e = -2 F_0 + F_1 + F_2, e^eq = 3 R u^2 - m (R = s + m),
      n = e - e^eq, r = sig n - 2 n, b = r / 6, F* = F + (-2 b, b, b): the increment has zero mass and momentum
      bit for bit (-2 b exact), so only the final additions round the totals.
Mixed-precision scheme: the whole step in FP32 RtN, then each population rounded once to the 16-bit format (the store).
Correction: totals M = sum F, J = sum c F in fp64 every step, d_i = fl(W_i [dM + 3 c_i dJ] / s) added by SR.

    uv run python scripts/d1q3_probe.py dpcheck            # double precision: single harmonic over a decay time
    uv run python scripts/d1q3_probe.py time               # cost of one condition
    uv run python scripts/d1q3_probe.py cond <fmt> <N> <dw> <out.json.gz> [--kicks]   # kicks (+ every arm)
    uv run python scripts/d1q3_probe.py analyse <dir>      # -> results/d1q3_probe.json, .md
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _radd, _round  # noqa: E402

S = 6.0 * 2.0**10
W = np.array([4.0, 1.0, 1.0]) * 2.0**10
C = np.array([0, 1, -1])
CS = 1.0 / math.sqrt(3.0)
UNIT = {"bf16": 2.0**-8, "fp16": 2.0**-11}
REPS = 32
NKICK = 256
NMARK = 20
REAC = 0.2  # acoustic Reynolds number U / (nu k) of every condition (registered)
REAC_HI = 3.0  # the exploratory steepened arm inc_hi
ARMS = ("bgk", "inc", "inc_corr", "mix", "mix_corr", "inc_rtn", "inc_hi")
F64 = _FMT["fp64"]


@nb.njit(error_model="numpy", cache=True)
def _r(y, fmt, sr, st):
    """``lbmlp.fast._round`` behind a call (not inlined: keeps the compiled kernel small)."""
    return _round(y, fmt, sr, st)


@nb.njit(error_model="numpy", cache=True)
def _ra(a, b, fmt, sr, st):
    """``lbmlp.fast._radd`` behind a call."""
    return _radd(a, b, fmt, sr, st)
F32 = _FMT["fp32"]


@nb.njit(error_model="numpy", cache=True)
def _run(F, G, nsteps, fm, sr, st, s, sig, coll, sto, fs, ss, corr, M0, J0, X):
    """Advance F (3, R, N) by nsteps.  fm/sr: format and rounding of the step (sr 0 RtN, 1 SR); sto: round every
    population once to fs with ss after the step (mixed-precision store); corr: restore the totals M0, J0 (Eq. of the
    correction, fp64 sums, increment rounded to fs once, added with ss).  X[r] += J / (s N) after every step."""
    nR, N = F.shape[1], F.shape[2]
    W0, W1 = s * (2.0 / 3.0), s / 6.0
    for t in range(nsteps):
        for r in range(nR):
            for x in range(N):
                f0 = F[0, r, x]
                f1 = F[1, r, x]
                f2 = F[2, r, x]
                m = _ra(_ra(f0, f1, fm, sr, st), f2, fm, sr, st)
                j = _ra(f1, -f2, fm, sr, st)
                R = _ra(s, m, fm, sr, st)
                if coll == 1:
                    u = _r(j / R, fm, sr, st)
                    usq = _r(u * u, fm, sr, st)
                    t3 = _r(3.0 * _r(R * usq, fm, sr, st), fm, sr, st)
                    meq = _ra(t3, -m, fm, sr, st)
                    e = _ra(_ra(-2.0 * f0, f1, fm, sr, st), f2, fm, sr, st)
                    n = _ra(e, -meq, fm, sr, st)
                    rr = _ra(_r(sig * n, fm, sr, st), -2.0 * n, fm, sr, st)
                    b = _r(rr / 6.0, fm, sr, st)
                    p0 = _ra(f0, -2.0 * b, fm, sr, st)
                    p1 = _ra(f1, b, fm, sr, st)
                    p2 = _ra(f2, b, fm, sr, st)
                else:
                    drho = _r(m / s, fm, sr, st)
                    rho = _r(R / s, fm, sr, st)
                    u = _r(j / R, fm, sr, st)
                    b = _r(1.5 * _r(u * u, fm, sr, st), fm, sr, st)
                    # i = 0 (c = 0): a = 0, P = -b
                    fe0 = _r(W0 * _ra(drho, _r(rho * -b, fm, sr, st), fm, sr, st), fm, sr, st)
                    a = _r(_ra(_r(4.5 * u, fm, sr, st), 3.0, fm, sr, st) * u, fm, sr, st)
                    fe1 = _r(W1 * _ra(drho, _r(rho * _ra(a, -b, fm, sr, st), fm, sr, st), fm, sr, st),
                                 fm, sr, st)
                    a = _r(_ra(_r(4.5 * -u, fm, sr, st), 3.0, fm, sr, st) * -u, fm, sr, st)
                    fe2 = _r(W1 * _ra(drho, _r(rho * _ra(a, -b, fm, sr, st), fm, sr, st), fm, sr, st),
                                 fm, sr, st)
                    q0 = _ra(f0, -fe0, fm, sr, st)
                    q1 = _ra(f1, -fe1, fm, sr, st)
                    q2 = _ra(f2, -fe2, fm, sr, st)
                    p0 = _ra(fe0, _ra(_r(sig * q0, fm, sr, st), -q0, fm, sr, st), fm, sr, st)
                    p1 = _ra(fe1, _ra(_r(sig * q1, fm, sr, st), -q1, fm, sr, st), fm, sr, st)
                    p2 = _ra(fe2, _ra(_r(sig * q2, fm, sr, st), -q2, fm, sr, st), fm, sr, st)
                G[0, r, x] = p0
                G[1, r, (x + 1) % N] = p1
                G[2, r, (x - 1 + N) % N] = p2
        for r in range(nR):
            for x in range(N):
                for i in range(3):
                    F[i, r, x] = _r(G[i, r, x], fs, ss, st) if sto else G[i, r, x]
            if corr:
                Mt = 0.0
                Jt = 0.0
                for x in range(N):
                    Mt += F[0, r, x] + F[1, r, x] + F[2, r, x]
                    Jt += F[1, r, x] - F[2, r, x]
                dM = (M0[r] - Mt) / N
                dJ = (J0[r] - Jt) / N
                d0 = _r(W0 * (dM / s), fs, 0, st)  # sum W = s, sum W c^2 = s / 3
                d1 = _r(W1 * ((dM + 3.0 * dJ) / s), fs, 0, st)
                d2 = _r(W1 * ((dM - 3.0 * dJ) / s), fs, 0, st)
                for x in range(N):
                    F[0, r, x] = _ra(F[0, r, x], d0, fs, ss, st)
                    F[1, r, x] = _ra(F[1, r, x], d1, fs, ss, st)
                    F[2, r, x] = _ra(F[2, r, x], d2, fs, ss, st)
            Jt = 0.0
            for x in range(N):
                Jt += F[1, r, x] - F[2, r, x]
            X[r] += Jt / (s * N)
    return nsteps


@nb.njit(error_model="numpy", cache=True)
def _round_arr(A, fmt, sr, st):
    out = np.empty_like(A)
    fl = A.ravel()
    o = out.ravel()
    for i in range(fl.size):
        o[i] = _round(fl[i], fmt, sr, st)
    return out


def params(fmt, N, dw, reac=None):
    """Rounded constants and the wave of one condition.  dw = 2 - omega (given)."""
    sig = float(_round_arr(np.array([dw]), _FMT[fmt], 0, np.zeros(1, np.uint64))[0])
    om = 2.0 - sig
    nu = (1.0 / om - 0.5) / 3.0
    k = 2.0 * math.pi / N
    U = (REAC if reac is None else reac) * nu * k
    lam = nu * k * k
    T = int(round(1.0 / lam))
    return dict(sig=sig, nu=nu, k=k, U=U, lam=lam, T=T)


def wave(N, U, shift=0.0):
    """Exact populations (3, N) of the right-going linear sound wave: rho u = U cos k(x - shift), rho = 1 + rho u / c_s,
    at equilibrium; total mass and momentum excess zero."""
    x = np.arange(N) - shift
    k = 2.0 * math.pi / N
    j = U * np.cos(k * x)
    rho = 1.0 + j / CS
    u = j / rho
    w = np.array([2 / 3, 1 / 6, 1 / 6])
    f = np.empty((3, N))
    for i in range(3):
        cu = C[i] * u
        f[i] = w[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * u * u)
    return S * (f - w[:, None])


def obs(F, k):
    """Per replica: Fourier coefficients of u at k and 2k, total mass and momentum (fp64 from the stored values)."""
    N = F.shape[2]
    m = F.sum(axis=0)
    j = F[1] - F[2]
    u = j / (S + m)
    x = np.arange(N)
    c1 = (u * np.exp(-1j * k * x)).sum(axis=1) * (2.0 / N)
    c2 = (u * np.exp(-2j * k * x)).sum(axis=1) * (2.0 / N)
    return c1, c2, m.sum(axis=1), j.sum(axis=1)


def arm_cfg(arm, fmt):
    """(fm, sr, coll, sto, fs, ss, corr) of an arm."""
    f = _FMT[fmt]
    return {"bgk": (f, 1, 0, False, f, 1, False), "inc": (f, 1, 1, False, f, 1, False),
            "inc_corr": (f, 1, 1, False, f, 1, True), "mix": (F32, 0, 1, True, f, 1, False),
            "mix_corr": (F32, 0, 1, True, f, 1, True), "inc_rtn": (f, 0, 1, False, f, 0, False),
            "mixbgk": (F32, 0, 0, True, f, 1, False)}[arm]


def initial(fmt, N, U, rtn, seed):
    st = np.array([seed], np.uint64)
    if rtn:  # deterministic: replica r starts from the wave shifted by r / REPS of a grid spacing, rounded RtN
        F = np.stack([wave(N, U, r / REPS) for r in range(REPS)], axis=1)
        return _round_arr(F, _FMT[fmt], 0, st)
    F = np.repeat(wave(N, U)[:, None, :], REPS, axis=1)
    return _round_arr(F, _FMT[fmt], 1, st)


def marks(T):
    return [int(round(i * T / NMARK)) for i in range(NMARK + 1)]


def evolve(F, fmt, arm, p, seed, companion=False):
    """Run to t = T, recording obs and X at every mark.  companion: fp64 step, same constants, from the same F."""
    F = F.copy()
    G = np.empty_like(F)
    R = F.shape[1]
    st = np.array([seed], np.uint64)
    if companion:
        fm, sr, coll, sto, fs, ss, corr = F64, 0, 1, False, F64, 0, False
    else:
        fm, sr, coll, sto, fs, ss, corr = arm_cfg(arm, fmt)
    _, _, M0, J0 = obs(F, p["k"])
    X = np.zeros(R)
    rec = {"c1": [], "c2": [], "M": [], "J": [], "X": [], "t": []}
    t = 0
    for tm in marks(p["T"]):
        if tm > t:
            _run(F, G, tm - t, fm, sr, st, S, p["sig"], coll, sto, fs, ss, corr, M0, J0, X)
            t = tm
        c1, c2, M, J = obs(F, p["k"])
        rec["c1"].append(c1)
        rec["c2"].append(c2)
        rec["M"].append(M)
        rec["J"].append(J)
        rec["X"].append(X.copy())
        rec["t"].append(t)
    return {k: np.array(v) for k, v in rec.items()}, F


def kicks(fmt, N, p, arm, seed):
    """Single-step variances from states along the fp64 trajectory (replica 0 of the SR start), each rounded RtN to
    the format: D = Var(dJ) / u^2, kappa = Var(da) N / u^2 over NKICK single SR steps, and the store floor
    sum_x sum_i c_i^2 ulp(F_i)^2 / 6 / u^2, at t = 0, T/3, 2T/3, T."""
    u = UNIT[fmt]
    F0 = initial(fmt, N, p["U"], False, seed)[:, :1, :]
    times = [int(round(f * p["T"])) for f in (0, 1 / 3, 2 / 3, 1)]
    fm, sr, coll, sto, fs, ss, corr = arm_cfg(arm, fmt)
    out = {"t": times, "D": [], "kappa": [], "kth": [], "floor": []}
    Fd = F0.copy()
    G1 = np.empty_like(Fd)
    t = 0
    st = np.array([seed + 7], np.uint64)
    X1 = np.zeros(1)
    for tm in times:
        if tm > t:
            _run(Fd, G1, tm - t, F64, 0, st, S, p["sig"], 1, False, F64, 0, False, X1, X1, X1)
            t = tm
        Fr = _round_arr(Fd, _FMT[fmt], 0, st)
        c10, _, _, J0 = obs(Fr, p["k"])
        Fk = np.repeat(Fr, NKICK, axis=1)
        Gk = np.empty_like(Fk)
        Xk = np.zeros(NKICK)
        _run(Fk, Gk, 1, fm, sr, st, S, p["sig"], coll, sto, fs, ss, False, Xk, Xk, Xk)
        c1, _, _, J = obs(Fk, p["k"])
        out["D"].append(float(np.var(J - J0[0])) / u**2)
        out["kappa"].append(float(np.var(np.abs(c1) / abs(c10[0]))) * N / u**2)
        out["kth"].append(float(np.var(np.angle(c1 / c10[0]))) * N / u**2)
        a = np.maximum(np.abs(Fr[1:, 0, :]), 2.0**-14 if fmt == "fp16" else 2.0**-126)
        ulp = 2.0 ** (np.floor(np.log2(a)) + 1) * u  # spacing at |F| = 2 u 2^e
        out["floor"].append(float((ulp**2).sum() / 6.0) / u**2)
    return out


def walk_pred(kk, p, N, u):
    """Var theta(T) = (k u / (s N))^2 sum_{s=1}^T D(s) (T - s + 1)^2, D(s) log-linear between the sampled times."""
    ts = np.array(kk["t"], float)
    lD = np.log(np.array(kk["D"]))
    s = np.arange(1, p["T"] + 1)
    D = np.exp(np.interp(s, ts, lD))
    return math.sqrt((p["k"] * u / (S * N)) ** 2 * float((D * (p["T"] - s + 1.0) ** 2).sum()))


def record(rec, ref, k):
    r1 = rec["c1"] / ref["c1"]
    return {"t": ref["t"].tolist(), "theta": np.angle(r1).tolist(), "a": (np.abs(r1) - 1).tolist(),
            "kdX": (-k * (rec["X"] - ref["X"])).tolist(),
            "dM": (rec["M"] - ref["M"]).tolist(), "dJ": (rec["J"] - ref["J"]).tolist(),
            "ref_abs1": np.abs(ref["c1"][:, 0]).tolist(), "ref_h2": (np.abs(ref["c2"]) / np.abs(ref["c1"])).max(axis=1).tolist()}


def cond(fmt, N, dw, out, kicks_only=False):
    """One condition: single-step kicks of every collision, then every arm against its fp64 companion."""
    p = params(fmt, N, dw)
    phi = params(fmt, N, dw, REAC_HI)
    seed = 1000003 * N + int(round(1e4 * dw)) * 17 + (1 if fmt == "bf16" else 2)
    res = {"fmt": fmt, "N": N, "dw": dw, "p": p, "p_hi": phi, "reps": REPS, "arms": {}, "kicks": {}}
    t0 = time.time()
    for arm in ("bgk", "inc", "mix", "mixbgk"):
        res["kicks"][arm] = kicks(fmt, N, p, arm, seed + 11)
    if not kicks_only:
        res["kicks"]["inc_hi"] = kicks(fmt, N, phi, "inc", seed + 13)
        F = initial(fmt, N, p["U"], False, seed)
        ref, _ = evolve(F, fmt, None, p, seed, companion=True)
        for arm in ("bgk", "inc", "inc_corr", "mix", "mix_corr"):
            rec, _ = evolve(F, fmt, arm, p, seed + 100 + ARMS.index(arm))
            res["arms"][arm] = record(rec, ref, p["k"])
        F = initial(fmt, N, p["U"], True, seed + 5)
        ref, _ = evolve(F, fmt, None, p, seed, companion=True)
        rec, _ = evolve(F, fmt, "inc_rtn", p, seed + 200)
        res["arms"]["inc_rtn"] = record(rec, ref, p["k"])
        F = initial(fmt, N, phi["U"], False, seed + 9)
        ref, _ = evolve(F, fmt, None, phi, seed, companion=True)
        rec, _ = evolve(F, fmt, "inc", phi, seed + 300)
        res["arms"]["inc_hi"] = record(rec, ref, phi["k"])
    res["seconds"] = time.time() - t0
    with gzip.open(out, "wt") as fh:
        json.dump(res, fh)
    print(fmt, N, dw, f"{res['seconds']:.0f} s", flush=True)


def dpcheck(Ns=(32, 64, 128), dws=(0.1, 0.05, 0.02), reacs=(0.05, 0.1, 0.2, 0.5, 1.0, 3.0, 30.0)):
    """Double precision, exact start: max over t <= T of |u_2k| / |u_k| and the decay rate of |u_k| over
    0.2 <= lam t <= 1 relative to nu k^2, against the acoustic Reynolds number U / (nu k)."""
    global REAC
    rows = []
    for dw in dws:
        for N in Ns:
            for reac in reacs:
                REAC = reac
                p = params("fp16", N, dw)
                p["sig"] = dw
                p["nu"] = (1.0 / (2 - dw) - 0.5) / 3.0
                F = wave(N, p["U"])[:, None, :]
                rec, _ = evolve(F, "fp16", "inc", p, 1, companion=True)
                a1 = np.abs(rec["c1"][:, 0])
                h2 = float((np.abs(rec["c2"][:, 0]) / a1).max())
                t = rec["t"]
                sel = (t >= 0.2 * p["T"])
                rate = -np.polyfit(t[sel], np.log(a1[sel]), 1)[0] / p["lam"]
                rows.append(dict(dw=dw, N=N, reac=reac, U=p["U"], T=p["T"], h2max=h2, rate=float(rate)))
                print(f"dw={dw} N={N} U/(nu k)={reac} U={p['U']:.3g} T={p['T']} h2max={h2:.4f} rate/nu k^2={rate:.4f}",
                      flush=True)
    REAC = 0.2
    return rows


def loc_pred(kk, p, N, u):
    """Exploratory: Var theta_loc = (u^2 / N) sum_{s=1}^T kappa_theta(s), kappa_theta linear between the sampled times."""
    s = np.arange(1, p["T"] + 1)
    kt = np.interp(s, np.array(kk["t"], float), np.array(kk["kth"]))
    return math.sqrt(u * u / N * float(kt.sum()))


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def analyse(raw, outdir):
    import glob
    rows = [json.load(gzip.open(f, "rt")) for f in sorted(glob.glob(os.path.join(raw, "c_*.json.gz")))]
    key = lambda r: (r["fmt"], r["dw"], r["N"])  # noqa: E731
    rows.sort(key=key)
    out = {"R1": [], "R2": [], "R3": [], "RtN": [], "hi": [], "seconds": sum(r["seconds"] for r in rows)}
    # R1
    for r in rows:
        k = {a: {q: float(np.mean(r["kicks"][a][q])) for q in ("D", "kappa", "kth", "floor")} for a in r["kicks"]}
        e = dict(fmt=r["fmt"], dw=r["dw"], N=r["N"], kap_ratio=k["bgk"]["kappa"] / k["inc"]["kappa"],
                 D_ratio=k["bgk"]["D"] / k["inc"]["D"], Dmixbgk_floor=k["mixbgk"]["D"] / k["mixbgk"]["floor"],
                 Dinc_floor=k["inc"]["D"] / k["inc"]["floor"], Dbgk_floor=k["bgk"]["D"] / k["bgk"]["floor"],
                 kap_inc_mixbgk=k["inc"]["kappa"] / k["mixbgk"]["kappa"], D_inc_mixbgk=k["inc"]["D"] / k["mixbgk"]["D"],
                 D_bgk_mixbgk=k["bgk"]["D"] / k["mixbgk"]["D"], kap_bgk_mixbgk=k["bgk"]["kappa"] / k["mixbgk"]["kappa"],
                 d_inc=k["inc"]["D"] / (r["N"] * (S * r["p"]["U"]) ** 2),
                 kth_inc=k["inc"]["kth"], kap_inc=k["inc"]["kappa"])
        e["P1a"] = e["kap_ratio"] >= 10 and e["D_ratio"] >= 5
        e["P1b"] = 0.7 <= e["Dmixbgk_floor"] <= 1.4 and 0.7 <= e["Dinc_floor"] <= 1.4
        e["absent"] = e["kap_ratio"] < 2 and e["D_ratio"] < 2
        out["R1"].append(e)
    runs = [r for r in rows if r["arms"]]
    rng = np.random.default_rng(20261119)
    slopes = {"inc": [[], []], "inc_hi": [[], []]}
    for r in runs:
        u, N, p = UNIT[r["fmt"]], r["N"], r["p"]
        A = {a: {q: np.array(v) for q, v in r["arms"][a].items()} for a in r["arms"]}
        for arm in ("inc", "mix", "bgk"):
            th, kx = A[arm]["theta"][-1], A[arm]["kdX"][-1]
            law = walk_pred(r["kicks"][arm], p, N, u)
            loc = loc_pred(r["kicks"][arm], p, N, u)
            out["R2"].append(dict(fmt=r["fmt"], dw=r["dw"], N=N, arm=arm, theta_rms=_rms(th), kdX_rms=_rms(kx), law=law,
                                  loc=loc, r_theta=_rms(th) / law, r_kdX=_rms(kx) / law,
                                  r_two=_rms(th) / math.hypot(law, loc), corr=float(np.corrcoef(th, kx)[0, 1]),
                                  h2=float(max(A[arm]["ref_h2"])), a_rms=_rms(A[arm]["a"][-1])))
        for arm in ("inc", "inc_hi"):
            slopes[arm][0].append(A[arm]["theta"][-1])
            slopes[arm][1].append(A[arm]["kdX"][-1])
        ph = r["p_hi"]
        th, kx = A["inc_hi"]["theta"][-1], A["inc_hi"]["kdX"][-1]
        law = walk_pred(r["kicks"]["inc_hi"], ph, N, u)
        loc = loc_pred(r["kicks"]["inc_hi"], ph, N, u)
        out["hi"].append(dict(fmt=r["fmt"], dw=r["dw"], N=N, theta_rms=_rms(th), kdX_rms=_rms(kx), law=law, loc=loc,
                              r_theta=_rms(th) / law, r_kdX=_rms(kx) / law, r_two=_rms(th) / math.hypot(law, loc),
                              corr=float(np.corrcoef(th, kx)[0, 1]), h2=float(max(A["inc_hi"]["ref_h2"]))))
        # R3
        def em(arm, idx=None):
            th, a = A[arm]["theta"][-1], A[arm]["a"][-1]
            if idx is not None:
                th, a = th[idx], a[idx]
            return math.sqrt(np.mean(th**2) + np.mean(a**2))
        boots = []
        R = len(A["inc_corr"]["a"][-1])
        for _ in range(2000):
            boots.append(math.log(em("inc_corr", rng.integers(0, R, R)) / em("mix_corr", rng.integers(0, R, R))))
        out["R3"].append(dict(fmt=r["fmt"], dw=r["dw"], N=N,
                              kdX_corr_ratio=_rms(A["inc_corr"]["kdX"][-1]) / _rms(A["inc"]["kdX"][-1]),
                              theta_corr_ratio=_rms(A["inc_corr"]["theta"][-1]) / _rms(A["inc"]["theta"][-1]),
                              em_inc_corr=em("inc_corr"), em_mix_corr=em("mix_corr"), em_inc=em("inc"), em_mix=em("mix"),
                              lr=math.log(em("inc_corr") / em("mix_corr")), lr_boot=boots,
                              dJ_corr=float(np.abs(A["inc_corr"]["dJ"][-1]).max()) / u,
                              dJ_inc=float(np.abs(A["inc"]["dJ"][-1]).max()) / u))
        # RtN
        t = np.array(A["inc_rtn"]["t"], float)
        sel = t >= 0.2 * p["T"]
        ref = np.array(A["inc_rtn"]["ref_abs1"])
        lr_ref = -np.polyfit(t[sel], np.log(ref[sel]), 1)[0]
        rates = [-np.polyfit(t[sel], np.log(ref[sel] * (1 + A["inc_rtn"]["a"][sel, q])), 1)[0] / lr_ref
                 for q in range(A["inc_rtn"]["a"].shape[1])]
        a_end = A["inc_rtn"]["a"][-1]
        out["RtN"].append(dict(fmt=r["fmt"], dw=r["dw"], N=N, chi=p["lam"] / u, rate_ratio=float(np.mean(rates)),
                               a_mean=float(a_end.mean()), a_se=float(a_end.std(ddof=1) / math.sqrt(len(a_end))),
                               theta_mean=float(A["inc_rtn"]["theta"][-1].mean()),
                               a_sr_mean=float(A["inc"]["a"][-1].mean()),
                               a_sr_se=float(A["inc"]["a"][-1].std(ddof=1) / math.sqrt(len(a_end)))))
    for arm, (th, kx) in slopes.items():
        th, kx = np.concatenate(th), np.concatenate(kx)
        b = float((th * kx).sum() / (kx * kx).sum())
        res = th - b * kx
        out[f"slope_{arm}"] = dict(b=b, se=float(math.sqrt((res**2).sum() / (len(th) - 1) / (kx * kx).sum())),
                                   corr=float(np.corrcoef(th, kx)[0, 1]), n=len(th))
    # N exponents of rms kdX at dw = 0.05
    out["P2d"] = []
    for fmt in ("bf16", "fp16"):
        for arm in ("inc", "mix"):
            pts = [(e["N"], e["kdX_rms"], e["theta_rms"]) for e in out["R2"]
                   if e["fmt"] == fmt and e["arm"] == arm and abs(e["dw"] - 0.05) < 1e-9]
            Ns, kx, th = map(np.array, zip(*sorted(pts)))
            out["P2d"].append(dict(fmt=fmt, arm=arm, p_kdX=float(np.polyfit(np.log(Ns), np.log(kx), 1)[0]),
                                   p_theta=float(np.polyfit(np.log(Ns), np.log(th), 1)[0])))
    lr = np.array([e["lr"] for e in out["R3"]])
    lb = np.array([e["lr_boot"] for e in out["R3"]]).mean(axis=0)
    out["P3c"] = dict(pooled=float(np.exp(lr.mean())), lo=float(np.exp(np.percentile(lb, 2.5))),
                      hi=float(np.exp(np.percentile(lb, 97.5))))
    for e in out["R3"]:
        del e["lr_boot"]
    # verdicts
    r1, r2 = out["R1"], [e for e in out["R2"] if e["arm"] in ("inc", "mix")]
    n1a, n1b, nab = sum(e["P1a"] for e in r1), sum(e["P1b"] for e in r1), sum(e["absent"] for e in r1)
    n1 = sum(e["P1a"] and e["P1b"] for e in r1)
    n2a = sum(1 / 1.5 <= e["r_theta"] <= 1.5 for e in r2)
    n2b = sum(1 / 1.5 <= e["r_kdX"] <= 1.5 for e in r2)
    n3a = sum(e["kdX_corr_ratio"] <= 0.1 for e in out["R3"])
    n3b = sum(e["theta_corr_ratio"] <= 0.3 for e in out["R3"])
    p3c = 0.8 <= out["P3c"]["pooled"] <= 1.5
    sl = out["slope_inc_hi"]
    v = {"P1a": f"{n1a}/16", "P1b": f"{n1b}/16", "P1ab": f"{n1}/16", "absent": f"{nab}/16",
         "R1": "same form" if n1 >= 13 else ("does not appear" if nab >= 13 else "different form"),
         "P2a": f"{n2a}/20", "P2b": f"{n2b}/20", "P2c": 0.7 <= sl["b"] <= 1.3,
         "P3a": f"{n3a}/10", "P3b": f"{n3b}/10", "P3c": p3c}
    v["hi within 1.5 (exploratory)"] = f"{sum(1 / 1.5 <= e['r_theta'] <= 1.5 for e in out['hi'])}/10"
    v["R2"] = ("same form" if n2a >= 16 and n2b >= 16 else "different form" if n2b >= 16 else "does not appear")
    v["R3"] = ("same form" if n3a >= 8 and n3b >= 8 and p3c else
               "different form" if n3a >= 8 and p3c else "criteria failed: P3a %s, P3c %s" % (n3a >= 8, p3c))
    out["verdicts"] = v
    json.dump(out, open(os.path.join(outdir, "d1q3_probe.json"), "w"), indent=1)
    write_md(out, os.path.join(outdir, "d1q3_probe.md"))
    print(json.dumps(v, indent=1))


def write_md(o, path):
    f3 = lambda x: f"{x:.3g}"  # noqa: E731
    L = ["# D1Q3 probe: results", "", "Generated by `scripts/d1q3_probe.py analyse`; registration notes/d1q3-probe-prereg.md.",
         "", "## Verdicts", ""]
    L += [f"- {k}: {v}" for k, v in o["verdicts"].items()]
    L += ["", "## R1 write-back (kicks, mean over t = 0, T/3, 2T/3, T)", "",
          "| fmt | 2−ω | N | κ bgk/inc | D bgk/inc | D inc/floor | D mixbgk/floor | D bgk/mixbgk | κ inc/mixbgk | d (inc) | κ_θ inc |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {e['fmt']} | {e['dw']} | {e['N']} | {f3(e['kap_ratio'])} | {f3(e['D_ratio'])} | {f3(e['Dinc_floor'])} | "
          f"{f3(e['Dmixbgk_floor'])} | {f3(e['D_bgk_mixbgk'])} | {f3(e['kap_inc_mixbgk'])} | {f3(e['d_inc'])} | {f3(e['kth_inc'])} |"
          for e in o["R1"]]
    L += ["", "## R2 walk (at T, 32 replicas)", "",
          "| fmt | 2−ω | N | arm | θ_rms | rms kΔX | law | θ/law | kΔX/law | θ/√(law²+loc²) | corr(θ, kΔX) | max h2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {e['fmt']} | {e['dw']} | {e['N']} | {e['arm']} | {f3(e['theta_rms'])} | {f3(e['kdX_rms'])} | {f3(e['law'])} | "
          f"{f3(e['r_theta'])} | {f3(e['r_kdX'])} | {f3(e['r_two'])} | {e['corr']:.2f} | {e['h2']:.3f} |" for e in o["R2"]]
    L += ["", "Exploratory arm inc_hi (Re_ac = 3):", "",
          "| fmt | 2−ω | N | θ_rms | rms kΔX | law | θ/law | kΔX/law | θ/√(law²+loc²) | corr | max h2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {e['fmt']} | {e['dw']} | {e['N']} | {f3(e['theta_rms'])} | {f3(e['kdX_rms'])} | {f3(e['law'])} | {f3(e['r_theta'])} | "
          f"{f3(e['r_kdX'])} | {f3(e['r_two'])} | {e['corr']:.2f} | {e['h2']:.3f} |" for e in o["hi"]]
    L += ["", "Slopes of θ on kΔX through the origin (all replicas, 10 conditions): "
          + "; ".join(f"{a}: {o['slope_' + a]['b']:.3f} ± {o['slope_' + a]['se']:.3f} (corr {o['slope_' + a]['corr']:.2f}, "
                      f"n = {o['slope_' + a]['n']})" for a in ("inc", "inc_hi")), "",
          "N exponents at 2−ω = 0.05: " + "; ".join(f"{e['fmt']} {e['arm']}: kΔX {e['p_kdX']:.2f}, θ {e['p_theta']:.2f}"
                                                for e in o["P2d"]),
          "", "## R3 correction", "",
          "| fmt | 2−ω | N | kΔX corr/inc | θ corr/inc | e_m inc_corr | e_m mix_corr | ratio | e_m inc | e_m mix | max abs ΔJ/u corr, inc |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {e['fmt']} | {e['dw']} | {e['N']} | {f3(e['kdX_corr_ratio'])} | {f3(e['theta_corr_ratio'])} | {f3(e['em_inc_corr'])} | "
          f"{f3(e['em_mix_corr'])} | {f3(e['em_inc_corr'] / e['em_mix_corr'])} | {f3(e['em_inc'])} | {f3(e['em_mix'])} | "
          f"{f3(e['dJ_corr'])}, {f3(e['dJ_inc'])} |" for e in o["R3"]]
    L += ["", f"Pooled e_m(inc_corr)/e_m(mix_corr): {o['P3c']['pooled']:.3f} (95% bootstrap {o['P3c']['lo']:.3f}–{o['P3c']['hi']:.3f})",
          "", "## RtN (inc_rtn, not graded)", "",
          "| fmt | 2−ω | N | χ | rate/companion | mean â (%) ± SE | mean θ | SR mean â (%) ± SE |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {e['fmt']} | {e['dw']} | {e['N']} | {e['chi']:.3f} | {e['rate_ratio']:.3f} | {100 * e['a_mean']:.3f} ± {100 * e['a_se']:.3f} | "
          f"{e['theta_mean']:.2e} | {100 * e['a_sr_mean']:.3f} ± {100 * e['a_sr_se']:.3f} |" for e in o["RtN"]]
    L += ["", f"Wall-clock seconds summed over conditions: {o['seconds']:.0f}", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


def main():
    cmd = sys.argv[1]
    if cmd == "dpcheck":
        rows = dpcheck()
        if len(sys.argv) > 2:
            json.dump(rows, open(sys.argv[2], "w"), indent=1)
    elif cmd == "time":
        t0 = time.time()
        p = params("bf16", 32, 0.05)
        F = initial("bf16", 32, p["U"], False, 3)
        evolve(F, "bf16", "inc", p, 3)
        t1 = time.time()
        evolve(F, "bf16", "inc", p, 3)
        evolve(F, "bf16", "bgk", p, 3)
        evolve(F, "bf16", "inc", p, 3, companion=True)
        t2 = time.time()
        print(f"compile+run {t1 - t0:.1f} s; inc+bgk+companion at N=32 dw=0.05 (T={p['T']}): {t2 - t1:.2f} s")
    elif cmd == "cond":
        cond(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], kicks_only="--kicks" in sys.argv)
    elif cmd == "analyse":
        analyse(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "..", "results"))


if __name__ == "__main__":
    main()
