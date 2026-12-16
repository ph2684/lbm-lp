"""v20 runs (notes/v20-prereg.md): the Reynolds stress of the roundoff noise against the mean loss (blocks M, U) and the
late seed-only energy (block S).

    uv run python scripts/v20_runs.py selftest
    uv run python scripts/v20_runs.py estimate
    uv run python scripts/v20_runs.py warm
    uv run python scripts/v20_runs.py run --raw <dir> [--jobs 6]   # -> <dir>/v20_runs.jsonl (+ .mem.log)
    uv run python scripts/v20_runs.py compact --raw <dir>          # -> results/v20_runs.jsonl.gz

Blocks M and U (``stress_one``): the run (fully 16-bit or mixed precision) and its double-precision companion from the
same SR-rounded initial state.  Every ``EVERY`` steps, per replica, with du = u(run) - u(companion), the x average
R(y) = <du_x du_y>_x split into its x-dependent part <du'_x du'_y>_x (du' = du minus its x mean) and its x-independent
part (x mean of du_x times x mean of du_y), each projected on the wave, S = (2/N) sum_y R(y) exp(-i k y), and the
companion's wave coefficient c_ref.  The amplitude equation of the wave, x averaged, gives
d(c/c_ref)/dt = -i sin(k) S / c_ref, so the stress predicts the mean loss -Re<c/c_ref - 1> after time T as
L_pred = Re[i sin(k) sum_t <S(t)/c_ref(t)>] dt (trapezoid over the samples) plus the change of the kinematic term
Re<K/c_ref>, K the projection of <d(rho) du_x>_x (u = j/rho), with no fitted constant (notes/v20-prereg.md
section 3; the factor sin k is checked by ``selftest``).  The measured dA and theta are recorded at M_MARKS marks per
decay time as in v15.1, so that L_pred and L come from the same replicas.

Block S (``seed_one``): the seed-only control of v19 (companion from the SR-rounded initial state against one lattice
from the exact initial state, both in double precision with the same constants) for ``ndt`` decay times; per mark and
replica the energy of the difference per Fourier shell n^2 = q_x^2 + q_y^2 (in units of the box wavenumber), split by
component (u_x, u_y), into x-dependent (q_x != 0) and x-independent parts, and the density difference per shell.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v15_2_runs as base  # noqa: E402  (installs the cached kernels and the lattice class)

import numpy as np  # noqa: E402

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
NAME = "v20_runs"
SALT = "v20"
EVERY = 8  # steps between stress samples
M_MARKS = runs.M_MARKS
OA = 2.0 - runs.OA  # 0.0203
OC = 0.0100
RATE64 = 0.8e-6
NMAX2 = 40  # shells n^2 <= NMAX2 recorded singly, the rest summed


def spec(blk, prec, n, delta, U, U0y, arith=None, reps=32, ndt=1.0, salt=SALT):
    kw = {"U0y": U0y} if U0y else {}
    j = c13.P(blk, "shear", prec, n, n, 2.0 - delta, U, reps, "irb", "bgk", "sr", ne=0.0, salt=salt, delta=delta,
              ndt=ndt, qcorr=1, qround="sr", qmass=1, **kw)
    if arith:
        j["arith"] = arith
    return j


def specs():
    out = []
    for ar in (None, "fp32"):
        out.append(spec("M", "bf16", 24, OA, 0.08, 0.08, ar))  # main condition (block H, Q, G)
        out.append(spec("M", "bf16", 38, OC, 0.08, 0.08, ar))  # second: the K e_f^2 law fails between the schemes
        out.append(spec("U", "bf16", 24, OC, 0.04, 0.08, ar))  # away from the divergence: U k / (2 - omega) = 1.05
    out.append(spec("S", "bf16", 24, OC, 0.08, 0.08, reps=8, ndt=6.0))
    out.append(spec("S", "bf16", 24, OA, 0.08, 0.0, reps=8, ndt=6.0))
    return out


def cost(j):
    lam = c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    if j["blk"] == "S":
        return j["ndt"] / lam * j["nx"] * j["ny"] * (j["reps"] + 1) * RATE64
    return j["ndt"] / lam * j["nx"] * j["ny"] * j["reps"] * runs.RATE * 1.25


def estimate(js=None):
    js = js or specs()
    for j in js:
        print(f"{j['blk']} {j['prec']} {j['ny']} 2-w {j['delta']:.4f} U {j['U']} U0y {j.get('U0y', 0)} "
              f"{'mix' if j.get('arith') else '16 ' if j['blk'] != 'S' else 'seed'} ndt {j['ndt']}: {cost(j) / 3600:.3f} core-h")
    print(f"total {len(js)} runs, {sum(cost(j) for j in js) / 3600:.2f} core-h")


# --- block M, U: the stress -------------------------------------------------------------------------------------------

def stress(fa, fb, k, N):
    """Per replica: the projections on the wave of the x-dependent and x-independent parts of <du_x du_y>_x."""
    _, _, _, ua, va = h.fields(fa)
    _, _, _, ub, vb = h.fields(fb)
    du, dv = ua - ub, va - vb
    mu, mv = du.mean(1, keepdims=True), dv.mean(1, keepdims=True)
    r2 = ((du - mu) * (dv - mv)).mean(1)  # (R, N): x-dependent part
    r1 = (mu * mv)[:, 0, :]  # x-independent part
    e = np.exp(-1j * k * np.arange(N))[None, :] * (2.0 / N)
    return (r2 * e).sum(-1), (r1 * e).sum(-1)


def kin(fa, fb, k, N):
    """Per replica: the projection on the wave of <d(rho) du_x>_x, d(rho) = (m_a - m_b)/36 (u = j/rho: to second order
    the velocity mode differs from the momentum mode by this correlation)."""
    ma, _, _, ua, _ = h.fields(fa)
    mb, _, _, ub, _ = h.fields(fb)
    r = ((ma - mb) / 36.0 * (ua - ub)).mean(1)
    return (r * np.exp(-1j * k * np.arange(N))[None, :] * (2.0 / N)).sum(-1)


def cref(fb, k, N):
    _, _, _, ub, _ = h.fields(fb)
    return (ub * np.exp(-1j * k * np.arange(N))[None, None, :]).sum((-2, -1)) * (2.0 / (ub.shape[1] * N))


def cpair(fa, fb, k, N):
    _, _, _, ua, _ = h.fields(fa)
    e = np.exp(-1j * k * np.arange(N))[None, None, :]
    ca = (ua * e).sum((-2, -1)) * (2.0 / (ua.shape[1] * N))
    return ca, cref(fb, k, N)


def stress_one(j):
    t0 = time.time()
    a = runs.Lat16(j)
    b = a.companion()
    N, k = a.ny, a.k
    T = 1.0 / a.lam
    nend = int(round(j["ndt"] * T))
    marks = {int(round(i * T / M_MARKS)) for i in range(int(round(j["ndt"] * M_MARKS)) + 1)}
    samples = sorted(set(range(0, nend + 1, EVERY)) | marks | {nend})
    acc2 = np.zeros(a.f.shape[1], complex)  # sum over samples (trapezoid) of S/c_ref, per replica
    acc1 = np.zeros(a.f.shape[1], complex)
    prev = None
    rec = {q: [] for q in ("t", "theta", "dA", "lp2", "lp1", "lk", "nf")}
    k0 = None
    for t in samples:
        a.step(t - a.t)
        b.step(t - b.t)
        s2, s1 = stress(a.f, b.f, k, N)
        cb = cref(b.f, k, N)
        cur = (t, s2 / cb, s1 / cb)
        if prev is not None:
            dt = t - prev[0]
            acc2 += 0.5 * dt * (prev[1] + cur[1])
            acc1 += 0.5 * dt * (prev[2] + cur[2])
        prev = cur
        if t in marks:
            ca, _ = cpair(a.f, b.f, k, N)
            rec["t"].append(t)
            rec["theta"].append(runs._f(-np.angle(ca * np.conj(cb))))
            rec["dA"].append(runs._f(np.abs(ca) / np.abs(cb) - 1))
            # predicted relative deviation of the amplitude, Re part: -Re[i sin k acc] is the predicted Re(c/c_ref - 1)
            rec["lp2"].append(runs._f(np.real(-1j * math.sin(k) * acc2)))
            rec["lp1"].append(runs._f(np.real(-1j * math.sin(k) * acc1)))
            kc = kin(a.f, b.f, k, N) / cb
            k0 = kc if k0 is None else k0
            rec["lk"].append(runs._f(np.real(-(kc - k0))))
            rec["nf"].append(int((~np.isfinite(a.f).all(axis=(0, 2, 3))).sum()))
    return {"key": c13.jkey(j), "spec": j, "steps": a.t, "T": T, "sigma": a.sigma, "seconds": time.time() - t0, **rec}


# --- block S: the late seed-only energy ---------------------------------------------------------------------------------

def shells(fa, fb):
    """Per replica: energy of the difference per shell n^2 (index 0..NMAX2, last = rest), for u_x and u_y split into
    x-dependent and x-independent parts, and of the density difference.  Sums over nodes (Parseval)."""
    ma, _, _, ua, va = h.fields(fa)
    mb, _, _, ub, vb = h.fields(fb)
    nx, N = ua.shape[1], ua.shape[2]
    qx = np.fft.fftfreq(nx, 1.0 / nx)[:, None] * (N / nx)
    qy = np.fft.fftfreq(N, 1.0 / N)[None, :]
    n2 = np.rint(qx * qx + qy * qy).astype(int)
    idx = np.minimum(n2, NMAX2 + 1)
    xdep = (qx != 0) & np.ones_like(qy, bool)
    out = {}
    for name, d in (("ux", ua - ub), ("uy", va - vb), ("rho", (ma - mb) / 36.0)):
        P = np.abs(np.fft.fft2(d)) ** 2 / (nx * N)
        for part, sel in (("2d", xdep), ("1d", ~xdep)):
            m = np.where(sel, idx, NMAX2 + 2)
            out[f"{name}_{part}"] = np.stack([np.bincount(m.ravel(), weights=P[r].ravel(), minlength=NMAX2 + 3)[:NMAX2 + 2]
                                              for r in range(P.shape[0])])
    return out


def seed_one(j):
    t0 = time.time()
    a = runs.Lat16(j)
    b = a.companion()
    x = runs.Lat16(dict(j, reps=1), rounding="fp64", init="exact")
    e = a.companion()
    e.f, e.g = x.f.copy(), np.empty_like(x.f)
    del a, x
    T = 1.0 / b.lam
    marks = [int(round(i * T / M_MARKS)) for i in range(int(round(j["ndt"] * M_MARKS)) + 1)]
    rec = {"t": [], "nf": []}
    for mk in marks:
        for lat in (b, e):
            lat.step(mk - lat.t)
        with np.errstate(all="ignore"):
            sh = shells(b.f, e.f)
        rec["t"].append(mk)
        for q, v in sh.items():
            rec.setdefault(q, []).append([[float(f"{y:.6g}") for y in row] for row in v.tolist()])
        rec["nf"].append(int((~np.isfinite(b.f).all(axis=(0, 2, 3))).sum()) + int(not np.isfinite(e.f).all()))
        if rec["nf"][-1] >= b.f.shape[1]:
            break
    return {"key": c13.jkey(j), "spec": j, "steps": b.t, "T": T, "sigma": b.sigma, "seconds": time.time() - t0, **rec}


def one(j):
    return seed_one(j) if j["blk"] == "S" else stress_one(j)


# --- self-test ----------------------------------------------------------------------------------------------------------

def selftest():
    """(1) In double precision, a small x-dependent perturbation of amplitude +-eps changes the wave coefficient over
    n steps, relative to the unperturbed run, by the time integral of -i sin(k) S / c_ref less the change of the
    kinematic term <d(rho) du_x> / c_ref (second order in eps; the odd orders cancel in the mean of +eps and -eps),
    within 8 %; (2) a stress run and a seed run return finite records."""
    n, U, eps = 16, 0.05, 2e-3
    j = spec("X", "bf16", n, OA, U, 0.04, reps=1, salt="s20")
    base_ = runs.Lat16(j, rounding="fp64", reps=1, init="exact")
    rng = np.random.default_rng(7)
    kx = 2 * math.pi / n
    X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    # x-dependent perturbation: two modes whose product has a part at (0, k)
    pu = np.cos(kx * X + 0.3) * np.sin(kx * Y) + 0.7 * np.sin(kx * X + 1.1) * np.cos(2 * kx * Y)
    pv = -np.sin(kx * X + 0.3) * np.cos(kx * Y) + 0.5 * np.cos(kx * X - 0.4) * np.sin(2 * kx * Y)
    del rng

    def perturbed(sgn):
        lat = runs.Lat16(j, rounding="fp64", reps=1, init="exact")
        _, _, _, ux, uy = h.fields(lat.f)
        rho = np.ones_like(ux)
        ux2, uy2 = ux + sgn * eps * U * pu[None], uy + sgn * eps * U * pv[None]
        lat.f = feq(rho, ux2, uy2) + (lat.f - feq(rho, ux, uy))
        return lat

    lp, lm = perturbed(+1), perturbed(-1)
    k, steps, acc = base_.k, 200, 0.0
    def rel():  # mean over +-eps of c/c_base - 1, and of the kinematic term over c_base
        cb = cref(base_.f, k, n)[0]
        r = 0.5 * (cref(lp.f, k, n)[0] + cref(lm.f, k, n)[0]) / cb - 1
        return r, 0.5 * (kin(lp.f, base_.f, k, n) + kin(lm.f, base_.f, k, n))[0] / cb

    r0, k0 = rel()
    for s in range(steps):
        cb = cref(base_.f, k, n)[0]
        s2p, s1p = stress(lp.f, base_.f, k, n)
        s2m, s1m = stress(lm.f, base_.f, k, n)
        acc += 0.5 * ((s2p + s1p) + (s2m + s1m))[0] / cb
        for x in (base_, lp, lm):
            x.step(1)
    r1, k1 = rel()
    meas = r1 - r0
    pred = -1j * math.sin(k) * acc - (k1 - k0)
    print("dynamic", -1j * math.sin(k) * acc, "kinematic", -(k1 - k0), "measured", meas)
    ratio = meas / pred
    assert abs(ratio - 1) < 0.08, ratio
    r = stress_one(dict(spec("X", "bf16", 12, OA, 0.08, 0.08, reps=2, salt="s20"), ndt=0.05))
    assert all(y is not None for y in r["lp2"][-1])
    q = seed_one(dict(spec("S", "bf16", 12, OA, 0.08, 0.0, reps=2, salt="s20"), ndt=0.1))
    assert q["nf"][-1] == 0
    print(f"selftest ok (stress-predicted change of the wave over {steps} steps: measured / predicted = "
          f"{ratio.real:.3f}{ratio.imag:+.3f}i)", flush=True)


def feq(rho, ux, uy):
    """D2Q9 equilibrium in the shifted x36 units of v13_counter (populations F = 36 f - W)."""
    W = np.array([16, 4, 4, 4, 4, 1, 1, 1, 1], float)
    cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], float)
    cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], float)
    out = []
    for i in range(9):
        cu = cx[i] * ux + cy[i] * uy
        out.append(W[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy)) - W[i])
    return np.stack(out)


# --- runner -------------------------------------------------------------------------------------------------------------

def warm():
    base.warm()
    for ar in (None, "fp32"):
        stress_one(dict(spec("W", "bf16", 4, OA, 0.08, 0.08, ar, reps=1, salt="w"), ndt=0.002))
    seed_one(dict(spec("S", "bf16", 4, OA, 0.08, 0.0, reps=1, salt="w"), ndt=0.002))


def run(js, raw, njobs, name=NAME):
    import threading
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        warm()
        runs._run(one, js, path, njobs, "v20", cost)
    finally:
        stop.set()
        th.join()


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}.jsonl"))
    with gzip.open(os.path.join(RES, f"{NAME}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "estimate", "warm", "run", "compact"))
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "estimate":
        estimate()
    elif a.cmd == "warm":
        warm()
    elif a.cmd == "run":
        run(specs(), a.raw, a.jobs)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
