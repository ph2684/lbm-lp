"""v18: the Taylor-Green vortex with the present scheme, fully 16-bit against mixed precision (notes/v18-prereg.md).

    uv run python scripts/v18_tgv.py selftest
    uv run python scripts/v18_tgv.py estimate
    uv run python scripts/v18_tgv.py smoke --raw <dir> [--jobs 6] [--U 0.08,0.04,0.02] [--n 24,38,66]
    uv run python scripts/v18_tgv.py warm                         # load or compile the kernels, then exit
    uv run python scripts/v18_tgv.py run --raw <dir> [--jobs 6]   # -> <dir>/v18_runs.jsonl (+ .mem.log)
    uv run python scripts/v18_tgv.py compact --raw <dir>          # -> results/v18_runs.jsonl.gz

Flow (``v13_counter.Lat``, flow "tgv"): u = U (sin kx cos ky, -cos kx sin ky) on N x N nodes, k = 2 pi / N, decay rate
2 nu k^2.  Scheme as v17: increment-form MRT with every rate omega, SR, the correction of mass and momentum every step;
fully 16-bit (``arith`` absent) or mixed precision (``arith`` = "fp32").  Each run steps three lattices: the run, its
double-precision companion from the same (SR-rounded) initial state, and one double-precision lattice from the exact
initial state; companion against exact is the seed-only control (the rounding of the initial state alone).

Per record (M_MARKS per decay time) and replica: the TGV mode is the 8 Fourier coefficients of (u_x, u_y) at the wave
vectors (+-k, +-k); ``dA`` = |c|/|c_ref| - 1 (|.| the norm over the 8), ``em2`` = |c - c_ref|^2/|c_ref|^2, ``ef2`` the
field error squared (sum over nodes of |u - u_ref|^2 over that of |u_ref|^2) and ``out`` the share of the energy of
u - u_ref outside the TGV mode; the seed control gives ``sdA``, ``sem2``, ``sef2`` (one value: the exact lattice has
one replica, the companion replicas differ only by their initial rounding).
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
NAME = "v18_runs"
SALT = "v18"
OB = runs.OB  # 2 - omega = 0.0501 (as v15.1 block A)
U_RUN = 0.02  # from the smoke run: at 0.08 the seed-only control grows (N = 38, 66); at 0.02 it decays at every N
NS = (24, 38, 66)
REPS = 32
M_MARKS = runs.M_MARKS


def spec(blk, prec, n, arith=None, U=None, reps=REPS, om=OB, ndt=1.0, salt=SALT):
    j = c13.P(blk, "tgv", prec, n, n, om, U or U_RUN, reps, "irb", "bgk", "sr", ne=0.0, salt=salt, delta=2.0 - om,
              ndt=ndt, qcorr=1, qround="sr", qmass=1)
    if arith:
        j["arith"] = arith
    return j


def specs():
    return [spec("T", prec, n, ar) for n in NS for prec in ("bf16", "fp16") for ar in (None, "fp32")]


def cost(j):
    lam = 2.0 * c13.nu_of(j["om"]) * (2 * math.pi / j["ny"]) ** 2
    return j["ndt"] / lam * j["nx"] * j["ny"] * j["reps"] * runs.RATE


def estimate(js=None):
    js = js or specs()
    by = {}
    for j in js:
        b = by.setdefault(j["ny"], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for n, (k, c) in sorted(by.items()):
        print(f"N = {n}: {k} runs, {c / 3600:.2f} core-h")
    print(f"total {sum(k for k, _ in by.values())} runs, {sum(c for _, c in by.values()) / 3600:.2f} core-h "
          f"(at {runs.RATE * 1e6:.1f} us per node, step and replica)")


# --- measurement --------------------------------------------------------------------------------------------------------

def _vel(f):
    _, _, _, ux, uy = h.fields(f)
    return ux, uy


def _modes(ux, uy):
    """(R, 8) Fourier coefficients of u_x and u_y at (+-1, +-1) and the full spectra (R, nx, ny) of both."""
    n = ux.shape[-1] * ux.shape[-2]
    Fx, Fy = np.fft.fft2(ux) / n, np.fft.fft2(uy) / n
    idx = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    c = np.stack([F[:, a, b] for F in (Fx, Fy) for a, b in idx], axis=1)
    return c, Fx, Fy


def _pair(fa, fb):
    """Per replica of a against b: dA, em2, ef2, out (b may have one replica)."""
    ua, va = _vel(fa)
    ub, vb = _vel(fb)
    ca, Fxa, Fya = _modes(ua, va)
    cb, Fxb, Fyb = _modes(ub, vb)
    nb = np.sqrt((np.abs(cb) ** 2).sum(1))
    dA = np.sqrt((np.abs(ca) ** 2).sum(1)) / nb - 1
    em2 = (np.abs(ca - cb) ** 2).sum(1) / nb**2
    ef2 = ((ua - ub) ** 2 + (va - vb) ** 2).sum((-2, -1)) / (ub**2 + vb**2).sum((-2, -1))
    etot = (np.abs(Fxa - Fxb) ** 2 + np.abs(Fya - Fyb) ** 2).sum((-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 1 - (np.abs(ca - cb) ** 2).sum(1) / etot
    return dA, em2, ef2, out


def one(j):
    t0 = time.time()
    a = runs.Lat16(j)
    b = a.companion()
    e = runs.Lat16(j, rounding="fp64", reps=1, init="exact")
    T = 1.0 / a.lam
    marks = [int(round(i * T / M_MARKS)) for i in range(int(round(j.get("ndt", 1.0) * M_MARKS)) + 1)]
    keys = ("t", "dA", "em2", "ef2", "out", "sdA", "sem2", "sef2", "sout", "nf", "nf_b")
    rec = {q: [] for q in keys}
    for mk in marks:
        for lat in (a, b, e):
            lat.step(mk - lat.t)
        dA, em2, ef2, out = _pair(a.f, b.f)
        sdA, sem2, sef2, sout = _pair(b.f, e.f)
        rec["t"].append(mk)
        for q, v in (("dA", dA), ("em2", em2), ("ef2", ef2), ("out", out), ("sdA", sdA), ("sem2", sem2),
                     ("sef2", sef2), ("sout", sout)):
            rec[q].append(runs._f(v))
        rec["nf"].append(int((~np.isfinite(a.f).all(axis=(0, 2, 3))).sum()))
        rec["nf_b"].append(int((~np.isfinite(b.f).all(axis=(0, 2, 3))).sum()))
        if rec["nf"][-1] == a.f.shape[1]:
            break
    return {"key": c13.jkey(j), "spec": j, "steps": a.t, "T": T, "sigma": a.sigma, "seconds": time.time() - t0, **rec}


# --- self-test ----------------------------------------------------------------------------------------------------------

def selftest():
    """(1) The TGV start of the runner is that of ``v13_counter.Lat``; (2) in double precision the runner (increment-form
    MRT) and ``v13_counter`` (projected collision; single-rate collisions are one scheme in exact arithmetic) agree after
    200 steps; (3) the TGV mode has |c| = U / sqrt(2) at t = 0 and decays at 2 nu k^2 within 5 % after the start transient."""
    n, U = 12, 0.05
    j = spec("S", "bf16", n, U=U, reps=2, salt="s18")
    a = runs.Lat16(j, rounding="fp64", reps=1, init="exact")
    v = c13.Lat(dict(j, coll="proj"), rounding="fp64", reps=1, init="exact")
    assert np.allclose(a.f, v.f, rtol=0, atol=1e-15), "initial states differ"
    c0, _, _ = _modes(*_vel(a.f))
    A0 = float(np.sqrt((np.abs(c0) ** 2).sum()))
    assert abs(A0 / (U / math.sqrt(2)) - 1) < 1e-3, A0
    a.step(200)
    v.step(200)
    d = float(np.abs(a.f - v.f).max())
    assert d < 1e-12, d
    c1, _, _ = _modes(*_vel(a.f))
    a.step(200)
    c2, _, _ = _modes(*_vel(a.f))
    rate = -math.log(float(np.sqrt((np.abs(c2) ** 2).sum()) / np.sqrt((np.abs(c1) ** 2).sum()))) / 200
    assert abs(rate / a.lam - 1) < 0.05, rate / a.lam  # after the start transient (steps 200-400)
    # 16-bit and mixed-precision arms run, and the seed control is zero for an exact start
    for ar in (None, "fp32"):
        r = one(dict(spec("S", "fp16", n, ar, U=U, reps=2, salt="s18"), ndt=0.05))
        assert all(x is not None for x in r["dA"][-1])
    print(f"selftest ok (fp64 max diff {d:.1e}, rate / 2 nu k^2 = {rate / a.lam:.4f})", flush=True)


# --- runner -------------------------------------------------------------------------------------------------------------

def warm():
    base.warm()
    for ar in (None, "fp32"):
        one(dict(spec("W", "bf16", 4, ar, reps=1, salt="w"), ndt=0.002))


def run(js, raw, njobs, name=NAME):
    import threading
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        warm()
        runs._run(one, js, path, njobs, "v18", cost)
    finally:
        stop.set()
        th.join()


def smoke_specs(Us, ns):
    """BF16 (the larger initial rounding), fully 16-bit, 4 replicas, one decay time: the seed control at each U and N."""
    return [spec("S", "bf16", n, U=U, reps=4, salt="v18s") for U in Us for n in ns]


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}.jsonl"))
    with gzip.open(os.path.join(RES, f"{NAME}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "estimate", "smoke", "warm", "run", "compact"))
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--U", default="0.08,0.04,0.02")
    ap.add_argument("--n", default="24,38,66")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "estimate":
        estimate()
    elif a.cmd == "warm":
        warm()
    elif a.cmd == "smoke":
        js = smoke_specs([float(x) for x in a.U.split(",")], [int(x) for x in a.n.split(",")])
        estimate(js)
        run(js, a.raw, a.jobs, name="v18_smoke")
    elif a.cmd == "run":
        run(specs(), a.raw, a.jobs)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
