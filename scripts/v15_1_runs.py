"""v15.1: conditions and error measure of the comparison with the control (notes/v15.1-prereg.md).

    uv run python scripts/v15_1_runs.py estimate                       # core-hours of the design, per block
    uv run python scripts/v15_1_runs.py run [--block A,B] [--jobs 8] [--raw D]   # -> D/v15_1_runs.jsonl
    uv run python scripts/v15_1_runs.py stab [--jobs 8] [--raw D]      # block E -> D/v15_1_stab.jsonl
    uv run python scripts/v15_1_runs.py compact [--raw D]              # -> results/v15_1_runs.jsonl.gz, v15_1_stab.jsonl.gz
    V15_1_MINI=1 ...                                                   # the same design on lattices a third the size,
                                                                     # 4 replicas, files v15_1mini_* (code paths only)

Kernel and runner: ``v14_highomega.HWLat`` (``v13_square._sq``; fully 16-bit arithmetic, or with ``arith`` = "fp32"
the step in FP32 RtN and one rounding of the populations to the format; ``qcorr`` = 1 the total momentum restored
every step).  New here (``Lat16``): the initial state rounded to the format by RtN instead of SR (``start`` = "rtn"),
with an optional deterministic perturbation that depends on x (``pert``); a wave with ``mw`` wavelengths per box; the
total momentum of the correction accumulated in FP32 (``qacc``).  Every record holds the mode error and the field
error side by side, the latter split by wavenumber.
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
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.steady import dither, nearest  # noqa: E402

import v14_highomega as h  # noqa: E402
import v13_counter as c13  # noqa: E402

RES = os.path.join(ROOT, "results")
EPS = c13.EPS
MINI = bool(os.environ.get("V15_1_MINI"))
NAME = "v15_1mini" if MINI else "v15_1"
SALT = "v16mini" if MINI else "v16"  # the seeds of the records: named before the work was renamed v15.1
M_MARKS = 20  # records per decay time
OA, OB = c13.om_for(0.03, 24, "bf16"), c13.om_for(0.03, 38, "bf16")  # 2 - omega = 0.0203, 0.0501 (as v14)
if MINI:  # the small lattices are beyond the stability bound of the scheme at 0.0203
    OA = OB
REST, CROSS, ALONG = (0.0, 0.0), (0.0, 0.08), (0.08, 0.0)
CORR = (REST, CROSS, ALONG)
FLOWS = (REST, (0.0, 0.02), CROSS, (0.02, 0.0), ALONG)
RATE = 2.5e-6  # s per node, step and replica, companion included (v14 blocks U, V on the same host: 2.0-2.8e-6)
_MINI_N = {24: 8, 38: 12, 48: 16, 66: 22, 96: 32}


# --- runner -----------------------------------------------------------------------------------------------------------

@nb.njit
def _tot32_seq(f):
    """Total momentum (x, y) per replica accumulated in FP32, node after node and population after population."""
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    jx, jy = np.zeros(nR, np.float32), np.zeros(nR, np.float32)
    for r in range(nR):
        ax, ay = np.float32(0.0), np.float32(0.0)
        for x in range(NX):
            for y in range(NY):
                for i in range(1, 9):
                    v = np.float32(f[i, r, x, y])
                    if cx[i] == 1:
                        ax = np.float32(ax + v)
                    elif cx[i] == -1:
                        ax = np.float32(ax - v)
                    if cy[i] == 1:
                        ay = np.float32(ay + v)
                    elif cy[i] == -1:
                        ay = np.float32(ay - v)
        jx[r], jy[r] = ax, ay
    return jx, jy


def _tot32_pair(f):
    """The same totals with the momentum of each node formed in FP32 and summed by numpy's pairwise FP32 sum."""
    g = f.astype(np.float32)
    jx = g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
    jy = g[2] - g[4] + g[5] + g[6] - g[7] - g[8]
    R = f.shape[1]
    return jx.reshape(R, -1).sum(1, dtype=np.float32), jy.reshape(R, -1).sum(1, dtype=np.float32)


class Lat16(h.HWLat):
    """``HWLat`` with: ``start`` = "rtn" (the exact initial state rounded to the format by RtN; default: every node
    dithered by SR, as v13/v14); ``ysh`` (replica r starts from the wave shifted by r / R of a spacing along y);
    ``pert`` = e (adds u' = -e U cos(k_b x) sin(k_b y), v' = e U sin(k_b x) cos(k_b y), k_b = 2 pi / N, before the
    rounding); ``mw`` = m (the wave has m wavelengths per box, k = 2 pi m / N_y); ``qacc`` = "seq" or "pair" (the
    correction every step with the total momentum, its initial value and the defect per node in FP32)."""

    NEW = ("start", "ysh", "pert", "mw")

    def __init__(self, j, rounding=None, reps=None, init="dither"):
        new = j.get("start") == "rtn" or j.get("ysh") or j.get("pert") or j.get("mw", 1) != 1
        base = {k: v for k, v in j.items() if k not in self.NEW}
        if new:
            base["salt"] = "|".join([str(j.get("salt", ""))] + [f"{k}={j[k]!r}" for k in self.NEW if k in j])
        super().__init__(base, rounding, reps, init)
        self.j = j
        if not new:
            return
        R, nx, ny, U = self.f.shape[1], self.nx, self.ny, self.U
        mw, ep = j.get("mw", 1), j.get("pert", 0.0)
        self.k = 2 * math.pi * mw / ny
        self.lam = self.nu * self.k**2
        X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        Ys = Y[None] + ((np.arange(R) / R)[:, None, None] if j.get("ysh") else np.zeros((R, 1, 1)))
        kbx, kby = 2 * math.pi / nx, 2 * math.pi / ny
        ux = U * np.sin(self.k * Ys) + j.get("U0x", 0.0) - ep * U * np.cos(kbx * X) * np.sin(kby * Y)
        uy = 0.0 * ux + j.get("U0y", 0.0) + ep * U * np.sin(kbx * X) * np.cos(kby * Y)
        ex = D2Q9(Config("fp64", True, "sigma", "int36", 0), self.nu, np.ones((R, nx, ny)), ux, uy).f.astype(np.float64)
        if init != "dither" or self.prec == "fp64":
            f = ex
        elif j.get("start") == "rtn":
            f = nearest(ex, self.prec)
        else:
            f = dither(ex, self.prec, self.seed)
        self.f = np.ascontiguousarray(f.reshape(9, R, nx, ny))

    def step(self, n):
        acc = self.j.get("qacc")
        if not acc or self.rounding == "fp64" or n <= 0:
            return super().step(n)
        tot = _tot32_seq if acc == "seq" else _tot32_pair
        if not hasattr(self, "J0"):
            self.J0 = tot(self.f)
        nn = np.float32(self.nx * self.ny)
        qs = {"sr": 1, "rne": 0}[self.j["qround"]]
        for _ in range(n):
            self.kernel(self.f, 1, self.fm, self.sr, self.st)
            self.t += 1
            jx, jy = tot(self.f)
            djx = ((self.J0[0] - jx).astype(np.float32) / nn).astype(np.float64)
            djy = ((self.J0[1] - jy).astype(np.float32) / nn).astype(np.float64)
            h._mom_correct(self.f, djx, djy, self.K, self.fm, qs, self.st)


def _f(x, d=6):
    return c13._f(x, d)


def one(j):
    """The arm and its fp64 companion from the same initial state for ``ndt`` decay times; M_MARKS records per decay
    time.  Per replica: phase and relative modulus error of the Fourier coefficient of u_x at the wavenumber of the
    wave (against the companion); differences of the total momentum and mass (eps); the energy of the velocity
    difference over the energy of the companion's wave, in total (``erel``) and split into the uniform part
    (``ek0``), the wave mode (``ewave``), the modes below the wave (``elow``, 0 < |q| < k), the other modes at |q| = k
    (``eshell``) and above (``ehigh``), and the part that depends on x (``e2d``; ``e2d_b`` the companion's own);
    the variance of the density difference (``erho``); the variance over the columns x of the phase of the wave
    (``deph``) and the mean over the columns of the modulus, relative to the companion, less one (``colmod``)."""
    t0 = time.time()
    a = Lat16(j)
    b = a.companion()
    eps = EPS[j["prec"]]
    nx, N, k, mw = a.nx, a.ny, a.k, j.get("mw", 1)
    T = 1.0 / a.lam
    marks = [int(round(i * T / M_MARKS)) for i in range(int(round(j.get("ndt", 1.0) * M_MARKS)) + 1)]
    keys = ("t", "theta", "dA", "dM", "dJx", "dJy", "erel", "ek0", "ewave", "elow", "eshell", "ehigh", "e2d", "e2d_b",
            "erho", "deph", "colmod", "nf", "nf_b")
    rec = {q: [] for q in keys}
    e = np.exp(-1j * k * np.arange(N))[None, None, :]
    ix = np.fft.fftfreq(nx, 1.0 / nx)[:, None] * (N / nx)
    iy = np.fft.fftfreq(N, 1.0 / N)[None, :]
    n2 = np.rint(ix * ix + iy * iy)
    low, shell, high = (n2 > 0) & (n2 < mw * mw), n2 == mw * mw, n2 > mw * mw
    for mk in marks:
        a.step(mk - a.t)
        b.step(mk - b.t)
        ma, jxa, jya, ua, va = h.fields(a.f)
        mb, jxb, jyb, ub, vb = h.fields(b.f)
        cxa = (ua * e).sum(-1) * (2.0 / N)  # per column x
        ca, cb = cxa.mean(-1), (ub * e).sum((-2, -1)) * (2.0 / (nx * N))
        sig = np.abs(cb) ** 2 / 2
        Fx = np.fft.fft2(ua - ub) / (nx * N)
        Fy = np.fft.fft2(va - vb) / (nx * N)
        Pq = np.abs(Fx) ** 2 + np.abs(Fy) ** 2
        wave = np.abs(Fx[:, 0, mw]) ** 2 + np.abs(Fx[:, 0, -mw]) ** 2
        r = rec
        r["t"].append(mk)
        r["theta"].append(_f(-np.angle(ca * np.conj(cb))))
        r["dA"].append(_f(np.abs(ca) / np.abs(cb) - 1))
        r["dM"].append(_f((ma.sum((-2, -1)) - mb.sum((-2, -1))) / eps))
        r["dJx"].append(_f((jxa.sum((-2, -1)) - jxb.sum((-2, -1))) / eps))
        r["dJy"].append(_f((jya.sum((-2, -1)) - jyb.sum((-2, -1))) / eps))
        r["erel"].append(_f(Pq.sum((-2, -1)) / sig))
        r["ek0"].append(_f(Pq[:, 0, 0] / sig))
        r["ewave"].append(_f(wave / sig))
        r["elow"].append(_f(Pq[:, low].sum(-1) / sig))
        r["eshell"].append(_f((Pq[:, shell].sum(-1) - wave) / sig))
        r["ehigh"].append(_f(Pq[:, high].sum(-1) / sig))
        r["e2d"].append(_f(Pq[:, 1:, :].sum((-2, -1)) / sig))
        r["e2d_b"].append(_f(((ub - ub.mean(1, keepdims=True)) ** 2 + (vb - vb.mean(1, keepdims=True)) ** 2)
                             .mean((-2, -1)) / sig))
        r["erho"].append(_f((((ma - mb) / 36.0) ** 2).mean((-2, -1))))
        r["deph"].append(_f((np.angle(cxa * np.conj(ca)[:, None]) ** 2).mean(-1)))
        r["colmod"].append(_f(np.abs(cxa).mean(-1) / np.abs(cb) - 1))
        r["nf"].append(int((~np.isfinite(a.f).all(axis=(0, 2, 3))).sum()))
        r["nf_b"].append(int((~np.isfinite(b.f).all(axis=(0, 2, 3))).sum()))
        if r["nf"][-1] == a.f.shape[1]:
            break
    return {"key": c13.jkey(j), "spec": j, "steps": a.t, "T": T, "sigma": a.sigma, "seconds": time.time() - t0, **rec}


def stab_one(j):
    """Block E: the scheme in double precision from the SR-dithered state of the format, ``nta`` flow-through times
    N / U; every half flow-through time the energy of the part of the velocity that depends on x over U^2 / 2 and the
    modulus of the wave over U.  Stops when non-finite or when that energy exceeds 100."""
    t0 = time.time()
    a = Lat16(j, rounding="fp64", init="dither")
    N, U = a.ny, a.U
    Ta = N / U
    e = np.exp(-1j * a.k * np.arange(N))[None, None, :]
    ts, e2d, amp, stopped = [], [], [], None
    for i in range(int(round(2 * j["nta"])) + 1):
        mk = int(round(0.5 * i * Ta))
        a.step(mk - a.t)
        _, _, _, u, v = h.fields(a.f)
        with np.errstate(all="ignore"):
            x = ((u - u.mean(1, keepdims=True)) ** 2 + (v - v.mean(1, keepdims=True)) ** 2).mean((-2, -1)) / (U * U / 2)
            c = np.abs((u * e).sum((-2, -1)) * (2.0 / (a.nx * N))) / U
        ts.append(mk)
        e2d.append(_f(x))
        amp.append(_f(c))
        if not np.isfinite(x).all() or (x > 100).any():
            stopped = mk
            break
    return {"key": c13.jkey(j), "spec": j, "Ta": Ta, "lam": a.lam, "sigma": a.sigma, "t": ts, "e2d": e2d, "amp": amp,
            "stopped": stopped, "seconds": time.time() - t0}


# --- design -----------------------------------------------------------------------------------------------------------

def _n(n):
    return _MINI_N[n] if MINI else n


def _add(out, blk, prec, n, om, fl, coll, rnd, reps, U=0.08, nx=None, **kw):
    kw = {k: v for k, v in kw.items() if v is not None}
    if fl[0]:
        kw["U0x"] = fl[0]
    if fl[1]:
        kw["U0y"] = fl[1]
    n = _n(n)
    out.append(c13.P(blk, "shear", prec, nx or n, n, om, U, 4 if MINI else reps, coll, "bgk", rnd, ne=0.0, salt=SALT,
                     delta=2.0 - om, ndt=1.0, **kw))


def specs():
    out = []
    # A: lattice size; corrected SR arms, fully 16-bit and control, the same collision (irb), 2 - omega = 0.0501
    for n, reps in ((24, 32), (38, 32), (66, 16), (96, 8)):
        for prec in ("bf16", "fp16"):
            for fl in CORR:
                if any(fl) and (n == 96 or (n == 66 and prec == "fp16")):
                    continue
                _add(out, "A", prec, n, OB, fl, "irb", "sr", reps, qcorr=1, qround="sr")
                if n < 96:
                    _add(out, "A", prec, n, OB, fl, "irb", "sr", reps, arith="fp32", qcorr=1, qround="sr")
    # B: the mean amplitude; corrected SR arms, 2 - omega = 0.0203
    for prec, n, U, fls in (("bf16", 24, 0.08, (REST, CROSS)), ("bf16", 38, 0.08, (REST, CROSS)),
                            ("fp16", 24, 0.08, (CROSS,)), ("bf16", 24, 0.04, ((0.0, 0.04),))):
        for fl in fls:
            for coll, arith in (("irb", None), ("proj", None), ("irb", "fp32")):
                _add(out, "B", prec, n, OA, fl, coll, "sr", 32, U=U, arith=arith, qcorr=1, qround="sr")
    # C: round-to-nearest, fully 16-bit, irb
    lats = (("bf16", 38, OB), ("fp16", 38, OB), ("bf16", 24, OA))
    for prec, n, om in lats:  # C1: deterministic start, no dependence on x: the 1 x N_y lattice
        for fl in FLOWS:
            _add(out, "C1", prec, n, om, fl, "irb", "rne", 32, nx=1, start="rtn", ysh=1)
            if fl in CORR:
                _add(out, "C1", prec, n, om, fl, "irb", "rne", 32, nx=1, start="rtn", ysh=1, qcorr=1, qround="rne")
    for fl in (REST, CROSS):  # ... and the same on N x N: must stay independent of x and equal the 1 x N_y run
        _add(out, "C1", "bf16", 24, OA, fl, "irb", "rne", 32, start="rtn", ysh=1)
    for prec, n, om in lats:  # C2: deterministic start with a perturbation that depends on x
        for fl in (REST, CROSS):
            _add(out, "C2", prec, n, om, fl, "irb", "rne", 8, start="rtn", ysh=1, pert=0.01)
    for prec, n, om in lats:  # C3: with the correction (SR-dithered start, as the RtN arms of v14 block V)
        for fl in CORR:
            _add(out, "C3", prec, n, om, fl, "irb", "rne", 32, ysh=1, qcorr=1, qround="rne")
    for n, reps in ((24, 32), (66, 8)):  # C4: lattice size (38 x 38: v14 block V and C3)
        for prec in ("bf16", "fp16"):
            _add(out, "C4", prec, n, OB, REST, "irb", "rne", reps, ysh=1)
            _add(out, "C4", prec, n, OB, CROSS, "irb", "rne", reps, ysh=1)
            _add(out, "C4", prec, n, OB, CROSS, "irb", "rne", reps, ysh=1, qcorr=1, qround="rne")
    # D1: m wavelengths per box at 24 nodes per wavelength (m = 1 corrected is the arm of block A)
    for n, m, reps in ((24, 1, 32), (48, 2, 32), (96, 4, 16)):
        _add(out, "D1", "bf16", n, OB, REST, "irb", "sr", reps, mw=m if m > 1 else None)
        if m > 1:
            _add(out, "D1", "bf16", n, OB, REST, "irb", "sr", reps, mw=m, qcorr=1, qround="sr")
    # D2: the total momentum of the correction accumulated in FP32
    for prec in ("bf16", "fp16"):
        for acc in ("seq", "pair"):
            _add(out, "D2", prec, 38, OB, CROSS, "irb", "sr", 32, qcorr=1, qround="sr", qacc=acc)
    return out


F_RE = 1.0  # block F: Reynolds number U / (nu k) of the wave, below the threshold 2^(1/2) of its instability


def multi_specs():
    """Block F (registered after blocks A-E): m wavelengths per box at 24 nodes per wavelength, U = F_RE nu k."""
    out = []
    U = F_RE * c13.nu_of(OB) * 2 * math.pi / _n(24)
    for prec in ("bf16", "fp16"):
        for n, m, reps in ((24, 1, 32), (48, 2, 32), (96, 4, 16)):
            for q in (None, 1):
                _add(out, "F", prec, n, OB, REST, "irb", "sr", reps, U=U, mw=m if m > 1 else None, qcorr=q,
                     qround="sr" if q else None)
    return out


E_DELTAS = (2.0 - OA, 0.0140, 0.0100, 0.0080, 0.0060)


def stab_specs():
    out = []

    def add(n, delta, fl, nta):
        kw = ({"U0x": fl[0]} if fl[0] else {}) | ({"U0y": fl[1]} if fl[1] else {})
        out.append(c13.P("E", "shear", "bf16", _n(n), _n(n), 2.0 - delta, 0.08, 2, "std", "bgk", "sr", ne=0.0, salt=SALT,
                         delta=delta, nta=3 if MINI else nta, **kw))

    for fl in CORR:
        for d in E_DELTAS:
            add(24, d, fl, 100)
        for d in (2.0 - OA, 2.0 - OB):
            add(38, d, fl, 60)
    return out


def cost(j):
    lam = c13.nu_of(j["om"]) * (2 * math.pi * j.get("mw", 1) / j["ny"]) ** 2
    return j.get("ndt", 1.0) / lam * j["nx"] * j["ny"] * j["reps"] * RATE


def estimate():
    by = {}
    for j in specs():
        b = by.setdefault(j["blk"][0], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"block {k}: {n} runs, {c / 3600:.2f} core-h")
    es = sum(j["nta"] * j["ny"] / j["U"] * j["nx"] * j["ny"] * j["reps"] * 0.8e-6 for j in stab_specs())
    print(f"block E: {len(stab_specs())} runs, {es / 3600:.2f} core-h (fp64 only)")
    print(f"total: {(sum(c for _, c in by.values()) + es) / 3600:.2f} core-h at {RATE * 1e6:.1f} us per node-step-replica")


def _run(fn, js, path, njobs, label, costf):
    done = c13.load(path)
    todo = sorted((j for j in js if c13.jkey(j) not in done), key=lambda j: -costf(j))
    print(f"{len(js)} runs, {len(todo)} to run, {sum(costf(j) for j in todo) / 3600:.2f} core-h", flush=True)
    h._pool(fn, todo, path, njobs, label)


def compact(raw):
    for nm in ("runs", "stab", "multi"):
        src = os.path.join(raw, f"{NAME}_{nm}.jsonl")
        if not os.path.exists(src):
            continue
        rows = c13.load(src)
        with gzip.open(os.path.join(RES, f"{NAME}_{nm}.jsonl.gz"), "wt", encoding="utf-8") as fh:
            for key in sorted(rows):
                fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
        print(nm, len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "run", "stab", "multi", "compact"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--raw", default=os.path.join(ROOT, "raw"))
    ap.add_argument("--block", default="")
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        js = [j for j in specs() if not a.block or j["blk"][0] in a.block.split(",")]
        _run(one, js, os.path.join(a.raw, f"{NAME}_runs.jsonl"), a.jobs, "run", cost)
    elif a.cmd == "stab":
        os.makedirs(a.raw, exist_ok=True)
        _run(stab_one, stab_specs(), os.path.join(a.raw, f"{NAME}_stab.jsonl"), a.jobs, "stab",
             lambda j: j["nta"] * j["ny"] ** 3)
    elif a.cmd == "multi":
        os.makedirs(a.raw, exist_ok=True)
        _run(one, multi_specs(), os.path.join(a.raw, f"{NAME}_multi.jsonl"), a.jobs, "multi", cost)
    elif a.cmd == "compact":
        compact(a.raw)


if __name__ == "__main__":
    main()
