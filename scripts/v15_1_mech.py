"""v15.1 blocks G, H, M (notes/v15.1-prereg.md, section 9): where the mean amplitude deficit of the fully 16-bit SR
scheme in BF16 comes from, how it scales, and the total mass in the correction.

    uv run python scripts/v15_1_mech.py estimate
    uv run python scripts/v15_1_mech.py selftest
    uv run python scripts/v15_1_mech.py run --jobs 8 --raw <dir>     # -> <dir>/v15_1_mech.jsonl
    uv run python scripts/v15_1_mech.py compact --raw <dir>          # -> results/v15_1_mech.jsonl.gz
    V15_1_MINI=1 ...                                                 # small lattices, 4 replicas: code paths only

New keys of a run, on top of those of scripts/v15_1_runs.py (records as there):

``gm``    bit mask of the operation groups of the increment-form MRT collision that are rounded to the 16-bit format
          with the rounding of the run; the others are rounded to FP32 by RtN.  1 SUM (the sums that form the density,
          the momentum and the six non-conserved moments), 2 EQ (density, velocity and the equilibrium moments),
          4 NEQ (moment minus equilibrium moment), 8 REL (the relaxation product, its sum and the division by the
          norm), 16 BACK (the sums of the back-transform), 32 FIN (the final addition to the stored population).
          Absent: the kernel of the registered blocks (all groups).
``pb``    significand bits p of a format with the exponent range of BF16 (unit roundoff 2^-p); the constant
          fl(2 - omega) is rounded to it, and the initial state is the exact state rounded to it by SR.
``qmass`` 1: the correction every step restores the total mass as well as the total momentum (double-precision sums):
          d_i = fl(W_i (c_i . dJ / 12 + dM / 36)), added with the rounding of ``qround``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _fmt, _radd, _round  # noqa: E402

import v11_controls as vc  # noqa: E402
import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
MINI = runs.MINI
NAME = "v15_1mini_mech" if MINI else "v15_1_mech"
F32 = _FMT["fp32"]
SUM, EQ, NEQ, REL, BACK, FIN = 1, 2, 4, 8, 16, 32
GROUPS = (("SUM", SUM), ("EQ", EQ), ("NEQ", NEQ), ("REL", REL), ("BACK", BACK))
REPS = 64


def pfmt(p):
    return _fmt(p, _FMT["bf16"][1], _FMT["bf16"][2])


@nb.njit(inline="always")
def _rg(y, on, fm, sr, f32, st):
    return _round(y, fm, sr, st) if on else _round(y, f32, 0, st)


@nb.njit(inline="always")
def _rag(a, b, on, fm, sr, f32, st):
    return _radd(a, b, fm, sr, st) if on else _radd(a, b, f32, 0, st)


@nb.njit(error_model="numpy")
def _sqm(f, g, nsteps, fm, sr, st, sigma, M, NM, gm, f32):
    """The increment-form MRT branch (every rate omega) of ``v13_square._sq`` with one switch per operation group."""
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    osum, oeq, oneq, orel, obk, ofin = gm & 1, (gm >> 1) & 1, (gm >> 2) & 1, (gm >> 3) & 1, (gm >> 4) & 1, (gm >> 5) & 1
    fi = np.empty(9)
    mom = np.empty(9)
    meq = np.empty(9)
    bk = np.empty(9)
    for t in range(nsteps):
        for r in range(nR):
            for x in range(NX):
                for y in range(NY):
                    for i in range(9):
                        fi[i] = f[i, r, x, y]
                    m = fi[0]
                    for i in range(1, 9):
                        m = _rag(m, fi[i], osum, fm, sr, f32, st)
                    jx = fi[1]
                    jx = _rag(jx, -fi[3], osum, fm, sr, f32, st)
                    jx = _rag(jx, fi[5], osum, fm, sr, f32, st)
                    jx = _rag(jx, -fi[6], osum, fm, sr, f32, st)
                    jx = _rag(jx, -fi[7], osum, fm, sr, f32, st)
                    jx = _rag(jx, fi[8], osum, fm, sr, f32, st)
                    jy = fi[2]
                    jy = _rag(jy, -fi[4], osum, fm, sr, f32, st)
                    jy = _rag(jy, fi[5], osum, fm, sr, f32, st)
                    jy = _rag(jy, fi[6], osum, fm, sr, f32, st)
                    jy = _rag(jy, -fi[7], osum, fm, sr, f32, st)
                    jy = _rag(jy, -fi[8], osum, fm, sr, f32, st)
                    for k in (1, 2, 4, 6, 7, 8):
                        acc = 0.0
                        first = True
                        for i in range(9):
                            if M[k, i] != 0.0:
                                if first:
                                    acc = M[k, i] * fi[i]
                                    first = False
                                else:
                                    acc = _rag(acc, M[k, i] * fi[i], osum, fm, sr, f32, st)
                        mom[k] = acc
                    R = _rag(36.0, m, oeq, fm, sr, f32, st)
                    ux = _rg(jx / R, oeq, fm, sr, f32, st)
                    uy = _rg(jy / R, oeq, fm, sr, f32, st)
                    uxx = _rg(ux * ux, oeq, fm, sr, f32, st)
                    uyy = _rg(uy * uy, oeq, fm, sr, f32, st)
                    usq = _rag(uxx, uyy, oeq, fm, sr, f32, st)
                    t3 = _rg(3.0 * _rg(R * usq, oeq, fm, sr, f32, st), oeq, fm, sr, f32, st)
                    meq[1] = _rag(t3, -2.0 * m, oeq, fm, sr, f32, st)
                    meq[2] = _rag(m, -t3, oeq, fm, sr, f32, st)
                    meq[7] = _rg(R * _rag(uxx, -uyy, oeq, fm, sr, f32, st), oeq, fm, sr, f32, st)
                    meq[8] = _rg(R * _rg(ux * uy, oeq, fm, sr, f32, st), oeq, fm, sr, f32, st)
                    meq[4], meq[6] = -jx, -jy
                    for k in (1, 2, 4, 6, 7, 8):
                        nk = _rag(mom[k], -meq[k], oneq, fm, sr, f32, st)
                        mom[k] = _rag(_rg(sigma * nk, orel, fm, sr, f32, st), -2.0 * nk, orel, fm, sr, f32, st)
                        bk[k] = _rg(mom[k] / NM[k], orel, fm, sr, f32, st)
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
                                    acc = _rag(acc, term, obk, fm, sr, f32, st)
                        g[i, r, (x + cx[i]) % NX, (y + cy[i]) % NY] = _rag(fi[i], acc, ofin, fm, sr, f32, st)
        for i in range(9):
            for r in range(nR):
                for x in range(NX):
                    for y in range(NY):
                        f[i, r, x, y] = g[i, r, x, y]
    return nsteps


@nb.njit
def _mm_correct(f, dm, djx, djy, K, fs, ss, st):
    """Total mass and total momentum: d_i = fl(K_i (c_i . dJ / 12 + dM / 36)) per node (dM, dJ the defects per node)."""
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    for i in range(9):
        for r in range(nR):
            d = _round(K[i] * ((cx[i] * djx[r] + cy[i] * djy[r]) / 12.0 + dm[r] / 36.0), fs, 0, st)
            if d == 0.0:
                continue
            for x in range(NX):
                for y in range(NY):
                    f[i, r, x, y] = _radd(f[i, r, x, y], d, fs, ss, st)


class LatM(runs.Lat16):
    def __init__(self, j, rounding=None, reps=None, init="dither"):
        pb = j.get("pb")
        base = {k: v for k, v in j.items() if k not in ("gm", "pb", "qmass")}
        if not pb:
            super().__init__(base, rounding, reps, init)
            self.j = j
            return
        assert j["prec"] == "bf16"
        super().__init__(dict(base, salt=f"{base.get('salt', '')}|pb={pb}"), rounding, reps, "exact")
        self.j = j
        fmt = pfmt(pb)
        self.sigma = float(c13._rne_arr(np.array([2.0 - j["om"]]), fmt)[0])
        if self.rounding != "fp64":
            self.fm = fmt
            if init == "dither":  # the exact state rounded to the format by SR, node by node
                h._store_round(self.f, fmt, 1, np.array([(self.seed * 2654435761 + 97) % 2**64], dtype=np.uint64))

    def kernel(self, F, n, fm, sr, st):
        gm = self.j.get("gm")
        if gm is None or fm[0] == 0 or (fm[0] == F32[0] and sr == 0):
            return super().kernel(F, n, fm, sr, st)
        assert self.coll == 4 and self.sigma_m < 0.0
        _sqm(F, np.empty_like(F) if F is not self.f else self.g, n, fm, sr, st, self.sigma, vc.MLL, vc.NLL, gm, F32)

    def step(self, n):
        if not self.j.get("qmass") or self.rounding == "fp64" or n <= 0:
            return super().step(n)
        assert not self.j.get("arith")
        if not hasattr(self, "J0"):
            self.J0 = h.tot(self.f)
        nn = self.nx * self.ny
        qs = {"sr": 1, "rne": 0}[self.j["qround"]]
        for _ in range(n):
            self.kernel(self.f, 1, self.fm, self.sr, self.st)
            self.t += 1
            m, jx, jy = h.tot(self.f)
            _mm_correct(self.f, (self.J0[0] - m) / nn, (self.J0[1] - jx) / nn, (self.J0[2] - jy) / nn, self.K, self.fm,
                        qs, self.st)


runs.Lat16 = LatM  # ``runs.one`` builds its lattice through the module global


def one(j):
    return runs.one(j)


# --- design -----------------------------------------------------------------------------------------------------------
OA, OB = runs.OA, runs.OB
CROSS = (0.0, 0.08)
DELTAS = (2.0 - OB, 0.030, 0.014)  # block H: 2 - omega beside 0.0203


def specs():
    out = []

    def add(blk, prec, n, om, reps, U=0.08, fl=CROSS, **kw):
        runs._add(out, blk, prec, n, om, fl, "irb", "sr", reps, U=U, qcorr=1, qround="sr", **kw)

    # G: which operations.  BF16 24 x 24, 2 - omega = 0.0203, cross-flow 0.08, corrected, 64 replicas
    add("G", "bf16", 24, OA, REPS)                       # every group in 16 bits (the registered kernel)
    add("G", "bf16", 24, OA, REPS, arith="fp32")         # the control
    add("G", "bf16", 24, OA, REPS, gm=FIN)               # the final addition only
    for _, g in GROUPS:
        add("G", "bf16", 24, OA, REPS, gm=FIN | g)       # the final addition and one group
    # H: scaling
    for p in (7, 9, 10):
        add("H", "bf16", 24, OA, REPS, pb=p)
    add("H", "bf16", 24, OA, REPS, pb=7, arith="fp32")
    for d in DELTAS:
        add("H", "bf16", 24, OA if MINI else 2.0 - d, REPS, hd=d)
    add("H", "bf16", 24, OA, REPS, U=0.04)
    add("H", "bf16", 24, OA, REPS, fl=(0.0, 0.04))
    # M: the total mass restored as well
    for prec, n, reps in (("bf16", 24, 32), ("bf16", 38, 32), ("bf16", 66, 16), ("fp16", 24, 32), ("fp16", 38, 32)):
        add("M", prec, n, OB, reps, qmass=1)
    add("M", "bf16", 24, OA, REPS, qmass=1)
    return out


def cost(j):
    return runs.cost(j) * (1.5 if j.get("gm") is not None else 1.0)


def estimate():
    by = {}
    for j in specs():
        b = by.setdefault(j["blk"], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"block {k}: {n} runs, {c / 3600:.2f} core-h")
    print(f"total: {sum(c for _, c in by.values()) / 3600:.2f} core-h")


def selftest():
    """The masked kernel with every group on is the registered kernel bit for bit; with FIN only it differs."""
    j = c13.P("T", "shear", "bf16", 6, 6, OB, 0.08, 2, "irb", "bgk", "sr", ne=0.0, salt="t", delta=2.0 - OB, ndt=1.0,
              U0y=0.08, qcorr=1, qround="sr")
    a, b, c = LatM(j), LatM(dict(j, gm=63)), LatM(dict(j, gm=FIN))
    for lat in (a, b, c):
        lat.step(40)
    assert np.array_equal(a.f, b.f), "masked kernel with every group differs from the registered kernel"
    assert not np.array_equal(a.f, c.f)
    d = LatM(dict(j, qmass=1))
    m0 = h.tot(d.f)[0].copy()
    d.step(40)
    e = LatM(dict(j, pb=9))
    e.step(40)
    assert np.isfinite(e.f).all()
    print("selftest ok; mass defect with qmass (eps):", np.abs(h.tot(d.f)[0] - m0).max() / 2.0**-8,
          "without:", np.abs(h.tot(a.f)[0] - m0).max() / 2.0**-8)


def compact(raw):
    src = os.path.join(raw, f"{NAME}.jsonl")
    rows = c13.load(src)
    with gzip.open(os.path.join(RES, f"{NAME}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "selftest", "run", "compact"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        runs._run(one, specs(), os.path.join(a.raw, f"{NAME}.jsonl"), a.jobs, "mech", cost)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
