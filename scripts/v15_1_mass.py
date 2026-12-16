"""v15.1, the corrected arms again with the correction of the total mass and the total momentum
(notes/v15.1-prereg.md, section 10).

    uv run python scripts/v15_1_mass.py estimate
    uv run python scripts/v15_1_mass.py selftest
    uv run python scripts/v15_1_mass.py run [--part main|mech] --jobs 6 --raw <dir>   # -> <dir>/v15_1_mass.jsonl
    uv run python scripts/v15_1_mass.py compact --raw <dir>                           # -> results/v15_1_mass.jsonl.gz
    V15_1_MINI=1 ...                                                                  # small lattices: code paths only

Every arm is an arm of scripts/v15_1_runs.py (blocks A, B, C1, C3, C4, D2, F) or scripts/v15_1_mech.py (blocks G, H)
that had the correction of the total momentum, with the same keys and seeds plus ``qmass`` = 1: every step
d_i = fl(W_i (c_i . dJ / 12 + dM / 36)) is added to every population, dM and dJ the defects per node of the total mass
and the total momentum from their initial values (``mech._mm_correct``).  New here: the control (``arith`` = "fp32")
with that correction, and the three sums accumulated in FP32 (``qacc``).  The arms that block M already ran (the same
keys but for the name of the block, hence the same run bit for bit) are not run again: ``twins``.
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

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402
import v15_1_mech as mech  # noqa: E402

RES, MINI = runs.RES, runs.MINI
NAME = "v15_1mini_mass" if MINI else "v15_1_mass"
F32 = mech.F32


@nb.njit
def _tot32_seq(f):
    """Total mass and momentum per replica accumulated in FP32, node after node and population after population."""
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    m, jx, jy = np.zeros(nR, np.float32), np.zeros(nR, np.float32), np.zeros(nR, np.float32)
    for r in range(nR):
        am, ax, ay = np.float32(0.0), np.float32(0.0), np.float32(0.0)
        for x in range(NX):
            for y in range(NY):
                for i in range(9):
                    v = np.float32(f[i, r, x, y])
                    am = np.float32(am + v)
                    if cx[i] == 1:
                        ax = np.float32(ax + v)
                    elif cx[i] == -1:
                        ax = np.float32(ax - v)
                    if cy[i] == 1:
                        ay = np.float32(ay + v)
                    elif cy[i] == -1:
                        ay = np.float32(ay - v)
        m[r], jx[r], jy[r] = am, ax, ay
    return m, jx, jy


def _tot32_pair(f):
    """The same totals with the mass and the momentum of each node formed in FP32 and summed by numpy's pairwise sum."""
    g = f.astype(np.float32)
    m = g[0] + g[1] + g[2] + g[3] + g[4] + g[5] + g[6] + g[7] + g[8]
    jx = g[1] - g[3] + g[5] - g[6] - g[7] + g[8]
    jy = g[2] - g[4] + g[5] + g[6] - g[7] - g[8]
    R = f.shape[1]
    return tuple(v.reshape(R, -1).sum(1, dtype=np.float32) for v in (m, jx, jy))


class LatQ(mech.LatM):
    """``LatM`` whose step with ``qmass`` also serves the control and the FP32 sums."""

    def step(self, n):
        if not self.j.get("qmass") or self.rounding == "fp64" or n <= 0:
            return super().step(n)
        arith, acc = self.j.get("arith"), self.j.get("qacc")
        tot = {None: h.tot, "seq": _tot32_seq, "pair": _tot32_pair}[acc]
        if not hasattr(self, "J0"):
            self.J0 = tot(self.f)
        nn = np.float32(self.nx * self.ny) if acc else self.nx * self.ny
        qs = {"sr": 1, "rne": 0}[self.j["qround"]]
        for _ in range(n):
            if arith:
                self.kernel(self.f, 1, F32, 0, self.st)
                h._store_round(self.f, self.fm, self.sr, self.st)
            else:
                self.kernel(self.f, 1, self.fm, self.sr, self.st)
            self.t += 1
            d = [a - b for a, b in zip(self.J0, tot(self.f))]
            if acc:
                d = [(v.astype(np.float32) / nn).astype(np.float64) for v in d]
            else:
                d = [v / nn for v in d]
            mech._mm_correct(self.f, d[0], d[1], d[2], self.K, self.fm, qs, self.st)


runs.Lat16 = LatQ  # ``runs.one`` builds its lattice through the module global


def one(j):
    return runs.one(j)


def warm():
    """Compile every kernel of the design in the parent, so that no worker compiles (a compilation takes 9 GB)."""
    j = c13.P("W", "shear", "bf16", 2, 8, runs.OB, 0.08, 1, "irb", "bgk", "sr", ne=0.0, salt="w", delta=2.0 - runs.OB,
              ndt=1.0, U0y=0.08, qcorr=1, qround="sr", qmass=1)
    for kw in ({}, {"arith": "fp32"}, {"qacc": "seq"}, {"qacc": "pair"}, {"coll": "proj"}, {"gm": mech.FIN | mech.SUM},
               {"pb": 9}, {"rounding": "rne", "qround": "rne"}, {"prec": "fp16"}):
        a = LatQ(dict(j, **kw))
        a.step(2)
        a.companion().step(2)


def specs():
    main, mch = [], []
    for j in runs.specs():
        b = j["blk"]
        if b in ("A", "B", "D2") or (b in ("C1", "C3", "C4") and j.get("qcorr")):
            main.append(dict(j, qmass=1))
    # the SR arm against which the RtN arm of C3 at 24 x 24 with the flow along x is set (v14 had it, momentum only)
    runs._add(main, "B", "bf16", 24, runs.OA, runs.ALONG, "irb", "sr", 32, qcorr=1, qround="sr", qmass=1)
    main += [dict(j, qmass=1) for j in runs.multi_specs() if j.get("qcorr")]
    mch += [dict(j, qmass=1) for j in mech.specs() if j["blk"] in ("G", "H")]
    return main, mch


def twin_key(j):
    """Key of the block M run with the same keys as j but for the name of the block (and so the same run)."""
    return c13.jkey(dict(j, blk="M"))


def twins():
    """Records of block M by key, from results/ (the compacted, committed file)."""
    p = os.path.join(RES, ("v15_1mini_mech" if MINI else "v15_1_mech") + ".jsonl.gz")
    if not os.path.exists(p):
        return {}
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh]
    return {r["key"]: r for r in rows if r["spec"]["blk"] == "M"}


def cost(j):
    return mech.cost(j) if j["blk"] in ("G", "H") else runs.cost(j)


def estimate():
    tw = twins()
    by, sk = {}, 0.0
    for part, js in zip(("main", "mech"), specs()):
        for j in js:
            if twin_key(j) in tw:
                sk += cost(j)
                continue
            b = by.setdefault((part, j["blk"][0]), [0, 0.0])
            b[0] += 1
            b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"{k[0]} block {k[1]}: {n} runs, {c / 3600:.2f} core-h")
    print(f"total: {sum(n for n, _ in by.values())} runs, {sum(c for _, c in by.values()) / 3600:.2f} core-h; "
          f"taken from block M: {sk / 3600:.2f} core-h")


def selftest():
    j = c13.P("A", "shear", "bf16", 6, 6, runs.OB, 0.08, 2, "irb", "bgk", "sr", ne=0.0, salt="t", delta=2.0 - runs.OB,
              ndt=1.0, U0y=0.08, qcorr=1, qround="sr", qmass=1)
    a, b = LatQ(j), mech.LatM(j)
    a.step(40)
    b.step(40)
    assert np.array_equal(a.f, b.f), "the step differs from that of block M"
    ra, rb = one(dict(j, ndt=0.1)), one(dict(j, ndt=0.1, blk="M"))
    assert all(ra[q] == rb[q] for q in ("theta", "dA", "dM", "erel")), "the name of the block changes the run"
    eps = 2.0**-8
    for kw in ({"arith": "fp32"}, {"qacc": "seq"}, {"qacc": "pair"}, {"arith": "fp32", "rounding": "rne", "qround": "rne"},
               {"gm": mech.FIN | mech.SUM}, {"pb": 9}, {"pb": 7, "arith": "fp32"}):
        c = LatQ(dict(j, **kw))
        m0 = [v.copy() for v in h.tot(c.f)]
        c.step(40)
        dm = [float(np.abs(v - w).max()) / eps for v, w in zip(h.tot(c.f), m0)]
        assert np.isfinite(c.f).all() and ("qacc" in kw or not np.array_equal(c.f, a.f))
        print(kw, "defects of mass, J_x, J_y after 40 steps (eps of BF16):", [round(v, 2) for v in dm])
    print("selftest ok")


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}.jsonl"))
    with gzip.open(os.path.join(RES, f"{NAME}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "selftest", "run", "compact"))
    ap.add_argument("--part", default="main,mech")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "run":
        os.makedirs(a.raw, exist_ok=True)
        tw = twins()
        js = [j for part, pj in zip(("main", "mech"), specs()) if part in a.part.split(",") for j in pj
              if twin_key(j) not in tw]
        warm()
        runs._run(one, js, os.path.join(a.raw, f"{NAME}.jsonl"), a.jobs, "mass", cost)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
