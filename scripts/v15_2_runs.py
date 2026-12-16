"""v15.2: the registered runs of notes/v15.2-prereg.md.

    uv run python scripts/v15_2_kern.py compile                         # once, in a throwaway process
    uv run python scripts/v15_2_runs.py estimate
    uv run python scripts/v15_2_runs.py selftest
    uv run python scripts/v15_2_runs.py run --block R,S,Q,Z --jobs 6 --raw <dir>   # -> <dir>/v15_2_runs.jsonl
    uv run python scripts/v15_2_runs.py sums                            # plan Z (ii): FP32 totals, no time stepping
    uv run python scripts/v15_2_runs.py compact --raw <dir>             # -> results/v15_2_runs.jsonl.gz

Every arm is an arm of scripts/v15_1_mass.py (``LatQ``: increment-form MRT, the correction of the total mass and the
total momentum, the record of ``v15_1_runs.one``) with one of four additions:

- ``qround`` = "quant" (block R): the correction under RtN without a dead band.  Every step the change that Eq. 19
  asks of population i, summed over the lattice, Delta_i = N_x N_y W_i (dM / 36 + c_i . dJ / 12) (dM, dJ the defects
  per node, double precision, as in v15.1), is rounded to a whole number n_i of quanta q_i, q_i the spacing of the
  format at the largest |F_i| on the lattice (a power of two, so F_i +- q_i is exact for every smaller |F_i|), and
  sign(n_i) q_i is added by RtN to |n_i| nodes taken in turn along a fixed stride through the lattice (coprime with
  N_x N_y, about 0.618 N_x N_y), so that every node receives in turn whatever the wave.  No random number is drawn;
  what is not delivered in one step is in the defect of the next.  ``qround`` = "sr" with ``rounding`` = "rne": the
  RtN step with the addition of Eq. 19 rounded by SR (the arm is then not fully RtN).
- ``qftz`` (block Z): increments d_i below the smallest normal number of the format are flushed to zero.
- ``noise`` (block Q): the double-precision scheme from the SR-dithered start, plus every step a Gaussian increment
  eta_i of zero mean added to every population, with its density and momentum removed node by node
  (eta_i - W_i [sum_j eta_j / 36 + c_i . sum_j c_j eta_j / 12]), so that the totals are untouched; standard deviation
  ``namp`` * ulp(F_i) / sqrt(6) of the format at the population's own value ("store") or the rms of that over the
  lattice for each direction ("flat").  No rounding at all.
- ``salt`` "v152": new replicas of a v15.1 arm (block S), pooled with the old ones in the analysis.

Kernels: ``v15_2_kern.install()`` (cached on disk; the parent loads them before it forks the workers).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v15_2_kern as kern  # noqa: E402

kern.install()

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _radd, _round  # noqa: E402

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_mass as mass  # noqa: E402
import v15_1_mech as mech  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
NAME = "v15_2_runs"
SALT = "v152"
OA, OB = runs.OA, runs.OB
REST, CROSS, ALONG = runs.REST, runs.CROSS, runs.ALONG
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
W = np.array([16, 4, 4, 4, 4, 1, 1, 1, 1], float)
PBITS = {"bf16": 8, "fp16": 11}
TINY = {"bf16": 2.0**-126, "fp16": 2.0**-14}


@nb.njit(cache=True)
def _quant_add(f, need, q, ptr, order, fs, st):
    """Add sign(need) q to |need| nodes per (population, replica), RtN; the nodes are taken in turn from ``order``
    (a fixed sequence of the node indices x N_y + y), from where the previous step stopped."""
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    nn = NX * NY
    for i in range(9):
        for r in range(nR):
            n = need[i, r]
            if n == 0:
                continue
            d = q[i, r] if n > 0 else -q[i, r]
            for _ in range(abs(n)):
                p = order[ptr[i, r]]
                x, y = p // NY, p % NY
                f[i, r, x, y] = _radd(f[i, r, x, y], d, fs, 0, st)
                ptr[i, r] = (ptr[i, r] + 1) % nn


@nb.njit(cache=True)
def _mm_correct_ftz(f, dm, djx, djy, K, fs, ss, st, tiny):
    """``v15_1_mech._mm_correct`` with increments below ``tiny`` flushed to zero."""
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    nR, NX, NY = f.shape[1], f.shape[2], f.shape[3]
    for i in range(9):
        for r in range(nR):
            d = _round(K[i] * ((cx[i] * djx[r] + cy[i] * djy[r]) / 12.0 + dm[r] / 36.0), fs, 0, st)
            if abs(d) < tiny:
                continue
            for x in range(NX):
                for y in range(NY):
                    f[i, r, x, y] = _radd(f[i, r, x, y], d, fs, ss, st)


def _stride(nn):
    s = max(1, int(round(0.6180339887 * nn)))
    while math.gcd(s, nn) != 1:
        s += 1
    return s


def ulp_of(F, prec):
    """Spacing of the format at |F| (normal range; F = 0 gives the spacing at the smallest normal number)."""
    p = PBITS[prec]
    a = np.maximum(np.abs(F), TINY[prec])
    return 2.0 ** (np.floor(np.log2(a)) - (p - 1))


class LatR(mass.LatQ):
    def step(self, n):
        j = self.j
        if n <= 0 or self.rounding == "fp64" and not getattr(self, "noisy", False):
            return super().step(n)
        if j.get("noise"):
            return self._noise_step(n)
        if j.get("qround") == "quant":
            return self._quant_step(n)
        if j.get("qftz"):
            return self._ftz_step(n)
        return super().step(n)

    # --- block R ---
    def _quant_step(self, n):
        assert not self.j.get("arith") and not self.j.get("qacc")
        if not hasattr(self, "J0"):
            self.J0 = h.tot(self.f)
            nn = self.nx * self.ny
            if self.j.get("qorder", "stride") == "stride":  # k-th node: k s mod N_x N_y, s coprime, about 0.618 N_x N_y
                self.order = (np.arange(nn, dtype=np.int64) * _stride(nn)) % nn
            else:  # "perm": a fixed scrambled order (a permutation drawn once from a fixed seed; no draw while running)
                self.order = np.random.default_rng(20261118).permutation(nn).astype(np.int64)
            R = self.f.shape[1]
            self.ptr = np.array([[(i * 7919 + r * 104729) % nn for r in range(R)] for i in range(9)], dtype=np.int64)
            self.qsum = np.zeros(9)  # quanta delivered, by population (diagnostic)
        nn = self.nx * self.ny
        for _ in range(n):
            self.kernel(self.f, 1, self.fm, self.sr, self.st)
            self.t += 1
            m, jx, jy = h.tot(self.f)
            dm, djx, djy = (self.J0[0] - m) / nn, (self.J0[1] - jx) / nn, (self.J0[2] - jy) / nn
            delta = nn * W[:, None] * (dm[None] / 36.0 + (CX[:, None] * djx[None] + CY[:, None] * djy[None]) / 12.0)
            q = ulp_of(np.abs(self.f).max(axis=(2, 3)), self.prec)
            need = np.rint(delta / q).astype(np.int64)
            np.clip(need, -nn, nn, out=need)
            self.qsum += np.abs(need).sum(1)
            _quant_add(self.f, need, q, self.ptr, self.order, self.fm, self.st)

    # --- block Z ---
    def _ftz_step(self, n):
        assert not self.j.get("arith") and not self.j.get("qacc")
        if not hasattr(self, "J0"):
            self.J0 = h.tot(self.f)
        nn = self.nx * self.ny
        qs = {"sr": 1, "rne": 0}[self.j["qround"]]
        for _ in range(n):
            self.kernel(self.f, 1, self.fm, self.sr, self.st)
            self.t += 1
            m, jx, jy = h.tot(self.f)
            _mm_correct_ftz(self.f, (self.J0[0] - m) / nn, (self.J0[1] - jx) / nn, (self.J0[2] - jy) / nn, self.K,
                            self.fm, qs, self.st, TINY[self.prec])

    # --- block Q ---
    def _noise_step(self, n):
        if not hasattr(self, "rng"):
            self.rng = np.random.default_rng(self.seed + 7)
        kind, a = self.j["noise"], self.j["namp"]
        for _ in range(n):
            self.kernel(self.f, 1, self.fm, self.sr, self.st)
            self.t += 1
            u = ulp_of(self.f, self.prec)
            if kind == "flat":
                u = np.sqrt((u**2).mean(axis=(2, 3), keepdims=True)) * np.ones_like(u)
            eta = self.rng.standard_normal(self.f.shape) * (a / math.sqrt(6.0)) * u
            em = eta.sum(0)
            ex = np.tensordot(CX, eta, axes=(0, 0))
            ey = np.tensordot(CY, eta, axes=(0, 0))
            eta -= W[:, None, None, None] * (em[None] / 36.0 + (CX[:, None, None, None] * ex[None]
                                                                 + CY[:, None, None, None] * ey[None]) / 12.0)
            self.f += eta

    def companion(self):
        c = super().companion()
        c.noisy = False
        return c


def _make(j):
    a = LatR(j)
    if j.get("noise"):
        a.rounding, a.fm, a.sr, a.noisy = "fp64", c13.F64, 0, True
    return a


runs.Lat16 = LatR


def one(j):
    if not j.get("noise"):
        return runs.one(j)
    orig = runs.Lat16
    runs.Lat16 = _make
    try:
        return runs.one(j)
    finally:
        runs.Lat16 = orig


# --- design -----------------------------------------------------------------------------------------------------------

def _add(out, blk, prec, n, om, fl, rnd, reps, **kw):
    runs._add(out, blk, prec, n, om, fl, "irb", rnd, reps, **kw)
    out[-1]["salt"] = SALT


def specs():
    out = []
    # R: RtN with a correction that works; the two variants; C3 conditions (2 - omega = 0.0203) and C4 (0.0501, cross)
    for prec, n in (("bf16", 24), ("bf16", 38), ("fp16", 38)):
        for fl in (CROSS, ALONG):
            _add(out, "R", prec, n, OA, fl, "rne", 32, ysh=1, qcorr=1, qround="quant", qmass=1)
    for prec in ("bf16", "fp16"):
        for n, reps in ((24, 32), (38, 32), (66, 8)):
            _add(out, "R", prec, n, OB, CROSS, "rne", reps, ysh=1, qcorr=1, qround="quant", qmass=1)
            if n < 66:
                _add(out, "R", prec, n, OB, CROSS, "rne", reps, ysh=1, qcorr=1, qround="sr", qmass=1)
    # the order of the nodes: a scrambled order beside the stride, BF16, at four conditions with a flow
    for n, om, fl in ((24, OA, CROSS), (24, OA, ALONG), (38, OA, CROSS), (38, OB, CROSS)):
        _add(out, "R", "bf16", n, om, fl, "rne", 32, ysh=1, qcorr=1, qround="quant", qmass=1, qorder="perm")
    _add(out, "R", "bf16", 96, OB, REST, "rne", 4, ysh=1)  # RtN at chi = 0.0047, no correction (none acts at rest)
    # S: the SR mean loss against N, BF16, 2 - omega = 0.0501; new replicas of the arms of block A
    for n, reps in ((24, 64), (38, 64), (66, 32)):
        _add(out, "S", "bf16", n, OB, ALONG, "sr", reps, qcorr=1, qround="sr", qmass=1)
        _add(out, "S", "bf16", n, OB, ALONG, "sr", reps, qcorr=1, qround="sr", qmass=1, arith="fp32")
        _add(out, "S", "bf16", n, OB, CROSS, "sr", reps, qcorr=1, qround="sr", qmass=1)
    for part in "abcd":  # 96 x 96, 16 replicas in four runs of four (independent seeds), so that the workers share it
        _add(out, "S", "bf16", 96, OB, ALONG, "sr", 4, qcorr=1, qround="sr", qmass=1)
        out[-1]["salt"] = SALT + part
    # Q: conserving synthetic noise in the double-precision scheme, the condition of block G (BF16 24 x 24, 0.0203,
    # cross-flow 0.08)
    for kind in ("store", "flat"):
        for a in (1.0, 1.6):
            _add(out, "Q", "bf16", 24, OA, CROSS, "sr", 64, noise=kind, namp=a)
    # Z: flush-to-zero of the increments; FP32 sequential sums at 66 x 66 with their double-sum reference
    _add(out, "Z", "fp16", 38, OB, CROSS, "sr", 32, qcorr=1, qround="sr", qmass=1, qftz=1)
    _add(out, "Z", "fp16", 66, OB, CROSS, "sr", 8, qcorr=1, qround="sr", qmass=1)
    _add(out, "Z", "fp16", 66, OB, CROSS, "sr", 8, qcorr=1, qround="sr", qmass=1, qacc="seq")
    return out


def cost(j):
    c = runs.cost(j)
    return c * (1.3 if j.get("noise") else 1.0)


def estimate():
    by = {}
    for j in specs():
        b = by.setdefault(j["blk"], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"block {k}: {n} runs, {c / 3600:.2f} core-h")
    print(f"total {sum(n for n, _ in by.values())} runs, {sum(c for _, c in by.values()) / 3600:.2f} core-h")


# --- memory ------------------------------------------------------------------------------------------------------------

def _pss(pid):
    try:
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for line in fh:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def _children(pid):
    out = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{t}/children") as fh:
                out += [int(x) for x in fh.read().split()]
    except OSError:
        pass
    return out


def _monitor(path, stop):
    me, peak = os.getpid(), 0
    with open(path, "a") as fh:
        while not stop.is_set():
            pids = [me] + _children(me)
            tot = sum(_pss(p) for p in pids)
            if tot > peak:
                peak = tot
                fh.write(f"{time.strftime('%F %T')} pss_total {tot / 2**30:.3f} GiB over {len(pids)} processes "
                         f"(parent {_pss(me) / 2**30:.3f})\n")
                fh.flush()
            stop.wait(10)
        fh.write(f"{time.strftime('%F %T')} peak pss_total {peak / 2**30:.3f} GiB\n")


# --- self-test, sums, runner --------------------------------------------------------------------------------------------

def warm():
    """Run every kernel of the design once on a tiny lattice, in the parent (after ``mass.warm``), so that no worker
    compiles; with the caches of ``v15_2_kern compile`` this only loads them."""
    mass.warm()
    j = c13.P("W", "shear", "bf16", 2, 8, OB, 0.08, 1, "irb", "bgk", "rne", ne=0.0, salt="w", delta=2.0 - OB, ndt=1.0,
              U0y=0.08, ysh=1, qcorr=1, qmass=1)
    for kw in ({"qround": "quant"}, {"qround": "sr"}, {"rounding": "sr", "qround": "sr", "qftz": 1, "prec": "fp16"},
               {"rounding": "sr", "noise": "store", "namp": 1.0}, {"rounding": "sr", "qround": "sr", "qacc": "seq"}):
        a = _make(dict(j, **kw))
        a.step(2)
        a.companion().step(2)

def selftest():
    """Small-lattice checks of the four additions."""
    base = c13.P("T", "shear", "bf16", 6, 8, OB, 0.08, 3, "irb", "bgk", "rne", ne=0.0, salt="t152", delta=2.0 - OB,
                 ndt=1.0, U0y=0.08, ysh=1, qcorr=1, qmass=1)
    eps = 2.0**-8
    out = {}
    for qr, od in (("rne", None), ("quant", "stride"), ("sr", None), ("quantp", "perm")):
        a = LatR(dict(base, qround=qr[:5] if qr.startswith("quant") else qr, qorder=od))
        J0 = [v.copy() for v in h.tot(a.f)]
        a.step(300)
        out[qr] = [float(np.abs(v - w).max()) / eps for v, w in zip(h.tot(a.f), J0)]
        assert np.isfinite(a.f).all()
        if qr.startswith("quant"):  # every stored value stays a number of the format
            assert np.array_equal(a.f, c13._rne_arr(a.f, _FMT["bf16"])), "quant: a value left the format"
    print("largest defect of mass, J_x, J_y after 300 RtN steps (eps):", {k: [round(x, 2) for x in v] for k, v in out.items()})
    assert max(max(out["quant"]), max(out["quantp"]), max(out["sr"])) < 0.25 * max(out["rne"]), out
    j = c13.P("T", "shear", "fp16", 6, 8, OB, 0.08, 2, "irb", "bgk", "sr", ne=0.0, salt="t152", delta=2.0 - OB,
              ndt=1.0, U0y=0.08, qcorr=1, qmass=1, qround="sr")
    a, b = LatR(j), LatR(dict(j, qftz=1))
    a.step(50)
    b.step(50)
    assert not np.array_equal(a.f, b.f)
    print("ftz: the state differs from gradual underflow after 50 steps (as it must at FP16 increments)")
    jn = dict(base, rounding="sr", qround="sr", noise="store", namp=1.0)
    r = one(dict(jn, ndt=0.1))
    assert all(np.isfinite(r["dA"][-1])) and max(abs(v) for v in r["dM"][-1]) < 1e-6, r["dM"][-1]
    print("noise: totals held to", max(abs(v) for v in r["dM"][-1] + r["dJx"][-1] + r["dJy"][-1]), "eps; dA",
          r["dA"][-1][:3])
    print("selftest ok")


def sums():
    """Plan Z (ii): error of the three totals accumulated in FP32 (node after node; pairwise) on SR-rounded states of
    the wave with the cross-flow, N x N for N = 38 ... 768; in eps of the format; no time stepping."""
    rows = []
    for prec in ("fp16", "bf16"):
        eps = 2.0 ** -PBITS[prec]
        for n in (38, 66, 96, 192, 384, 768):
            reps = 4 if n <= 192 else 2
            j = c13.P("Z", "shear", prec, n, n, OB, 0.08, reps, "irb", "bgk", "sr", ne=0.0, salt="z152", delta=2.0 - OB,
                      ndt=1.0, U0y=0.08)
            a = LatR(j)
            ex = h.tot(a.f)
            sq = mass._tot32_seq(a.f)
            pr = mass._tot32_pair(a.f)
            for nm, v in (("seq", sq), ("pair", pr)):
                err = [np.sqrt(np.mean((np.asarray(x, float) - y) ** 2)) / eps for x, y in zip(v, ex)]
                rows.append({"prec": prec, "N": n, "acc": nm, "err_M": err[0], "err_Jx": err[1], "err_Jy": err[2],
                             "Jy": float(ex[2].mean())})
            print(prec, n, [(r["acc"], round(r["err_Jy"], 3)) for r in rows[-2:]], flush=True)
    with open(os.path.join(RES, "v15_2_sums.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


def run(js, raw, njobs):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{NAME}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=_monitor, args=(os.path.join(raw, f"{NAME}.mem.log"), stop), daemon=True)
    th.start()
    try:
        runs._run(one, js, path, njobs, "v15.2", cost)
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
    ap.add_argument("cmd", choices=("estimate", "selftest", "run", "memtest", "sums", "compact"))
    ap.add_argument("--block", default="R,S,Q,Z")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "run":
        warm()  # loads the cached kernels in the parent (no compilation once v15_2_kern compile has run)
        run([j for j in specs() if j["blk"] in a.block.split(",")], a.raw, a.jobs)
    elif a.cmd == "memtest":  # the memory of a whole job: 12 arms of the design for a twentieth of a decay time
        warm()
        run([dict(j, ndt=0.05) for j in specs()][:12], a.raw, a.jobs)
    elif a.cmd == "sums":
        sums()
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
