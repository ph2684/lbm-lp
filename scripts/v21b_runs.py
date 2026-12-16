"""v21b: the registered runs of notes/v21b-prereg.md (the projected collision throughout, one clean design).

    uv run python scripts/v21b_runs.py estimate [--stage 1|2]
    uv run python scripts/v21b_runs.py warm
    uv run python scripts/v21b_runs.py verify                  # committed records bit for bit; the new mixed proj arm
    uv run python scripts/v21b_runs.py rate                    # stage 0: us per node, step and replica (proj, std)
    uv run python scripts/v21b_runs.py smoke --stage 1 --raw <dir>
    uv run python scripts/v21b_runs.py run --stage 1 --jobs 6 --raw <dir>   # -> <dir>/v21b_s1.jsonl, longest first
    uv run python scripts/v21b_runs.py compact --raw <dir>     # -> results/v21b_runs.jsonl.gz

No kernel and no other file is changed.  Every arm is built by the spec builder of the driver that ran it before
(``v15_1_runs._add``, ``v14_highomega``'s V arms, ``v18_tgv.spec``, ``v19_stab.spec``, ``v20_runs.spec``) and then given
``coll`` = "proj" (the projected collision; ``std`` = BGK where the design says so), and it is run by that driver's
runner unchanged, chosen by the key ``drv``:

    run     v15_2_runs.one   (v15_1_runs.one with LatR: SR/RtN, the corrections, sums, flush to zero, noise, bits)
    line    v16_runs.one     (the same with ``marks`` records per decay time)
    v14m    v14_highomega.m_one;  v14c  v14_highomega.vc_one   (block V of v14: kappa, D, theta on N x N)
    tgv     v18_tgv.one;  stab  v19_stab.one;  stress  v20_runs.stress_one;  seed  v20_runs.seed_one

Defaults: SR, the correction of the total mass and the total momentum (added by SR, double-precision totals), U = 0.08,
one decay time, matched pairs (fully 16-bit and ``arith`` = "fp32", the same start), salt "v21b".  The moment-sum
group test is not in the design (the first author's ruling of 2026-11-25).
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

import v15_2_runs as base  # noqa: E402  (installs the cached kernels and the lattice class)

import numpy as np  # noqa: E402

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402
import v16_runs as v16  # noqa: E402
import v18_tgv as tgv  # noqa: E402
import v19_stab as stab  # noqa: E402
import v20_runs as v20  # noqa: E402

RES = runs.RES
NAME = "v21b"
SALT = "v21b"
OA, OB, OC = runs.OA, runs.OB, 1.99  # omega = 1.98, 1.95, 1.99
OD, OE = 2.0 - 0.030, 2.0 - 0.014  # omega = 1.97, 1.986
REST, CROSS, ALONG = runs.REST, runs.CROSS, runs.ALONG
FLOWS = (REST, CROSS, ALONG)
FMTS = ("bf16", "fp16")
RN = {24: 32, 38: 32, 66: 16, 96: 8}
COR = dict(qcorr=1, qround="sr", qmass=1)
RATE = {"nn": 3.1e-6, "line": 3.5e-6, "f64": 0.8e-6}  # s per node, step and replica (registration section 7)


def _add(out, g, prec, n, om, fl, reps, coll="proj", rnd="sr", nx=None, arith=None, drv="run", **kw):
    runs._add(out, g, prec, n, om, fl, coll, rnd, reps, nx=nx, arith=arith, **kw)
    out[-1].update(salt=SALT, drv=drv)


def _pair(out, g, prec, n, om, fl, reps, **kw):
    for ar in (None, "fp32"):
        _add(out, g, prec, n, om, fl, reps, arith=ar, **dict(COR, **kw))


def _proj(j, g, drv, salt=SALT):
    return dict(j, blk=g, coll="proj", salt=salt, drv=drv)


def specs():
    out = []
    # G1: the grid of corrected SR pairs
    for n in (24, 38, 66, 96):
        for prec in FMTS:
            for fl in FLOWS:
                _pair(out, "G1", prec, n, OB, fl, RN[n])
    for n in (24, 38, 66):
        for prec in FMTS:
            for fl in FLOWS:
                _pair(out, "G1", prec, n, OA, fl, 64 if (n == 24 and fl == CROSS) else RN[n])
    for prec in FMTS:
        for n in (24, 38, 66):
            _pair(out, "G1", prec, n, OC, CROSS, RN[n])
            _pair(out, "G1", prec, n, OC, REST, RN[n])  # 24 x 24 at rest: run to record its divergence
        for n in (24, 38):
            _pair(out, "G1", prec, n, OC, ALONG, RN[n])
            for om in (OD, OE):
                _pair(out, "G1", prec, n, om, CROSS, 64 if n == 24 else 32)
    # G1s: the SR mean loss against N along x, BF16, more replicas (as v15.2 S)
    for n, r in ((24, 64), (38, 64), (66, 32), (96, 16)):
        _pair(out, "G1s", "bf16", n, OB, ALONG, r)
    # G2: fully 16-bit at 1.95 without the correction (at rest) and with the momentum alone (at rest, across)
    for n in (24, 38, 66, 96):
        for prec in FMTS:
            _add(out, "G2", prec, n, OB, REST, RN[n])
            _add(out, "G2", prec, n, OB, REST, RN[n], qcorr=1, qround="sr")
            _add(out, "G2", prec, n, OB, CROSS, RN[n], qcorr=1, qround="sr")
    # G3: 1 x N (v16 L, M)
    for prec in FMTS:
        for n in (16, 24, 48, 96, 192):
            _pair(out, "G3", prec, n, OB, REST, 64, nx=1, drv="line")
            if n < 192:
                _add(out, "G3", prec, n, OB, REST, 64, nx=1, drv="line", marks=100)
                _pair(out, "G3", prec, n, OA, REST, 64, nx=1, drv="line")
    mom = dict(qcorr=1, qround="sr", marks=100)
    for U0y in (0.08, 0.02):
        for n in (38, 96):
            _add(out, "G3", "bf16", n, OB, (0.0, U0y), 64, nx=1, drv="line", **mom)
            _add(out, "G3", "bf16", n, OB, (0.0, U0y), 64, nx=1, drv="line", qmass=1, **mom)
    _add(out, "G3", "fp16", 96, OB, CROSS, 64, nx=1, drv="line", **mom)
    _add(out, "G3", "fp16", 96, OB, CROSS, 64, nx=1, drv="line", qmass=1, **mom)
    # G4: the loss on 1 x 24, BF16, chunks of 512 replicas (as v17 L)
    for om, fl, nch in ((OB, CROSS, 1), (OA, CROSS, 3), (OA, REST, 3), (OA, ALONG, 3), (OC, CROSS, 6), (OC, REST, 6)):
        for c in range(nch):
            _pair(out, "G4", "bf16", 24, om, fl, 512, nx=1, chunk=c)
            out[-2]["salt"] = out[-1]["salt"] = f"{SALT}c{c}"
    # G5: RtN.  1 x N at 1.95, proj and BGK, 16 shifted starts, no correction (block H of v21)
    for prec in FMTS:
        for n in (24, 48, 96, 192):
            for coll in ("proj", "std"):
                _add(out, "G5", prec, n, OB, REST, 16, coll=coll, rnd="rne", nx=1, start="rtn", ysh=1)
    rq = dict(qcorr=1, qround="rne", qmass=1)
    for prec in FMTS:
        for n, r in ((24, 32), (66, 8)):  # N x N at 1.95 without and with the RtN-added correction (as v15.1 C4)
            _add(out, "G5", prec, n, OB, REST, r, rnd="rne", ysh=1)
            _add(out, "G5", prec, n, OB, CROSS, r, rnd="rne", ysh=1)
            if n == 66:  # 24 x 24 with the correction is in the next loop
                _add(out, "G5", prec, n, OB, CROSS, r, rnd="rne", ysh=1, **rq)
        for n in (24, 38):  # with the RtN-added correction, both omegas, three flows (as v15.1 C3)
            for om in (OB, OA):
                for fl in FLOWS:
                    _add(out, "G5", prec, n, om, fl, 32, rnd="rne", ysh=1, **rq)
        qq = dict(qcorr=1, qround="quant", qmass=1)
        for n in (24, 38):  # the quantum correction (as v15.2 R)
            for fl in (CROSS, ALONG):
                _add(out, "G5", prec, n, OA, fl, 32, rnd="rne", ysh=1, **qq)
        for n, r in ((24, 32), (38, 32), (66, 8)):
            _add(out, "G5", prec, n, OB, CROSS, r, rnd="rne", ysh=1, **qq)
            if n < 66:
                _add(out, "G5", prec, n, OB, CROSS, r, rnd="rne", ysh=1, qcorr=1, qround="sr", qmass=1)
    for nx in (1, 24):  # the deterministic start: 1 x 24 against 24 x 24 (as v15.1 C1)
        _add(out, "G5", "bf16", 24, OA, REST, 32, rnd="rne", nx=nx, start="rtn", ysh=1)
    # G6: block V of v14 with proj (theta and amplitude of the uncorrected and corrected arms; single-step kicks), at
    # the conditions and flows of v14 V and with its salt, so that the kicks share the states of the BGK records
    vb = [j for j in h.v_specs() if j["blk"] == "Vb"]
    out += [_proj(j, "G6", "v14m", salt=h.V_SALT) for j in vb]
    out += [_proj(j, "G6", "v14c", salt=h.V_SALT) for j in h.vc_specs() if j["coll"] == "irb"]
    # G7: the tests of the mean loss at BF16 24 x 24, 1.98, across
    _add(out, "G7", "bf16", 24, OA, CROSS, 128, U=0.02, **COR)
    _add(out, "G7", "bf16", 24, OA, CROSS, 64, U=0.04, **COR)
    _add(out, "G7", "bf16", 24, OA, (0.0, 0.04), 64, U=0.04, **COR)
    for p in (7, 9, 10):
        _add(out, "G7", "bf16", 24, OA, CROSS, 64, pb=p, **COR)
    _add(out, "G7", "bf16", 24, OA, CROSS, 64, pb=7, arith="fp32", **COR)
    for kind in ("store", "flat"):
        for a in (1.0, 1.6):
            _add(out, "G7", "bf16", 24, OA, CROSS, 64, noise=kind, namp=a)
    for n, d, U in ((24, 2.0 - OA, 0.08), (38, 0.01, 0.08), (24, 0.01, 0.04), (24, 0.01, 0.08)):
        for ar in (None, "fp32"):
            out.append(_proj(v20.spec("M", "bf16", n, d, U, 0.08, ar), "G7", "stress"))
    out.append(_proj(v20.spec("S", "bf16", 24, 0.01, 0.08, 0.08, reps=8, ndt=6.0), "G7", "seed"))
    out.append(_proj(v20.spec("S", "bf16", 24, 2.0 - OA, 0.08, 0.0, reps=8, ndt=6.0), "G7", "seed"))
    # G8: the totals
    for prec in FMTS:
        for acc in ("seq", "pair"):
            _add(out, "G8", prec, 38, OB, CROSS, 32, qacc=acc, **COR)
    _add(out, "G8", "fp16", 66, OB, CROSS, 8, **COR)
    _add(out, "G8", "fp16", 66, OB, CROSS, 8, qacc="seq", **COR)
    _add(out, "G8", "fp16", 38, OB, CROSS, 32, qftz=1, **COR)
    # G9: the Taylor-Green vortex (as v18)
    out += [_proj(j, "G9", "tgv") for j in tgv.specs()]
    # G10: seed-only stability controls (v19 style) for every N x N cell of G1 at omega >= 1.98
    for j in [x for x in out if x["blk"] == "G1" and x["om"] in (OA, OC, OE) and not x.get("arith")]:
        fl = "along" if j.get("U0x") else "across" if j.get("U0y") else "rest"
        out.append(_proj(stab.spec(j["prec"], j["ny"], 2.0 - j["om"], fl, 0.08), "G10", "stab"))
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def stage(j):
    g = j["blk"]
    if g in ("G1s", "G2", "G5", "G6", "G8", "G9"):
        return 1
    if g in ("G1", "G3"):
        return 1 if j["om"] == OB else 2
    return 2


def _nsr(j):
    """Node-step-replicas of the run (companion included in the rate)."""
    k = j.get("mw", 1) * 2 * math.pi / j["ny"]
    lam = c13.nu_of(j["om"]) * k * k * (2.0 if j["drv"] == "tgv" else 1.0)
    reps = j["reps"] + (1 if j["drv"] in ("stab", "seed") else 0)
    return j.get("ndt", 1.0) / lam * j["nx"] * j["ny"] * reps


def cost(j):
    kind = "f64" if j["drv"] in ("stab", "seed") or j.get("noise") else "line" if j["nx"] == 1 else "nn"
    fac = {"stress": 1.25, "v14c": 0.5}.get(j["drv"], 1.0) * (1.3 if j.get("noise") else 1.0)
    return _nsr(j) * RATE[kind] * fac


def estimate(st=None):
    js = [j for j in specs() if st is None or stage(j) == st]
    by = {}
    for j in js:
        b = by.setdefault((stage(j), j["blk"]), [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"stage {k[0]} {k[1]}: {n} runs, {c / 3600:.1f} core-h")
    print(f"total {len(js)} runs, {sum(cost(j) for j in js) / 3600:.1f} core-h; largest run "
          f"{max(cost(j) for j in js) / 3600:.2f} core-h")


def one(j):
    d = j["drv"]
    if d == "line":
        return v16.one(j)
    if d == "v14m":
        return h.m_one(j)
    if d == "v14c":
        return h.vc_one(j)
    if d == "tgv":
        return tgv.one(j)
    if d == "stab":
        return stab.one(j)
    if d == "stress":
        return v20.stress_one(j)
    if d == "seed":
        return v20.seed_one(j)
    return base.one(j)


def warm():
    """Every kernel of the design loaded in the parent (the caches of v15_2_kern only loaded), proj and std included."""
    base.warm()
    j = c13.P("W", "shear", "bf16", 2, 8, OB, 0.08, 1, "proj", "bgk", "sr", ne=0.0, salt="w", delta=2.0 - OB, ndt=1.0,
              U0y=0.08, **COR)
    for kw in ({}, {"arith": "fp32"}, {"prec": "fp16"}, {"pb": 7}, {"qacc": "seq"}, {"qftz": 1, "prec": "fp16"},
               {"rounding": "rne", "qround": "rne", "ysh": 1}, {"rounding": "rne", "qround": "quant", "ysh": 1},
               {"noise": "store", "namp": 1.0, "qcorr": None, "qmass": None, "qround": None},
               {"coll": "std", "rounding": "rne", "start": "rtn", "ysh": 1, "nx": 1, "qcorr": None, "qmass": None,
                "qround": None}):
        x = {k: v for k, v in dict(j, **kw).items() if v is not None}
        a = base._make(x) if x.get("noise") else runs.Lat16(x)
        a.step(2)
        a.companion().step(2)


def check_mix():
    """The new arm, the mixed-precision scheme with proj, as a check of the code path (amended 2026-11-25, after the
    diagnostic of job 211; notes/v21b-prereg.md section 4).  On 8 seeds, after 40 steps: the largest defect of the total
    mass and momentum of the mixed proj arm is at most the largest of the mixed irb arm on the same seeds and at most
    12 eps; the mixed proj state is finite and differs from the fully 16-bit proj state; the fully 16-bit proj and irb
    states differ (the switch of the collision acts)."""
    eps = c13.EPS["bf16"]
    dmax = {"proj": [], "irb": []}
    for s in range(8):
        j = c13.P("T", "shear", "bf16", 6, 6, OB, 0.08, 2, "proj", "bgk", "sr", ne=0.0, salt=f"t21b{s or ''}",
                  delta=2.0 - OB, ndt=1.0, U0y=0.08, **COR)
        lat = {(c, ar): runs.Lat16(dict(j, coll=c, **({"arith": ar} if ar else {})))
               for c in ("proj", "irb") for ar in ("fp32", None)}
        t0 = {k: h.tot(a.f) for k, a in lat.items()}
        for a in lat.values():
            a.step(40)
        for c in ("proj", "irb"):
            a = lat[(c, "fp32")]
            dmax[c].append(max(float(np.abs(v - w).max()) / eps for v, w in zip(h.tot(a.f), t0[(c, "fp32")])))
        assert np.isfinite(lat[("proj", "fp32")].f).all(), f"seed {s}: mixed proj arm not finite"
        assert not np.array_equal(lat[("proj", "fp32")].f, lat[("proj", None)].f), f"seed {s}: mixed = fully 16-bit"
        assert not np.array_equal(lat[("proj", None)].f, lat[("irb", None)].f), f"seed {s}: proj = irb (fully 16-bit)"
    print("largest defect after 40 steps (eps), mixed proj:", [round(x, 2) for x in dmax["proj"]],
          "mixed irb:", [round(x, 2) for x in dmax["irb"]], flush=True)
    assert max(dmax["proj"]) <= min(12.0, max(dmax["irb"])), "mixed proj defects beyond the mixed irb range"
    print("mixed proj arm: check passed", flush=True)


def verify():
    """Committed records reproduced bit for bit through this module's runners: v15.1 mass B, projected collision, BF16
    24 x 24 at 1.98 at rest (fully 16-bit, mass and momentum correction); v16 W, projected collision, FP16 1 x 96 at
    1.95 (single steps); v16 R, BF16 1 x 24 (RtN, kernel chain); then the new mixed-precision proj arm."""
    def load(name):
        with gzip.open(os.path.join(RES, f"{name}.jsonl.gz"), "rt", encoding="utf-8") as fh:
            return [json.loads(x) for x in fh]

    picks = []
    for r in load("v15_1_mass"):
        s = r["spec"]
        if (s["blk"] == "B" and s["coll"] == "proj" and s["prec"] == "bf16" and s["ny"] == 24 and not s.get("U0y")
                and not s.get("U0x") and s["U"] == 0.08):
            picks.append(("run", r))
    for r in load("v16_runs"):
        s = r["spec"]
        if s["blk"] == "W" and s["coll"] == "proj" and s["prec"] == "fp16" and s["om"] == 1.95:
            picks.append(("w", r))
        elif s["blk"] == "R" and s["prec"] == "bf16" and s["ny"] == 24:
            picks.append(("run", r))
    assert [p[0] for p in picks].count("run") == 2 and [p[0] for p in picks].count("w") == 1, len(picks)
    for kind, ref in picks:
        s = ref["spec"]
        if kind == "w":
            r = v16.w_one(s)
            same = r["rows"] == ref["rows"]
        else:
            r = base.one(s)
            same = all(r[q] == ref[q] for q in ("t", "theta", "dA", "dM", "dJx", "dJy", "erel"))
        print(f"{s['blk']} {s['coll']} {s['prec']} {s['nx']} x {s['ny']} {s['rounding']}: "
              f"{'bit-identical' if same else 'DIFFERENT'}", flush=True)
        assert same
    check_mix()


def rate():
    """Stage 0: s per node, step and replica (companion included) of proj and BGK on 1 x 96 and of proj on 24 x 24, one
    process, 0.1 decay time."""
    rows = []
    for coll, nx, n, reps in (("proj", 1, 96, 64), ("std", 1, 96, 64), ("proj", 24, 24, 32)):
        j = c13.P("R0", "shear", "bf16", nx, n, OB, 0.08, reps, coll, "bgk", "sr", ne=0.0, salt="rate", delta=2.0 - OB,
                  ndt=0.1, **COR)
        t0 = time.time()
        r = base.one(j)
        s = (time.time() - t0) / (r["steps"] * nx * n * reps)
        rows.append((coll, f"{nx}x{n}", s))
        print(f"rate {coll} {nx} x {n}: {s * 1e6:.2f} us per node, step and replica", flush=True)
    est = {("proj", "1x96"): RATE["line"], ("std", "1x96"): RATE["line"] / 1.5, ("proj", "24x24"): RATE["nn"]}
    worst = max(s / est[(c, l)] for c, l, s in rows)
    print(f"rate: largest measured / registered estimate = {worst:.2f} (stop if > 1.5)", flush=True)
    return worst


def run(js, raw, njobs, name):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        runs._run(one, js, path, njobs, "v21b", cost)
    finally:
        stop.set()
        th.join()


def compact(raw):
    rows = {}
    for nm in ("v21b_s1", "v21b_s2"):
        p = os.path.join(raw, f"{nm}.jsonl")
        if os.path.exists(p):
            rows.update(c13.load(p))
    with gzip.open(os.path.join(RES, "v21b_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "warm", "verify", "rate", "smoke", "run", "compact"))
    ap.add_argument("--stage", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    st = a.stage or None
    if a.cmd == "estimate":
        estimate(st)
    elif a.cmd == "warm":
        warm()
        print("warm ok", flush=True)
    elif a.cmd == "verify":
        warm()
        verify()
    elif a.cmd == "rate":
        warm()
        if rate() > 1.5:
            sys.exit(3)
    elif a.cmd == "smoke":
        warm()
        js = [dict(j, reps=4, ndt=0.05, salt=j["salt"] + "smoke") for j in specs()
              if (st is None or stage(j) == st) and j.get("chunk", 0) == 0]
        for j in js:
            if j["drv"] == "seed":
                j["ndt"] = 0.1
        run(js, a.raw, a.jobs, NAME + "_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if max(r.get("nf", [0]) or [0]) > 0]
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
        for k in bad:
            print("  non-finite:", k, flush=True)
    elif a.cmd == "run":
        assert st in (1, 2), "--stage 1 or 2"
        warm()
        run([j for j in specs() if stage(j) == st], a.raw, a.jobs, f"{NAME}_s{st}")
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
