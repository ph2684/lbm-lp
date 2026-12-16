"""v21b stage 3: the older cited records rerun in this design (notes/v21b-prereg.md section 11, as approved 2026-11-26).

    uv run python scripts/v21b_s3.py estimate
    uv run python scripts/v21b_s3.py check                     # stage 1-2 driver and specs unchanged, no shared key
    uv run python scripts/v21b_s3.py smoke --raw <dir>         # 4 replicas, 0.05 decay time; fails if a kernel compiles
    uv run python scripts/v21b_s3.py gate --raw <stage-2 dir>  # stop conditions of section 9, ruling 4, on stage 2
    uv run python scripts/v21b_s3.py rate                      # us per node, step and replica of the new arm kinds
    uv run python scripts/v21b_s3.py run --jobs 6 --raw <dir>  # -> <dir>/v21b_s3.jsonl, longest first
    uv run python scripts/v21b_s3.py compact --raw <dir>       # -> results/v21b_s3.jsonl.gz

The driver of stages 1 and 2 (``scripts/v21b_runs.py``) is imported, not changed.  No kernel and no other file is
changed.  Every arm runs through a runner of an earlier driver, chosen by ``drv``:

    line    v16_runs.one        (the walk on 1 x N: 100 records per decay time of theta, dA and dJy)
    run     v15_2_runs.one      (N x N: the walk, the attribution arms and RtN)
    v14c    v14_highomega.vc_one (single-step kicks along the double-precision trajectory: D, kappa)
    w       v16_runs.w_one      (single SR steps: D, kappa and the mass against their store floors)

The mixed-precision arm is the projected collision with FP32 arithmetic and the SR (or RtN) store (rule 1).  The walk
tests run fully 16-bit and uncorrected (rule 2).  Salt "v21b"; the cells are the defaults of section 3.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v21b_runs as d  # noqa: E402  (installs the cached kernels)

import v13_counter as c13  # noqa: E402
import v14_highomega as h  # noqa: E402
import v15_1_runs as runs  # noqa: E402
import v15_2_runs as base  # noqa: E402
import v16_runs as v16  # noqa: E402

NAME = "v21b_s3"
SALT = d.SALT
OA, OB, OC = d.OA, d.OB, d.OC
REST, CROSS, ALONG = d.REST, d.CROSS, d.ALONG
FMTS, RN = d.FMTS, d.RN
NN = [(n, OB) for n in (24, 38, 66, 96)] + [(n, OA) for n in (24, 38, 66)]
LINE = [(n, OB) for n in (16, 24, 48, 96, 192)] + [(n, OA) for n in (16, 24, 48, 96)]
W_OMS = (1.0, 1.9, OB, OA, OC)  # single steps: omega >= 1.9 and 1.0 for the growth of kappa (drop D7)
W_ARMS = (("std", "bgk", None), ("std", "l4w", None), ("proj", "bgk", None), ("proj", "bgk", "fp32"))
# sha256 of scripts/v21b_runs.py (CR removed) at the driver commit of stages 1 and 2, and of the sorted keys of its specs
DRIVER_SHA = "91cd3ac852c3180ec839342d922bc671af212d5b8886209f9ddf0e8ba78f916b"
SPECS_SHA = "ad3c941026e1a6bdc68264ee6445a86bd07701bcb4ce5ec7a6da61810671be2c"


def _kick(out, g, prec, nx, n, om, coll, arith=None):
    j = c13.P(g, "shear", prec, nx, n, om, 0.08, 8, coll, "bgk", "sr", ne=0.0, salt=SALT, delta=2.0 - om, drv="v14c")
    if arith:
        j["arith"] = arith
    out.append(j)


def _w(out, g, prec, om, U, coll, rates, arith):
    j = c13.P(g, "shear", prec, 1, 96, om, U, v16.W_STATES, coll, rates, "sr", ne=0.0, salt=SALT, delta=2.0 - om,
              drv="w")
    if arith:
        j["arith"] = arith
    out.append(j)


def specs():
    out = []
    # G11: the walk on 1 x N (BGK and proj), fully 16-bit, uncorrected, at rest, 64 replicas, 100 records per decay
    # time.  proj at 1.95 with N <= 96 is the walk arm of G3 (stage 1, the same run but the group) and is not repeated.
    for prec in FMTS:
        for n, om in LINE:
            for coll in ("std", "proj"):
                if not (coll == "proj" and om == OB and n < 192):
                    d._add(out, "G11", prec, n, om, REST, 64, coll=coll, nx=1, drv="line", marks=100)
    # G11k: the kicks of the G11 arms (D for the predicted phase, kappa for Eq. (sr))
    for prec in FMTS:
        for n, om in LINE:
            for coll in ("std", "proj"):
                _kick(out, "G11k", prec, 1, n, om, coll)
    # G13: the walk on N x N, fully 16-bit, uncorrected, at rest: BGK at every cell, proj at 1.98 (at 1.95: G2)
    for prec in FMTS:
        for n, om in NN:
            d._add(out, "G13", prec, n, om, REST, RN[n], coll="std")
            if om == OA:
                d._add(out, "G13", prec, n, om, REST, RN[n])
    # G13k: the kicks on N x N: BGK fully 16-bit, the mixed arm, proj fully 16-bit
    for prec in FMTS:
        for n, om in NN:
            for coll, arith in (("std", None), ("proj", "fp32"), ("proj", None)):
                _kick(out, "G13k", prec, n, n, om, coll, arith)
    # G14: attribution and RtN on N x N, uncorrected
    for prec in FMTS:
        for n in (24, 38):
            for om in (OB, OA):
                for fl in (CROSS, ALONG):
                    d._add(out, "G14", prec, n, om, fl, 32)  # (i) proj fully 16-bit
                    d._add(out, "G14", prec, n, om, fl, 32, arith="fp32")  # (i) the mixed arm
        for n, om in NN:
            d._add(out, "G14", prec, n, om, REST, RN[n], arith="fp32")  # (ii) the mixed arm at rest
    for n in (24, 38):
        for om in (OB, OA):
            for fl in (CROSS, ALONG):  # (iii) BGK fully 16-bit with RtN, shifted starts (as G5)
                d._add(out, "G14", "bf16", n, om, fl, 32, coll="std", rnd="rne", ysh=1)
    for prec in FMTS:
        for n, om in [(n, OB) for n in (24, 38, 66, 96)] + [(24, OA), (38, OA)]:
            d._add(out, "G14", prec, n, om, REST, RN[n], rnd="rne", arith="fp32", ysh=1)  # (iv) the mixed arm, RtN store
    # G15: single SR steps on 1 x 96 at U = 0.08; G15m: TRT at U = 0.01 (the binade argument)
    for prec in FMTS:
        for om in W_OMS:
            for coll, rates, arith in W_ARMS:
                _w(out, "G15", prec, om, 0.08, coll, rates, arith)
        for om in (1.9, OB, OA, OC):
            _w(out, "G15m", prec, om, 0.01, "std", "l4w", None)
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def cost(j):
    if j["drv"] == "w":  # the companion to 0.6 decay time, W_STATES states, one step of W_DRAWS draws per snapshot
        return 0.6 * d._nsr(j) * d.RATE["f64"]
    return d.cost(j)


def estimate():
    js = specs()
    by = {}
    for j in js:
        b = by.setdefault(j["blk"], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for g, (n, c) in by.items():
        print(f"stage 3 {g}: {n} runs, {c / 3600:.1f} core-h")
    print(f"total {len(js)} runs, {sum(cost(j) for j in js) / 3600:.1f} core-h; largest run "
          f"{max(cost(j) for j in js) / 3600:.2f} core-h")


def jit_compiled():
    """Signatures that a numba dispatcher of a loaded module compiled in this process instead of loading from the
    cache (any compile counts)."""
    from numba.core.dispatcher import Dispatcher
    out = []
    for m in list(sys.modules.values()):
        for nm, f in list(getattr(m, "__dict__", {}).items()):
            if isinstance(f, Dispatcher):
                miss = f.stats.cache_misses
                if miss:
                    out.append(f"{getattr(m, '__name__', '?')}.{nm}: {sum(miss.values())}")
    return sorted(set(out))


def one(j):
    dv = j["drv"]
    if dv == "w":
        r = v16.w_one(j)
    elif dv == "v14c":
        r = h.vc_one(j)
    elif dv == "line":
        r = v16.one(j)
    else:
        r = base.one(j)
    r["jit"] = jit_compiled()
    return r


def warm():
    """Every kernel of stage 3 loaded in the parent: the arms of stages 1-2, the single steps and the RtN store of the
    mixed arm."""
    d.warm()
    v16.warm()
    for kw in ({"coll": "proj", "arith": "fp32"}, {"coll": "proj", "arith": "fp32", "rounding": "rne", "ysh": 1},
               {"coll": "std", "rates": "l4w"}):
        j = c13.P("W", "shear", "bf16", 2, 8, OB, 0.08, 1, "std", "bgk", "sr", ne=0.0, salt="w", delta=2.0 - OB)
        a = h.HWLat(dict(j, **kw))
        a.step(2)
        a.companion().step(2)


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def specs_sha():
    return hashlib.sha256("\n".join(sorted(c13.jkey(j) for j in d.specs())).encode()).hexdigest()


def check():
    a, b = _sha(os.path.join(HERE, "v21b_runs.py")), specs_sha()
    print(f"driver of stages 1-2: {a} ({'unchanged' if a == DRIVER_SHA else 'CHANGED'})", flush=True)
    print(f"specs of stages 1-2: {b} ({'unchanged' if b == SPECS_SHA else 'CHANGED'})", flush=True)
    old = {c13.jkey(j) for j in d.specs()}
    new = [c13.jkey(j) for j in specs()]
    shared = [k for k in new if k in old]
    print(f"stage 3: {len(new)} runs, {len(shared)} keys shared with stages 1-2", flush=True)
    cell = lambda j: (j["prec"], j["ny"], j["om"])  # noqa: E731
    g11 = [cell(j) for j in specs() if j["blk"] == "G11" and j["coll"] == "proj"]
    walk = [cell(j) for j in d.specs() if j["blk"] == "G3" and j.get("marks") == 100 and not j.get("qcorr")]
    want = {(p, n, om) for p in FMTS for n, om in LINE}
    ok = set(g11).isdisjoint(walk) and set(g11) | set(walk) == want and len(g11) + len(walk) == len(want)
    print(f"proj walk arms of G11: {len(g11)} new, {len(walk)} from G3 of stage 1, every cell once: {ok}", flush=True)
    return a == DRIVER_SHA and b == SPECS_SHA and not shared and ok


GATE_SKIP = "the registered divergence: 24 x 24 at rest at omega = 1.99 (any group)"  # section 11.10, step 2; the
# first version exempted G1 only and stopped stage 3 on the G10 controls of the same cell (2026-11-27)


def gate(raw):
    """Stage 3 starts only if stage 2 is complete and shows no non-finite replica other than the registered one.
    Reads the counts of non-finite replicas and nothing else."""
    js = [j for j in d.specs() if d.stage(j) == 2]
    rows = c13.load(os.path.join(raw, "v21b_s2.jsonl"))
    miss = [c13.jkey(j) for j in js if c13.jkey(j) not in rows]
    bad = []
    for j in js:
        r = rows.get(c13.jkey(j))
        if r is None or not max(r.get("nf", [0]) or [0]):
            continue
        if j["nx"] == 24 and j["ny"] == 24 and abs(j["om"] - OC) < 1e-9 and not j.get("U0x") and not j.get("U0y"):
            continue
        bad.append(c13.jkey(j))
    print(f"stage 2: {len(rows)} of {len(js)} records, {len(miss)} missing, {len(bad)} with a non-finite replica "
          f"(not counting {GATE_SKIP})", flush=True)
    for k in bad:
        print("  non-finite:", k, flush=True)
    return not miss and not bad


def rate():
    """s per node, step and replica of the new arm kinds, one process, 0.1 decay time: the mixed arm with the RtN store
    on 24 x 24 and BGK on 1 x 96 (the walk)."""
    rows = []
    for nx, n, kw, est in ((24, 24, {"arith": "fp32", "rounding": "rne", "ysh": 1}, d.RATE["nn"]),
                           (1, 96, {"coll": "std"}, d.RATE["line"])):
        j = c13.P("R3", "shear", "bf16", nx, n, OB, 0.08, 32 if nx > 1 else 64, "proj", "bgk", "sr", ne=0.0,
                  salt="rate", delta=2.0 - OB, ndt=0.1)
        j.update(kw)
        t0 = time.time()
        r = base.one(j)
        s = (time.time() - t0) / (r["steps"] * nx * n * j["reps"])
        rows.append(s / est)
        print(f"rate {nx} x {n} {kw}: {s * 1e6:.2f} us per node, step and replica", flush=True)
    print(f"rate: largest measured / registered estimate = {max(rows):.2f} (stop if > 1.5)", flush=True)
    return max(rows)


def run(js, raw, njobs, name):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        runs._run(one, js, path, njobs, "v21b-s3", cost)
    finally:
        stop.set()
        th.join()
    return c13.load(path)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "check", "smoke", "gate", "rate", "run", "compact"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "check":
        sys.exit(0 if check() else 1)
    elif a.cmd == "gate":
        sys.exit(0 if gate(a.raw) else 1)
    elif a.cmd == "rate":
        warm()
        sys.exit(0 if rate() <= 1.5 else 3)
    elif a.cmd in ("smoke", "run"):
        warm()
        js = specs()
        if a.cmd == "smoke":  # every run of the walk and N x N arms; one single-step and one kick run per kind of arm
            pick = {}
            for j in js:
                if j["drv"] in ("w", "v14c"):
                    k = (j["blk"], j["coll"], j["rates"], j.get("arith"), j["prec"], j["U"])
                    if k not in pick or cost(j) < cost(pick[k]):
                        pick[k] = j
            js = [j for j in js if j["drv"] not in ("w", "v14c")] + list(pick.values())
            js = [dict(j, reps=4, ndt=0.05, salt=j["salt"] + "smoke") for j in js]
        parent = jit_compiled()
        print(f"compiled in the parent after warm: {parent or 'none'}", flush=True)
        rows = run(js, a.raw, a.jobs, NAME + ("_smoke" if a.cmd == "smoke" else ""))
        nf = [k for k, r in rows.items() if max(r.get("nf", [0]) or [0]) > 0]
        jit = sorted({x for r in rows.values() for x in r.get("jit", [])})
        print(f"{a.cmd}: {len(rows)} of {len(js)} runs recorded, {len(nf)} with a non-finite replica; compiled in a "
              f"worker: {jit or 'none'}", flush=True)
        for k in nf:
            print("  non-finite:", k, flush=True)
        if a.cmd == "smoke" and (parent or jit or nf or len(rows) != len(js)):
            sys.exit(1)
    else:
        rows = c13.load(os.path.join(a.raw, f"{NAME}.jsonl"))
        with gzip.open(os.path.join(runs.RES, f"{NAME}.jsonl.gz"), "wt", encoding="utf-8") as fh:
            for key in sorted(rows):
                fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
        print(len(rows), "records")


if __name__ == "__main__":
    main()
