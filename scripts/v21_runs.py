"""v21: the registered runs of notes/v21-prereg.md (runs that complete the design).

    uv run python scripts/v21_runs.py estimate
    uv run python scripts/v21_runs.py warm                           # load (or compile once) every kernel of the design
    uv run python scripts/v21_runs.py verify                         # committed records reproduced bit for bit
    uv run python scripts/v21_runs.py smoke --raw <dir>              # every arm, 4 replicas, 1/20 decay time
    uv run python scripts/v21_runs.py run --jobs 6 --raw <dir>       # -> <dir>/v21_runs.jsonl (longest first)
    uv run python scripts/v21_runs.py compact --raw <dir>            # -> results/v21_runs.jsonl.gz

Every arm is an arm of scripts/v15_2_runs.py (``base.one`` = ``v15_1_runs.one`` with ``v15_1_mass.LatQ``), built by
``v15_1_runs._add``; no kernel is new.  SR arms: increment-form MRT ``irb`` with every rate omega, the correction of the
total mass and the total momentum (``qcorr``/``qmass`` = 1, added by SR, totals in double precision), U = 0.08, salt
"v21"; a pair is the fully 16-bit arm and the mixed-precision arm (``arith`` = "fp32") with the same keys otherwise,
hence the same start.  Partners of committed fully 16-bit records (blocks D at 96 x 96 and F at 24 x 24) take the spec
of the record with ``arith`` = "fp32" and the name of the v21 block (the seed reads neither).  Block H: RtN, BGK
(``std``) and the projected collision (``proj``) on 1 x N, start rounded by RtN, shifted replicas, no correction, as
v16 block R.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v15_2_runs as base  # noqa: E402  (installs the cached kernels)

import v13_counter as c13  # noqa: E402
import v15_1_runs as runs  # noqa: E402

RES = runs.RES
NAME = "v21_runs"
SALT = "v21"
OA, OB, OC = runs.OA, runs.OB, 1.99  # omega = 1.98, 1.95, 1.99 (run values 1.9796908, 1.9498533, 1.99)
OD, OE = 2.0 - 0.030, 2.0 - 0.014  # omega = 1.97, 1.986 (as v15_1_mech.DELTAS)
REST, CROSS, ALONG = runs.REST, runs.CROSS, runs.ALONG
COR = dict(qcorr=1, qround="sr", qmass=1)


def _pair(out, blk, prec, n, om, fl, reps, nx=None):
    for ar in (None, "fp32"):
        runs._add(out, blk, prec, n, om, fl, "irb", "sr", reps, nx=nx, arith=ar, **COR)
        out[-1]["salt"] = SALT


def _load(name):
    with gzip.open(os.path.join(RES, f"{name}.jsonl.gz"), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def partners():
    """Mixed-precision partners of committed fully 16-bit records of v15.1 (mass): A at 96 x 96, omega = 1.95, at rest,
    both formats (block D); H at 24 x 24, omega = 1.97 and 1.986, across (block F)."""
    out = []
    for r in _load("v15_1_mass"):
        s = r["spec"]
        if s.get("arith") or not s.get("qmass"):
            continue
        if s["blk"] == "A" and s["ny"] == 96 and s["om"] == OB and not s.get("U0x") and not s.get("U0y"):
            out.append(dict(s, arith="fp32", blk="D"))
        elif (s["blk"] == "H" and s["ny"] == 24 and s["om"] in (OD, OE) and s["U"] == 0.08 and s.get("U0y") == 0.08
              and not s.get("pb") and not s.get("gm")):
            out.append(dict(s, arith="fp32", blk="F"))
    assert sorted((j["blk"], j["prec"], j["om"]) for j in out) == sorted(
        [("D", "bf16", OB), ("D", "fp16", OB), ("F", "bf16", OD), ("F", "bf16", OE)]), out
    return out


def specs():
    out = []
    # A: BF16 66 x 66 at 1.99, across and at rest (the rest pair added by the first author's decision of 2026-11-25)
    for fl in (CROSS, REST):
        _pair(out, "A", "bf16", 66, OC, fl, 16)
    # B: FP16 24 x 24 at 1.98 at rest
    _pair(out, "B", "fp16", 24, OA, REST, 32)
    # C: FP16 at 1.99, across on 24, 38, 66; at rest on 38, 66 (added 2026-11-25; 24 x 24 at rest not run)
    for n, reps in ((24, 32), (38, 32), (66, 16)):
        _pair(out, "C", "fp16", n, OC, CROSS, reps)
    for n, reps in ((38, 32), (66, 16)):
        _pair(out, "C", "fp16", n, OC, REST, reps)
    # D: FP16 66 x 66 at 1.95 across and along; the mixed-precision partners at 96 x 96 at rest (partners())
    for fl in (CROSS, ALONG):
        _pair(out, "D", "fp16", 66, OB, fl, 16)
    # E: FP16 66 x 66 at 1.98 at rest and across
    for fl in (REST, CROSS):
        _pair(out, "E", "fp16", 66, OA, fl, 16)
    # F: BF16 38 x 38 across at 1.97 and 1.986; the mixed-precision partners at 24 x 24 (partners())
    for om in (OD, OE):
        _pair(out, "F", "bf16", 38, om, CROSS, 32)
    # G: FP16 1 x N at 1.98 with the correction, pairs, 64 replicas (as v16 L)
    for n in (16, 24, 48, 96):
        _pair(out, "G", "fp16", n, OA, REST, 64, nx=1)
    # H: RtN on 1 x N at 1.95, BGK and the projected collision, 16 shifted starts, no correction (as v16 R)
    for prec in ("bf16", "fp16"):
        for n in (24, 48, 96, 192):
            for coll in ("std", "proj"):
                runs._add(out, "H", prec, n, OB, REST, coll, "rne", 16, nx=1, start="rtn", ysh=1)
                out[-1]["salt"] = SALT
    out += partners()
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def cost(j):
    return runs.cost(j)


def estimate():
    by = {}
    for j in specs():
        b = by.setdefault(j["blk"], [0, 0.0])
        b[0] += 1
        b[1] += cost(j)
    for k, (n, c) in sorted(by.items()):
        print(f"block {k}: {n} runs, {c / 3600:.2f} core-h (at {runs.RATE * 1e6:.1f} us per node, step and replica)")
    js = specs()
    print(f"total {len(js)} runs, {sum(cost(j) for j in js) / 3600:.2f} core-h at {runs.RATE * 1e6:.1f} us; "
          f"{sum(cost(j) for j in js) / runs.RATE * 2.0e-6 / 3600:.2f} at 2.0 us; "
          f"largest run {max(cost(j) for j in js) / 3600:.2f} core-h")


def warm():
    """Every kernel of the design in the parent (with the caches of v15_2_kern only loaded), BGK under RtN included."""
    base.warm()
    j = c13.P("W", "shear", "bf16", 1, 8, OB, 0.08, 1, "std", "bgk", "rne", ne=0.0, salt="w", delta=2.0 - OB, ndt=1.0,
              start="rtn", ysh=1)
    for prec in ("bf16", "fp16"):
        for coll in ("std", "proj"):
            a = runs.Lat16(dict(j, prec=prec, coll=coll))
            a.step(2)
            a.companion().step(2)


def verify():
    """Committed records reproduced bit for bit through this module's runner: v16 R (RtN, irb, 1 x 24, BF16), v16 L
    (FP16 1 x 16 at 1.95, corrected, both schemes), v15.1 (mass) A (FP16 24 x 24 at 1.95 at rest, both schemes)."""
    picks = []
    for r in _load("v16_runs"):
        s = r["spec"]
        if s["blk"] == "R" and s["prec"] == "bf16" and s["ny"] == 24:
            picks.append(r)
        elif s["blk"] == "L" and s["prec"] == "fp16" and s["ny"] == 16 and s["om"] == OB and s.get("qmass"):
            picks.append(r)
    for r in _load("v15_1_mass"):
        s = r["spec"]
        if s["blk"] == "A" and s["prec"] == "fp16" and s["ny"] == 24 and not s.get("U0x") and not s.get("U0y"):
            picks.append(r)
    assert len(picks) == 5, len(picks)
    for ref in picks:
        s = ref["spec"]
        runs.M_MARKS = s.get("marks", 20)
        r = base.one(s)
        runs.M_MARKS = 20
        same = all(r[q] == ref[q] for q in ("t", "theta", "dA", "dM", "dJx", "dJy", "erel"))
        print(f"{s['blk']} {s['prec']} {s['nx']} x {s['ny']} {s['rounding']} {s.get('arith') or '16'}: "
              f"{'bit-identical' if same else 'DIFFERENT'}", flush=True)
        assert same


def run(js, raw, njobs, name=NAME):
    os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, f"{name}.jsonl")
    stop = threading.Event()
    th = threading.Thread(target=base._monitor, args=(os.path.join(raw, f"{name}.mem.log"), stop), daemon=True)
    th.start()
    try:
        runs._run(base.one, js, path, njobs, "v21", cost)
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
    ap.add_argument("cmd", choices=("estimate", "warm", "verify", "smoke", "run", "compact"))
    ap.add_argument("--block", default="A,B,C,D,E,F,G,H")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "warm":
        warm()
        print("warm ok", flush=True)
    elif a.cmd == "verify":
        warm()
        verify()
    elif a.cmd == "smoke":
        warm()
        js = [dict(j, reps=4, ndt=0.05, salt=j["salt"] + "smoke") for j in specs()]
        run(js, a.raw, a.jobs, name=NAME + "_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if max(r.get("nf", [0])) > 0]
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
    elif a.cmd == "run":
        warm()
        run([j for j in specs() if j["blk"] in a.block.split(",")], a.raw, a.jobs)
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
