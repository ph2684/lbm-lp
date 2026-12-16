"""v23: the registered runs of notes/v23-design.md (the two schemes on N x N lattices at omega = 1.9).

    uv run python scripts/v23_runs.py estimate
    uv run python scripts/v23_runs.py check                    # v21b pair bit for bit (v22 check); v23 specs and starts
    uv run python scripts/v23_runs.py smoke --raw <dir>        # one FP16 24 x 24 pair at rest, 32 replicas, "v23smoke"
    uv run python scripts/v23_runs.py run --jobs 6 --raw <dir> # -> <dir>/v23_runs.jsonl, longest first
    uv run python scripts/v23_runs.py compact --raw <dir>      # -> results/v23_runs.jsonl.gz

Each run is a v21b G1 pair (``v21b_runs._add`` with ``COR``, run by ``v15_2_runs.one`` unchanged): projected collision,
BGK rates, SR, the correction of the total mass and momentum, U = 0.08, one decay time, the fully 16-bit arm and the
mixed arm ``arith`` = "fp32" from the same start.  Only omega = 1.9, the block "V23", 32 replicas per run and the salt
"v23k<k>" of run k differ.  No kernel and no other file is changed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v22_runs as v  # noqa: E402  (v21b spec builder and runner, seed rule, v21b bit-for-bit check)
import v22b_runs as v22b  # noqa: E402

import v13_counter as c13  # noqa: E402
import v15_1_runs as runs  # noqa: E402

b = v.b
NAME = "v23"
OM = 1.9
R = 32
FMTS = ("fp16", "bf16")
FLOWS = (b.REST, b.CROSS)
K = {24: 8, 38: 8, 66: 4}  # runs (pairs of 32 replicas) per condition: 256, 256, 128 replicas per arm
NOMINAL = 2.6e-6  # s per node, step and replica: the median logged v21b/v22/v22b N x N rate (registration section 4)


def _spec(prec, n, fl, k, ar, salt=None):
    out = []
    b._add(out, "V23", prec, n, OM, fl, R, arith=ar, chunk=k, **b.COR)
    out[-1]["salt"] = salt or f"v23k{k}"
    return out[-1]


def specs():
    out = [_spec(prec, n, fl, k, ar) for prec in FMTS for n, kk in K.items() for fl in FLOWS for k in range(kk)
           for ar in v.ARMS]
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def estimate():
    js = specs()
    by = {}
    for j in js:
        x = by.setdefault((j["prec"], j["ny"]), [0, 0.0, 0.0])
        x[0] += 1
        x[1] += b._nsr(j) * NOMINAL
        x[2] += b._nsr(j) * v.SLOW
    for (p, n), (k, c, s) in sorted(by.items()):
        print(f"{p} {n} x {n}: {k} runs, {c / 3600:.2f} core-h nominal, {s / 3600:.2f} pessimistic")
    nom, pes = sum(x[1] for x in by.values()), sum(x[2] for x in by.values())
    print(f"total {len(js)} runs, {nom / 3600:.1f} core-h nominal, {pes / 3600:.1f} pessimistic; longest run "
          f"{max(b._nsr(j) for j in js) * NOMINAL / 3600:.2f}-{max(b._nsr(j) for j in js) * v.SLOW / 3600:.2f} h")


def check():
    """The v22 check (the v21b G1 FP16 24 x 24 pair at 1.95 at rest bit for bit through this code); every v23 spec
    equals its v21b G1 counterpart at 1.95 except omega, block, salt, chunk and replicas; the starts are distinct and
    none is shared with v21b, v22 or v22b."""
    v.check()
    js = specs()
    with gzip.open(os.path.join(runs.RES, "v21b_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        old = [json.loads(x)["spec"] for x in fh]
    g1 = {(s["prec"], s["ny"], s.get("U0x", 0.0), s.get("U0y", 0.0), s.get("arith")): s for s in old
          if s["blk"] == "G1" and abs(s["om"] - v.OM) < 1e-9 and s["nx"] == s["ny"]}
    skip = ("om", "delta", "blk", "salt", "chunk", "reps")
    for j in js:
        ref = g1[(j["prec"], j["ny"], j.get("U0x", 0.0), j.get("U0y", 0.0), j.get("arith"))]
        a = {k: x for k, x in j.items() if k not in skip}
        r = {k: x for k, x in ref.items() if k not in skip}
        assert a == r, (c13.jkey(j), set(a.items()) ^ set(r.items()))
        assert j["om"] == OM and abs(j["delta"] - (2.0 - OM)) < 1e-15
    print(f"v23: {len(js)} specs equal their v21b G1 counterparts at 1.95 but for omega, block, salt, chunk, replicas",
          flush=True)
    s = {}
    for j in js:
        s.setdefault(v.seed(j), set()).add((j["prec"], j["ny"], j.get("U0y", 0.0), j["chunk"]))
    assert all(len(x) == 1 for x in s.values()), "two v23 runs share a start"
    assert len(s) == len(js) // 2
    other = {v.seed(x) for x in old} | {v.seed(j) for j in v.specs()} | {v.seed(j) for j in v22b.specs()}
    assert not set(s) & other, "a v23 start equals a v21b, v22 or v22b start"
    print(f"v23: {len(js)} runs, {len(s)} distinct starts, none shared with v21b, v22 or v22b", flush=True)


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}_runs.jsonl"))
    keys = {c13.jkey(j) for j in specs()}
    assert set(rows) == keys, f"{len(keys - set(rows))} runs missing, {len(set(rows) - keys)} unexpected"
    with gzip.open(os.path.join(runs.RES, "v23_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for key in sorted(rows):
            fh.write(json.dumps(rows[key], separators=(",", ":")) + "\n")
    print(len(rows), "records")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("estimate", "check", "smoke", "run", "compact"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--raw", default=os.path.join(runs.ROOT, "raw"))
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    elif a.cmd == "check":
        b.warm()
        check()
    elif a.cmd == "smoke":
        b.warm()
        js = [_spec("fp16", 24, b.REST, 0, ar, salt="v23smoke") for ar in v.ARMS]
        b.run(js, a.raw, min(a.jobs, 2), f"{NAME}_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if max(r.get("nf", [0]) or [0]) > 0]
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
    elif a.cmd == "run":
        b.warm()
        b.run(specs(), a.raw, a.jobs, f"{NAME}_runs")
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
