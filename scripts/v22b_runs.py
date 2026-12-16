"""v22b: the registered runs of notes/v22b-prereg.md (a run-level component in 32-replica runs?).

    uv run python scripts/v22b_runs.py estimate
    uv run python scripts/v22b_runs.py check                    # v22 check (v21b pair bit for bit); v22b starts distinct
    uv run python scripts/v22b_runs.py smoke --raw <dir>        # one FP16 24 x 24 pair of 32 replicas, salt "v22bsmoke"
    uv run python scripts/v22b_runs.py run --jobs 6 --raw <dir> # -> <dir>/v22b_runs.jsonl, longest first
    uv run python scripts/v22b_runs.py compact --raw <dir>      # -> results/v22b_runs.jsonl.gz

Each run is the v21b G1 pair at 1.95 without a flow with R = 32 replicas, as in v21b (the same spec builder, seed rule
and draw layout; `v22_runs._one_spec`), with the block "V22B" and the salt "v22bk<k>" of run k.  No kernel and no
other file is changed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v22_runs as v  # noqa: E402  (v21b spec builder, runner, seed rule)

import v13_counter as c13  # noqa: E402
import v15_1_runs as runs  # noqa: E402

NAME = "v22b"
R = 32
K = {("fp16", 24): 64, ("fp16", 38): 48, ("bf16", 24): 64}  # runs per cell, each a pair (fully 16-bit, mixed)


def _spec(prec, n, k, ar, salt=None):
    return dict(v._one_spec(prec, n, k, ar, reps=R, salt=salt or f"v22bk{k}"), blk="V22B")


def specs():
    out = [_spec(prec, n, k, ar) for (prec, n), kk in K.items() for k in range(kk) for ar in v.ARMS]
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def estimate():
    js = specs()
    for (prec, n), kk in K.items():
        sel = [j for j in js if (j["prec"], j["ny"]) == (prec, n)]
        print(f"{prec} {n} x {n}: {len(sel)} runs ({kk} pairs of {R}), {sum(v.b.cost(j) for j in sel) / 3600:.2f} core-h "
              f"(registered rate), {sum(v.b._nsr(j) for j in sel) * v.SLOW / 3600:.2f} (pessimistic)")
    tot = sum(v.b._nsr(j) for j in js) * v.SLOW
    print(f"total {len(js)} runs, {sum(v.b.cost(j) for j in js) / 3600:.1f} core-h at the registered rate, "
          f"{tot / 3600:.1f} pessimistic ({2 * tot / 3600:.1f} with x 2); longest run "
          f"{max(v.b._nsr(j) for j in js) * v.SLOW / 3600:.2f} h")


def check():
    v.check()  # the v22 starts, and the v21b G1 FP16 24 x 24 pair at 1.95 at rest bit for bit through this code
    js = specs()
    s = {}
    for j in js:
        s.setdefault(v.seed(j), set()).add((j["prec"], j["ny"], j["chunk"]))
    assert all(len(x) == 1 for x in s.values()), "two v22b runs share a start"
    other = {v.seed(j) for j in v.specs()}
    with gzip.open(os.path.join(runs.RES, "v21b_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        other |= {v.seed(json.loads(x)["spec"]) for x in fh}
    assert not set(s) & other, "a v22b start equals a v21b or v22 start"
    print(f"v22b: {len(js)} runs, {len(s)} distinct starts, none shared with v21b or v22", flush=True)


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}_runs.jsonl"))
    keys = {c13.jkey(j) for j in specs()}
    assert set(rows) == keys, f"{len(keys - set(rows))} runs missing, {len(set(rows) - keys)} unexpected"
    with gzip.open(os.path.join(runs.RES, "v22b_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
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
        v.b.warm()
        check()
    elif a.cmd == "smoke":
        v.b.warm()
        js = [_spec("fp16", 24, 0, ar, salt="v22bsmoke") for ar in v.ARMS]
        v.b.run(js, a.raw, min(a.jobs, 2), f"{NAME}_smoke")
        rows = c13.load(os.path.join(a.raw, f"{NAME}_smoke.jsonl"))
        bad = [k for k, r in rows.items() if max(r.get("nf", [0]) or [0]) > 0]
        print(f"smoke: {len(rows)} of {len(js)} runs recorded, {len(bad)} with a non-finite replica", flush=True)
    elif a.cmd == "run":
        v.b.warm()
        v.b.run(specs(), a.raw, a.jobs, f"{NAME}_runs")
    else:
        compact(a.raw)


if __name__ == "__main__":
    main()
