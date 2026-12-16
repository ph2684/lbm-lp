"""v22: the registered runs of notes/v22-prereg.md (does the store floor break at 1.95 without a uniform flow?).

    uv run python scripts/v22_runs.py estimate
    uv run python scripts/v22_runs.py check                    # salts and seeds distinct; two v21b records bit for bit
    uv run python scripts/v22_runs.py smoke --raw <dir>        # one 8-replica chunk, FP16 24 x 24, salt "v22smoke"
    uv run python scripts/v22_runs.py run --jobs 6 --raw <dir> # -> <dir>/v22_runs.jsonl, longest first
    uv run python scripts/v22_runs.py compact --raw <dir>      # -> results/v22_runs.jsonl.gz

No kernel and no other file is changed.  Each run is a v21b G1 pair at 1.95 without a flow, built by
``v21b_runs._add`` (projected collision, SR, the correction of the total mass and momentum, U = 0.08, one decay time;
the fully 16-bit arm and the mixed arm ``arith`` = "fp32" from the same start) and run by ``v15_2_runs.one`` unchanged.
The only differences from v21b are the block "V22", 8 replicas per run and the salt "v22c<chunk>" of each chunk.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v21b_runs as b  # noqa: E402  (installs the cached kernels; the v21b spec builder and runner)

import v13_counter as c13  # noqa: E402
import v15_1_runs as runs  # noqa: E402

NAME = "v22"
OM = b.OB  # 2 - omega = 0.0501 (1.95), as G1 of v21b
CHUNK = 8
NREP = {"fp16": {24: 128, 38: 128, 66: 64, 96: 32}, "bf16": {24: 128, 38: 128}}
ARMS = (None, "fp32")  # fully 16-bit, mixed precision
SLOW = 4.06e-6  # s per node, step and replica: the slowest v21b G1 run at 1.95 without a flow (pessimistic rate)


def _one_spec(prec, n, c, ar, reps=CHUNK, salt=None):
    out = []
    b._add(out, "V22", prec, n, OM, b.REST, reps, arith=ar, chunk=c, **b.COR)
    out[-1]["salt"] = salt or f"v22c{c}"
    return out[-1]


def specs():
    out = [_one_spec(prec, n, c, ar) for prec, d in NREP.items() for n, r in d.items() for c in range(r // CHUNK)
           for ar in ARMS]
    keys = [c13.jkey(j) for j in out]
    assert len(set(keys)) == len(keys)
    return out


def seed(j):
    """The seed of the start (v13_counter.Lat): the same for the two arms of a chunk, distinct otherwise."""
    return zlib.crc32(f"{c13.TAG}|{j['flow']}|{j['prec']}|{j['nx']}|{j['ny']}|{j['om']!r}|{j['U']!r}|"
                      f"{j.get('U0x', 0.0)!r}|{j.get('U0y', 0.0)!r}|{j['reps']}|{j.get('salt', '')}".encode())


def estimate():
    js = specs()
    by = {}
    for j in js:
        k = (j["prec"], j["ny"])
        x = by.setdefault(k, [0, 0.0, 0.0])
        x[0] += 1
        x[1] += b.cost(j)
        x[2] += b._nsr(j) * SLOW
    for (p, n), (k, c, s) in sorted(by.items()):
        print(f"{p} {n} x {n}: {k} runs, {c / 3600:.2f} core-h (registered rate), {s / 3600:.2f} (pessimistic)")
    tot = sum(x[2] for x in by.values())
    print(f"total {len(js)} runs, {sum(x[1] for x in by.values()) / 3600:.1f} core-h at the registered rate, "
          f"{tot / 3600:.1f} pessimistic ({2 * tot / 3600:.1f} with x 2); longest run "
          f"{max(b._nsr(j) for j in js) * SLOW / 3600:.2f} h")


def check():
    """Salts distinct per chunk, the seeds of all starts distinct (and distinct from the v21b G1 starts at 1.95 without
    a flow); then the v21b G1 FP16 24 x 24 pair at 1.95 without a flow reproduced bit for bit through this module's spec
    builder and runner, so that the code that runs v22 is the code that ran v21b."""
    js = specs()
    s = {}
    for j in js:
        s.setdefault(seed(j), set()).add((j["prec"], j["ny"], j["chunk"]))
    assert all(len(v) == 1 for v in s.values()), "two chunks share a start"
    with gzip.open(os.path.join(runs.RES, "v21b_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        old = [json.loads(x)["spec"] for x in fh if '"blk":"G1"' in x]
    old = [x for x in old if abs(x["om"] - OM) < 1e-9 and not x.get("U0x") and not x.get("U0y")]
    assert old and not {seed(x) for x in old} & set(s), "a v22 start equals a v21b start"
    print(f"{len(js)} runs, {len(s)} distinct starts, none shared with the {len(old)} v21b G1 runs at 1.95 at rest",
          flush=True)
    for ar in ARMS:
        ref = [x for x in old if x["prec"] == "fp16" and x["ny"] == 24 and x.get("arith") == ar]
        assert len(ref) == 1
        mine = dict(_one_spec("fp16", 24, 0, ar, reps=ref[0]["reps"], salt=b.SALT), blk="G1")
        mine.pop("chunk")
        assert c13.jkey(mine) == c13.jkey(ref[0]), (c13.jkey(mine), c13.jkey(ref[0]))
        with gzip.open(os.path.join(runs.RES, "v21b_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
            rec = next(json.loads(x) for x in fh if json.loads(x)["key"] == c13.jkey(ref[0]))
        r = b.one(mine)
        same = all(r[q] == rec[q] for q in ("t", "theta", "dA", "dM", "dJx", "dJy", "erel"))
        print(f"v21b G1 FP16 24 x 24 1.95 rest {'mixed' if ar else '16-bit'}: "
              f"{'bit-identical' if same else 'DIFFERENT'}", flush=True)
        assert same


def compact(raw):
    rows = c13.load(os.path.join(raw, f"{NAME}_runs.jsonl"))
    keys = {c13.jkey(j) for j in specs()}
    assert set(rows) == keys, f"{len(keys - set(rows))} runs missing, {len(set(rows) - keys)} unexpected"
    with gzip.open(os.path.join(runs.RES, "v22_runs.jsonl.gz"), "wt", encoding="utf-8") as fh:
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
        js = [_one_spec("fp16", 24, 0, ar, salt="v22smoke") for ar in ARMS]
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
