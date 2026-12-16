"""Is the irregular TGV branch (over-decay / growth at small sigma) a 16-bit effect or BGK itself?

    uv run python scripts/tgv_diag.py [--jobs 9] --raw-a DIR_A [--raw DIR]   # -> DIR/tgv_diag.jsonl, results/tgv_diag.{json,md}

For irregular-branch configurations of batch A (``tgv_crossover.py``, same keys, so the same dithered initial
states), replicas 0-3 are advanced in fp64 arithmetic from the 16-bit dithered initial state ("seeded fp64").
Three decay rates in lambda_64 t in [0.2, 1] and [1, 2], each relative to nu |k|^2:

* 16-bit: the batch A replicas 0-3 (fp16 / bf16 arithmetic);
* seeded fp64: same initial state, fp64 arithmetic -- BGK seeded by an ulp-size perturbation;
* pure fp64: the batch A reference (exact initial state, fp64) -- BGK itself at that (N, omega).

beta is the rate over that of the pure fp64 run minus 1, as in the scan.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import second_var_runs as SV  # noqa: E402
from tgv_crossover import load, nu_of_x, work_rep  # noqa: E402

# (format, X, N): batch A rows of the irregular branch -- over-decay and growth, both formats
CASES = [("fp16", 5.657, 32), ("fp16", 8.0, 24), ("fp16", 4.0, 48),  # over-decay
         ("fp16", 2.0, 48), ("fp16", 2.0, 64),  # growth (lost replicas / late growth)
         ("bf16", 4.0, 12), ("bf16", 0.25, 128),  # over-decay
         ("bf16", 2.0, 16), ("bf16", 1.0, 32)]  # growth
XGRID = [0.25 * 2 ** (i / 2) for i in range(15)]
REPS = 4


def job_of(prec, x, n):
    x = min(XGRID, key=lambda g: abs(g / x - 1))  # the exact grid value, so the key matches batch A
    return SV.job("G", "tgv", prec, n, nu_of_x(x, n, prec))


def rel_rates(t, a, lam):
    """Decay rate / lam in the two windows, per replica (nan if the amplitude leaves (0, inf))."""
    t = np.asarray(t, float)
    a = np.asarray(a, float)
    if a.ndim == 1:
        a = a[:, None]
    out = []
    for w in SV.WINDOWS:
        out.append((SV.rates(t, a, w, lam) / lam).tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--raw-a", required=True)
    ap.add_argument("--raw", default="results")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "tgv_diag.jsonl")
    done = {}
    if os.path.exists(raw):
        for line in open(raw):
            p = json.loads(line)
            done[(p["key"], p["rep"])] = p
    js = [job_of(*c) for c in CASES]
    todo = [(j, r) for j in js for r in range(REPS) if (SV.key(j), r) not in done]
    print(f"{len(todo)} tasks", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        for fu in as_completed([ex.submit(work_rep, j, r, "fp64") for j, r in todo]):
            p = fu.result()
            done[(p["key"], p["rep"])] = p
            fh.write(json.dumps(p) + "\n")
            fh.flush()
            print(f"{p['key']} rep {p['rep']} ({p['seconds']:.0f} s)", flush=True)
    A = load(os.path.join(args.raw_a, "tgv_crossover.jsonl"))
    out, L = [], ["# Seeded-fp64 diagnostic of the irregular TGV branch (scripts/tgv_diag.py)", "",
                  "Rates relative to nu |k|^2 in lambda_64 t in [0.2, 1] / [1, 2]; replicas 0-3 (16-bit, seeded "
                  "fp64) and the single pure fp64 run.  beta = rate / pure-fp64 rate - 1, mean over replicas "
                  "(range in brackets); lost = replicas with a non-finite or non-positive amplitude in the window.", "",
                  "| format | X | N | omega | pure fp64 rate / nu k^2 | 16-bit beta [0.2, 1] | seeded fp64 beta [0.2, 1] "
                  "| 16-bit beta [1, 2] | seeded fp64 beta [1, 2] |", "|---|---|---|---|---|---|---|---|---|"]
    for (prec, x, n), j in zip(CASES, js):
        k = SV.key(j)
        ref = A[SV.key(SV.job("R", "tgv", "fp64", j["n"], j["nu"], reps=1))]
        g = A[k]
        lam = SV.lam0(j)
        r64 = rel_rates(ref["t"], ref["amp"], lam)
        r16 = rel_rates(g["t"], np.asarray(g["amp"], float)[:, :REPS], lam)
        parts = [done[(k, r)] for r in range(REPS)]
        rs = rel_rates(parts[0]["t"], np.array([p["amp"] for p in parts]).T, lam)
        row = {"prec": prec, "X": x, "n": n, "omega": j["omega"], "pure64": [w[0] for w in r64],
               "beta16": [[v / r64[i][0] - 1 for v in r16[i]] for i in range(2)],
               "beta_seeded64": [[v / r64[i][0] - 1 for v in rs[i]] for i in range(2)]}
        out.append(row)

        def s(v):
            v = np.array(v, float)
            f = v[np.isfinite(v)]
            lost = len(v) - len(f)
            if not len(f):
                return "all lost"
            return f"{f.mean():+.3f} ({f.min():+.2f} ... {f.max():+.2f})" + (f", {lost} lost" if lost else "")
        L.append(f"| {prec} | {x:.2f} | {n} | {j['omega']:.4f} | {r64[0][0]:.4f} / {r64[1][0]:.4f} | "
                 f"{s(row['beta16'][0])} | {s(row['beta_seeded64'][0])} | {s(row['beta16'][1])} | "
                 f"{s(row['beta_seeded64'][1])} |")
    json.dump(out, open(os.path.join(ROOT, "results", "tgv_diag.json"), "w"), indent=1)
    open(os.path.join(ROOT, "results", "tgv_diag.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
