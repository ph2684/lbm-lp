"""Runs for the sqrt(nu) theory (notes/sqrt-nu-theory.md), column shear wave, RNE.

    uv run python scripts/theory_runs.py [--jobs 18] [--only base,noise,trt,linear]

Kernel: scripts/theory_lab.py (bit-identical to lbmlp.fast for BGK).  Every
row measures beta over lambda_64 t in [0.2, 1] (16 replicas, dithered initial
state as scripts/second_var_runs.py) and the ghost amplitudes gP, gQ (ulp).
Blocks:

* ``base``: fp16 / bf16, chi in {0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10}, N = 8 ... 256
  (omega in [1, 1.996]): the collapse variable;
* ``noise``: Gaussian noise of 0.25 ... 8 ulp per step injected into Pi_xy;
* ``trt``: TRT, antisymmetric rate 2 - sigma_m for sigma_m in {sigma, 0.1, 0.5, 1, 1.5};
* ``linear``: linear equilibrium.
Finished rows go to results/theory_runs.jsonl (skipped on restart).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(__file__))
from theory_lab import decay  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
NS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
CHIS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
POINTS = [("fp16", 64, 1.5), ("fp16", 32, 1.9), ("fp16", 64, 1.9), ("bf16", 32, 1.5), ("bf16", 16, 1.8),
          ("bf16", 16, 1.9), ("bf16", 32, 1.9), ("fp16", 32, 1.98)]


def nu_of(om):
    return (1 / om - 0.5) / 3


def om_of(nu):
    return 1 / (3 * nu + 0.5)


def kh2(n):
    return 4 * math.sin(math.pi / n) ** 2


def jobs(only):
    out = []
    if "base" in only:
        for prec in ("fp16", "bf16"):
            for chi in CHIS:
                for n in NS:
                    nu = chi * EPS[prec] / (2 * math.pi / n) ** 2
                    if 1.0 <= om_of(nu) <= 1.996:
                        out.append({"block": "base", "prec": prec, "n": n, "nu": nu})
    if "decouple" in only:  # threshold chi* vs the odd-ghost rate at fixed nu (N scans chi)
        for prec, om in (("fp16", 1.9), ("fp16", 1.5), ("bf16", 1.9), ("bf16", 1.5)):
            for n in (8, 12, 16, 24, 32, 48, 64, 96, 128):
                for sm in (0.02, 0.1, 0.5, 1.0, 2 - om):
                    out.append({"block": "decouple", "prec": prec, "n": n, "nu": nu_of(om), "sigma_m": sm})
    for prec, n, om in POINTS:
        nu = nu_of(om)
        if "noise" in only:
            out += [{"block": "noise", "prec": prec, "n": n, "nu": nu, "noise": a} for a in (0.25, 0.5, 1, 2, 4, 8)]
        if "trt" in only:
            out += [{"block": "trt", "prec": prec, "n": n, "nu": nu, "sigma_m": sm} for sm in
                    (2 - om, 0.02, 0.1, 0.5, 1.0, 1.5)]
        if "linear" in only:
            out.append({"block": "linear", "prec": prec, "n": n, "nu": nu, "linear": True})
        out.append({"block": "base", "prec": prec, "n": n, "nu": nu})
    seen, uniq = set(), []
    for j in out:
        k = key(j)
        if k not in seen:
            seen.add(k)
            uniq.append(j)
    return uniq


def key(j):
    return "|".join(f"{k}={j[k]:.10g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


def work(j):
    kw = {k: j[k] for k in ("noise", "sigma_m", "linear") if k in j}
    r = decay(j["prec"], j["n"], j["nu"], **kw)
    om = om_of(j["nu"])
    return {**j, **r, "key": key(j), "omega": om, "sigma": 2 - om,
            "chi": j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[j["prec"]],
            "chi_h": j["nu"] * kh2(j["n"]) / EPS[j["prec"]]}


def load(path="results/theory_runs.jsonl"):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--only", default="base,noise,trt,linear")
    args = ap.parse_args()
    js = jobs(set(args.only.split(",")))
    done = load()
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open("results/theory_runs.jsonl", "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["n"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                              if k not in ("key",)}), flush=True)
