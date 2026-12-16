"""16-bit storage with fp32 arithmetic: the baseline of the precision sweep.

    uv run python scripts/storage.py [--jobs 12] [--out results]

Populations are rounded to fp16 / bf16 after every step (RNE, or SR at the
store only) and all arithmetic is fp32 with fp32 coefficients, as in
16-bit-storage GPU codes.  Same setups, replicas and metric as
``scripts/sweep.py``; the matching fully 16-bit row of ``results/sweep.json``
is shown alongside.  Writes ``<out>/storage.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lbmlp.d2q9 import Config  # noqa: E402
from sweep import CHUNK, REPLICAS, REPLICAS_1_99, SETUPS, fmt, merge, run  # noqa: E402


def configs():
    out = []
    for st in ("fp16", "bf16"):
        for sr in ("rne", "sr"):
            for shift in (True, False):
                out.append(Config("fp32", shift, "omega", "rounded", storage=st, store_rounding=sr))
            out.append(Config("fp32", True, "sigma", "int36", storage=st, store_rounding=sr))
    return out


def chunks(setup, cfg):
    sr = cfg.store_rounding
    r = (REPLICAS_1_99 if setup[2] > 1.95 else REPLICAS)[sr]
    if sr != "sr" or r <= CHUNK:
        return [(setup, cfg, r)]
    return [(setup, replace(cfg, seed=k), CHUNK) for k in range(r // CHUNK)]


def full16(sweep, setup, cfg):
    """The fully 16-bit row of results/sweep.json with the same switches."""
    name, n, omega, _ = setup
    for r in sweep:
        c = r["cfg"]
        if ((r["case"], r["n"], r["omega"]) == (name, n, omega) and c["precision"] == cfg.storage
                and c["rounding"] == cfg.store_rounding and c["shift"] == cfg.shift and c["relax"] == cfg.relax
                and c["weights"] == cfg.weights):
            return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    runs = [(s, Config("fp64")) for s in SETUPS] + [(s, c) for s in SETUPS for c in configs()]
    jobs = [[(s, c, 1)] if c.precision == "fp64" else chunks(s, c) for s, c in runs]
    with ProcessPoolExecutor(args.jobs) as ex:
        flat = list(ex.map(run, [j for js in jobs for j in js]))
    res, i = [], 0
    for (s, c), js in zip(runs, jobs):
        res.append(merge(s, c, flat[i:i + len(js)]))
        i += len(js)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "storage.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(args.out, "sweep.json")) as f:
        sweep = json.load(f)
    lines = []
    for setup in SETUPS:
        name, n, omega, steps = setup
        ref = next(r for r in res if (r["case"], r["n"], r["omega"]) == (name, n, omega)
                   and r["cfg"]["precision"] == "fp64")
        lines += [f"\n### {name} N={n} omega={omega} ({steps} steps, U=0.01): fp32 arithmetic, 16-bit storage\n",
                  "| storage | store rounding | shift | relax | weights | replicas | measured | +- (1 s.e.) "
                  "| predicted | fully 16-bit (sweep.md) | +- |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in res:
            c = r["cfg"]
            if (r["case"], r["n"], r["omega"]) != (name, n, omega) or c["storage"] is None:
                continue
            f16 = full16(sweep, setup, Config(**c))
            fb = (fmt(f16["lam"] / f16_ref(sweep, setup) - 1), f"{f16['lam_err'] / f16_ref(sweep, setup):.1e}") \
                if f16 else ("-", "-")
            lines.append(f"| {c['storage']} | {c['store_rounding']} | {'on' if c['shift'] else 'off'} | {c['relax']} "
                         f"| {c['weights']} | {r['replicas']} | {fmt(r['lam'] / ref['lam'] - 1)} "
                         f"| {r['lam_err'] / ref['lam']:.1e} | {fmt(r['pred'])} | {fb[0]} | {fb[1]} |")
    with open(os.path.join(args.out, "storage.md"), "w") as f:
        f.write("\n".join(lines).lstrip() + "\n")
    print("\n".join(lines))


def f16_ref(sweep, setup):
    name, n, omega, _ = setup
    return next(r["lam"] for r in sweep if (r["case"], r["n"], r["omega"]) == (name, n, omega)
                and r["cfg"]["precision"] == "fp64")


if __name__ == "__main__":
    main()
