"""Sensitivity to hardware-like rounding: wide accumulation and few-bit SR.

    uv run python scripts/hardware.py [--jobs 12] [--out results]

Shear wave, the two ``scripts/sweep.py`` setups, fp16 / bf16, sigma form,
int36 weights, DDF shifting.  Variants of the fully 16-bit kernel:

* ``accum=fp32``: moment sums accumulated in fp32 (RNE) and rounded once;
* ``srbits=k``: SR with k random bits (``r`` in {0, ..., 2**k - 1} / 2**k,
  biased down by up to 2**-k ulp per operation);
* SR only at the store is the fp32-arithmetic / 16-bit-storage row of
  ``scripts/storage.py`` (16-bit arithmetic gives nothing wider to round).

Writes ``<out>/hardware.{json,md}``.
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
from sweep import CHUNK, REPLICAS, REPLICAS_1_99, fmt, merge, run  # noqa: E402

SETUPS = [("shear", 32, 1.9, 3000), ("shear", 16, 1.99, 8000)]


def configs():
    out = []
    for prec in ("fp16", "bf16"):
        base = Config(prec, True, "sigma", "int36")
        out += [replace(base, rounding="sr"), replace(base, accum="fp32"), replace(base, rounding="sr", accum="fp32"),
                replace(base, rounding="sr", sr_bits=8), replace(base, rounding="sr", sr_bits=16),
                replace(base, rounding="sr", sr_bits=8, accum="fp32")]
    return out


def chunks(setup, cfg):
    r = (REPLICAS_1_99 if setup[2] > 1.95 else REPLICAS)[cfg.rounding]
    if cfg.rounding != "sr" or r <= CHUNK:
        return [(setup, cfg, r)]
    return [(setup, replace(cfg, seed=200 + k), CHUNK) for k in range(r // CHUNK)]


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
    with open(os.path.join(args.out, "hardware.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = []
    for name, n, omega, steps in SETUPS:
        ref = next(r for r in res if (r["n"], r["omega"]) == (n, omega) and r["cfg"]["precision"] == "fp64")
        lines += [f"\n### {name} N={n} omega={omega} ({steps} steps, U=0.01), sigma, int36, shift\n",
                  "| precision | rounding | SR bits | accumulation | replicas | measured | +- (1 s.e.) | predicted |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in res:
            c = r["cfg"]
            if (r["n"], r["omega"]) != (n, omega) or c["precision"] == "fp64":
                continue
            lines.append(f"| {c['precision']} | {c['rounding']} | {c['sr_bits'] or 'exact'} | {c['accum'] or '-'} "
                         f"| {r['replicas']} | {fmt(r['lam'] / ref['lam'] - 1)} | {r['lam_err'] / ref['lam']:.1e} "
                         f"| {fmt(r['pred'])} |")
    with open(os.path.join(args.out, "hardware.md"), "w") as f:
        f.write("\n".join(lines).lstrip() + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
