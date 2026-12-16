"""Why does the shear-wave law fail below omega = 1?  Fine omega scan through 1 with the ghost diagnostic.

    uv run python scripts/omega_one.py [--jobs 8] [--raw DIR]   # -> DIR/omega_one.jsonl
    uv run python scripts/omega_one.py --analyse [--raw DIR]     # -> results/omega_one.{md,json}

Needs scripts/theory_lab.py with the ``qmode`` switch of scripts/quad_control.py (PR 25); without it only the
full-scheme rows run.

Column shear wave, BGK, full equilibrium, RNE, shifted int36 storage, U = 1e-2, 16 replicas, seeds of block N of
scripts/second_var_runs.py (tag N), beta over lambda_64 t in [0.2, 1] against fp64 of the same scheme, through
``theory_lab.decay``, which also returns the ghost amplitudes gP, gQ (half the rms step-to-step change of the
non-conserved moments Pi, Q at one node, in ulp of the crest diagonal population; g_Pi of the TRT appendix) and
dJ, medians over the window.  For each nominal chi in CHIS and omega in OMEGAS: N = the nearest integer to the
N of that (chi, nu), nu = nu(omega) exactly, so omega = 1 is hit exactly and the actual chi (reported) differs
from the nominal one by a few per cent.  Variant ``split`` (theory_lab qmode "split", the C switch of
scripts/quad_control.py): the u^2 part rounded as usual but without the mixed rounding of 4.5 c.u + 3, at chi in
SPLIT_CHIS.  OU reference for a ghost with per-step factor 1 - omega and unit kicks: g = (2 (2 - omega))^-1/2.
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

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
CHIS = (0.7, 1.0, 1.4, 2.0)
SPLIT_CHIS = (1.0, 1.4)
OMEGAS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.2, 1.3)


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def jobs():
    out = []
    for prec in EPS:
        for chi in CHIS:
            for om in OMEGAS:
                nu = nu_of(om)
                n = round(2 * math.pi * math.sqrt(nu / (chi * EPS[prec])))
                for var in ("full",) + (("split",) if chi in SPLIT_CHIS else ()):
                    out.append({"prec": prec, "chi0": chi, "omega": om, "n": n, "nu": nu, "var": var})
    return out


def key(j):
    return "|".join(f"{k}={j[k]}" for k in sorted(j))


def work(j):
    from theory_lab import decay
    kw = {"qmode": "split"} if j["var"] == "split" else {}
    r = decay(j["prec"], j["n"], j["nu"], ne=1.0, tag="N", reps=16, **kw)
    chi = j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[j["prec"]]
    return {**j, "key": key(j), "chi": chi, **r}


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


def analyse(raw):
    rows = list(load(os.path.join(raw, "omega_one.jsonl")).values())
    L = ["# beta and ghost amplitudes through omega = 1 (scripts/omega_one.py)", "",
         "BGK column shear wave, U = 1e-2, 16 replicas, window lambda_64 t in [0.2, 1].  gP = g_Pi, gQ: half the "
         "rms step-to-step change of Pi and Q at one node (ulp of the crest diagonal population), median over the "
         "window; OU = (2 (2 - omega))^-1/2, the value for unit kicks and per-step factor 1 - omega.  full = "
         "the usual scheme; split = without the mixed rounding of 4.5 c.u + 3 (theory_lab qmode split).", ""]
    J = {"rows": rows}
    for prec in EPS:
        for chi in CHIS:
            L += [f"## {prec}, chi ~ {chi:g}", "",
                  "| omega | N | chi | beta full (s.e.) | gP | gQ | dJ | OU | beta split (s.e.) | gP split | gQ split |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for om in OMEGAS:
                f = [r for r in rows if r["prec"] == prec and r["chi0"] == chi and r["omega"] == om]
                a = next((r for r in f if r["var"] == "full"), None)
                s = next((r for r in f if r["var"] == "split"), None)
                if a is None:
                    continue
                ou = 1 / math.sqrt(2 * (2 - om))
                sp = (f"{s['beta']:+.3f} ({s['se']:.3f}) | {s['gP']:.2f} | {s['gQ']:.2f}" if s else "- | - | -")
                L.append(f"| {om:.2f} | {a['n']} | {a['chi']:.3f} | {a['beta']:+.3f} ({a['se']:.3f}) | "
                         f"{a['gP']:.2f} | {a['gQ']:.2f} | {a['dJ']:.2f} | {ou:.2f} | {sp} |")
            L.append("")
    open(os.path.join(ROOT, "results", "omega_one.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "omega_one.json"), "w"), separators=(",", ":"))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--raw", default="results")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--only", default="", help="limit to one format (smoke test)")
    args = ap.parse_args()
    if args.analyse:
        analyse(args.raw)
        sys.exit()
    log = os.path.join(args.raw, "omega_one.jsonl")
    os.makedirs(args.raw, exist_ok=True)
    js = [j for j in jobs() if not args.only or j["prec"] == args.only]
    done = load(log)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["n"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['prec']} {r['var']} chi {r['chi']:.2f} omega {r['omega']:.2f} N {r['n']}: beta "
                  f"{r['beta']:+.3f} gP {r['gP']:.2f} gQ {r['gQ']:.2f}", flush=True)
    print("done", flush=True)
