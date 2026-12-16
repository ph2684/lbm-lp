"""Mechanism of RNE stagnation in the decaying shear wave (and C3: state rounding vs N).

    uv run python scripts/stagnation.py [--jobs 12] [--out results] [--only S,F]

Writes ``<out>/stagnation.{json,md}`` (finished jobs also go to
``stagnation.jsonl`` and are skipped on a restart).

Every run follows the x-invariant shear wave (one column) over ``NE = 4``
e-folds of the fp64 decay, with 16 independent replicas made by stochastic
rounding of the exact fp64 initial populations (sub-ulp dither; the
deterministic RNE run is replica-free and listed separately).  The decay-rate
bias ``beta = lambda / lambda_64 - 1`` is fitted per replica in the windows
``lambda_64 t`` in [0.2, 1], [1, 2], [2, 3], [3, 4] and [0.2, 4], each against
the fp64 rate in the same window.  ``unch`` is the fraction of populations
that did not change in a step, averaged over the window; ``eps/lam`` is the
unit roundoff over the fp64 decay rate per step.

Groups:

* ``S``: fp16 / bf16 RNE, sigma, int36, N = 16, 32, 64, omega = 1.5 ... 1.99;
* ``W``: omega form at the omega = 1.99 cases (the wrong-sign bias);
* ``A``: moment accumulation and dither: plain, fp32 accumulation, fp32
  accumulation with stochastic rounding of the accumulated moments only, and
  stochastic rounding of the 16-bit moment sums only (``mom-sr``);
* ``L``: linear equilibrium (u^2 terms dropped) against the full one;
* ``F``: fp32 RNE and SR, int36 and rounded weights, N = 16 ... 128, U scan;
* ``G``: fp32 RNE at N = 96 ... 256, U and omega scans (onset of the large-N bias);
* ``C``: (C3) state rounding alone: fp64 arithmetic, bf16 / fp16 RNE storage,
  N = 16 ... 128, omega = 1.9 ... 1.995, U = 0.005 ... 0.02.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.fast import Fast  # noqa: E402
from lbmlp.flows import Case, amplitude  # noqa: E402
from lbmlp.precision import get_format  # noqa: E402
from lbmlp.predict import nu_of_omega  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

NE = 4
REPS = 16
WINDOWS = ((0.2, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (0.2, 4.0))
SAMPLES = 400


def job(group, prec, rnd="rne", relax="sigma", weights="int36", n=32, omega=1.9, U=0.01, variant="plain",
        storage=None, reps=REPS):
    return {"group": group, "prec": prec, "rounding": rnd, "relax": relax, "weights": weights, "n": n,
            "omega": omega, "U": U, "variant": variant, "storage": storage, "reps": reps}


def key(j):
    return "|".join(str(j[k]) for k in ("group", "prec", "rounding", "relax", "weights", "n", "omega", "U",
                                        "variant", "storage", "reps"))


def jobs(only):
    out = []
    for prec in ("fp16", "bf16"):
        for n in (16, 32, 64):
            for om in (1.5, 1.8, 1.9, 1.95, 1.99):
                out += [job("S", prec, n=n, omega=om), job("S", prec, n=n, omega=om, reps=1)]
        for n in (16, 32):
            out += [job("W", prec, relax="omega", n=n, omega=1.99), job("W", prec, relax="omega", n=n, omega=1.99,
                                                                          reps=1)]
        for n, om in ((32, 1.9), (16, 1.99), (32, 1.99)):
            for v in ("accum", "accum-mom-sr", "mom-sr"):
                out.append(job("A", prec, n=n, omega=om, variant=v))
            out.append(job("A", prec, rnd="sr", n=n, omega=om))
        for n, om in ((32, 1.9), (32, 1.99), (16, 1.99)):
            out.append(job("L", prec, n=n, omega=om, variant="linear"))
            out.append(job("L", prec, rnd="sr", n=n, omega=om, variant="linear"))
    for w in ("int36", "rounded"):
        for rnd in ("rne", "sr"):
            for n in (16, 32, 64, 128):
                out.append(job("F", "fp32", rnd, weights=w, n=n))
            for U in (0.005, 0.02):
                out.append(job("F", "fp32", rnd, weights=w, n=32, U=U))
            out.append(job("F", "fp32", rnd, relax="omega", weights=w, n=32))
    for n in (96, 128, 192, 256):  # G: onset of the fp32 RNE bias at large N
        for rnd in ("rne", "sr"):
            out.append(job("G", "fp32", rnd, n=n))
    for U in (0.001, 0.1):
        out.append(job("G", "fp32", "rne", n=128, U=U))
    out.append(job("G", "fp32", "rne", relax="omega", n=128))
    out.append(job("G", "fp32", "rne", n=128, omega=1.5))
    out.append(job("G", "fp32", "rne", n=128, variant="mom-sr"))
    for sto in ("bf16", "fp16"):
        for n in (16, 32, 64, 128):
            for om in (1.9, 1.95, 1.98, 1.99, 1.995):
                out.append(job("C", "fp64", n=n, omega=om, storage=sto))
        for U in (0.005, 0.02):
            for n in (32, 64):
                out.append(job("C", "fp64", n=n, omega=1.99, U=U, storage=sto))
    if only:
        out = [j for j in out if j["group"] in only]
    refs = {}
    for j in out:  # one fp64 reference per flow and equilibrium
        lin = j["variant"] == "linear"
        refs[(j["n"], j["omega"], j["U"], lin)] = job("R", "fp64", n=j["n"], omega=j["omega"], U=j["U"],
                                                       variant="linear" if lin else "plain", reps=1)
    return list(refs.values()) + out


def lam0(j):
    return nu_of_omega(j["omega"]) * (2 * math.pi / j["n"]) ** 2


def cost(j):
    return NE / lam0(j) * j["n"] * j["reps"] * (0.75 if j["rounding"] == "sr" or "sr" in j["variant"] else 0.25)


def work(j):
    t0 = time.time()
    seed = zlib.crc32(key(j).encode())
    cfg = Config(j["prec"], True, j["relax"], j["weights"], 0, j["rounding"], seed=seed,
                 accum="fp32" if j["variant"].startswith("accum") else None, storage=j["storage"])
    nu = nu_of_omega(j["omega"])
    case = Case("shear", j["n"], j["U"], nx=1)
    rho, ux, uy, modes = case.fields(1)
    s = D2Q9(cfg, nu, rho, ux, uy)
    if j["reps"] > 1:  # independent replicas: stochastic rounding of the exact initial populations
        exact = D2Q9(Config("fp64", True, j["relax"], j["weights"]), nu, rho, ux, uy).f
        pop = np.broadcast_to(exact.astype(np.float64), (9, j["reps"]) + exact.shape[2:])
        s = D2Q9(cfg, nu, *(np.broadcast_to(v, (j["reps"],) + v.shape[1:]) for v in (rho, ux, uy)))
        s.f = dither(pop, j["storage"] or j["prec"], seed).astype(s.ar.dtype)
    if j["variant"] == "linear":
        s.c45 = s.c15 = s.ar.const(0)
    fast = Fast(s, moment_rounding="sr" if j["variant"].endswith("mom-sr") else None)
    steps = math.ceil(NE / lam0(j))
    every = max(1, steps // SAMPLES)
    total = s.f.size
    ts, amps, unch = [0], [amplitude(s, modes)], [np.nan]
    while s.t < steps:
        u = fast.step(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(amplitude(s, modes))
        unch.append(float(u.mean()) / total)
    return {**j, "key": key(j), "steps": steps, "lam0": lam0(j), "t": ts, "amp": np.array(amps).tolist(),
            "unch": unch, "eps_lam": get_format(j["storage"] or j["prec"]).eps / lam0(j) if j["prec"] != "fp64"
            or j["storage"] else None, "seconds": time.time() - t0}


def rates(t, a, w, lam):
    """Per-replica fitted decay rate in the window w (units of lam t)."""
    t = np.asarray(t, dtype=float)
    a = np.asarray(a)
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def analyse(rows):
    ref = {}
    for r in rows:
        if r["group"] == "R":
            ref[(r["n"], r["omega"], r["U"], r["variant"] == "linear")] = r
    out = []
    for r in rows:
        if r["group"] == "R":
            continue
        rf = ref[(r["n"], r["omega"], r["U"], r["variant"] == "linear")]
        t = np.asarray(r["t"], dtype=float)
        lam = r["lam0"]
        res = {k: r[k] for k in ("group", "prec", "rounding", "relax", "weights", "n", "omega", "U", "variant",
                                  "storage", "reps", "steps", "lam0", "eps_lam")}
        res["KnD"] = math.sqrt(3) * nu_of_omega(r["omega"])
        res["windows"] = []
        un = np.asarray(r["unch"], dtype=float)
        for w in WINDOWS:
            b = rates(t, r["amp"], w, lam) / rates(rf["t"], rf["amp"], w, lam)[0] - 1
            fin = b[np.isfinite(b)]
            sel = (lam * t >= w[0]) & (lam * t <= w[1])
            res["windows"].append({"w": w, "beta": float(fin.mean()) if len(fin) else None,
                                   "se": float(fin.std(ddof=1) / math.sqrt(len(fin))) if len(fin) > 1 else None,
                                   "sd": float(fin.std(ddof=1)) if len(fin) > 1 else None, "finite": int(len(fin)),
                                   "unch": float(np.nanmean(un[sel]))})
        a = np.asarray(r["amp"])
        pick = np.unique(np.linspace(0, len(t) - 1, 60).astype(int))
        res["series_lt"] = (lam * t[pick]).tolist()
        res["series_ratio"] = (a[pick].mean(axis=1) / np.asarray(rf["amp"])[pick, 0]).tolist()
        out.append(res)
    return out


def fmt(x, spec="+.2e"):
    return "-" if x is None or x != x else format(x, spec)


def report(res):
    L = ["# RNE stagnation of the decaying shear wave (scripts/stagnation.py)\n",
         f"x-invariant shear wave, one column, {NE} e-folds; beta = lambda / lambda_64 - 1 per window of "
         "lambda_64 t; dithered: mean +- s.e. over independent replicas (sub-ulp stochastic rounding of the "
         "initial state); det: the deterministic RNE run.  unch: fraction of populations unchanged per step.\n"]
    names = {"S": "fp16 / bf16 RNE, sigma, int36", "W": "omega form, omega = 1.99",
             "A": "moment accumulation and dither", "L": "linear equilibrium (u^2 terms dropped)",
             "F": "fp32", "G": "fp32 at large N", "C": "C3: state rounding alone (fp64 arithmetic, 16-bit RNE storage)"}
    for g, title in names.items():
        rs = [r for r in res if r["group"] == g]
        if not rs:
            continue
        L += [f"\n## {g}: {title}\n",
              "| prec | store | rnd | relax | w | N | omega | Kn_D | U | variant | reps | eps/lam | "
              + " | ".join(f"beta [{a:g},{b:g}]" for a, b in WINDOWS) + " | s.e. [0.2,1] | s.d. [0.2,1] | unch [0.2,1] | unch [3,4] |",
              "|" + "---|" * (16 + len(WINDOWS))]
        for r in rs:
            ws = r["windows"]
            L.append(f"| {r['prec']} | {r['storage'] or '-'} | {r['rounding']} | {r['relax']} | {r['weights']} "
                     f"| {r['n']} | {r['omega']} | {r['KnD']:.2e} | {r['U']} | {r['variant']} | "
                     f"{'det' if r['reps'] == 1 else r['reps']} | {fmt(r['eps_lam'], '.3g')} | "
                     + " | ".join(fmt(w["beta"]) for w in ws)
                     + f" | {fmt(ws[0]['se'], '.1e')} | {fmt(ws[0]['sd'], '.1e')} | {ws[0]['unch']:.3f} "
                     f"| {ws[3]['unch']:.3f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    js = jobs(set(args.only.split(",")) - {""})
    log = os.path.join(args.out, "stagnation.jsonl")
    done = {}
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, ~{sum(cost(j) for j in todo) / 3.6e9:.1f} core-hours", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            done[r["key"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['key']} ({r['seconds']:.0f} s)", flush=True)
    res = analyse([done[key(j)] for j in js])
    with open(os.path.join(args.out, "stagnation.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(args.out, "stagnation.md"), "w") as f:
        f.write(report(res))


if __name__ == "__main__":
    main()
