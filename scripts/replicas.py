"""Independent RNE replicas for the decay-rate tables (sweep, dense, hardware).

    uv run python scripts/replicas.py [--jobs 12] [--out results]

The RNE rows of ``sweep``, ``dense`` and ``hardware`` were sub-cell phase
shifts of one flow: deterministic, not iid.  Here every RNE row is re-run with
``k`` independent replicas made by stochastic rounding of the exact fp64
initial populations (each value to one of its two neighbours in the format,
with probabilities given by the distance: unbiased, below one ulp), then
evolved with RNE.  Same steps and fit window as the original tables (fit over
``t >= 0.2 steps``; dense also over the last 50 %).  The shear wave uses one
column per replica (the original runs had identical columns); TGV is 2-D.

Writes ``<out>/replicas.json`` (rows in the format of ``dense.json``, with a
``table`` field) and ``<out>/replicas.md``; ``scripts/stats.py`` uses them in
place of the deterministic RNE rows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.fast import Fast  # noqa: E402
from lbmlp.flows import Case, amplitude  # noqa: E402
from lbmlp.predict import nu_of_omega, predicted_bias  # noqa: E402
from lbmlp.steady import dither  # noqa: E402

SWEEP = [("shear", 32, 1.9, 3000), ("tgv", 32, 1.9, 1500), ("shear", 16, 1.99, 8000)]
DENSE_OMEGAS = (1.5, 1.7, 1.8, 1.9, 1.95, 1.98, 1.99, 1.995)
REPS, REPS_1_99 = 16, 64
SAMPLES = 50


def dense_steps(n, omega):
    return math.ceil(1.0 / (nu_of_omega(omega) * (2 * math.pi / n) ** 2))


def jobs():
    out = []  # (table, (case, n, omega, steps, u0), cfg, reps)
    for case, n, om, steps in SWEEP:
        s = (case, n, om, steps, 0.01)
        out.append(("sweep", s, Config("fp64"), 1))
        for prec in ("fp32", "fp16", "bf16"):
            for relax in ("omega", "sigma"):
                for w in ("rounded", "int36"):
                    if om > 1.95 and w == "rounded":
                        continue
                    reps = REPS_1_99 if om > 1.95 and prec != "fp32" else REPS
                    out.append(("sweep", s, Config(prec, True, relax, w), reps))
            if om < 1.95 and prec != "fp32":
                out.append(("sweep", s, Config(prec, False, "sigma", "int36"), REPS))
    dense = [(32, om, 0.01) for om in DENSE_OMEGAS] + [(16, 1.99, 0.01), (64, 1.99, 0.01)]
    dense += [(32, 1.99, 0.005), (32, 1.99, 0.02)]
    for n, om, u0 in dense:
        s = ("shear", n, om, dense_steps(n, om), u0)
        out.append(("dense", s, Config("fp64"), 1))
        for prec in ("fp16", "bf16"):
            for relax in ("omega", "sigma"):
                out.append(("dense full", s, Config(prec, True, relax, "int36"), REPS))
                out.append(("dense state", s, Config("fp64", True, relax, "int36", storage=prec), REPS))
    for s in (("shear", 32, 1.9, 3000, 0.01), ("shear", 16, 1.99, 8000, 0.01)):
        out.append(("hardware", s, Config("fp64"), 1))
        for prec in ("fp16", "bf16"):
            out.append(("hardware", s, Config(prec, True, "sigma", "int36", accum="fp32"),
                        REPS_1_99 if s[2] > 1.95 else REPS))
    return out


def work(j):
    table, (name, n, om, steps, u0), cfg, reps = j
    seed = zlib.crc32(repr(j).encode())
    nu = nu_of_omega(om)
    case = Case(name, n, u0, nx=1 if name == "shear" else None)
    rho, ux, uy, modes = case.fields(1)
    big = [np.broadcast_to(v, (reps,) + v.shape[1:]) for v in (rho, ux, uy)]
    s = D2Q9(cfg, nu, *big)
    if cfg.precision != "fp64" or cfg.storage:
        exact = D2Q9(Config("fp64", cfg.shift, cfg.relax, cfg.weights), nu, rho, ux, uy).f.astype(np.float64)
        s.f = dither(np.broadcast_to(exact, (9, reps) + exact.shape[2:]), cfg.storage or cfg.precision,
                     seed).astype(s.ar.dtype)
    stepper = Fast(s).step if cfg.shift else s.step
    every = max(1, steps // SAMPLES)
    ts, amps = [0], [amplitude(s, modes)]
    while s.t < steps:
        stepper(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(amplitude(s, modes))
    t, a = np.array(ts, dtype=float), np.array(amps)

    def fit(lo):
        sel = t >= lo * steps
        return [float(-np.polyfit(t[sel], np.log(a[sel, r]), 1)[0]) if np.all(np.isfinite(a[sel, r]))
                and np.all(a[sel, r] > 0) else float("nan") for r in range(reps)]

    return fit(0.2), fit(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    js = jobs()
    order = sorted(range(len(js)), key=lambda i: -js[i][1][3] * js[i][1][1] * (js[i][1][1] if js[i][1][0] == "tgv"
                                                                                  else 1) * js[i][3])
    with ProcessPoolExecutor(args.jobs) as ex:
        done = dict(zip(order, ex.map(work, [js[i] for i in order])))
    ref = {}
    for i, (table, s, cfg, reps) in enumerate(js):
        if cfg.precision == "fp64" and not cfg.storage:
            ref[s] = done[i]
    rows = []
    for i, (table, s, cfg, reps) in enumerate(js):
        if cfg.precision == "fp64" and not cfg.storage:
            continue
        name, n, om, steps, u0 = s
        lams, late = (np.asarray(x) for x in done[i])
        b = lams / ref[s][0][0] - 1
        bl = late / ref[s][1][0] - 1
        fin = b[np.isfinite(b)]
        k = len(fin)
        rows.append({"table": table, "case": name, "n": n, "omega": om, "u0": u0, "steps": steps,
                     "cfg": asdict(cfg), "label": cfg.label(), "replicas": reps, "finite": k,
                     "bias": float(fin.mean()) if k else float("nan"),
                     "bias_err": float(fin.std(ddof=1) / math.sqrt(k)) if k > 1 else float("nan"),
                     "scatter": float(fin.std(ddof=1)) if k > 1 else float("nan"),
                     "bias_late": float(np.nanmean(bl)) if k else float("nan"), "biases": b.tolist(),
                     "pred": predicted_bias(replace(cfg, storage=None) if cfg.storage else cfg, nu_of_omega(om),
                                            Case(name, n).kvec) if not cfg.storage else 0.0})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "replicas.json"), "w") as f:
        json.dump(rows, f, indent=1)
    L = ["# Independent RNE replicas (scripts/replicas.py)\n",
         "Replicas: stochastic rounding of the exact initial populations (sub-ulp, unbiased), then RNE.  "
         "bias = lambda / lambda_64 - 1 fitted over t >= 0.2 steps (late: last 50 %); predicted: coefficient "
         "prediction (0 for the state layer).\n",
         "| table | case | N | omega | U | steps | run | k (finite) | bias | s.e. | s.d. | late | predicted | z |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        z = (r["bias"] - r["pred"]) / r["bias_err"] if r["bias_err"] == r["bias_err"] and r["bias_err"] > 0 else float("nan")
        L.append(f"| {r['table']} | {r['case']} | {r['n']} | {r['omega']} | {r['u0']} | {r['steps']} | {r['label']} "
                 f"| {r['replicas']} ({r['finite']}) | {r['bias']:+.2e} | {r['bias_err']:.1e} | {r['scatter']:.1e} "
                 f"| {r['bias_late']:+.2e} | {r['pred']:+.2e} | {z:+.1f} |")
    with open(os.path.join(args.out, "replicas.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
