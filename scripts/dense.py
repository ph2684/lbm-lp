"""Dense omega / N / U sweep of the shear-wave decay, split into layers.

    uv run python scripts/dense.py [--jobs 12] [--out results]

Every run covers one decay time (lambda t = 1, fit over the last 80 %, and
over the last 50 % as a window check).  For fp16 and bf16, omega and sigma
form, int36 weights, DDF shifting:

* ``full``:  all arithmetic and storage 16-bit (RNE or SR);
* ``state``: fp64 arithmetic and coefficients, populations stored 16-bit
  (RNE or SR at the store): the state-rounding part alone;
* ``coef``:  fp64 arithmetic and storage, coefficients rounded to 16 bits:
  the coefficient part alone (deterministic, predicted by ``predicted_bias``).

The shear wave is x-invariant: RNE runs use one column (all columns are
identical) and 8 sub-cell phase shifts; SR runs use 8 columns and 32 replicas
(4 seeds).  Writes ``<out>/dense.{json,md}``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import Config  # noqa: E402
from lbmlp.flows import Case, measure_decay  # noqa: E402
from lbmlp.predict import nu_of_omega, predicted_bias  # noqa: E402

OMEGAS = (1.5, 1.7, 1.8, 1.9, 1.95, 1.98, 1.99, 1.995)
RNE_REPLICAS, SR_SEEDS, SR_PER_SEED, SR_NX = 8, 4, 8, 8


def setups():
    out = [("omega", 32, om, 0.01) for om in OMEGAS]
    out += [("N", n, 1.99, 0.01) for n in (16, 64)]
    out += [("U", 32, 1.99, u) for u in (0.005, 0.02)]
    return out


def steps_for(n, omega):
    return math.ceil(1.0 / (nu_of_omega(omega) * (2 * math.pi / n) ** 2))


def configs():
    out = []
    for prec in ("fp16", "bf16"):
        for relax in ("omega", "sigma"):
            for rnd in ("rne", "sr"):
                out.append(("full", Config(prec, True, relax, "int36", 0, rnd)))
                out.append(("state", Config("fp64", True, relax, "int36", storage=prec, store_rounding=rnd)))
            out.append(("coef", Config("fp64", True, relax, "int36", coef_precision=prec)))
    return out


def is_sr(cfg):
    return cfg.rounding == "sr" or cfg.store_rounding == "sr"


def jobs():
    out = []  # (setup, layer, cfg, replicas, nx)
    for s in setups():
        out.append((s, "ref", Config("fp64"), 1, 1))
        for layer, cfg in configs():
            if is_sr(cfg):
                out += [(s, layer, replace(cfg, seed=k), SR_PER_SEED, SR_NX) for k in range(SR_SEEDS)]
            else:
                out.append((s, layer, cfg, RNE_REPLICAS if layer != "coef" else 1, 1))
    return out


def work(job):
    (group, n, omega, u0), layer, cfg, reps, nx = job
    m = measure_decay(Case("shear", n, u0, nx), cfg, nu_of_omega(omega), steps_for(n, omega), replicas=reps)
    sel = m.t >= 0.5 * m.t[-1]
    late = [-np.polyfit(m.t[sel], np.log(m.amp[sel, r]), 1)[0] if np.all(m.amp[sel, r] > 0) else np.nan
            for r in range(reps)]
    return {"lams": m.lams.tolist(), "lams_late": late}


def fmt(x):
    return "nan" if x != x else f"{x:+.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    js = jobs()
    order = sorted(range(len(js)), key=lambda i: -steps_for(js[i][0][1], js[i][0][2]) * js[i][3] * js[i][4])
    with ProcessPoolExecutor(args.jobs) as ex:
        done = dict(zip(order, ex.map(work, [js[i] for i in order])))
    merged = {}
    for i, (s, layer, cfg, reps, nx) in enumerate(js):
        key = (s, layer, replace(cfg, seed=0))
        d = merged.setdefault(key, {"lams": [], "lams_late": []})
        d["lams"] += done[i]["lams"]
        d["lams_late"] += done[i]["lams_late"]
    ref = {s: d["lams"][0] for (s, layer, _), d in merged.items() if layer == "ref"}
    ref_late = {s: d["lams_late"][0] for (s, layer, _), d in merged.items() if layer == "ref"}
    rows = []
    for (s, layer, cfg), d in merged.items():
        if layer == "ref":
            continue
        group, n, omega, u0 = s
        b = np.asarray(d["lams"]) / ref[s] - 1
        bl = np.asarray(d["lams_late"]) / ref_late[s] - 1
        k = len(b)
        rows.append({"group": group, "n": n, "omega": omega, "u0": u0, "steps": steps_for(n, omega),
                     "layer": layer, "cfg": asdict(cfg), "label": cfg.label(), "replicas": k,
                     "lam0": ref[s], "bias": float(np.mean(b)),
                     "bias_err": float(np.std(b, ddof=1) / math.sqrt(k)) if k > 1 else float("nan"),
                     "scatter": float(np.std(b, ddof=1)) if k > 1 else float("nan"),
                     "bias_late": float(np.mean(bl)), "biases": b.tolist(),
                     "pred": predicted_bias(cfg, nu_of_omega(omega), Case("shear", n).kvec)})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "dense.json"), "w") as f:
        json.dump(rows, f, indent=1)
    md = report(rows)
    with open(os.path.join(args.out, "dense.md"), "w") as f:
        f.write(md)
    print(md)


def report(rows):
    L = []
    for group, title in (("omega", "omega scan, N=32, U=0.01"), ("N", "N scan, omega=1.99, U=0.01 (N=32: omega scan)"),
                         ("U", "U scan, N=32, omega=1.99 (U=0.01: omega scan)")):
        L += [f"\n### {title}\n",
              "| N | omega | U | steps | format | relax | layer | rounding | replicas | bias | +- (1 s.e.) "
              "| replica s.d. | last-50 % window | predicted (coef) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["group"] != group:
                continue
            c = r["cfg"]
            prec = c["storage"] or c["coef_precision"] or c["precision"]
            rnd = c["store_rounding"] or c["rounding"] if r["layer"] != "coef" else "-"
            L.append(f"| {r['n']} | {r['omega']} | {r['u0']} | {r['steps']} | {prec} | {c['relax']} | {r['layer']} "
                     f"| {rnd} | {r['replicas']} | {fmt(r['bias'])} | {r['bias_err']:.1e} | {r['scatter']:.1e} "
                     f"| {fmt(r['bias_late'])} | {fmt(r['pred'])} |")
    return "\n".join(L).lstrip() + "\n"


if __name__ == "__main__":
    main()
