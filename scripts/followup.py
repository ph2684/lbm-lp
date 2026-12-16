"""Diagnostics behind the open items of results/sweep.md.

    uv run python scripts/followup.py [--jobs 16] [--out results]

Writes ``<out>/followup.json`` and ``<out>/followup.md``:

A. fp32 rounded weights: fp64 arithmetic with fp32-rounded coefficients
   (``coef_precision``) against the prediction, i.e. the coefficient effect
   without any state rounding.
B. bf16 SR, sigma, omega = 1.99: dependence of the offset on the flow
   amplitude U, and with the u^2 terms of the equilibrium removed.
C. fp16 RNE stagnation: share of the x-moving population f_1 (constant along
   its streaming direction in the shear wave, so it changes by collision
   only) left unchanged by a step, and its mean step-to-step change in ulps.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.flows import Case, amplitude  # noqa: E402
from lbmlp.precision import get_format  # noqa: E402
from lbmlp.predict import nu_of_omega, predicted_bias  # noqa: E402

SAMPLES = 50


def run(job):
    """Per-replica decay rates; optionally linear equilibrium and f_1 statistics."""
    (name, n, omega, steps, u0), cfg, reps, linear, track = job
    case = Case(name, n, u0)
    rho, ux, uy, modes = case.fields(reps)
    s = D2Q9(cfg, nu_of_omega(omega), rho, ux, uy)
    if linear:  # drop 4.5 (c.u)^2 - 1.5 u^2 from the equilibrium
        s.c45 = s.c15 = s.ar.const(0)
    every = max(1, steps // SAMPLES)
    ts, amps, same, dulp = [0], [amplitude(s, modes)], [], []
    while s.t < steps:
        if track:
            s.step(every - 1)
            prev = s.f[1].astype(np.float64)
            s.step(1)
            cur = s.f[1].astype(np.float64)
            same.append(float(np.mean(cur == prev)))
            dulp.append(float(np.mean(np.abs(cur - prev) / np.spacing(np.abs(s.f[1])).astype(np.float64))))
        else:
            s.step(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(amplitude(s, modes))
    t = np.array(ts, dtype=float)
    a = np.array(amps)
    sel = t >= 0.2 * steps
    lams = np.array([-np.polyfit(t[sel], np.log(a[sel, r]), 1)[0] for r in range(reps)])
    return {"lams": lams.tolist(), "same": float(np.mean(same)) if track else None,
            "dulp": float(np.mean(dulp)) if track else None}


def stats(lams, lam0):
    b = np.asarray(lams) / lam0 - 1.0
    return float(b.mean()), float(b.std(ddof=1) / np.sqrt(len(b)))


def jobs():
    out = []  # (section, key, job)
    for name, steps in (("shear", 3000), ("tgv", 1500)):
        setup = (name, 32, 1.9, steps, 0.01)
        out.append(("A", "ref", (setup, Config("fp64"), 1, False, False)))
        for relax in ("omega", "sigma"):
            cfg = Config("fp64", True, relax, "rounded", coef_precision="fp32")
            out.append(("A", relax, (setup, cfg, 1, False, False)))
    for u0, linear in ((0.005, False), (0.01, False), (0.02, False), (0.01, True)):
        setup = ("shear", 16, 1.99, 8000, u0)
        out.append(("B", "ref", (setup, Config("fp64"), 1, linear, False)))
        for seed in range(4):  # seeds disjoint from scripts/sweep.py (0..7)
            cfg = Config("bf16", True, "sigma", "int36", 0, "sr", 100 + seed)
            out.append(("B", "bf16", (setup, cfg, 16, linear, False)))
    for n, omega, steps in ((16, 1.9, 1000), (32, 1.9, 3000), (16, 1.99, 8000), (32, 1.99, 12000)):
        setup = ("shear", n, omega, steps, 0.01)
        out.append(("C", "ref", (setup, Config("fp64"), 1, False, False)))
        for relax in ("omega", "sigma"):
            out.append(("C", relax, (setup, Config("fp16", True, relax, "int36"), 16, False, True)))
    return out


def fmt(x: float) -> str:
    return f"{x:+.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    js = jobs()
    with ProcessPoolExecutor(args.jobs) as ex:
        res = list(ex.map(run, [j for _, _, j in js]))
    rows = []
    ref = {}
    for (sec, key, (setup, cfg, reps, linear, _)), r in zip(js, res):
        if key == "ref":
            ref[(sec, setup, linear)] = r["lams"][0]
    for (sec, key, (setup, cfg, reps, linear, _)), r in zip(js, res):
        if key == "ref":
            continue
        name, n, omega, steps, u0 = setup
        rows.append({"section": sec, "case": name, "n": n, "omega": omega, "steps": steps, "u0": u0,
                     "linear_eq": linear, "label": cfg.label(), "lams": r["lams"], "same": r["same"],
                     "dulp": r["dulp"], "lam0": ref[(sec, setup, linear)],
                     "pred": predicted_bias(cfg, nu_of_omega(omega), Case(name, n).kvec)})
    # merge seed chunks
    merged = {}
    for row in rows:
        k = (row["section"], row["case"], row["n"], row["omega"], row["u0"], row["linear_eq"],
             row["label"].split(" seed")[0])
        if k in merged:
            merged[k]["lams"] += row["lams"]
        else:
            merged[k] = dict(row)
    rows = list(merged.values())
    for row in rows:
        lams = row["lams"]
        row["bias"], row["bias_err"] = stats(lams, row["lam0"]) if len(lams) > 1 else (lams[0] / row["lam0"] - 1, None)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "followup.json"), "w") as f:
        json.dump(rows, f, indent=1)

    u16 = get_format("fp16").eps
    L = ["## A. fp32 rounded weights: coefficient error alone (fp64 arithmetic, fp32 coefficients)\n",
         "| case | relax | measured | predicted |", "|---|---|---|---|"]
    for r in rows:
        if r["section"] == "A":
            L.append(f"| {r['case']} N={r['n']} omega={r['omega']} | {r['label'].split()[2]} "
                     f"| {fmt(r['bias'])} | {fmt(r['pred'])} |")
    L += ["\n## B. bf16 SR, sigma, int36, shear N=16 omega=1.99: amplitude and the u^2 terms\n",
          "| U | equilibrium | replicas | measured | +- (1 s.e.) | predicted |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["section"] == "B":
            L.append(f"| {r['u0']} | {'linear' if r['linear_eq'] else 'full'} | {len(r['lams'])} "
                     f"| {fmt(r['bias'])} | {r['bias_err']:.1e} | {fmt(r['pred'])} |")
    L += ["\n## C. fp16 RNE, int36, shear: stagnation of f_1\n",
          "| N | omega | relax | u/lambda | measured | +- (1 s.e.) | predicted | f_1 unchanged | mean abs step change of f_1 (ulp) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["section"] == "C":
            L.append(f"| {r['n']} | {r['omega']} | {r['label'].split()[2]} | {u16 / r['lam0']:.2f} | {fmt(r['bias'])} "
                     f"| {r['bias_err']:.1e} | {fmt(r['pred'])} | {r['same']:.3f} | {r['dulp']:.1f} |")
    with open(os.path.join(args.out, "followup.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
