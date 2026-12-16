"""Measured vs predicted decay-rate bias for every precision x switch.

    uv run python scripts/sweep.py [--jobs 16] [--out results]

Writes ``<out>/sweep.json`` and ``<out>/sweep.md``.  Bias is
``lambda / lambda_fp64 - 1`` of the shear-mode velocity decay rate; the
prediction is the linear-theory value from the rounded coefficients
(``predicted_bias``) with the leading-order closed form alongside.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import Config  # noqa: E402
from lbmlp.flows import Case, measure_decay  # noqa: E402
from lbmlp.predict import closed_form_bias, nu_of_omega, predicted_bias  # noqa: E402

# (case, n, omega, steps)
SETUPS = [("shear", 32, 1.9, 3000), ("tgv", 32, 1.9, 1500), ("shear", 16, 1.99, 8000)]
REPLICAS = {"rne": 4, "sr": 16}
# omega = 1.99 (fp16/bf16): RNE scatters strongly between replicas and the
# bf16 SR offset needs 128 replicas to resolve (results/followup.md).
REPLICAS_1_99 = {"rne": 64, "sr": 128}
CHUNK = 16  # SR replicas per job; chunk k uses seed k


def configs(omega: float):
    out = []
    for prec in ("fp32", "fp16", "bf16"):
        for rounding in ("rne", "sr"):
            for relax in ("omega", "sigma"):
                for weights in ("rounded", "int36"):
                    if omega > 1.95 and weights == "rounded":
                        continue  # weight effect is already shown at omega = 1.9
                    out.append(Config(prec, True, relax, weights, 0, rounding))
    if omega < 1.95:
        for prec in ("fp16", "bf16"):  # no shifting: the known failure, for reference
            out.append(Config(prec, False, "sigma", "int36", 0, "rne"))
            out.append(Config(prec, False, "sigma", "int36", 0, "sr"))
    return out


def replicas(setup, cfg) -> int:
    if cfg.precision == "fp64":
        return 1
    return (REPLICAS_1_99 if setup[2] > 1.95 and cfg.precision != "fp32" else REPLICAS)[cfg.rounding]


def chunks(setup, cfg):
    """(setup, cfg, replicas) jobs; SR replicas are split over seeds 0, 1, ..."""
    r = replicas(setup, cfg)
    if cfg.rounding != "sr" or r <= CHUNK:
        return [(setup, cfg, r)]
    return [(setup, replace(cfg, seed=k), CHUNK) for k in range(r // CHUNK)]


def run(job):
    (name, n, omega, steps), cfg, reps = job
    return measure_decay(Case(name, n), cfg, nu_of_omega(omega), steps, replicas=reps).lams


def merge(setup, cfg, lams):
    name, n, omega, steps = setup
    case = Case(name, n)
    nu = nu_of_omega(omega)
    lams = np.concatenate(lams)
    lam_err = float(np.std(lams, ddof=1) / np.sqrt(len(lams))) if len(lams) > 1 else float("nan")
    return {"case": name, "n": n, "omega": omega, "steps": steps, "cfg": asdict(cfg), "label": cfg.label(),
            "replicas": len(lams), "lam": float(np.mean(lams)), "lam_err": lam_err, "lams": lams.tolist(),
            "pred": predicted_bias(cfg, nu, case.kvec), "closed": closed_form_bias(cfg, nu, case.kvec)}


def fmt(x: float) -> str:
    return "nan" if x != x else f"{x:+.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    runs = [(s, Config("fp64")) for s in SETUPS] + [(s, c) for s in SETUPS for c in configs(s[2])]
    jobs = [chunks(s, c) for s, c in runs]
    with ProcessPoolExecutor(args.jobs) as ex:
        flat = list(ex.map(run, [j for js in jobs for j in js]))
    res, i = [], 0
    for (s, c), js in zip(runs, jobs):
        res.append(merge(s, c, flat[i:i + len(js)]))
        i += len(js)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sweep.json"), "w") as f:
        json.dump(res, f, indent=1)
    lines = []
    for name, n, omega, steps in SETUPS:
        ref = next(r for r in res if r["case"] == name and r["n"] == n and r["omega"] == omega
                   and r["cfg"]["precision"] == "fp64")
        reps = []
        for r in res:
            k = (r["cfg"]["precision"], r["cfg"]["rounding"], r["replicas"])
            if (r["case"], r["n"], r["omega"]) == (name, n, omega) and k[0] != "fp64" and k not in reps:
                reps.append(k)
        lines += [f"\n### {name} N={n} omega={omega} ({steps} steps, U=0.01, fp64 lambda={ref['lam']:.4e})\n",
                  "Replicas: " + ", ".join(f"{p} {rd.upper()} {k}" for p, rd, k in reps) + ".\n",
                  "| precision | rounding | shift | relax | weights | measured | +- (1 s.e.) | predicted | closed form |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in res:
            c = r["cfg"]
            if (r["case"], r["n"], r["omega"]) != (name, n, omega) or c["precision"] == "fp64":
                continue
            lines.append(f"| {c['precision']} | {c['rounding']} | {'on' if c['shift'] else 'off'} | {c['relax']} "
                         f"| {c['weights']} | {fmt(r['lam'] / ref['lam'] - 1)} | {r['lam_err'] / ref['lam']:.1e} "
                         f"| {fmt(r['pred'])} | {fmt(r['closed'])} |")
    with open(os.path.join(args.out, "sweep.md"), "w") as f:
        f.write("\n".join(lines).lstrip() + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
