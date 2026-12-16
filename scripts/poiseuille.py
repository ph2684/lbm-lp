"""Force-driven plane Poiseuille flow: precision sweep against fp64.

    uv run python scripts/poiseuille.py [--jobs 12] [--out results] [--quick]

Writes ``<out>/poiseuille.json`` and ``<out>/poiseuille.md``.  Every run starts
from rest and runs ``NTD`` diffusion times ``H^2 / (pi^2 nu)``; profiles are
averaged over the last 20 % of the run and over replicas.  Errors are
relative to the fp64 run of the same setup (same steps):

* ``uc``, ``q``: centreline velocity and mean velocity (flux / H);
* ``nu``, ``slip``: viscosity and wall slip from the parabola fit
  ``u = F / (2 nu) y (H - y) + u_s``;
* ``pred``: coefficient-only prediction of ``uc`` (``predicted_bias``);
* ``chi = 8 nu / (H^2 u)``: per-step relative momentum input ``F / U`` over
  the unit roundoff ``u`` of the format.

Sections: M = main matrix (U = 0.01), C = coefficients alone (fp64 arithmetic,
16-bit coefficients, both prefactor forms), U = amplitude scan and range
shift ``scale_exp`` at H = 16.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import Config  # noqa: E402
from lbmlp.poiseuille import diffusion_time, discrete_profile, fit_profile, force_for, predicted_bias, run  # noqa: E402
from lbmlp.precision import get_format  # noqa: E402
from lbmlp.predict import nu_of_omega  # noqa: E402

NTD = 12  # diffusion times per run (slowest transient e^-12 = 6e-6)
SR_REPLICAS = 16  # RNE from rest is deterministic: one replica
U0 = 0.01


def setups(quick: bool):
    if quick:
        return [(16, 1.5), (16, 1.99)]
    return [(8, 1.5), (8, 1.9), (16, 1.5), (16, 1.9), (16, 1.99), (32, 1.5), (32, 1.9), (32, 1.99)]


def main_configs(omega: float):
    out = []
    for prec in ("fp32", "fp16", "bf16"):
        for rounding in ("rne", "sr"):
            for relax in ("omega", "sigma"):
                for weights in ("rounded", "int36"):
                    if omega > 1.95 and weights == "rounded":
                        continue
                    out.append(Config(prec, True, relax, weights, 0, rounding))
    if omega < 1.95:
        for rounding in ("rne", "sr"):  # no shifting: the known failure, for reference
            out.append(Config("fp16", False, "sigma", "int36", 0, rounding))
    return out


def jobs(quick: bool, ntd: float = NTD):
    """(section, H, omega, U, steps, cfg, replicas)"""
    out = []

    def add(sec, H, omega, U, cfg):
        steps = math.ceil(ntd * diffusion_time(H, nu_of_omega(omega)))
        reps = SR_REPLICAS if cfg.rounding == "sr" else 1
        out.append((sec, H, omega, U, steps, cfg, reps))

    for H, omega in setups(quick):
        add("M", H, omega, U0, Config("fp64"))
        for cfg in main_configs(omega):
            add("M", H, omega, U0, cfg)
        for coef in ("fp16", "bf16"):
            for relax in ("omega", "sigma"):
                for pref in ("omega", "sigma"):
                    add("C", H, omega, U0, Config("fp64", True, relax, "int36", coef_precision=coef,
                                                  force_prefactor=pref))
    for omega in (1.9, 1.99):
        for U in (0.001, 0.003, 0.03, 0.1) if not quick else (0.1,):
            add("U", 16, omega, U, Config("fp64"))
            for prec in ("fp16", "bf16"):
                for rounding in ("rne", "sr"):
                    add("U", 16, omega, U, Config(prec, True, "sigma", "int36", 0, rounding))
        for U in (0.001, 0.01, 0.1) if not quick else (0.01,):
            for rounding in ("rne", "sr"):
                cfg = Config("fp16", True, "sigma", "int36", 8, rounding)
                add("U", 16, omega, U, Config("fp64"))
                add("U", 16, omega, U, cfg)
    # one fp64 reference per (H, omega, U)
    seen, uniq = set(), []
    for j in out:
        k = (j[1], j[2], j[3], j[5])
        if j[5].precision == "fp64" and j[5].coef_precision is None:
            if k in seen:
                continue
            seen.add(k)
        uniq.append(j)
    return uniq


def work(job):
    sec, H, omega, U, steps, cfg, reps = job
    nu = nu_of_omega(omega)
    r = run(cfg, H, nu, U, steps, replicas=reps)
    F = force_for(H, nu, U)
    nu_fit, slip = fit_profile(r.profile, F)
    t = r.t
    late = t > 0.9 * steps
    mid = (t > 0.7 * steps) & (t <= 0.8 * steps)
    return {"uc_rep": r.profile[:, (H - 1) // 2:H // 2 + 1].mean(axis=1).tolist(),
            "q_rep": r.profile.mean(axis=1).tolist(), "nu_rep": np.atleast_1d(nu_fit).tolist(),
            "slip_rep": np.atleast_1d(slip).tolist(), "profile": r.profile.mean(axis=0).tolist(),
            "drift": float(r.uc[late].mean() / r.uc[mid].mean() - 1),
            "noise": float(np.mean(r.uc[late].std(axis=1))) if reps > 1 else 0.0,
            "uc_series": r.uc.mean(axis=1).tolist(), "t": t.tolist(),
            "rho_drift": float(r.rho[-1] - 1)}


def stat(x, ref):
    x = np.asarray(x) / ref - 1
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"))


def fmt(x):
    return "nan" if x != x else f"{x:+.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ntd", type=float, default=NTD, help="diffusion times per run (smoke tests)")
    args = ap.parse_args()
    js = jobs(args.quick, args.ntd)
    order = sorted(range(len(js)), key=lambda i: -js[i][4] * (8 if js[i][5].rounding == "sr" else 1))
    with ProcessPoolExecutor(args.jobs) as ex:
        done = dict(zip(order, ex.map(work, [js[i] for i in order])))
    res = [done[i] for i in range(len(js))]
    ref = {}
    for (sec, H, omega, U, steps, cfg, reps), r in zip(js, res):
        if cfg.precision == "fp64" and cfg.coef_precision is None:
            ref[(H, omega, U)] = r
    rows = []
    for (sec, H, omega, U, steps, cfg, reps), r in zip(js, res):
        nu = nu_of_omega(omega)
        F = force_for(H, nu, U)
        rf = ref[(H, omega, U)]
        row = {"section": sec, "H": H, "omega": omega, "U": U, "steps": steps, "replicas": reps,
               "cfg": asdict(cfg), "label": cfg.label(), "F": F, "drift": r["drift"], "noise": r["noise"],
               "rho_drift": r["rho_drift"], "profile": r["profile"], "uc_series": r["uc_series"], "t": r["t"],
               "chi": 8 * nu / H**2 / get_format(cfg.precision).eps if cfg.precision != "fp64" else None}
        if cfg.precision == "fp64" and cfg.coef_precision is None:
            ex = discrete_profile(H, nu, F)
            row["vs_discrete"] = float(np.abs(np.array(r["profile"]) - ex).max() / ex.max())
            row["nu_vs_exact"] = r["nu_rep"][0] / nu - 1
            row["slip"] = r["slip_rep"][0]
        else:
            for k in ("uc", "q", "nu", "slip"):
                row[k], row[k + "_err"] = stat(r[k + "_rep"], rf[k + "_rep"][0])
            row["noise"] = r["noise"] / rf["uc_rep"][0]
            row["pred"] = predicted_bias(cfg, H, nu, U)
        rows.append(row)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "poiseuille.json"), "w") as f:
        json.dump(rows, f, indent=1)
    md = report(rows)
    with open(os.path.join(args.out, "poiseuille.md"), "w") as f:
        f.write(md)
    print(md)


def report(rows):
    L = ["## fp64 against the discrete BGK solution\n",
         "| H | omega | U | steps | max abs profile error / u_max | nu_fit / nu - 1 | slip / U | drift (last 10 % vs 70-80 %) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "vs_discrete" in r:
            L.append(f"| {r['H']} | {r['omega']} | {r['U']} | {r['steps']} | {r['vs_discrete']:.1e} "
                     f"| {fmt(r['nu_vs_exact'])} | {fmt(r['slip'] / r['U'])} | {fmt(r['drift'])} |")
    head = ("| precision | rounding | relax | weights | chi | uc | +- | q | nu | slip | pred uc | noise | drift |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    keys = []
    for r in rows:
        k = (r["H"], r["omega"])
        if r["section"] == "M" and k not in keys:
            keys.append(k)
    for H, omega in keys:
        L += [f"\n### M: H={H} omega={omega} U=0.01 (relative to fp64)\n", head]
        for r in rows:
            c = r["cfg"]
            if r["section"] != "M" or (r["H"], r["omega"]) != (H, omega) or c["precision"] == "fp64":
                continue
            L.append(row_md(r, f"| {c['precision']}{'' if c['shift'] else ' noshift'} | {c['rounding']} "
                               f"| {c['relax']} | {c['weights']} | {r['chi']:.2f} "))
    L += ["\n## C: fp64 arithmetic with 16-bit coefficients (coefficient effect alone)\n",
          "| H | omega | coef | relax | prefactor | uc | pred uc | pred force | nu | slip |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["section"] == "C":
            c = r["cfg"]
            L.append(f"| {r['H']} | {r['omega']} | {c['coef_precision']} | {c['relax']} | {c['force_prefactor']} "
                     f"| {fmt(r['uc'])} | {fmt(r['pred']['uc'])} | {fmt(r['pred']['force'])} "
                     f"| {fmt(r['nu'])} | {fmt(r['slip'])} |")
    L += ["\n## U: amplitude scan and range shift, H=16, sigma, int36\n",
          "| omega | U | precision | s | rounding | chi | uc | +- | q | nu | slip | pred uc | noise | drift |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["cfg"]
        if r["section"] == "U" and c["precision"] != "fp64":
            L.append(row_md(r, f"| {r['omega']} | {r['U']} | {c['precision']} | {c['scale_exp']} | {c['rounding']} "
                               f"| {r['chi']:.2f} "))
    return "\n".join(L) + "\n"


def row_md(r, prefix):
    return (prefix + f"| {fmt(r['uc'])} | {r['uc_err']:.1e} | {fmt(r['q'])} | {fmt(r['nu'])} | {fmt(r['slip'])} "
            f"| {fmt(r['pred']['uc'])} | {r['noise']:.1e} | {fmt(r['drift'])} |")


if __name__ == "__main__":
    main()
