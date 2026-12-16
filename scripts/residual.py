"""Sigma-form full-SR residual at small sigma: estimator artefact or physics?

    uv run python scripts/residual.py [--jobs 12] [--out results]

Shear wave N=32, lambda t = 1, fully 16-bit SR, int36 weights, shift, the
same replicas as ``scripts/dense.py`` (4 seeds x 8 replicas, 8 columns).
The amplitude time series is kept and the decay rate is estimated four ways:

* ``rep``:  log-linear fit per replica, then the mean (as in dense.py);
* ``mean``: log-linear fit of the replica-mean amplitude (no E[log A] bias);
* ``nls``:  least-squares fit of A0 exp(-lambda t) to the replica-mean amplitude;
* ``mean`` over the windows 20-100 %, 50-100 % and 20-60 % of the run.

Errors of the pooled estimators are delete-one jackknife over replicas.  Each
case runs with the full and with the linear equilibrium (u^2 terms dropped)
and at U = 0.005, 0.01, 0.02, against an fp64 run with the same equilibrium.
Writes ``<out>/residual.{json,md}``.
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

from lbmlp.d2q9 import D2Q9, Config  # noqa: E402
from lbmlp.flows import Case, amplitude  # noqa: E402
from lbmlp.predict import nu_of_omega, predicted_bias  # noqa: E402

N, SEEDS, PER_SEED, NX, SAMPLES = 32, 4, 8, 8, 100
CASES = [("fp16", "sigma", 1.99), ("fp16", "sigma", 1.995), ("bf16", "sigma", 1.95), ("bf16", "sigma", 1.99),
         ("fp16", "omega", 1.99)]
US = (0.005, 0.01, 0.02)
WINDOWS = ((0.2, 1.0), (0.5, 1.0), (0.2, 0.6))


def steps_for(omega):
    return math.ceil(1.0 / (nu_of_omega(omega) * (2 * math.pi / N) ** 2))


def work(job):
    omega, u0, linear, cfg, reps, nx = job
    case = Case("shear", N, u0, nx)
    rho, ux, uy, modes = case.fields(reps)
    s = D2Q9(cfg, nu_of_omega(omega), rho, ux, uy)
    if linear:  # drop 4.5 (c.u)^2 - 1.5 u^2 from the equilibrium
        s.c45 = s.c15 = s.ar.const(0)
    steps = steps_for(omega)
    every = max(1, steps // SAMPLES)
    ts, amps = [0], [amplitude(s, modes)]
    while s.t < steps:
        s.step(min(every, steps - s.t))
        ts.append(s.t)
        amps.append(amplitude(s, modes))
    return {"t": ts, "amp": np.array(amps).tolist()}


def loglin(t, a, lo, hi):
    sel = (t >= lo * t[-1]) & (t <= hi * t[-1])
    if not np.all(np.isfinite(a[sel])) or np.any(a[sel] <= 0):
        return np.nan
    return -np.polyfit(t[sel], np.log(a[sel]), 1)[0]


def nls(t, a, lo=0.2, hi=1.0):
    """Gauss-Newton fit of a = A0 exp(-lam t), started from the log-linear fit."""
    sel = (t >= lo * t[-1]) & (t <= hi * t[-1])
    t, a = t[sel], a[sel]
    if not np.all(np.isfinite(a)) or np.any(a <= 0):
        return np.nan
    lam, c = np.polyfit(t, np.log(a), 1)
    lam, a0 = -lam, math.exp(c)
    for _ in range(50):
        e = np.exp(-lam * t)
        r = a - a0 * e
        jac = np.stack([e, -a0 * t * e], axis=1)
        d = np.linalg.lstsq(jac, r, rcond=None)[0]
        a0, lam = a0 + d[0], lam + d[1]
        if abs(d[1]) < 1e-14 * abs(lam):
            break
    return lam


def jackknife(fn, amp):
    """Pooled estimate and its delete-one jackknife s.e. over replicas (columns of amp)."""
    k = amp.shape[1]
    full = fn(amp.mean(axis=1))
    loo = np.array([fn(np.delete(amp, i, axis=1).mean(axis=1)) for i in range(k)])
    return float(full), float(math.sqrt((k - 1) / k * np.sum((loo - loo.mean()) ** 2)))


def jobs():
    out = []  # (key, job)
    for _, _, omega in CASES:
        for u0 in US:
            for linear in (False, True):
                out.append(((omega, u0, linear, "ref"), (omega, u0, linear, Config("fp64"), 1, 1)))
    seen = set()
    out = [j for j in out if not (j[0] in seen or seen.add(j[0]))]
    for prec, relax, omega in CASES:
        cfg = Config(prec, True, relax, "int36", 0, "sr")
        for u0 in US:
            for linear in (False, True):
                out += [((omega, u0, linear, (prec, relax)), (omega, u0, linear, replace(cfg, seed=k), PER_SEED, NX))
                        for k in range(SEEDS)]
    return out


def fmt(x):
    return "nan" if x != x else f"{x:+.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    js = jobs()
    with ProcessPoolExecutor(args.jobs) as ex:
        done = list(ex.map(work, [j for _, j in js]))
    series = {}
    for (key, _), d in zip(js, done):
        e = series.setdefault(key, {"t": np.array(d["t"], dtype=float), "amp": []})
        e["amp"].append(np.array(d["amp"]))
    for e in series.values():
        e["amp"] = np.concatenate(e["amp"], axis=1)
    rows = []
    for prec, relax, omega in CASES:
        for u0 in US:
            for linear in (False, True):
                ref = series[(omega, u0, linear, "ref")]
                e = series[(omega, u0, linear, (prec, relax))]
                t, amp = e["t"], e["amp"]
                lam0 = {f"mean{lo}-{hi}": loglin(ref["t"], ref["amp"][:, 0], lo, hi) for lo, hi in WINDOWS}
                lam0["nls"] = nls(ref["t"], ref["amp"][:, 0])
                per = np.array([loglin(t, amp[:, r], 0.2, 1.0) for r in range(amp.shape[1])]) / lam0["mean0.2-1.0"] - 1
                ok = per[np.isfinite(per)]
                row = {"prec": prec, "relax": relax, "omega": omega, "u0": u0, "linear": linear,
                       "replicas": int(amp.shape[1]), "finite": int(ok.size),
                       "pred": predicted_bias(Config(prec, True, relax, "int36"), nu_of_omega(omega),
                                              Case("shear", N).kvec),
                       "rep": [float(ok.mean()), float(ok.std(ddof=1) / math.sqrt(ok.size))] if ok.size > 1
                       else [math.nan, math.nan]}
                for lo, hi in WINDOWS:
                    k = f"mean{lo}-{hi}"
                    b, se = jackknife(lambda a: loglin(t, a, lo, hi), amp)
                    row[k] = [b / lam0[k] - 1, se / lam0[k]]
                b, se = jackknife(lambda a: nls(t, a), amp)
                row["nls"] = [b / lam0["nls"] - 1, se / lam0["nls"]]
                rows.append(row)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "residual.json"), "w") as f:
        json.dump(rows, f, indent=1)
    keys = ["rep", "mean0.2-1.0", "nls", "mean0.5-1.0", "mean0.2-0.6"]
    L = ["| format | relax | omega | U | equilibrium | replicas | per-replica log fit | log fit of mean A "
         "| NLS fit of mean A | mean A, last 50 % | mean A, 20-60 % | predicted (coef) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cells = " | ".join(f"{fmt(r[k][0])} +- {r[k][1]:.1e}" for k in keys)
        L.append(f"| {r['prec']} | {r['relax']} | {r['omega']} | {r['u0']} | {'linear' if r['linear'] else 'full'} "
                 f"| {r['finite']}/{r['replicas']} | {cells} | {fmt(r['pred'])} |")
    md = "\n".join(L) + "\n"
    with open(os.path.join(args.out, "residual.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
