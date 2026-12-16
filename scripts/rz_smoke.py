"""RZ (round toward zero) smoke test next to RNE and SR: decay-rate bias and mass drift vs chi.

    uv run python scripts/rz_smoke.py [--jobs 18] [--out results]

Writes ``<out>/rz_smoke.{json,md}`` (finished jobs also go to ``rz_smoke.jsonl``
and are skipped on a restart).

Decaying shear wave (one column, the decaying Kolmogorov mode) and TGV, fp16 /
bf16, DDF shifting on (compiled kernel) and off (numpy reference), sigma form,
int36 weights, every operation rounded with RNE, SR or RZ.  Four replicas
differ by a sub-cell phase of the initial mode.  Each run follows ``NE`` e-folds
of the fp64 decay; ``beta = lambda / lambda_64 - 1`` is fitted per replica in the
windows ``lambda_64 t`` in [0.2, 1] and [0.2, NE] against the fp64 run in the
same window (negative: stall, positive: over-decay), ``amp`` is A / A_64 - 1 at
the end, ``dM`` the relative change of the total mass at the end.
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
from lbmlp.predict import nu_of_omega  # noqa: E402

NE = 4
REPS = 4
SAMPLES = 200
WINDOWS = ((0.2, 1.0), (0.2, float(NE)))
EPS = {"fp16": 2.0 ** -11, "bf16": 2.0 ** -8}


def job(flow, n, omega, prec, shift, rnd):
    return {"flow": flow, "n": n, "omega": omega, "prec": prec, "shift": shift, "rounding": rnd}


def key(j):
    return "|".join(str(j[k]) for k in ("flow", "n", "omega", "prec", "shift", "rounding"))


def jobs():
    out = []
    for flow, ns in (("shear", (16, 32, 64)), ("tgv", (16, 32))):
        for n in ns:
            for om in (1.5, 1.9):
                out.append(job(flow, n, om, "fp64", True, "rne"))
                for prec in ("fp16", "bf16"):
                    for shift in (True, False):
                        for rnd in ("rne", "sr", "rz"):
                            out.append(job(flow, n, om, prec, shift, rnd))
    return out


def lam0(j):
    return nu_of_omega(j["omega"]) * (2 * math.pi / j["n"]) ** 2 * (2 if j["flow"] == "tgv" else 1)


def cost(j):
    cells = j["n"] * (j["n"] if j["flow"] == "tgv" else 1)
    return NE / lam0(j) * cells * (1 if j["shift"] else 20)


def work(j):
    t0 = time.time()
    cfg = Config(j["prec"], j["shift"], "sigma", "int36", 0, j["rounding"], seed=zlib.crc32(key(j).encode()))
    case = Case(j["flow"], j["n"], 0.01, nx=1 if j["flow"] == "shear" else None)
    rho, ux, uy, modes = case.fields(REPS)
    s = D2Q9(cfg, nu_of_omega(j["omega"]), rho, ux, uy)
    adv = Fast(s).step if j["shift"] else s.step
    steps = math.ceil(NE / lam0(j))
    every = max(1, steps // SAMPLES)

    def mass():
        return s.macroscopic()[0].mean(axis=(-2, -1))

    ts, amps, ms = [0], [amplitude(s, modes)], [mass()]
    with np.errstate(all="ignore"):
        while s.t < steps:
            adv(min(every, steps - s.t))
            ts.append(s.t)
            amps.append(amplitude(s, modes))
            ms.append(mass())
    return {**j, "key": key(j), "steps": steps, "lam0": lam0(j), "t": ts, "amp": np.array(amps).tolist(),
            "mass": np.array(ms).tolist(), "seconds": time.time() - t0}


def rates(t, a, w, lam):
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def efold_time(t, a):
    """Per replica, the first time A / A(0) falls to 1/e (log-linear interpolation; nan if never)."""
    out = []
    for r in range(a.shape[1]):
        q = a[:, r] / a[0, r]
        below = ~(q > math.exp(-1))  # also catches nan and sign flips
        if not below.any():
            out.append(np.nan)
            continue
        k = int(np.argmax(below))
        y0, y1 = math.log(q[k - 1]), (math.log(q[k]) if q[k] > 0 else -math.inf)
        out.append(t[k] if not math.isfinite(y1) else t[k - 1] + (t[k] - t[k - 1]) * (-1 - y0) / (y1 - y0))
    return np.array(out)


def mass_rate(t, m):
    """Per replica, -d ln M / dt per step, fitted while M stays within a factor 1.5 of M(0)."""
    out = []
    for r in range(m.shape[1]):
        q = m[:, r] / m[0, r]
        ok = np.isfinite(q) & (q > 2 / 3) & (q < 1.5)
        k = len(q) if ok.all() else int(np.argmin(ok))
        out.append(-np.polyfit(t[:k], np.log(q[:k]), 1)[0] if k >= 3 else np.nan)
    return np.array(out)


def stat(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return (float(x.mean()) if len(x) else None, float(x.std(ddof=1)) if len(x) > 1 else None, int(len(x)))


def analyse(rows):
    ref = {(r["flow"], r["n"], r["omega"]): r for r in rows if r["prec"] == "fp64"}
    out = []
    for r in rows:
        if r["prec"] == "fp64":
            continue
        rf = ref[(r["flow"], r["n"], r["omega"])]
        t, a, lam = np.asarray(r["t"], float), np.asarray(r["amp"]), r["lam0"]
        a64 = np.asarray(rf["amp"])
        m = np.asarray(r["mass"])
        res = {k: r[k] for k in ("flow", "n", "omega", "prec", "shift", "rounding", "steps", "lam0")}
        res["chi"] = lam / EPS[r["prec"]]
        for w in WINDOWS:
            res[f"beta_{w[1]:g}"] = stat(rates(t, a, w, lam) / rates(t, a64, w, lam) - 1)
        res["amp"] = stat(a[-1] / a64[-1] - 1)
        res["dM"] = stat(m[-1] / m[0] - 1)
        te, te64 = efold_time(t, a), efold_time(t, a64)[0]
        res["beta_e"] = stat(te64 / te - 1)
        res["mass_rate_eps"] = stat(mass_rate(t, m) / EPS[r["prec"]])
        res["seconds"] = r["seconds"]
        out.append(res)
    return out


def f(x, spec="+.2e"):
    return "-" if x is None or x != x else format(x, spec)


def report(res):
    L = ["# RZ smoke test (scripts/rz_smoke.py)\n",
         f"sigma form, int36, U = 0.01, {NE} e-folds, {REPS} phase-shifted replicas (mean, s.d. in brackets).  "
         "beta = lambda / lambda_64 - 1 (stall < 0 < over-decay); amp = A / A_64 - 1 at the end; "
         "beta_e = t_e(fp64) / t_e - 1 from the first time A / A(0) falls to 1/e (defined even when A later "
         "reaches 0; '-' if no replica gets there: full stall); beta_e chi = extra decay per step in units of "
         "eps_u; dM = relative total-mass change at the end; drain = -d ln M / dt / eps_u while M is within a "
         "factor 1.5 of M(0); ok = replicas whose window fits are finite (blow-up, or A reaching 0, gives '-').\n",
         "| flow | N | omega | prec | shift | rnd | chi | beta [0.2,1] | beta [0.2,4] | beta_e | beta_e chi | amp(end) "
         "| dM(end) | drain | ok |",
         "|" + "---|" * 15]
    order = {"rne": 0, "sr": 1, "rz": 2}
    for r in sorted(res, key=lambda r: (r["flow"], r["prec"], not r["shift"], r["chi"], order[r["rounding"]])):
        b1, b4, be, am, dm, dr = (r[k] for k in ("beta_1", "beta_4", "beta_e", "amp", "dM", "mass_rate_eps"))
        L.append(f"| {r['flow']} | {r['n']} | {r['omega']} | {r['prec']} | {'on' if r['shift'] else 'off'} | "
                 f"{r['rounding']} | {r['chi']:.3g} | {f(b1[0])} | {f(b4[0])} | {f(be[0])} | "
                 f"{f(None if be[0] is None else be[0] * r['chi'], '.3g')} | {f(am[0])} | {f(dm[0])} | "
                 f"{f(dr[0], '+.2g')} | {b4[2]}/{REPS} |")
    L += ["\n## Summary per (shift, rounding, format)\n",
          "| shift | rnd | prec | rows | beta_e chi: mean (min, max) | drain: mean (min, max) |", "|---|---|---|---|---|---|"]
    for shift in (True, False):
        for rnd in ("rne", "sr", "rz"):
            for prec in ("fp16", "bf16"):
                rs = [r for r in res if r["shift"] == shift and r["rounding"] == rnd and r["prec"] == prec]
                c = [r["beta_e"][0] * r["chi"] for r in rs if r["beta_e"][0] is not None]
                d = [r["mass_rate_eps"][0] for r in rs if r["mass_rate_eps"][0] is not None]
                L.append(f"| {'on' if shift else 'off'} | {rnd} | {prec} | {len(rs)} | {span(c)} | {span(d)} |")
    L.append(f"\nCPU time: {sum(r['seconds'] for r in res) / 3600:.2f} core-h for {len(res)} runs "
             "(plus the fp64 references).\n")
    return "\n".join(L) + "\n"


def span(v):
    return f"{np.mean(v):+.3g} ({min(v):+.3g}, {max(v):+.3g})" if v else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    js = jobs()
    log = os.path.join(args.out, "rz_smoke.jsonl")
    done = {}
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for fu in as_completed(futs):
            r = fu.result()
            done[r["key"]] = r
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['key']} ({r['seconds']:.0f} s)", flush=True)
    res = analyse([done[key(j)] for j in js])
    with open(os.path.join(args.out, "rz_smoke.json"), "w") as fo:
        json.dump(res, fo, indent=1)
    with open(os.path.join(args.out, "rz_smoke.md"), "w") as fo:
        fo.write(report(res))


if __name__ == "__main__":
    main()
