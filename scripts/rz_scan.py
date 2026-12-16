"""RZ (round toward zero) scan next to matched RNE and SR runs: signed decay-rate error vs chi.

    uv run python scripts/rz_scan.py [--jobs 18] [--out results] [--raw DIR] [--only S,T,U]

Writes ``<out>/rz_scan.{json,md}``; the raw amplitude series go to
``<raw>/rz_scan.jsonl`` (finished jobs are skipped on a restart).

Shifted storage (compiled kernel), sigma form, int36, fp16 / bf16, every
operation rounded with RNE, SR or RZ.  Replicas are independent: the exact
fp64 initial populations are rounded stochastically (sub-ulp dither), as in
the stagnation S grid.

* ``S``: x-invariant shear wave (the decaying Kolmogorov mode), N = 16 ... 128,
  omega = 1.5 ... 1.99, 16 replicas;
* ``T``: Taylor-Green vortex, N = 16 ... 64, same omega, 4 replicas;
* ``U``: RZ shear wave at N = 32, omega = 1.5 and 1.9, U = 0.005 and 0.02
  (U = 0.01 is in ``S``).

The error is read from first-passage times: ``t_q`` is the first time
``A / A(0)`` falls to ``e^-q``, ``beta_q = t_q(fp64) / t_q - 1`` (q = 1 and 3;
a replica that never gets there within ``NE`` fp64 e-folds counts as
``t_q = inf``, i.e. ``beta_q = -1``, a full stall).  RZ amplitudes reach
exactly 0, so window fits of ln A are not usable at small chi; for RNE and SR
the window fit ``beta [0.2, 1]`` of the stagnation scripts is kept as a check.
RZ runs stop once every replica is below ``e^-NE``; they are sampled on the
time scale of the expected RZ decay so that small-chi runs still resolve t_1.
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
from lbmlp.steady import dither  # noqa: E402

NE = 4
SAMPLES = 400
EPS = {"fp16": 2.0 ** -11, "bf16": 2.0 ** -8}
OMEGAS = (1.5, 1.8, 1.9, 1.95, 1.99)
C_GUESS = 14.0  # RZ extra decay per step in eps_u (smoke test: 10 ... 13.6), for the sampling only


CHUNK_COST = 7e8  # split the replicas of longer jobs into chunks of at most this cost (see cost())


def job(group, flow, n, omega, prec, rnd, U=0.01, reps=16, chunk=0, total=None):
    """``reps`` replicas in this job, chunk ``chunk`` of a point with ``total`` replicas."""
    return {"group": group, "flow": flow, "n": n, "omega": omega, "prec": prec, "rounding": rnd, "U": U,
            "reps": reps, "chunk": chunk, "total": total or reps}


POINT = ("group", "flow", "n", "omega", "prec", "rounding", "U", "total")


def key(j):
    return "|".join(str(j[k]) for k in POINT) + f"|{j['chunk']}"


def point(j):
    return tuple(j[k] for k in POINT)


def split(j):
    """Chunks of equal size (a divisor of the replica count), each costing at most CHUNK_COST if possible."""
    nc = next((d for d in range(1, j["reps"] + 1) if j["reps"] % d == 0 and cost(j) / d <= CHUNK_COST), j["reps"])
    return [{**j, "reps": j["reps"] // nc, "chunk": c} for c in range(nc)]


def jobs(only):
    out = []
    for flow, ns, reps, g in (("shear", (16, 32, 64, 128), 16, "S"), ("tgv", (16, 32, 64), 4, "T")):
        for n in ns:
            for om in OMEGAS:
                for prec in ("fp16", "bf16"):
                    for rnd in ("rne", "sr", "rz"):
                        out.append(job(g, flow, n, om, prec, rnd, reps=reps))
    for om in (1.5, 1.9):
        for prec in ("fp16", "bf16"):
            for U in (0.005, 0.02):
                out.append(job("U", "shear", 32, om, prec, "rz", U=U))
    if only:
        out = [j for j in out if j["group"] in only]
    refs = {}
    for j in out:
        refs[(j["flow"], j["n"], j["omega"], j["U"])] = job("R", j["flow"], j["n"], j["omega"], "fp64", "rne",
                                                            U=j["U"], reps=1)
    return list(refs.values()) + [c for j in out for c in split(j)]


def lam0(j):
    return nu_of_omega(j["omega"]) * (2 * math.pi / j["n"]) ** 2 * (2 if j["flow"] == "tgv" else 1)


def lam_guess(j):
    return lam0(j) + (C_GUESS * EPS[j["prec"]] if j["rounding"] == "rz" else 0.0)


def cost(j):
    """Rough cost in microseconds (for scheduling the longest jobs first)."""
    cells = j["n"] * (j["n"] if j["flow"] == "tgv" else 1) * j["reps"]
    steps = min(NE / lam0(j), 2 * NE / lam_guess(j))
    return steps * cells * (0.75 if j["rounding"] == "sr" else 0.3)


def work(j):
    t0 = time.time()
    seed = zlib.crc32(key(j).encode())
    cfg = Config(j["prec"], True, "sigma", "int36", 0, j["rounding"], seed=seed)
    nu = nu_of_omega(j["omega"])
    case = Case(j["flow"], j["n"], j["U"], nx=1 if j["flow"] == "shear" else None)
    rho, ux, uy, modes = case.fields(1)
    s = D2Q9(cfg, nu, rho, ux, uy)
    if j["group"] != "R":  # independent replicas: stochastic rounding of the exact initial populations
        exact = D2Q9(Config("fp64", True, "sigma", "int36"), nu, rho, ux, uy).f
        pop = np.broadcast_to(exact.astype(np.float64), (9, j["reps"]) + exact.shape[2:])
        s = D2Q9(cfg, nu, *(np.broadcast_to(v, (j["reps"],) + v.shape[1:]) for v in (rho, ux, uy)))
        s.f = dither(pop, j["prec"], seed).astype(s.ar.dtype)
    fast = Fast(s)
    steps = math.ceil(NE / lam0(j))
    every = max(1, round(NE / lam_guess(j) / SAMPLES))
    floor = math.exp(-NE)

    def mass():
        return s.f.astype(np.float64).sum(axis=(0, -2, -1))

    a0 = amplitude(s, modes)
    ts, amps, ms = [0], [a0], [mass()]
    with np.errstate(all="ignore"):
        while s.t < steps:
            fast.step(min(every, steps - s.t))
            a = amplitude(s, modes)
            ts.append(s.t)
            amps.append(a)
            ms.append(mass())
            if j["rounding"] == "rz" and np.all(~(a / a0 > floor)):
                break
    return {**j, "key": key(j), "steps": steps, "lam0": lam0(j), "t": ts, "amp": np.array(amps).tolist(),
            "mass": np.array(ms).tolist(), "seconds": time.time() - t0}


def passage(t, a, q):
    """Per replica, the first time A / A(0) falls to e^-q (log-linear interpolation; inf if never)."""
    out = []
    for r in range(a.shape[1]):
        x = a[:, r] / a[0, r]
        below = ~(x > math.exp(-q))  # also catches nan, zero and sign flips
        if not below.any():
            out.append(math.inf)
            continue
        k = int(np.argmax(below))
        y0, y1 = math.log(x[k - 1]), (math.log(x[k]) if x[k] > 0 else -math.inf)
        out.append(t[k] if not math.isfinite(y1) else t[k - 1] + (t[k] - t[k - 1]) * (-q - y0) / (y1 - y0))
    return np.array(out)


def window_rates(t, a, w, lam):
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        ok = sel.sum() >= 3 and np.all(np.isfinite(ar)) and np.all(ar > 0)
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if ok else np.nan)
    return np.array(out)


def stat(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    return {"mean": float(x.mean()) if n else None, "se": float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
            "n": n}


def analyse(rows):
    """One result per point; the replicas of all its chunks are pooled."""
    ref = {(r["flow"], r["n"], r["omega"], r["U"]): r for r in rows if r["group"] == "R"}
    pts = {}
    for r in rows:
        if r["group"] != "R":
            pts.setdefault(point(r), []).append(r)
    out = []
    for chunks in pts.values():
        r = chunks[0]
        rf = ref[(r["flow"], r["n"], r["omega"], r["U"])]
        lam = r["lam0"]
        t64, a64 = np.asarray(rf["t"], float), np.asarray(rf["amp"])
        res = {k: r[k] for k in ("group", "flow", "n", "omega", "prec", "rounding", "U", "steps", "lam0")}
        res["reps"] = sum(c["reps"] for c in chunks)
        res["chunks"] = len(chunks)
        res["nu"] = nu_of_omega(r["omega"])
        res["chi"] = lam / EPS[r["prec"]]
        R_ref = 36.0 * r["n"] * (r["n"] if r["flow"] == "tgv" else 1)  # stored mass of rho = 1 per replica
        per = {"tq1": [], "tq3": [], "bw": [], "drift": []}
        for c in chunks:
            t, a, m = np.asarray(c["t"], float), np.asarray(c["amp"]), np.asarray(c["mass"])
            for q in (1, 3):
                per[f"tq{q}"].append(passage(t, a, q))
            if r["rounding"] != "rz":
                per["bw"].append(window_rates(t, a, (0.2, 1.0), lam) / window_rates(t64, a64, (0.2, 1.0), lam)[0] - 1)
            per["drift"].append(-(m[-1] - m[0]) / R_ref / max(t[-1], 1) / EPS[r["prec"]])
        for q in (1, 3):
            tq = np.concatenate(per[f"tq{q}"])
            res[f"beta_{q}"] = stat(passage(t64, a64, q)[0] / tq - 1)  # t = inf gives -1 (full stall)
            res[f"stalled_{q}"] = int(np.sum(~np.isfinite(tq)))
        if per["bw"]:
            res["beta_w"] = stat(np.concatenate(per["bw"]))
        res["mass_drift_eps"] = stat(np.concatenate(per["drift"]))
        res["seconds"] = sum(c["seconds"] for c in chunks)
        out.append(res)
    return out


def fit_c(res):
    """Least-squares c in beta_1 = c / chi per (flow, prec, omega) for RZ, and per omega overall."""
    rz = [r for r in res if r["rounding"] == "rz" and r["group"] in ("S", "T") and r["beta_1"]["mean"] is not None]
    fits = []
    groups = sorted({(r["flow"], r["prec"], r["omega"]) for r in rz}) + sorted({("all", "all", r["omega"]) for r in rz})
    for flow, prec, om in groups:
        sel = [r for r in rz if r["omega"] == om and flow in ("all", r["flow"]) and prec in ("all", r["prec"])]
        cs = np.array([r["beta_1"]["mean"] * r["chi"] for r in sel])
        # beta = c / chi exactly means c_i = beta_i chi_i; report the mean, spread and the slope of c vs chi
        chis = np.array([r["chi"] for r in sel])
        slope = float(np.polyfit(np.log(chis), cs, 1)[0]) if len(sel) > 2 else None
        fits.append({"flow": flow, "prec": prec, "omega": om, "c": float(cs.mean()), "c_sd": float(cs.std(ddof=1)),
                     "c_min": float(cs.min()), "c_max": float(cs.max()), "dc_dlnchi": slope, "points": len(sel),
                     "chi_min": float(chis.min()), "chi_max": float(chis.max())})
    return fits


def f(x, spec="+.2e"):
    return "-" if x is None or x != x else format(x, spec)


def report(res, fits):
    L = ["# RZ scan with matched RNE and SR (scripts/rz_scan.py)\n",
         f"Shifted storage, sigma form, int36, compiled kernel; iid replicas (sub-ulp dither of the initial "
         f"state).  beta_q = t_q(fp64) / t_q - 1 from the first time A / A(0) falls to e^-q (mean +- s.e. over "
         f"replicas; a replica that never gets there within {NE} fp64 e-folds counts as beta = -1, 'st' = how "
         "many did).  beta_w: window fit [0.2, 1] in lambda_64 t (RNE / SR only).  c = beta_1 chi = extra decay "
         "per step in units of eps_u.  drift: -dM/dt / (M_ref eps_u).\n",
         "## Fitted RZ law beta_1 = c / chi\n",
         "| flow | prec | omega | points | chi range | c (mean) | s.d. | min | max | dc / d ln chi |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for q in fits:
        L.append(f"| {q['flow']} | {q['prec']} | {q['omega']} | {q['points']} | {q['chi_min']:.3g} ... "
                 f"{q['chi_max']:.3g} | {q['c']:.2f} | {q['c_sd']:.2f} | {q['c_min']:.2f} | {q['c_max']:.2f} | "
                 f"{f(q['dc_dlnchi'], '+.2f')} |")
    names = {"S": "decaying shear wave", "T": "Taylor-Green vortex", "U": "U scan (RZ, shear, N = 32)"}
    order = {"rne": 0, "sr": 1, "rz": 2}
    for g, title in names.items():
        rs = sorted([r for r in res if r["group"] == g],
                    key=lambda r: (r["prec"], r["chi"], r["U"], order[r["rounding"]]))
        if not rs:
            continue
        L += [f"\n## {g}: {title}\n",
              "| prec | N | omega | U | rnd | reps | chi | beta_1 | s.e. | st | beta_3 | st | beta_w | c = beta_1 chi "
              "| drift | s |", "|" + "---|" * 16]
        for r in rs:
            b1, b3, bw = r["beta_1"], r["beta_3"], r.get("beta_w", {"mean": None})
            c = None if b1["mean"] is None else b1["mean"] * r["chi"]
            L.append(f"| {r['prec']} | {r['n']} | {r['omega']} | {r['U']} | {r['rounding']} | {r['reps']} | "
                     f"{r['chi']:.3g} | {f(b1['mean'])} | {f(b1['se'], '.1e')} | {r['stalled_1']} | {f(b3['mean'])} "
                     f"| {r['stalled_3']} | {f(bw['mean'])} | {f(c, '+.3g')} | {f(r['mass_drift_eps']['mean'], '+.1e')} "
                     f"| {r['seconds']:.0f} |")
    tot = sum(r["seconds"] for r in res)
    L.append(f"\nCPU time: {tot / 3600:.2f} core-h for {len(res)} runs (plus the fp64 references).\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--out", default="results")
    ap.add_argument("--raw", default=None, help="directory of the raw series (default: --out)")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    raw = args.raw or args.out
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(raw, exist_ok=True)
    js = jobs(set(args.only.split(",")) - {""})
    log = os.path.join(raw, "rz_scan.jsonl")
    done = {}
    if os.path.exists(log):
        for line in open(log):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, ~{sum(cost(j) for j in todo) / 3.6e9:.1f} core-hours", flush=True)
    if todo:  # compile the kernel once here (cached on disk): ~6 GB per compiling process
        for prec in ("fp64", "fp16", "bf16"):
            work(job("R", "shear", 8, 1.5, prec, "rne", reps=1) | ({"rounding": "rz"} if prec != "fp64" else {}))
        with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
            # TGV first (it is needed first), longest first within each flow
            futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: (j["flow"] != "tgv", -cost(j)))]
            for fu in as_completed(futs):
                r = fu.result()
                done[r["key"]] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{r['key']} ({r['seconds']:.0f} s)", flush=True)
    res = analyse([done[key(j)] for j in js])
    fits = fit_c(res)
    with open(os.path.join(args.out, "rz_scan.json"), "w") as fo:
        json.dump({"runs": res, "fits": fits}, fo, indent=1)
    with open(os.path.join(args.out, "rz_scan.md"), "w") as fo:
        fo.write(report(res, fits))


if __name__ == "__main__":
    main()
