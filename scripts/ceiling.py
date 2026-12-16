"""Reynolds-number ceiling of body-force-driven flow: settled runs to large H.

    uv run python scripts/ceiling.py [--jobs 12] [--out results] [--quick]
    uv run python scripts/ceiling.py --plan 8 [--out results]      # shard key lists
    uv run python scripts/ceiling.py --keys results/plan/shard_001.keys --jobs 112

Writes ``<out>/ceiling.json`` and ``<out>/ceiling.md``; finished jobs are
appended to ``<out>/ceiling.jsonl`` and skipped on a restart.  Batch use:
``--plan N`` splits the unfinished jobs into N key lists balanced by estimated
cost (``<out>/plan/shard_NNN.keys``); ``--keys`` runs one list and appends to
``<out>/ceiling.<list name>.jsonl`` without a report; a final run without
``--keys`` merges every ``ceiling*.jsonl`` in ``<out>`` and writes the report.

Flows (``lbmlp.forced``): Poiseuille (walls) and Kolmogorov (periodic,
``F0 sin(k y)``), sigma form, int36, DDF shifting, compiled kernel.  Errors
``err = q / q* - 1`` are against the exact fp64 steady state ``q*`` of the
lattice map.  ``chi = (F / U) / eps_u`` (``8 nu / (H^2 eps_u)`` for
Poiseuille, ``nu k^2 / eps_u`` for Kolmogorov), ``Kn_D = sqrt(3) nu``
(``tau - 1/2 = sqrt(3) Kn_D``), ``Re = U n / nu``.

Runs (``td`` = e-folding time of the slowest transient):

* RNE, ``rest`` or ``exact`` start, 20 td, value = mean over 18-20 td,
  ``drift`` = that minus the mean over 14-16 td; deterministic (``det``) or 4
  independent dithered replicas (``dith``); stops early at an exact fixed
  point;
* SR from ``exact``: 4 td, mean over 1-4 td, ``drift`` = 2.5-4 td minus 1-2.5 td;
  SR from ``rest`` (H <= 64): 12 td, mean over 8-12 td.

Sections: M = Poiseuille matrix, K = Kolmogorov matrix, N = channel width
``nx`` > 1 (dithered, so columns differ), U = amplitude scan at fixed chi
(Re varies with U), R = fixed Re (= U n / nu, 10 and 100) with chi varied
through (n, omega), A = Mach scan at fixed chi (Ma_D = U / c_s = sqrt(3) U,
U the peak velocity, 0.01-0.2), dithered as well as deterministic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from lbmlp.d2q9 import Config  # noqa: E402
from lbmlp.forced import Flow, run, velocity  # noqa: E402
from lbmlp.predict import nu_of_omega  # noqa: E402
from lbmlp.steady import newton_steady  # noqa: E402

OMEGAS = (1.5, 1.9, 1.99)
RNE_PRECS = ("fp32", "fp16", "bf16")
SR_PRECS = ("fp16", "bf16")
MACHS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2)
PRIORITY = {"K": 0, "U": 1, "R": 1, "A": 1}  # Kolmogorov first, then the Re / U tests, then the rest
CELL_US = {"rne": 0.53, "sr": 0.8}  # cost per cell-step and replica (microseconds, measured on host A)


def job(sec, kind, n, omega, U, prec, rnd, start, mode, reps, nx=1, ntd=None):
    if ntd is None:
        ntd = 20 if rnd == "rne" else (4 if start == "exact" else 12)
    return {"sec": sec, "kind": kind, "n": n, "omega": omega, "U": U, "prec": prec, "rounding": rnd,
            "start": start, "mode": mode, "reps": reps, "nx": nx, "ntd": ntd}


def key(j):
    return "|".join(str(j[k]) for k in ("sec", "kind", "n", "omega", "U", "prec", "rounding", "start", "mode",
                                        "reps", "nx", "ntd"))


def matrix(sec, kind, sizes, quick):
    out = []
    for n in sizes:
        for om in OMEGAS:
            big = n >= 256 and om > 1.95
            if n <= 64:  # fp64 check of the Newton steady state
                out.append(job(sec, kind, n, om, 0.01, "fp64", "rne", "rest", "det", 1))
            for prec in RNE_PRECS:
                for start in ("rest", "exact"):
                    out.append(job(sec, kind, n, om, 0.01, prec, "rne", start, "det", 1))
                    if not (big and start == "rest"):
                        out.append(job(sec, kind, n, om, 0.01, prec, "rne", start, "dith", 2 if big else 4))
            for prec in SR_PRECS:
                if big and prec == "bf16":
                    continue
                out.append(job(sec, kind, n, om, 0.01, prec, "sr", "exact", "dith", 4 if n >= 256 else 8,
                               ntd=3 if big else None))
                if n <= 64:
                    out.append(job(sec, kind, n, om, 0.01, prec, "sr", "rest", "dith", 8))
    if quick:
        out = [j for j in out if j["n"] <= 16 and j["omega"] < 1.95]
    return out


def jobs(quick):
    out = matrix("M", "poiseuille", (8, 16, 32, 64, 128, 256), quick)
    out += matrix("K", "kolmogorov", (16, 32, 64, 128, 256), quick)
    if not quick:
        for n in (32, 64):
            for om in OMEGAS:
                for prec in ("fp16", "bf16"):
                    for nx in (4, 16):
                        for start in ("rest", "exact"):
                            out.append(job("N", "poiseuille", n, om, 0.01, prec, "rne", start, "dith", 2, nx=nx))
        for U in (0.001, 0.1):
            out.append(job("U", "poiseuille", 64, 1.9, U, "fp64", "rne", "rest", "det", 1))
            for prec in ("fp16", "bf16"):
                for start in ("rest", "exact"):
                    out.append(job("U", "poiseuille", 64, 1.9, U, prec, "rne", start, "det", 1))
        # U: fixed chi (fixed n, omega), U and hence Re over a decade or two
        for kind, n, om in (("poiseuille", 64, 1.9), ("poiseuille", 32, 1.5), ("kolmogorov", 128, 1.9),
                            ("kolmogorov", 64, 1.5)):
            for U in (0.001, 0.003, 0.03, 0.1):
                for prec in RNE_PRECS:
                    for start in ("rest", "exact"):
                        out.append(job("U", kind, n, om, U, prec, "rne", start, "det", 1))
        # R: fixed Re = U n / nu, chi varied through (n, omega)
        for kind, sizes in (("poiseuille", (8, 16, 32, 64, 128)), ("kolmogorov", (16, 32, 64, 128, 256))):
            for Re in (10.0, 100.0):
                for n in sizes:
                    for om in OMEGAS:
                        U = float(f"{Re * nu_of_omega(om) / n:.6g}")
                        if not 1e-4 <= U <= 0.1:
                            continue
                        for prec in RNE_PRECS:
                            for start in ("rest", "exact"):
                                out.append(job("R", kind, n, om, U, prec, "rne", start, "det", 1))
        # A: fixed chi, Ma_D = sqrt(3) U from 0.01 to 0.2 (finite-Mach effect vs Re)
        for kind, n, om in (("kolmogorov", 16, 1.9), ("kolmogorov", 32, 1.9), ("kolmogorov", 64, 1.5),
                            ("poiseuille", 16, 1.9), ("poiseuille", 32, 1.5)):
            for ma in MACHS:
                U = float(f"{ma / math.sqrt(3):.6g}")
                for prec in ("fp16", "bf16"):
                    for start in ("rest", "exact"):
                        out.append(job("A", kind, n, om, U, prec, "rne", start, "det", 1))
                        out.append(job("A", kind, n, om, U, prec, "rne", start, "dith", 4))
    return list({key(j): j for j in out}.values())


def flow_of(j):
    return Flow(j["kind"], j["n"], nu_of_omega(j["omega"]), j["U"])


def cost(j):
    fl = flow_of(j)
    return j["ntd"] * fl.td * fl.n * j["nx"] * j["reps"] * CELL_US[j["rounding"]]


def plan(todo, n, out):
    """Longest-processing-time split of ``todo`` into ``n`` lists of similar estimated cost."""
    os.makedirs(out, exist_ok=True)
    bins = [[0.0, i, []] for i in range(n)]
    for j in sorted(todo, key=lambda j: -cost(j)):
        b = min(bins)
        b[0] += cost(j)
        b[2].append(key(j))
    for c, i, ks in sorted(bins, key=lambda b: b[1]):
        with open(os.path.join(out, f"shard_{i + 1:03d}.keys"), "w") as f:
            f.write("\n".join(ks) + "\n")
    longest = max((cost(j) for j in todo), default=0) / 3.6e9
    print(f"{len(todo)} jobs, {sum(cost(j) for j in todo) / 3.6e9:.1f} core-hours in {n} lists of "
          f"{min(b[0] for b in bins) / 3.6e9:.1f}-{max(b[0] for b in bins) / 3.6e9:.1f} core-hours; "
          f"longest single job {longest:.1f} h", flush=True)


def steady_work(args):
    kind, n, omega, U = args
    fl = Flow(kind, n, nu_of_omega(omega), U)
    f, res = newton_steady(fl.nu, n, fl.force(), fl.walls)
    q = float(fl.measure(velocity(f, fl)[None, None, :])[0])
    return args, f, res, q


def window(j):
    if j["rounding"] == "rne":
        return (18, 20), (14, 16)
    if j["start"] == "exact":
        return (1, 4), None
    return (8, 12), None


def work(j, f_exact, q_exact):
    t0 = time.time()
    fl = flow_of(j)
    cfg = Config(j["prec"], True, "sigma", "int36", 0, j["rounding"], seed=zlib.crc32(key(j).encode()))
    steps = math.ceil(j["ntd"] * fl.td)
    r = run(fl, cfg, steps, j["start"], f_exact, nx=j["nx"], replicas=j["reps"], dither=j["mode"] == "dith",
            seed=zlib.crc32(key(j).encode()))
    tt = r.t / fl.td
    e = r.q / q_exact - 1  # (samples, reps)
    (a, b), prev = window(j)
    sel = (tt >= a) & (tt <= b)
    val = e[sel].mean(axis=0)
    if prev is not None:
        ps = (tt >= prev[0]) & (tt <= prev[1])
        drift = float((val - e[ps].mean(axis=0)).mean())
    else:
        h = (a + b) / 2
        drift = float((e[(tt >= h) & (tt <= b)].mean(axis=0) - e[(tt >= a) & (tt < h)].mean(axis=0)).mean())
    pick = np.unique(np.linspace(0, len(tt) - 1, 120).astype(int))
    return {**j, "key": key(j), "steps": steps, "td": fl.td, "chi": fl.chi(j["prec"]) if j["prec"] != "fp64" else None,
            "KnD": math.sqrt(3) * fl.nu, "Re": fl.U * fl.n / fl.nu, "rate": fl.rate, "q_exact": q_exact,
            "err_rep": val.tolist(), "err": float(val.mean()),
            "err_se": float(val.std(ddof=1) / math.sqrt(len(val))) if len(val) > 1 else None,
            "err_sd": float(val.std(ddof=1)) if len(val) > 1 else None,
            "noise": float(e[sel].std(axis=0).mean()), "drift": drift,
            "fixed_at_td": None if r.fixed_at is None else r.fixed_at / fl.td,
            "unchanged": float(r.unchanged[-1]), "finite": bool(np.all(np.isfinite(r.q))),
            "series_t": tt[pick].tolist(), "series_err": e[pick].mean(axis=1).tolist(),
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plan", type=int, metavar="N", help="write N key lists of the unfinished jobs and exit")
    ap.add_argument("--keys", help="run only the jobs listed in this file (one key per line)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    js = jobs(args.quick)
    done = {}
    for name in sorted(os.listdir(args.out)):
        if name.startswith("ceiling") and name.endswith(".jsonl"):
            for line in open(os.path.join(args.out, name)):
                if line.endswith("\n"):  # a line still being written by a concurrent run is skipped
                    r = json.loads(line)
                    done[r["key"]] = r
    todo = [j for j in js if key(j) not in done]
    if args.plan:
        plan(todo, args.plan, os.path.join(args.out, "plan"))
        return
    log = os.path.join(args.out, "ceiling.jsonl")
    if args.keys:
        want = set(open(args.keys).read().split())
        todo = [j for j in todo if key(j) in want]
        log = os.path.join(args.out, f"ceiling.{os.path.splitext(os.path.basename(args.keys))[0]}.jsonl")
    flows = sorted({(j["kind"], j["n"], j["omega"], j["U"]) for j in todo})
    print(f"{len(js)} jobs, {len(todo)} to run, {len(flows)} steady states; "
          f"~{sum(cost(j) for j in todo) / 3.6e9:.1f} core-hours", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        steady = {}
        for a, f, res, q in ex.map(steady_work, flows):
            steady[a] = (f, q)
            print("steady", a, f"residual {res:.1e}", flush=True)
        futs = {ex.submit(work, j, *steady[(j["kind"], j["n"], j["omega"], j["U"])]): j
                for j in sorted(todo, key=lambda j: (PRIORITY.get(j["sec"], 9), -cost(j)))}
        with open(log, "a") as fh:
            for fu in as_completed(futs):
                try:
                    r = fu.result()
                except Exception as e:  # keep the other jobs; the failed one is rerun on restart
                    print(f"FAILED {key(futs[fu])}: {e!r}", flush=True)
                    continue
                done[r["key"]] = r
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"{r['key']}: err {r['err']:+.3e} drift {r['drift']:+.1e} ({r['seconds']:.0f} s)", flush=True)
    if args.keys:
        return
    rows = [done[key(j)] for j in js]
    with open(os.path.join(args.out, "ceiling.json"), "w") as f:
        json.dump(rows, f, indent=1)
    md = report(rows)
    with open(os.path.join(args.out, "ceiling.md"), "w") as f:
        f.write(md)


def fmt(x, spec="+.2e"):
    return "-" if x is None or x != x else format(x, spec)


def report(rows):
    L = ["# Re ceiling of body-force-driven flow (scripts/ceiling.py)\n",
         "err = q / q* - 1 against the exact fp64 steady state of the lattice map; sigma form, int36, shift.  "
         "det: one deterministic run; dith: independent dithered replicas (mean, s.e., s.d.).  "
         "drift: change of err over the last window (see the script).  fixed: exact fixed point reached at "
         "this many td.  unch.: fraction of populations unchanged in the last step.\n"]
    for sec, title in (("M", "Poiseuille"), ("K", "Kolmogorov"), ("N", "Poiseuille, channel width nx > 1"),
                       ("U", "amplitude U at fixed chi (Re varies)"), ("R", "fixed Re, chi varied")):
        rs = [r for r in rows if r["sec"] == sec]
        if not rs:
            continue
        L += [f"\n## {sec}: {title}\n",
              "| n | omega | Kn_D | Re | U | prec | rnd | start | mode | nx | chi | err | s.e. | s.d. | drift | fixed (td) | unch. |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            L.append(f"| {r['kind']} | {r['n']} | {r['omega']} | {r['KnD']:.2e} | {r['Re']:.3g} | {r['U']} | {r['prec']} "
                     f"| {r['rounding']} | {r['start']} | {r['mode']}{'' if r['reps'] == 1 else ' x' + str(r['reps'])} "
                     f"| {r['nx']} | {fmt(r['chi'], '.3g')} | {fmt(r['err'])} | {fmt(r['err_se'], '.1e')} "
                     f"| {fmt(r['err_sd'], '.1e')} | {fmt(r['drift'], '+.1e')} | {fmt(r['fixed_at_td'], '.2f')} "
                     f"| {r['unchanged']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
