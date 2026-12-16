"""Pin the exponent q of the shear-wave threshold, x = chi / nu^q: design points at fixed chi with nu spread wide.

    uv run python scripts/q_pin.py --design                       # -> results/q_pin_design.md (no simulation)
    uv run python scripts/q_pin.py --selftest                     # new runner reproduces committed rows (beta to 1e-12)
    uv run python scripts/q_pin.py [--jobs 18] [--raw DIR]        # -> DIR/q_pin.jsonl
    uv run python scripts/q_pin.py --compact [--raw DIR]          # -> results/q_pin.json
    uv run python scripts/q_pin.py --analyse [--boot 1000] [--jobs 16]   # -> results/q_pin.md, q_pin_fit.json

The 36 shear design points of the manuscript (results/second_var.json, U = 1e-2, 0.3 <= chi <= 3; fp16 24,
bf16 12) give q = 0.45 (95 % 0.20-1.30) in fp16 and 0.65 (0.35-1.70) in bf16 with the design-point bootstrap of
paper/scripts/v8_numbers.py.  Their nu range at fixed chi stops at omega = 1 (nu = 1/6), where q = 1/2 and q = 1
still predict nearly the same beta.  The design below adds, for chi in {0.5, 0.7, 1, 1.4, 2, 3}, every N of the
half-octave grid of scripts/second_var_runs.py with 1/2 <= omega <= 1.996 (nu up to 1/2), i.e. nu over 2-3 decades
at fixed chi, both formats.

Run protocol, unchanged: column shear wave, BGK, RNE, sigma form, shifted int36 storage, U = 1e-2, 16 replicas
(sub-ulp stochastic rounding of the exact fp64 initial populations, seed crc32 of the second_var_runs key with
block N), NE = 2 e-folds, beta per replica over lambda_64 t in [0.2, 1] (and [1, 2]) against fp64 of the same
scheme; kernel and bookkeeping are scripts/lineq_crossover.work (theory_lab.Col, bit-identical to lbmlp.fast)
with the full equilibrium.  Configurations already in second_var.json are rerun as a check and not double-counted.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
CHIS = (0.5, 0.7, 1.0, 1.4, 2.0, 3.0)
NGRID = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
OMEGA = (0.5, 1.996)
HYP = (0.0, 0.5, 1.0)
R_CHIS = (0.7, 1.0, 1.4, 2.0)
R_STEP = {"fp16": 8, "bf16": 4}
R_OMEGA = (0.5, 1.3)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def gkey(r):
    """Design point (format, N, chi to 0.01); second_var.json derives nu from a rounded omega, so nu itself differs
    in the sixth digit."""
    return (r["prec"], r["n"], round(r["nu"] * (2 * math.pi / r["n"]) ** 2 / EPS[r["prec"]], 2))


def old_rows(prec):
    """The 36 design points of Table I (as paper/scripts/v8_numbers.sets)."""
    return [p for p in rj("second_var.json")["points"]
            if p["prec"] == prec and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3 and p["U"] == 0.01]


def jobs(sets=("Q", "R")):
    """Q: the design (half-octave N grid).  R: added after Q showed beta returning towards 0 at omega < 1 for
    chi >= 1; a finer N step (8 in fp16, 4 in bf16) over 0.5 <= omega <= 1.3 at chi in R_CHIS."""
    import second_var_runs as SV
    out = []
    for prec in EPS:
        for chi in CHIS:
            for n in NGRID:
                nu = SV.nu_for("shear", prec, chi, n)
                if "Q" in sets and OMEGA[0] <= SV.omega_of(nu) <= OMEGA[1]:
                    out.append({"set": "Q", "tag": "N", "prec": prec, "n": n, "nu": nu, "U": 0.01, "linear": False})
        for chi in R_CHIS:
            for n in range(R_STEP[prec], 400, R_STEP[prec]):
                nu = SV.nu_for("shear", prec, chi, n)
                if "R" in sets and n not in NGRID and R_OMEGA[0] <= SV.omega_of(nu) <= R_OMEGA[1]:
                    out.append({"set": "R", "tag": "N", "prec": prec, "n": n, "nu": nu, "U": 0.01, "linear": False})
    return out


def key(j):
    from lineq_crossover import key as k
    return k(j)


# --- design -------------------------------------------------------------------------------------------------

def design():
    """Fit the 36 points with q fixed at 0, 1/2, 1 and predict beta at every candidate of jobs()."""
    from theory_fit import fit
    L = ["# q-pinning design (scripts/q_pin.py --design)", "",
         "Eq. (4), beta = -1/(1 + (x/x0)^p), x = chi/nu^q, fitted to the 36 design points of Table I with q fixed at "
         "0, 1/2 and 1 (each with its own x0, p).  Each candidate below is predicted by the three fits; 'spread' is "
         "max - min of the three predictions.  Candidates: chi in " + ", ".join(f"{c:g}" for c in CHIS)
         + f", N in the half-octave grid, {OMEGA[0]} <= omega <= {OMEGA[1]}.  'old' marks a configuration already in "
         "the 36 (rerun as a check).", ""]
    D = {}
    for prec in EPS:
        rs = old_rows(prec)
        chi = np.array([r["chi"] for r in rs])
        nu = np.array([r["nu"] for r in rs])
        b = np.array([r["beta"] for r in rs])
        F = {q: fit(chi / nu**q, b) for q in HYP}
        old = {gkey(r) for r in rs}
        L.append(f"## {prec}: fits of the 36 at fixed q")
        L.append("")
        for q in HYP:
            L.append(f"* q = {q:g}: x0 = {F[q]['x0']:.3g}, p = {F[q]['p']:.2f}, rms = {F[q]['rms']:.3f}")
        L.append("")
        L.append("| chi | N | nu | omega | beta q=0 | q=1/2 | q=1 | spread | |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        js = [j for j in jobs(("Q",)) if j["prec"] == prec]
        sp = []
        for j in js:
            c = j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[prec]
            pr = [-1 / (1 + (c / j["nu"] ** q / F[q]["x0"]) ** F[q]["p"]) for q in HYP]
            s = max(pr) - min(pr)
            sp.append(s)
            L.append(f"| {c:.2f} | {j['n']} | {j['nu']:.3g} | {1 / (3 * j['nu'] + 0.5):.3f} | {pr[0]:+.2f} | "
                     f"{pr[1]:+.2f} | {pr[2]:+.2f} | {s:.2f} | {'old' if gkey(j) in old else ''} |")
        new = [j for j in js if gkey(j) not in old]
        L.append("")
        L.append(f"{len(js)} candidates ({len(new)} new); spread >= 0.3 at {sum(s >= 0.3 for s in sp)}.  "
                 f"Old points: nu up to {max(r['nu'] for r in rs):.3g}; new up to {max(j['nu'] for j in js):.3g}.")
        L.append("")
        D[prec] = {"fits": F, "n_candidates": len(js), "n_new": len(new)}
    open(os.path.join(ROOT, "results", "q_pin_design.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


# --- runs ---------------------------------------------------------------------------------------------------

def selftest():
    """lineq_crossover.work with tag N reproduces committed second_var rows (block N), beta to 1e-12."""
    from lineq_crossover import compact, work
    sv = {gkey(r): r for r in rj("second_var_runs.json") if r["block"] == "N" and r["flow"] == "shear" and r["prec"] in EPS
          and not r["scale_exp"] and not r["phase"]}
    for j in sorted([j for j in jobs() if gkey(j) in sv], key=lambda j: j["n"] ** 3 / j["nu"])[:3]:
        c = compact(work(j))
        ref = sv[gkey(j)]
        print(f"{j['prec']} N {j['n']} omega {c['omega']:.4f}: beta {c['beta']!r} against second_var_runs "
              f"{ref['beta']!r}")
        assert abs(c["beta"] - ref["beta"]) < 1e-12, "runner does not reproduce the committed row"
    print("selftest ok")


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


# --- analysis -----------------------------------------------------------------------------------------------

def v8():
    """paper/scripts/v8_numbers.py as an importable module (the bootstrap workers pickle its functions)."""
    sys.path.insert(0, os.path.join(ROOT, "paper", "scripts"))
    import v8_numbers
    return v8_numbers


def boot_set(V, rows, nboot, jobs):
    chi = np.array([r["chi"] for r in rows])
    nu = np.array([r["nu"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    groups = [(r["n"], round(r["nu"], 12)) for r in rows]
    st = V.stats(chi, nu, b, False)
    seeds = [V.SEED + k for k in range(nboot)]
    chunks = [seeds[k::jobs] for k in range(jobs)]
    with ProcessPoolExecutor(jobs) as ex:
        res = [x for part in ex.map(V._boot_chunk, [(chi, nu, b, groups, False, None, c) for c in chunks])
               for x in part]
    bq = np.array([r["q"] for r in res])
    bx = np.array([r["X0"] for r in res])
    from theory_fit import fit
    fx = {q: fit(chi / nu**q, b) for q in HYP}
    return {"n": len(rows), **st, "q68": V.pct(bq, 16, 84), "q95": V.pct(bq, 2.5, 97.5),
            "X068": V.pct(bx, 16, 84), "X095": V.pct(bx, 2.5, 97.5),
            "P_q_ge_1": float(np.mean(bq >= 1 - 1e-9)), "P_q_le_0": float(np.mean(bq <= 1e-9)),
            "rms_fixed": {f"{q:g}": fx[q]["rms"] for q in HYP},
            "npos": int(sum(r["beta"] > 0 for r in rows))}


def predict(F, q, c, nu):
    return -1 / (1 + (c / nu**q / F[q]["x0"]) ** F[q]["p"])


def analyse(nboot, jobs):
    from theory_fit import fit
    V = v8()
    allnew = rj("q_pin.json")
    new = [r for r in allnew if r["set"] == "Q"]
    L = ["# Pinning q of the shear-wave threshold (scripts/q_pin.py)", "",
         f"Design: results/q_pin_design.md.  Fits: Eq. (4), x = chi / nu^q, q profiled on -2.5 ... 2.5 (step 0.05), "
         f"{nboot} resamples of the design points (paper/scripts/v8_numbers.stats / _boot_chunk, seed 2026).  "
         "'old' = the 36 design points of Table I (U = 1e-2, 0.3 <= chi <= 3); 'new' = the q-pinning configurations "
         "not already among them (set Q); R = the finer omega < 1.3 scan added afterwards (not in the fits); X0 = "
         "chi*/sqrt(nu) at q = 1/2.  P(q >= 1), P(q <= 0): fraction of resamples.", ""]
    J = {"check": [], "fits": [], "predict": []}
    L += ["## Rerun check", ""]
    for prec in EPS:
        old = {gkey(r): r for r in old_rows(prec)}
        for r in new:
            if r["prec"] == prec and gkey(r) in old:
                d = r["beta"] - old[gkey(r)]["beta"]
                J["check"].append({"prec": prec, "n": r["n"], "chi": r["chi"], "d": d})
        cs = [c for c in J["check"] if c["prec"] == prec]
        if cs:
            L.append(f"* {prec}: {len(cs)} configurations of the 36 rerun, max |beta_new - beta_old| = "
                     f"{max(abs(c['d']) for c in cs):.2e}")
    L.append("")
    L += ["## New configurations", "", "| set | prec | chi | N | nu | omega | beta | s.e. | late | finite | frozen |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(allnew, key=lambda r: (r["prec"], round(r["chi"], 2), r["nu"])):
        f = lambda x: "-" if x is None else f"{x:+.3f}"  # noqa: E731
        L.append(f"| {r['set']} | {r['prec']} | {r['chi']:.2f} | {r['n']} | {r['nu']:.3g} | {r['omega']:.3f} | {f(r['beta'])} | "
                 f"{r['se'] or 0:.3f} | {f(r['beta_late'])} | {r['finite']} | {r['frozen']} |")
    L.append("")
    L += ["## beta against omega at fixed chi (old + Q + R, U = 1e-2)", "",
          "Rows sorted by omega (large nu first).  'min' = the configuration with the lowest beta.", ""]
    J["omega_scan"] = []
    for prec in EPS:
        pool = old_rows(prec) + [r for r in allnew if r["prec"] == prec and gkey(r) not in
                                 {gkey(o) for o in old_rows(prec)}]
        for chi in R_CHIS:
            g = sorted([r for r in pool if abs(r["chi"] - chi) < 0.01 and r["beta"] is not None],
                       key=lambda r: r["omega"])
            if len(g) < 3:
                continue
            m = min(g, key=lambda r: r["beta"])
            J["omega_scan"].append({"prec": prec, "chi": chi, "rows": [[r["n"], r["omega"], r["beta"], r["se"],
                                                                        r.get("finite", 16)] for r in g],
                                    "omega_min": m["omega"], "beta_min": m["beta"]})
            L.append(f"* {prec} chi = {chi:g}: " + ", ".join(f"{r['omega']:.2f}:{r['beta']:+.2f}" for r in g)
                     + f"; min {m['beta']:+.2f} at omega {m['omega']:.3f}")
    L.append("")
    L += ["## Out-of-sample: the three fixed-q fits of the 36 against the new configurations", "",
          "rms of beta_measured - beta_predicted over the new configurations (all replicas finite), each hypothesis "
          "calibrated on the 36 only (results/q_pin_design.md).", "",
          "| prec | new configs | rms q=0 | q=1/2 | q=1 | rms (spread >= 0.3 only) q=0 | q=1/2 | q=1 | n |",
          "|---|---|---|---|---|---|---|---|---|"]
    for prec, ge1 in [(p, g) for g in (False, True) for p in EPS]:
        rs = old_rows(prec)
        chi = np.array([r["chi"] for r in rs])
        nu = np.array([r["nu"] for r in rs])
        b = np.array([r["beta"] for r in rs])
        F = {q: fit(chi / nu**q, b) for q in HYP}
        old = {gkey(r) for r in rs}
        nw = [r for r in new if r["prec"] == prec and gkey(r) not in old and r["finite"] == 16]
        if ge1:
            nw = [r for r in nw if r["omega"] >= 1]
        P = np.array([[predict(F, q, r["chi"], r["nu"]) for q in HYP] for r in nw])
        y = np.array([r["beta"] for r in nw])
        rm = np.sqrt(((P - y[:, None]) ** 2).mean(0))
        hi = (P.max(1) - P.min(1)) >= 0.3
        rh = np.sqrt(((P[hi] - y[hi, None]) ** 2).mean(0))
        J["predict"].append({"prec": prec, "omega_ge_1": ge1, "n": len(nw), "rms": rm.tolist(), "n_hi": int(hi.sum()),
                             "rms_hi": rh.tolist()})
        L.append(f"| {prec}{' (omega >= 1)' if ge1 else ''} | {len(nw)} | {rm[0]:.3f} | {rm[1]:.3f} | {rm[2]:.3f} | {rh[0]:.3f} | {rh[1]:.3f} | "
                 f"{rh[2]:.3f} | {int(hi.sum())} |")
    L.append("")
    L += ["## Bootstrap fits", "",
          "| set | prec | rows | q (LR) | q boot 68 % | q boot 95 % | P(q>=1) | P(q<=0) | X0 | X0 boot 95 % | p | "
          "rms q / 1/2 | rms at q=0 / 1/2 / 1 | beta>0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for prec in EPS:
        rs = old_rows(prec)
        old = {gkey(r) for r in rs}
        nw = [r for r in new if r["prec"] == prec and gkey(r) not in old and r["finite"] == 16
              and r["beta"] is not None]
        lost = [r for r in new if r["prec"] == prec and gkey(r) not in old and r["finite"] < 16]
        n1 = [r for r in nw if r["omega"] >= 1]
        for name, rows in (("old (36)", rs), ("old + new", rs + nw), ("new only", nw),
                           ("old + new, omega >= 1", rs + n1), ("new only, omega >= 1", n1)):
            s = boot_set(V, rows, nboot, jobs)
            s.update({"set": name, "prec": prec, "lost": len(lost)})
            J["fits"].append(s)
            rf = s["rms_fixed"]
            L.append(f"| {name} | {prec} | {s['n']} | {s['q']:.2f} [{s['q_lo']:.2f}, {s['q_hi']:.2f}] | "
                     f"{s['q68'][0]:.2f}-{s['q68'][1]:.2f} | {s['q95'][0]:.2f}-{s['q95'][1]:.2f} | "
                     f"{s['P_q_ge_1']:.3f} | {s['P_q_le_0']:.3f} | {s['X0']:.3g} | {s['X095'][0]:.3g}-"
                     f"{s['X095'][1]:.3g} | {s['p']:.2f} | {s['rms_q']:.3f} / {s['rms_half']:.3f} | "
                     f"{rf['0']:.3f} / {rf['0.5']:.3f} / {rf['1']:.3f} | {s['npos']} |")
            print(name, prec, "done", flush=True)
        if lost:
            L.append(f"| ({prec}: {len(lost)} new configurations with lost replicas left out: "
                     + ", ".join(f"chi {r['chi']:.2f} N {r['n']}" for r in lost) + ") |")
    L.append("")
    open(os.path.join(ROOT, "results", "q_pin.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "q_pin_fit.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--raw", default="results")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--design", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "q_pin.jsonl")
    if args.design:
        design()
    elif args.selftest:
        selftest()
    elif args.analyse:
        analyse(args.boot, args.jobs)
    elif args.compact:
        from lineq_crossover import compact
        rows = [compact(r) for r in load(raw).values()]
        json.dump(rows, open(os.path.join(ROOT, "results", "q_pin.json"), "w"), separators=(",", ":"))
        print(f"{len(rows)} rows -> results/q_pin.json")
    else:
        from lineq_crossover import compact, work
        js = jobs()
        done = load(raw)
        todo = [j for j in js if key(j) not in done]
        print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
        with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
            futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["n"] / j["nu"])]
            for fu in as_completed(futs):
                r = fu.result()
                fh.write(json.dumps(r) + "\n")
                fh.flush()
                c = compact(r)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                                  if k in ("prec", "n", "omega", "chi", "beta", "se", "frozen", "seconds")}),
                      flush=True)
