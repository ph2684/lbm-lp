"""Is the fp16 stagnation threshold (and the format factor) a subnormal artefact?  Wide-fp16 crossover scan.

    uv run python scripts/wide_crossover.py --selftest
    uv run python scripts/wide_crossover.py [--jobs 18] [--raw DIR] [--only T1,S60]   # -> DIR/wide_crossover.jsonl
    uv run python scripts/wide_crossover.py --compact [--raw DIR]                     # -> results/wide_crossover.json
    uv run --no-project --with numpy --with numba python scripts/wide_crossover.py --analyse
                                                                                      # -> results/wide_crossover.md

"Wide" fp16 (``lbmlp.fast.WIDE16``): the fp16 significand (11 bits) with the bf16 exponent range, so no value
is subnormal; it rounds exactly as fp16 wherever fp16 is normal.  At U = 0.01 the fp16 u^2 terms are
subnormal (|u| < 7.8e-3) and late velocities fall below 2^-14; wide fp16 removes both and changes nothing
else.  Column shear wave, BGK, RNE, shifted int36 storage, kernel ``theory_lab.Col`` (bit-identical to
``lbmlp.fast``).  Every fp16 configuration runs twice from the *same* dithered fp16 initial state and seed,
once in fp16 and once in wide fp16, so beta is compared replica by replica.

Blocks:

* ``T1`` -- the row set of Table I: the 33 fp16 ``series`` rows of ``scripts/mechanism_runs.py`` (tag M,
  16 replicas, beta over lambda_64 t in [0.2, 1], 0.3 <= chi_h <= 3), through ``mechanism_runs.run``; the
  fp16 rerun reproduces ``results/mechanism_runs.json``;
* ``S60`` -- the 48 fp16 configurations of the 60 shear configurations of Appendix B
  (``results/second_var.json``, 0.3 <= chi <= 3, U = 0.0025 ... 0.04), 16 replicas, NE = 2 e-folds,
  windows [0.2, 1] and [1, 2] as ``scripts/second_var_runs.py``; tag = that script's block (N, U) where the
  configuration is one of its rows (same seed and initial state), S for the five configurations that only
  ``stagnation.py`` / ``replicas.py`` ran.

The bf16 rows of both sets are taken from the committed records unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
TINY16 = 2.0**-14
NE = 2
WINDOWS = ((0.2, 1.0), (1.0, 2.0))
SAMPLES = 200
QS = np.arange(-2.5, 2.51, 0.05)  # unrestricted grid of appendix_tables.py / objections.py
NBOOT = 400


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def key(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


# --- jobs ---------------------------------------------------------------------------------------------------

def t1_jobs():
    from theory_runs import jobs as theory_jobs, kh2
    out = []
    for j in theory_jobs({"base"}):
        if j["prec"] == "fp16" and 0.3 <= j["nu"] * kh2(j["n"]) / EPS["fp16"] <= 3:
            for wide in (False, True):
                out.append({"set": "T1", "block": "series", "tag": "M", "prec": "fp16", "n": j["n"], "nu": j["nu"],
                            "wide": wide})
    return out


def s60_jobs():
    import second_var_runs as SV
    ref = [j for j in SV.jobs({"N", "U"}) if j["prec"] == "fp16" and j["flow"] == "shear"]
    pts = [p for p in rj("second_var.json")["points"]
           if p["prec"] == "fp16" and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]
    out = []
    for p in pts:
        m = [j for j in ref if j["n"] == p["n"] and abs(j["omega"] - p["omega"]) < 1e-6 and j["U"] == p["U"]]
        if m:
            tag, nu = m[0]["block"], m[0]["nu"]
        else:
            tag, nu = "S", SV.nu_of(p["omega"])
        for wide in (False, True):
            out.append({"set": "S60", "tag": tag, "prec": "fp16", "n": p["n"], "nu": nu, "U": p["U"], "wide": wide})
    return out


# --- runs ---------------------------------------------------------------------------------------------------

def rates(t, a, w, lam):
    t = np.asarray(t, float)
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def sub_frac(c):
    """Fraction of (replica, node) with 0 < |u_x| < 2^-14 (subnormal in fp16), from the stored state."""
    G = c.f
    ux = np.abs((G[1] - G[3] + G[5] - G[6] - G[7] + G[8]) / (c.R_ref + G.sum(0)))
    return float(np.mean((ux > 0) & (ux < TINY16)))


def history(prec, n, nu, U, tag, reps, wide, steps, every, subs=False):
    from theory_lab import Col
    c = Col(prec, n, nu, U=U, reps=reps, tag=tag, wide=wide)
    ts, amps, sf = [0], [c.amp()], [sub_frac(c)]
    while c.t < steps:
        c.step(min(every, steps - c.t))
        ts.append(c.t)
        amps.append(c.amp())
        sf.append(sub_frac(c) if subs else 0.0)
    return c, np.array(ts), np.array(amps), np.array(sf)


def run_s60(j):
    t0 = time.time()
    from second_var_runs import lam0, job
    lam = lam0(job(j["tag"], "shear", "fp16", j["n"], j["nu"], U=j["U"]))
    steps = math.ceil(NE / lam)
    every = max(1, steps // SAMPLES)
    c, t, a, sf = history("fp16", j["n"], j["nu"], j["U"], j["tag"], 16, j["wide"], steps, every, subs=True)
    _, t64, a64, _ = history("fp64", j["n"], j["nu"], j["U"], j["tag"], 1, False, steps, every)
    ws = []
    for w in WINDOWS:
        r64 = rates(t64, a64, w, lam)[0]
        ws.append((rates(t, a, w, lam) / r64 - 1).tolist())
    lt = lam * t
    subs = {f"{x:g}": float(sf[np.argmin(np.abs(lt - x))]) for x in (0.0, 0.2, 0.5, 1.0, 2.0)}
    return {**j, "key": key(j), "omega": 1 / (3 * j["nu"] + 0.5), "chi": lam / EPS["fp16"], "lam": lam,
            "steps": steps, "betas": ws, "sub_ux": subs, "seconds": time.time() - t0}


def run_t1(j):
    import mechanism_runs as M
    r = M.run({k: j[k] for k in ("block", "tag", "prec", "n", "nu", "wide")})
    a = np.array(r["amp"], float)
    r["betas"] = [(M.rates(r["t"], a, 0.2, 1.0, r["lam"]) / r["r64"] - 1).tolist()]
    r.update({"set": "T1", "key": key(j)})
    return r


def work(j):
    return run_t1(j) if j["set"] == "T1" else run_s60(j)


def compact(r):
    if r["set"] == "T1":
        import mechanism_runs as M
        c = M.compact(r)
        keep = ("set", "block", "tag", "prec", "wide", "n", "nu", "omega", "sigma", "chi", "chi_h", "lam", "steps",
                "r64", "beta", "se", "finite", "gP", "gQ", "gP_pre", "gQ_pre", "seconds", "key")
        out = {k: c.get(k) for k in keep}
    else:
        out = {k: r[k] for k in ("set", "tag", "prec", "wide", "n", "nu", "omega", "U", "chi", "lam", "steps",
                                 "sub_ux", "seconds", "key")}
    out["betas"] = [[None if not math.isfinite(x) else float(f"{x:.6g}") for x in b] for b in r["betas"]]
    for i, w in enumerate(("", "_late") if r["set"] == "S60" else ("",)):
        b = np.array([x for x in r["betas"][i] if math.isfinite(x)])
        out["beta" + w] = float(b.mean()) if len(b) else None
        out["se" + w] = float(b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 1 else None
        out["finite" + w] = int(len(b))
    return out


def selftest():
    """Wide and fp16 start equal and part only through subnormal intermediates (near the velocity nodes,
    where u^2 is subnormal at any U); the fp16 rerun reproduces the records."""
    from theory_lab import Col
    a = Col("fp16", 16, (1 / 1.6 - 0.5) / 3, U=0.04, reps=2, tag="Z")
    b = Col("fp16", 16, (1 / 1.6 - 0.5) / 3, U=0.04, reps=2, tag="Z", wide=True)
    assert np.array_equal(a.f, b.f)
    for n in (1, 19):
        a.step(n)
        b.step(n)
        print(f"after {a.t} steps at U = 0.04: {np.mean(a.f != b.f):.3f} of the populations differ, "
              f"max |diff| {np.abs(a.f - b.f).max():.3g}")
    pts = {(r["n"], round(r["nu"], 12)): r["beta"] for r in rj("mechanism_runs.json") if r["block"] == "series"}
    j = [x for x in t1_jobs() if not x["wide"]][0]
    c = compact(run_t1(j))
    print(f"T1 fp16 N {j['n']}: beta {c['beta']!r} against record {pts[(j['n'], round(j['nu'], 12))]!r}")
    assert c["beta"] == pts[(j["n"], round(j["nu"], 12))]


# --- analysis -----------------------------------------------------------------------------------------------

def boot_x0(rows, rng):
    """X0 of chi / sqrt(nu) (q = 1/2) and its 16-84 % bootstrap range over configurations."""
    from theory_fit import fit
    x = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rows])
    b = np.array([r["beta"] for r in rows])
    f = fit(x, b)
    bs = []
    for _ in range(NBOOT):
        i = rng.integers(0, len(x), len(x))
        bs.append(fit(x[i], b[i])["x0"])
    return f, np.percentile(bs, [16, 84]), np.array(bs)


def analyse():
    from theory_fit import fit, scan_q
    rs = rj("wide_crossover.json")
    L = ["# Wide-fp16 crossover scan (scripts/wide_crossover.py)", "",
         "Wide fp16 = fp16 significand, bf16 exponent range (no subnormals).  fp16 and wide runs share the "
         "initial state and seed; bf16 rows are the committed ones.  q profiled on the unrestricted grid "
         "(-2.5 ... 2.5, step 0.05; 95 % likelihood-ratio interval), X0 = threshold of chi/sqrt(nu) with q = 1/2, "
         "16-84 % range from a bootstrap over configurations, format factor F = X0(bf16) / X0(fp16 or wide).", ""]
    J = {"sets": {}}
    # row sets: T1 (chi_h, as Table I) and S60 (chi, as Appendix B)
    t1b = [{"chi": r["chi_h"], "nu": r["nu"], "beta": r["beta"]} for r in rj("mechanism_runs.json")
           if r["block"] == "series" and r["prec"] == "bf16" and 0.3 <= r["chi_h"] <= 3]
    rec_t1 = {(r["n"], round(r["nu"], 12)): r["beta"] for r in rj("mechanism_runs.json")
              if r["block"] == "series" and r["prec"] == "fp16" and 0.3 <= r["chi_h"] <= 3}
    pts = [p for p in rj("second_var.json")["points"] if p["prec"] in EPS and p["flow"] == "shear"
           and 0.3 <= p["chi"] <= 3]
    s60b = [p for p in pts if p["prec"] == "bf16"]
    s60rec = [p for p in pts if p["prec"] == "fp16"]

    def sel(s, wide):
        out = []
        for r in rs:
            if r["set"] == s and r["wide"] == wide:
                out.append({**r, "chi": r["chi_h"] if s == "T1" else r["chi"]})
        return out

    T1 = {"fp16": sel("T1", False), "wide": sel("T1", True)}
    S = {"fp16": sel("S60", False), "wide": sel("S60", True)}
    nrep = sum(1 for r in T1["fp16"] if r["beta"] == rec_t1.get((r["n"], round(r["nu"], 12))))
    L.append(f"T1 fp16 reruns equal to results/mechanism_runs.json (beta bit for bit): {nrep} of {len(T1['fp16'])}.")
    rec_s = {(p["n"], round(p["omega"], 6), p["U"]): p for p in s60rec}
    d = [r["beta"] - rec_s[(r["n"], round(r["omega"], 6), r["U"])]["beta"] for r in S["fp16"]
         if rec_s[(r["n"], round(r["omega"], 6), r["U"])]["src"].startswith("runs") and r["tag"] != "S"]
    L.append(f"S60 fp16 reruns against the committed second_var rows of the same seed (runs N / U only, combined "
             f"sets differ): {len(d)} configurations, max |beta - record| = {max(abs(x) for x in d):.2g}.")
    L.append("")
    L += ["## Collapse and thresholds", "",
          "| row set | fp16 variant | n (fp16 + bf16) | q (95 %) | rms at q | rms, q = 1/2 | X0 fp16-like (16-84 %) | "
          "X0 bf16 (16-84 %) | F = X0 bf16 / X0 | rms, q = 1/2, fp16-like only |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    sets = [("Table I (54 column runs)", "T1", t1b, [("fp16 (record)", T1["fp16"]), ("wide fp16", T1["wide"])]),
            ("60 shear configurations", "S60", s60b,
             [("fp16 (record)", s60rec), ("fp16 (rerun, 16 reps)", S["fp16"]), ("wide fp16", S["wide"])])]
    for lab, sk, bf, variants in sets:
        fb, cib, bsb = boot_x0(bf, np.random.default_rng(11))
        for vl, rows16 in variants:
            allr = list(rows16) + list(bf)
            chi = np.array([r["chi"] for r in allr])
            nu = np.array([r["nu"] for r in allr])
            b = np.array([r["beta"] for r in allr])
            fq = scan_q(chi, nu, b, qs=QS)
            q, lo, hi = -fq["q"], -fq["q_hi"], -fq["q_lo"]
            fh = fit(chi / np.sqrt(nu), b)
            f16, ci16, bs16 = boot_x0(rows16, np.random.default_rng(11))
            F = fb["x0"] / f16["x0"]
            Fci = np.percentile(bsb / bs16, [16, 84])
            L.append(f"| {lab} | {vl} | {len(rows16)} + {len(bf)} | {q:.2f} [{lo:.2f}, {hi:.2f}] | {fq['rms']:.3f} | "
                     f"{fh['rms']:.3f} | {f16['x0']:.2f} ({ci16[0]:.2f}-{ci16[1]:.2f}) | {fb['x0']:.2f} "
                     f"({cib[0]:.2f}-{cib[1]:.2f}) | {F:.2f} ({Fci[0]:.2f}-{Fci[1]:.2f}) | {f16['rms']:.3f} |")
            J["sets"].setdefault(sk, {})[vl] = {"n16": len(rows16), "nbf": len(bf), "q": q, "q_ci": [lo, hi],
                                               "rms_q": fq["rms"], "rms_half": fh["rms"], "X0": f16["x0"],
                                               "X0_ci": ci16.tolist(), "p": f16["p"], "rms16": f16["rms"],
                                               "X0_bf16": fb["x0"], "X0_bf16_ci": cib.tolist(), "F": F,
                                               "F_ci": Fci.tolist()}
    L.append("")
    # paired comparison
    L += ["## Paired beta, wide - fp16 (same initial state and seed, replica by replica)", "",
          "| row set | configs | mean d | median d | max abs d | configs with abs d > 3 s.e. | "
          "max abs d / s.e. | corr(beta fp16, beta wide) |", "|---|---|---|---|---|---|---|---|"]
    J["paired"] = {}
    for lab, D in (("Table I", T1), ("60 shear", S)):
        idx = {(r["n"], round(r["nu"], 12), r.get("U")): r for r in D["wide"]}
        per = []
        for r in D["fp16"]:
            w = idx[(r["n"], round(r["nu"], 12), r.get("U"))]
            a, bb = np.array(r["betas"][0], float), np.array(w["betas"][0], float)
            ok = np.isfinite(a) & np.isfinite(bb)
            dd = bb[ok] - a[ok]
            se = dd.std(ddof=1) / math.sqrt(len(dd)) if len(dd) > 1 else float("nan")
            per.append({"n": r["n"], "omega": r["omega"], "U": r.get("U", 0.01), "chi": r["chi"],
                        "X": r["chi"] / math.sqrt(r["nu"]), "b16": float(a[ok].mean()), "bw": float(bb[ok].mean()),
                        "d": float(dd.mean()), "se": float(se), "ident": int(np.sum(dd == 0)), "reps": int(ok.sum()),
                        "sub": r.get("sub_ux")})
        dv = np.array([p["d"] for p in per])
        z = np.array([abs(p["d"]) / p["se"] if p["se"] > 0 else (0.0 if p["d"] == 0 else np.inf) for p in per])
        cc = np.corrcoef([p["b16"] for p in per], [p["bw"] for p in per])[0, 1]
        L.append(f"| {lab} | {len(per)} | {dv.mean():+.4f} | {np.median(dv):+.4f} | {np.abs(dv).max():.4f} | "
                 f"{int(np.sum(z > 3))} | {z[np.isfinite(z)].max():.1f} | {cc:.4f} |")
        J["paired"][lab] = per
    L.append("")
    for lab in ("Table I", "60 shear"):
        L += [f"### {lab}: per configuration", "",
              "| N | omega | U | chi | chi/sqrt(nu) | beta fp16 | beta wide | d | s.e.(d) | identical replicas | "
              "fp16 subnormal u_x at lambda t = 0.2, 1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(J["paired"][lab], key=lambda p: p["X"]):
            s = p["sub"]
            ss = f"{s['0.2']:.2f}, {s['1']:.2f}" if s else "-"
            L.append(f"| {p['n']} | {p['omega']:.4f} | {p['U']:.4g} | {p['chi']:.3f} | {p['X']:.2f} | "
                     f"{p['b16']:+.4f} | "
                     f"{p['bw']:+.4f} | {p['d']:+.4f} | {p['se']:.4f} | {p['ident']}/{p['reps']} | {ss} |")
        L.append("")
    # late window (S60): does wide change the second e-fold?
    idx = {(r["n"], round(r["nu"], 12), r["U"]): r for r in S["wide"]}
    late = []
    for r in S["fp16"]:
        w = idx[(r["n"], round(r["nu"], 12), r["U"])]
        a, bb = np.array(r["betas"][1], float), np.array(w["betas"][1], float)
        ok = np.isfinite(a) & np.isfinite(bb)
        if ok.sum() > 1:
            dd = bb[ok] - a[ok]
            late.append({"n": r["n"], "omega": r["omega"], "U": r["U"], "X": r["chi"] / math.sqrt(r["nu"]),
                         "b16": float(a[ok].mean()), "bw": float(bb[ok].mean()), "d": float(dd.mean()),
                         "se": float(dd.std(ddof=1) / math.sqrt(ok.sum()))})
    dl = np.array([p["d"] for p in late])
    zl = np.array([abs(p["d"]) / p["se"] if p["se"] > 0 else 0.0 for p in late])
    L += ["## Late window lambda t in [1, 2] (60 shear set, outside the fit window)", "",
          f"{len(late)} configurations: mean d {dl.mean():+.4f}, median {np.median(dl):+.4f}, "
          f"{int(np.sum(zl > 3))} with |d| > 3 s.e.; largest |d| / s.e. first:", "",
          "| N | omega | U | chi/sqrt(nu) | beta fp16 [1,2] | beta wide [1,2] | d | s.e. |",
          "|---|---|---|---|---|---|---|---|"]
    for p, z in sorted(zip(late, zl), key=lambda x: -x[1])[:5]:
        L.append(f"| {p['n']} | {p['omega']:.4f} | {p['U']:.4g} | {p['X']:.2f} | {p['b16']:+.4f} | {p['bw']:+.4f} | "
                 f"{p['d']:+.4f} | {p['se']:.4f} |")
    J["late"] = late
    with open(os.path.join(ROOT, "results", "wide_crossover.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "wide_crossover_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--only", default="T1,S60")
    ap.add_argument("--raw", default="results")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "wide_crossover.jsonl")
    if args.selftest:
        selftest()
        sys.exit()
    if args.analyse:
        analyse()
        sys.exit()
    if args.compact:
        rows = [compact(r) for r in load(raw).values()]
        json.dump(rows, open(os.path.join(ROOT, "results", "wide_crossover.json"), "w"), separators=(",", ":"))
        print(f"{len(rows)} rows -> results/wide_crossover.json")
        sys.exit()
    only = set(args.only.split(","))
    js = (t1_jobs() if "T1" in only else []) + (s60_jobs() if "S60" in only else [])
    done = load(raw)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["n"] ** 3 / j["nu"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            c = compact(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                              if k in ("set", "tag", "n", "omega", "U", "wide", "beta", "se", "seconds")}), flush=True)
