"""Two v8 checks of the first-e-fold crossover: mass correction (demass) and the amplitude U.

    uv run python scripts/demass_uscan.py --selftest
    uv run python scripts/demass_uscan.py --only D,L [--jobs 9] [--raw DIR]   # -> DIR/runs.jsonl
    uv run python scripts/demass_uscan.py --only U [--jobs 9] [--raw DIR]
    uv run python scripts/demass_uscan.py --compact --raw DIR                 # -> results/demass_crossover.json,
                                                                              #    results/u_scan.json (rows of DIR)
    uv run python scripts/demass_uscan.py --analyse     # -> results/demass_crossover.md, results/u_scan.md, *_fit.json
    uv run --with matplotlib python scripts/demass_uscan.py --figure            # -> results/fig_demass_uscan.{pdf,png}

Column shear wave, BGK, RNE, shifted int36 storage, kernel ``theory_lab.Col`` (bit-identical to ``lbmlp.fast``),
16 replicas from the dithered initial state of ``second_var_runs.build``; beta per replica against an fp64 run
of the same flow over lambda_64 t in [0.2, 1] (primary) and [1, 2].

Blocks:

* ``D`` -- the 60 shear configurations of Appendix B (``results/second_var.json``, 0.3 <= chi <= 3; 48 fp16,
  12 bf16), each run plain and with ``demass`` (the mean mass offset removed every step, as
  ``scripts/lock_cause.py``) from the same initial state and seed; tags (seeds) as ``scripts/wide_crossover.py``,
  so the fp16 plain runs repeat its fp16 reruns.  Plain and demass rows also record the column means of the
  mass deviation m = sum_i f_i and of J_x, J_y at every sample and their change over one step;
* ``L`` -- the four long-run configurations of ``scripts/lock_cause.py`` (tag K, U0 = 0.01, 14 e-folds, fp16
  populations x 2^10), plain and demass, same diagnostics: drift beyond the fit window;
* ``U`` -- the fixed-chi N grids of ``second_var_runs`` (block N: chi = 0.1, 0.3, 1, 3 inside its omega range;
  bf16 24, fp16 33 configurations) at U = 0.005 * 2^(j/2), j = 0 ... 8 (bf16) and U = 0.00125 * 2^(j/2),
  j = 0 ... 10 (fp16), plain; fp16 also in wide fp16 (no subnormals) at U <= 0.0025.  The threshold
  X0 of chi / sqrt(nu) is fitted per (format, U).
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
WINDOWS = ((0.2, 1.0), (1.0, 2.0))
QS = np.arange(-2.5, 2.51, 0.05)
NBOOT = 400
U_GRID = {"bf16": [0.005 * 2 ** (j / 2) for j in range(9)], "fp16": [0.00125 * 2 ** (j / 2) for j in range(11)]}
LONG = [("bf16", 1.5, 16), ("fp16", 1.5, 46), ("bf16", 1.9, 10), ("fp16", 1.8, 43)]  # lock_cause.CONFIGS
DRIFT_BINS = {"D": ((0.2, 1.0), (0.0, 2.0)), "L": ((0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 14.0))}


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def key(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


def base(block, prec, n, nu, U, tag, scale=0, ne=2.0, wide=False, demass=False):
    return {"block": block, "prec": prec, "n": n, "nu": nu, "U": U, "tag": tag, "scale": scale, "ne": ne,
            "wide": wide, "demass": demass}


# --- jobs ---------------------------------------------------------------------------------------------------

def d_jobs():
    import second_var_runs as SV
    ref = [j for j in SV.jobs({"N", "U"}) if j["flow"] == "shear"]
    pts = [p for p in rj("second_var.json")["points"]
           if p["prec"] in EPS and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]
    out = []
    for p in pts:
        m = [j for j in ref if j["prec"] == p["prec"] and j["n"] == p["n"] and abs(j["omega"] - p["omega"]) < 1e-6
             and j["U"] == p["U"]]
        tag, nu = (m[0]["block"], m[0]["nu"]) if m else ("S", SV.nu_of(p["omega"]))
        for dm in (False, True):
            out.append(base("D", p["prec"], p["n"], nu, p["U"], tag, demass=dm))
    return out


def l_jobs():
    from theory_runs import nu_of
    return [base("L", prec, n, nu_of(om), 0.01, "K", scale=10 if prec == "fp16" else 0, ne=14.0, demass=dm)
            for prec, om, n in LONG for dm in (False, True)]


def u_configs(prec):
    import second_var_runs as SV
    chis = (0.1, 0.3, 1.0, 3.0)
    return [(n, nu) for _, n, nu in SV.chi_rows("shear", prec, chis, 512)]


def u_jobs():
    out = []
    for prec in ("bf16", "fp16"):
        for n, nu in u_configs(prec):
            for U in U_GRID[prec]:
                out.append(base("U", prec, n, nu, U, "N"))
                if prec == "fp16" and U <= 0.0025 + 1e-12:
                    out.append(base("U", prec, n, nu, U, "N", wide=True))
    return out


def all_jobs(only):
    return (d_jobs() if "D" in only else []) + (l_jobs() if "L" in only else []) + (u_jobs() if "U" in only else [])


# --- runs ---------------------------------------------------------------------------------------------------

def rates(t, a, w, lam):
    t = np.asarray(t, float)
    sel = (lam * t >= w[0]) & (lam * t <= w[1])
    out = []
    for r in range(a.shape[1]):
        ar = a[sel, r]
        out.append(-np.polyfit(t[sel], np.log(ar), 1)[0] if np.all(np.isfinite(ar)) and np.all(ar > 0) else np.nan)
    return np.array(out)


def totals(c):
    """Column means of m = sum_i f_i, J_x, J_y and the crest diagonal max|J_x| / 12, per replica: (4, R)."""
    G = c.f
    jx = G[1] - G[3] + G[5] - G[6] - G[7] + G[8]
    jy = G[2] - G[4] + G[5] + G[6] - G[7] - G[8]
    return np.stack([G.sum(0).mean(-1), jx.mean(-1), jy.mean(-1), np.abs(jx).max(-1) / 12])


def history(j, prec, reps, diag):
    from theory_lab import Col
    c = Col(prec, j["n"], j["nu"], U=j["U"], reps=reps, tag=j["tag"], scale=j["scale"],
            wide=j["wide"] and prec != "fp64", demass=j["demass"] and prec != "fp64")
    steps = math.ceil(j["ne"] / c.lam)
    every = max(1, steps // int(100 * j["ne"]))
    ts, amps, tot, inc = [0], [c.amp()], [totals(c)], []
    while c.t < steps:
        k = min(every, steps - c.t)
        if diag:
            c.step(k - 1)
            T0 = totals(c)
            c.step(1)
            T1 = totals(c)
            tot.append(T1)
            inc.append(T1[:3] - T0[:3])
        else:
            c.step(k)
        ts.append(c.t)
        amps.append(c.amp())
    return c, np.array(ts), np.array(amps), np.array(tot), np.array(inc)


def work(j):
    t0 = time.time()
    diag = j["block"] in ("D", "L")
    c, t, a, tot, inc = history(j, j["prec"], 16, diag)
    _, t64, a64, _, _ = history(j, "fp64", 1, False)
    betas = []
    for w in WINDOWS:
        r64 = rates(t64, a64, w, c.lam)[0]
        betas.append((rates(t, a, w, c.lam) / r64 - 1).tolist())
    out = {**j, "key": key(j), "omega": 1 / (3 * j["nu"] + 0.5), "chi": c.lam / EPS[j["prec"]], "lam": c.lam,
           "steps": int(t[-1]), "betas": betas, "t": t.tolist(), "seconds": 0.0}
    if diag:
        out["tot"] = tot.tolist()
        out["inc"] = inc.tolist()
        out["amp"] = a.tolist()
    out["seconds"] = time.time() - t0
    return out


# --- compact rows -------------------------------------------------------------------------------------------

def drift(r):
    """Mass and momentum drift per window of lambda_64 t, in ulp of the crest diagonal (2 eps_u max|J_x| / 12).

    inc_*: rms (and mean) over samples and replicas of the one-step change of the column mean of m, J_x, J_y;
    rate_*: |net change over the window| / steps, per replica, median, same unit; off_*: at the window end,
    |<m>| / 36 / crest (density offset over the crest diagonal) and |<J>| / max|J_x|, median over replicas."""
    t = np.array(r["t"], float)
    lt = r["lam"] * t
    tot, inc = np.array(r["tot"]), np.array(r["inc"])  # (S+1, 4, R), (S, 3, R)
    eps = EPS[r["prec"]]
    ulp = 2 * eps * tot[:, 3]  # (S+1, R)
    out = {}
    for w in DRIFT_BINS[r["block"]]:
        sel = (lt >= w[0] - 1e-9) & (lt <= w[1] + 1e-9)
        idx = np.nonzero(sel)[0]
        i0, i1 = idx[0], idx[-1]
        si = idx[idx > 0]
        d = {}
        for q, name in enumerate(("m", "jx", "jy")):
            x = inc[si - 1, q] / ulp[si]
            d["inc_" + name] = float(np.sqrt(np.mean(x**2)))
            d["mean_" + name] = float(np.mean(x))
            net = (tot[i1, q] - tot[i0, q]) / max(t[i1] - t[i0], 1) / np.median(ulp[idx], axis=0)
            d["rate_" + name] = float(np.median(np.abs(net)))
        crest = tot[i1, 3]
        d["off_m"] = float(np.median(np.abs(tot[i1, 0]) / 36 / crest))
        d["off_jx"] = float(np.median(np.abs(tot[i1, 1]) / (12 * crest)))
        d["off_jy"] = float(np.median(np.abs(tot[i1, 2]) / (12 * crest)))
        out[f"{w[0]:g}-{w[1]:g}"] = {k: float(f"{v:.4g}") for k, v in d.items()}
    return out


def compact(r):
    out = {k: r[k] for k in ("block", "prec", "n", "nu", "omega", "U", "tag", "scale", "ne", "wide", "demass",
                             "chi", "lam", "steps", "seconds", "key")}
    out["betas"] = [[None if not math.isfinite(x) else float(f"{x:.6g}") for x in b] for b in r["betas"]]
    for i, w in enumerate(("", "_late")):
        b = np.array([x for x in r["betas"][i] if math.isfinite(x)])
        out["beta" + w] = float(b.mean()) if len(b) else None
        out["se" + w] = float(b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 1 else None
        out["finite" + w] = int(len(b))
    if "tot" in r:
        out["drift"] = drift(r)
    return out


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            q = json.loads(line)
            done[q["key"]] = q
    return done


def selftest():
    """The plain D runs repeat the fp16 reruns of wide_crossover.py (same kernel, seed, sample times); the
    sample-pair diagnostics do not change the trajectory; demass is the lock_cause.py kernel."""
    from lock_cause import LC
    from theory_lab import Col
    rec = {(r["n"], round(r["nu"], 12), r["U"]): r for r in rj("wide_crossover.json")
           if r["set"] == "S60" and not r["wide"]}
    js = [j for j in d_jobs() if j["prec"] == "fp16" and not j["demass"]]
    j = min(js, key=lambda j: j["n"] ** 3 / j["nu"])
    c = compact(work(j))
    w = rec[(j["n"], round(j["nu"], 12), j["U"])]
    print(f"D fp16 N {j['n']} U {j['U']:.4g}: beta {c['beta']!r} against wide_crossover {w['beta']!r}")
    assert c["betas"] == w["betas"]
    j2 = dict(j, block="U")  # same flow without the step pairs
    c2 = compact(work(j2))
    assert c2["betas"] == c["betas"]
    for prec, sc in (("fp16", 10), ("bf16", 0)):
        a = Col(prec, 16, 0.02, tag="K", scale=sc, reps=2, demass=True)
        b = LC(prec, 16, 0.02, tag="K", scale=sc, reps=2, demass=True)
        a.step(200)
        b.step(200)
        assert np.array_equal(a.f, b.f), prec
    print("selftest: plain D rows = wide_crossover fp16 reruns; diagnostics leave the run unchanged; "
          "Col(demass) = lock_cause LC(demass)")


# --- analysis -----------------------------------------------------------------------------------------------

def boot_x0(rows, rng, nboot=NBOOT):
    from theory_fit import fit
    x = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rows])
    b = np.array([r["beta"] for r in rows])
    f = fit(x, b)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(x), len(x))
        bs.append(fit(x[i], b[i])["x0"])
    return f, np.percentile(bs, [16, 84]), np.array(bs)


def qfit(rows):
    from theory_fit import scan_q
    chi = np.array([r["chi"] for r in rows])
    nu = np.array([r["nu"] for r in rows])
    b = np.array([r["beta"] for r in rows])
    f = scan_q(chi, nu, b, qs=QS)
    return {"q": -f["q"], "q_ci": [-f["q_hi"], -f["q_lo"]], "rms": f["rms"]}


def paired(A, B, win=0):
    """Replica-by-replica d = beta(B) - beta(A) for rows matched on (n, nu, U)."""
    idx = {(r["n"], round(r["nu"], 12), r["U"]): r for r in B}
    per = []
    for r in A:
        q = idx[(r["n"], round(r["nu"], 12), r["U"])]
        a = np.array([np.nan if x is None else x for x in r["betas"][win]], float)
        b = np.array([np.nan if x is None else x for x in q["betas"][win]], float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 2:
            continue
        dd = b[ok] - a[ok]
        per.append({"n": r["n"], "omega": r["omega"], "U": r["U"], "chi": r["chi"],
                    "X": r["chi"] / math.sqrt(r["nu"]), "bA": float(a[ok].mean()), "bB": float(b[ok].mean()),
                    "d": float(dd.mean()), "se": float(dd.std(ddof=1) / math.sqrt(ok.sum()))})
    return per


def summ(per):
    d = np.array([p["d"] for p in per])
    z = np.array([abs(p["d"]) / p["se"] if p["se"] > 0 else (0.0 if p["d"] == 0 else np.inf) for p in per])
    cc = float(np.corrcoef([p["bA"] for p in per], [p["bB"] for p in per])[0, 1])
    return {"n": len(per), "mean": float(d.mean()), "median": float(np.median(d)), "maxabs": float(np.abs(d).max()),
            "n3": int(np.sum(z > 3)), "zmax": float(z[np.isfinite(z)].max()), "corr": cc}


def analyse_d(rows, L, J):
    D = {(p, dm): [r for r in rows if r["block"] == "D" and r["prec"] == p and r["demass"] == dm]
         for p in EPS for dm in (False, True)}
    rec = {(r["n"], round(r["nu"], 12), r["U"]): r for r in rj("wide_crossover.json")
           if r["set"] == "S60" and not r["wide"]}
    neq = sum(1 for r in D["fp16", False] if r["betas"] == rec[(r["n"], round(r["nu"], 12), r["U"])]["betas"])
    sv = {(p["n"], round(p["omega"], 6)): p for p in rj("second_var.json")["points"]
          if p["prec"] == "bf16" and p["flow"] == "shear"}
    dbf = [abs(r["beta"] - sv[(r["n"], round(r["omega"], 6))]["beta"]) for r in D["bf16", False] if r["tag"] == "N"]
    L += ["# Mass correction in the first-e-fold crossover (scripts/demass_uscan.py, block D)", "",
          "60 shear configurations (48 fp16, 12 bf16), 16 replicas, each plain and with demass (mean mass offset "
          "removed every step) from the same initial state and seed.  q profiled on -2.5 ... 2.5 (95 % "
          "likelihood-ratio interval); X0 = threshold of chi/sqrt(nu) (q = 1/2), 16-84 % bootstrap over "
          "configurations; F = X0(bf16) / X0(fp16).", "",
          f"Plain fp16 rows equal to the fp16 reruns of results/wide_crossover.json (16 betas bit for bit): {neq} "
          f"of {len(D['fp16', False])}.  Plain bf16 rows of block N against results/second_var.json: "
          f"{len(dbf)} configurations, max |beta - record| = {max(dbf):.2g}.", "",
          "## Paired beta, demass - plain (replica by replica)", "",
          "| format | window | configs | mean d | median d | max abs d | configs with abs d > 3 s.e. | "
          "max abs d / s.e. | corr |", "|---|---|---|---|---|---|---|---|---|"]
    J["paired"] = {}
    for p in ("fp16", "bf16"):
        for win, wl in ((0, "[0.2, 1]"), (1, "[1, 2]")):
            per = paired(D[p, False], D[p, True], win)
            s = summ(per)
            L.append(f"| {p} | {wl} | {s['n']} | {s['mean']:+.4f} | {s['median']:+.4f} | {s['maxabs']:.4f} | "
                     f"{s['n3']} | {s['zmax']:.1f} | {s['corr']:.4f} |")
            J["paired"][f"{p} {wl}"] = {"summary": s, "configs": per}
    L += ["", "## Thresholds with and without demass", "",
          "| variant | q pooled (95 %) | rms | q fp16 | q bf16 | X0 fp16 (16-84 %) | X0 bf16 (16-84 %) | F (16-84 %) | "
          "rms fp16 / bf16, q = 1/2 |", "|---|---|---|---|---|---|---|---|---|"]
    J["fits"] = {}
    for dm, lab in ((False, "plain"), (True, "demass")):
        qa, q16, qb = qfit(D["fp16", dm] + D["bf16", dm]), qfit(D["fp16", dm]), qfit(D["bf16", dm])
        f16, c16, b16 = boot_x0(D["fp16", dm], np.random.default_rng(11))
        fbf, cbf, bbf = boot_x0(D["bf16", dm], np.random.default_rng(11))
        F, Fc = fbf["x0"] / f16["x0"], np.percentile(bbf / b16, [16, 84])
        L.append(f"| {lab} | {qa['q']:.2f} [{qa['q_ci'][0]:.2f}, {qa['q_ci'][1]:.2f}] | {qa['rms']:.3f} | "
                 f"{q16['q']:.2f} [{q16['q_ci'][0]:.2f}, {q16['q_ci'][1]:.2f}] | "
                 f"{qb['q']:.2f} [{qb['q_ci'][0]:.2f}, {qb['q_ci'][1]:.2f}] | "
                 f"{f16['x0']:.2f} ({c16[0]:.2f}-{c16[1]:.2f}) | {fbf['x0']:.2f} ({cbf[0]:.2f}-{cbf[1]:.2f}) | "
                 f"{F:.2f} ({Fc[0]:.2f}-{Fc[1]:.2f}) | {f16['rms']:.3f} / {fbf['rms']:.3f} |")
        J["fits"][lab] = {"q": qa, "q_fp16": q16, "q_bf16": qb, "X0_fp16": f16["x0"], "X0_fp16_ci": c16.tolist(),
                          "X0_bf16": fbf["x0"], "X0_bf16_ci": cbf.tolist(), "F": F, "F_ci": Fc.tolist(),
                          "p_fp16": f16["p"], "p_bf16": fbf["p"]}
    # paired bootstrap of the shift in X0 (same configurations resampled for both variants)
    L += ["", "Shift of X0 by demass, paired bootstrap over configurations (same resample for both variants):", ""]
    from theory_fit import fit
    J["dX0"] = {}
    for p in ("fp16", "bf16"):
        A = {(r["n"], round(r["nu"], 12), r["U"]): r for r in D[p, False]}
        B = [(A[(r["n"], round(r["nu"], 12), r["U"])], r) for r in D[p, True]]
        x = np.array([a["chi"] / math.sqrt(a["nu"]) for a, _ in B])
        ba, bb = np.array([a["beta"] for a, _ in B]), np.array([b["beta"] for _, b in B])
        rng = np.random.default_rng(5)
        rs = []
        for _ in range(NBOOT):
            i = rng.integers(0, len(x), len(x))
            rs.append(fit(x[i], bb[i])["x0"] / fit(x[i], ba[i])["x0"])
        r0 = fit(x, bb)["x0"] / fit(x, ba)["x0"]
        ci = np.percentile(rs, [2.5, 16, 84, 97.5])
        L.append(f"* {p}: X0(demass) / X0(plain) = {r0:.3f} (16-84 % {ci[1]:.3f}-{ci[2]:.3f}, "
                 f"95 % {ci[0]:.3f}-{ci[3]:.3f})")
        J["dX0"][p] = {"ratio": r0, "ci68": [ci[1], ci[2]], "ci95": [ci[0], ci[3]]}
    L.append("")
    # per configuration
    for p in ("fp16", "bf16"):
        L += [f"### {p}: per configuration", "",
              "| N | omega | U | chi | chi/sqrt(nu) | beta plain | beta demass | d | s.e.(d) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for q in sorted(J["paired"][f"{p} [0.2, 1]"]["configs"], key=lambda q: q["X"]):
            L.append(f"| {q['n']} | {q['omega']:.4f} | {q['U']:.4g} | {q['chi']:.3f} | {q['X']:.2f} | "
                     f"{q['bA']:+.4f} | {q['bB']:+.4f} | {q['d']:+.4f} | {q['se']:.4f} |")
        L.append("")
    # drift
    L += ["## Mass and momentum drift of the plain (and demass) runs", "",
          "Unit: ulp of the crest diagonal, 2 eps_u max|J_x| / 12 at the sample.  inc = rms over samples and "
          "replicas of the one-step change of the column mean of m = sum_i f_i (J_x, J_y); rate = |net change "
          "over the window| / steps (median over replicas); off = at the window end, |<m>| / 36 / crest and "
          "|<J_x>| / max|J_x|, median over replicas.  Table: median [min, max] over the configurations.", "",
          "| block | format | variant | lambda t | inc m | rate m | inc J_x | rate J_x | inc J_y | rate J_y | "
          "off m | off J_x |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def mm(v):
        v = np.array(v)
        return f"{np.median(v):.3g} [{v.min():.2g}, {v.max():.2g}]"

    J["drift"] = {}
    for blk in ("D", "L"):
        for p in ("fp16", "bf16"):
            for dm in (False, True):
                rs = [r for r in rows if r["block"] == blk and r["prec"] == p and r["demass"] == dm]
                if not rs:
                    continue
                for w in rs[0]["drift"]:
                    g = lambda k: [r["drift"][w][k] for r in rs]  # noqa: E731
                    L.append(f"| {blk} | {p} | {'demass' if dm else 'plain'} | {w} | {mm(g('inc_m'))} | "
                             f"{mm(g('rate_m'))} | {mm(g('inc_jx'))} | {mm(g('rate_jx'))} | {mm(g('inc_jy'))} | "
                             f"{mm(g('rate_jy'))} | {mm(g('off_m'))} | {mm(g('off_jx'))} |")
                    J["drift"][f"{blk} {p} {'demass' if dm else 'plain'} {w}"] = {
                        k: [float(np.median(g(k))), float(np.min(g(k))), float(np.max(g(k)))]
                        for k in rs[0]["drift"][w]}
    L += ["", "Long runs (block L) per configuration, plain: inc m / off m / off J_x by e-fold bin.", "",
          "| format | omega | N | " + " | ".join(DRIFT_BINS["L"][i].__repr__() for i in range(4)) + " |",
          "|---|---|---|---|---|---|---|"]
    for r in sorted([r for r in rows if r["block"] == "L" and not r["demass"]], key=lambda r: (r["prec"], r["omega"])):
        cells = [f"{r['drift'][w]['inc_m']:.3g} / {r['drift'][w]['off_m']:.2g} / {r['drift'][w]['off_jx']:.2g}"
                 for w in r["drift"]]
        L.append(f"| {r['prec']} | {r['omega']:.2f} | {r['n']} | " + " | ".join(cells) + " |")
    L.append("")


def pooled(X, ue, b, isb, ss, gs):
    """Best (s, g) of beta = logistic(ln X - ln A - s ln(U/eps_u) - g [bf16]): coarse grid, then refined."""
    from theory_fit import fit

    def search(S, G):
        best = None
        for s in S:
            for g in G:
                f = fit(X / ue**s / np.exp(g * isb), b)
                if best is None or f["rms"] < best[2]["rms"]:
                    best = (float(s), float(g), f)
        return best

    s, g, _ = search(ss, gs)
    fine = lambda v, grid: np.unique(np.clip(v + np.arange(-0.1, 0.101, 0.02), grid.min(), grid.max()))         if len(grid) > 1 else grid  # noqa: E731
    return search(fine(s, np.asarray(ss)), fine(g, np.asarray(gs)))


def analyse_u(allrows, L, J):
    rows = [r for r in allrows if r["block"] == "U" and 0.3 - 1e-9 <= r["chi"] <= 3 + 1e-9]
    out = [r for r in allrows if r["block"] == "U" and not (0.3 - 1e-9 <= r["chi"] <= 3 + 1e-9)]
    nc = {p: len({(r["n"], r["nu"]) for r in rows if r["prec"] == p}) for p in EPS}
    L += ["# Amplitude scan of the threshold (scripts/demass_uscan.py, block U)", "",
          f"Fixed-chi N grids, plain, 16 replicas, beta over lambda_64 t in [0.2, 1].  Fits use the configurations "
          f"with 0.3 <= chi <= 3 (the range of the 60-configuration set; bf16 {nc['bf16']}, fp16 {nc['fp16']}); "
          "chi = 0.1 rows are listed separately below.  X0 = threshold of chi/sqrt(nu) per (format, U), 16-84 % "
          "bootstrap over configurations; U_q = (4/9) eps_u (the u^2 terms stop changing f_eq below it); "
          "'beta > 0.05' counts configurations decaying faster than fp64 (outside the logistic model).", "",
          "| format | U | U / eps_u | U / U_q | configs | X0 (16-84 %) | p | rms | beta > 0.05 |",
          "|---|---|---|---|---|---|---|---|---|"]
    J["X0"] = {}
    groups = sorted({(r["prec"], r["wide"], r["U"]) for r in rows})
    B = {}
    for p, w, U in groups:
        rs = [r for r in rows if r["prec"] == p and r["wide"] == w and r["U"] == U]
        f, ci, bs = boot_x0(rs, np.random.default_rng(int(U * 1e6) + (7 if w else 0)))
        lab = "wide fp16" if w else p
        npos = sum(1 for r in rs if r["beta"] > 0.05)
        L.append(f"| {lab} | {U:.4g} | {U / EPS[p]:.3g} | {U / (4 / 9 * EPS[p]):.3g} | {len(rs)} | "
                 f"{f['x0']:.2f} ({ci[0]:.2f}-{ci[1]:.2f}) | {f['p']:.2f} | {f['rms']:.3f} | {npos} |")
        J["X0"][f"{lab} {U:.6g}"] = {"prec": p, "wide": w, "U": U, "U_eps": U / EPS[p], "X0": f["x0"],
                                     "ci": ci.tolist(), "p": f["p"], "rms": f["rms"], "n": len(rs), "npos": npos}
        B[(p, w, U)] = (f["x0"], bs)
    L += ["", "## Trend with U and the format factor at equal U / eps_u", ""]
    J["slope"] = {}
    for p in ("fp16", "bf16"):
        Us = sorted(U for (q, w, U) in B if q == p and not w)
        lu = np.log(Us)
        s0 = np.polyfit(lu, np.log([B[(p, False, U)][0] for U in Us]), 1)[0]
        sb = [np.polyfit(lu, np.log([B[(p, False, U)][1][k] for U in Us]), 1)[0] for k in range(NBOOT)]
        ci = np.percentile(sb, [2.5, 16, 84, 97.5])
        L.append(f"* {p}: d ln X0 / d ln U = {s0:+.3f} (16-84 % {ci[1]:+.3f} ... {ci[2]:+.3f}, 95 % "
                 f"{ci[0]:+.3f} ... {ci[3]:+.3f}) over U = {Us[0]:.4g} ... {Us[-1]:.4g}")
        J["slope"][p] = {"s": s0, "ci68": [ci[1], ci[2]], "ci95": [ci[0], ci[3]]}
    L += ["", "F at equal U / eps_u pairs bf16 at U with fp16 at U / 8; F at equal U pairs equal U.", "",
          "| U / eps_u | U bf16 | U fp16 | X0 bf16 | X0 fp16 | F (16-84 %) |", "|---|---|---|---|---|---|"]
    J["F_matched"], J["F_sameU"] = [], []
    for Ub in U_GRID["bf16"]:
        Uf = [U for U in U_GRID["fp16"] if abs(U * 8 / Ub - 1) < 1e-9]
        if not Uf:
            continue
        xb, bb = B[("bf16", False, Ub)]
        xf, bf = B[("fp16", False, Uf[0])]
        ci = np.percentile(bb / bf, [16, 84])
        L.append(f"| {Ub / EPS['bf16']:.3g} | {Ub:.4g} | {Uf[0]:.4g} | {xb:.2f} | {xf:.2f} | {xb / xf:.2f} "
                 f"({ci[0]:.2f}-{ci[1]:.2f}) |")
        J["F_matched"].append({"U_eps": Ub / EPS["bf16"], "Ub": Ub, "Uf": Uf[0], "F": xb / xf, "ci": ci.tolist()})
    L += ["", "| U | X0 bf16 | X0 fp16 | F at equal U (16-84 %) |", "|---|---|---|---|"]
    for Ub in U_GRID["bf16"]:
        Uf = [U for U in U_GRID["fp16"] if abs(U / Ub - 1) < 1e-9]
        if not Uf:
            continue
        xb, bb = B[("bf16", False, Ub)]
        xf, bf = B[("fp16", False, Uf[0])]
        ci = np.percentile(bb / bf, [16, 84])
        L.append(f"| {Ub:.4g} | {xb:.2f} | {xf:.2f} | {xb / xf:.2f} ({ci[0]:.2f}-{ci[1]:.2f}) |")
        J["F_sameU"].append({"U": Ub, "F": xb / xf, "ci": ci.tolist()})
    for kind, pairs in (("equal U / eps_u", [(q["Ub"], q["Uf"]) for q in J["F_matched"]]),
                        ("equal U", [(q["U"], q["U"]) for q in J["F_sameU"]])):
        g0 = math.exp(np.mean([math.log(B[("bf16", False, ub)][0] / B[("fp16", False, uf)][0]) for ub, uf in pairs]))
        gb = np.exp(np.mean([np.log(B[("bf16", False, ub)][1] / B[("fp16", False, uf)][1]) for ub, uf in pairs], 0))
        ci = np.percentile(gb, [16, 84])
        L.append(f"* geometric mean of F at {kind} ({len(pairs)} pairs): {g0:.2f} (16-84 % {ci[0]:.2f}-{ci[1]:.2f})")
        J[f"F_gmean {kind}"] = {"F": g0, "ci": ci.tolist(), "pairs": len(pairs)}
    L += ["", "Pooled fits over the plain rows of both formats: beta = logistic(ln X - ln X0), "
          "X0 = A_f (U / eps_u)^s.  Common A (the format factor carried by U / eps_u) against one A per format; "
          "AIC = n ln rms^2 + 2k:", ""]
    J["pooled"] = {}
    lo, hi = U_GRID["bf16"][4 - 2] / EPS["bf16"], U_GRID["fp16"][6] / EPS["fp16"]
    for setlab, keep in (("all U", lambda r: True),
                         (f"overlap {lo:.3g} <= U / eps_u <= {hi:.3g}",
                          lambda r: lo - 1e-9 <= r["U"] / EPS[r["prec"]] <= hi + 1e-9)):
        rs = [r for r in rows if not r["wide"] and keep(r)]
        X = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rs])
        ue = np.array([r["U"] / EPS[r["prec"]] for r in rs])
        b = np.array([r["beta"] for r in rs])
        isb = np.array([r["prec"] == "bf16" for r in rs])
        res = {}
        S, G = np.arange(-0.6, 0.61, 0.1), np.arange(-0.4, 1.21, 0.1)
        L.append(f"{setlab} (n = {len(b)}):")
        for lab, ss, gs in (("common A, s free", S, np.array([0.0])), ("per-format A, s free", S, G),
                            ("per-format A, s = 0", np.array([0.0]), G)):
            s_, g, f = pooled(X, ue, b, isb, ss, gs)
            k = 2 + (len(ss) > 1) + (len(gs) > 1)
            aic = len(b) * math.log(f["rms"] ** 2) + 2 * k
            res[lab] = {"s": s_, "bf16_factor": math.exp(g), "rms": f["rms"], "aic": aic, "k": int(k)}
            L.append(f"* {lab}: s = {s_:+.2f}, extra bf16 factor at equal U / eps_u {math.exp(g):.2f}, "
                     f"rms {f['rms']:.4f}, AIC {aic:.1f} (k = {k})")
        L.append("")
        J["pooled"][setlab] = res
    L += ["", "## chi = 0.1 rows (not fitted)", "",
          "Configurations with beta > 0.05 (faster than fp64) of all chi = 0.1 configurations, per format and U:", "",
          "| format | U | beta > 0.05 | beta < -0.5 | configs |", "|---|---|---|---|---|"]
    for p, w, U in sorted({(r["prec"], r["wide"], r["U"]) for r in out}):
        rs = [r for r in out if r["prec"] == p and r["wide"] == w and r["U"] == U]
        L.append(f"| {'wide fp16' if w else p} | {U:.4g} | {sum(r['beta'] > 0.05 for r in rs)} | "
                 f"{sum(r['beta'] < -0.5 for r in rs)} | {len(rs)} |")
    L.append("")


def analyse():
    L, J = [], {}
    rows = rj("demass_crossover.json")
    analyse_d(rows, L, J)
    with open(os.path.join(ROOT, "results", "demass_crossover.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "demass_crossover_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))
    L, J = [], {}
    analyse_u(rj("u_scan.json"), L, J)
    with open(os.path.join(ROOT, "results", "u_scan.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "u_scan_fit.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"))
    print("\n".join(L))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from theory_fit import fit, model
    D = rj("demass_crossover.json")
    FU = rj("u_scan_fit.json")
    COL = {"fp16": "#0072B2", "bf16": "#D55E00", "wide": "#009E73"}
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    a = ax[0]
    xs = np.geomspace(0.7, 70, 300)
    for p in ("fp16", "bf16"):
        for dm, mk in ((False, "o"), (True, "^")):
            rs = [r for r in D if r["block"] == "D" and r["prec"] == p and r["demass"] == dm]
            x = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rs])
            b = np.array([r["beta"] for r in rs])
            f = fit(x, b)
            a.semilogx(x, b, mk, color=COL[p], ms=3.2, mfc="none" if not dm else COL[p], mew=0.7,
                       label=f"{p}{', demass' if dm else ''}: $X_0$ = {f['x0']:.2f}")
            a.semilogx(xs, model(np.log(xs), math.log(f["x0"]), f["p"]), "--" if dm else "-", color=COL[p], lw=0.7)
    a.set_xlabel(r"$\chi/\sqrt{\nu}$")
    a.set_ylabel(r"$\beta$ ($\lambda_{64}t\in[0.2,1]$)")
    a.set_ylim(-1.08, 0.12)
    a.legend(fontsize=6.3, loc="lower right", framealpha=0.9, edgecolor="none")
    a.set_title("(a) 60 shear configurations, plain / demass", fontsize=8, loc="left")
    a = ax[1]
    for lab, c, mk in (("fp16", COL["fp16"], "o"), ("bf16", COL["bf16"], "s"), ("wide fp16", COL["wide"], "x")):
        v = sorted([q for k, q in FU["X0"].items() if k.rsplit(" ", 1)[0] == lab], key=lambda q: q["U"])
        if not v:
            continue
        x = np.array([q["U_eps"] * 9 / 4 for q in v])
        y = np.array([q["X0"] for q in v])
        lo, hi = np.array([q["ci"][0] for q in v]), np.array([q["ci"][1] for q in v])
        a.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk + ("-" if lab != "wide fp16" else ""), color=c, ms=3.5,
                   mfc="none" if mk == "o" else c, mew=0.8, lw=0.7, capsize=1.5, label=lab)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_yticks([1.5, 2, 3, 4, 5, 6, 8])
    a.set_yticklabels(["1.5", "2", "3", "4", "5", "6", "8"])
    a.minorticks_off()
    a.set_xlabel(r"$U/U_q$,  $U_q=(4/9)\,\epsilon_u$")
    a.set_ylabel(r"threshold $X_0$ of $\chi/\sqrt{\nu}$")
    a.legend(fontsize=6.5, loc="best", framealpha=0.9, edgecolor="none")
    a.set_title("(b) amplitude scan", fontsize=8, loc="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_demass_uscan.{ext}"), dpi=200)
    print("results/fig_demass_uscan.{pdf,png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--only", default="D,L")
    ap.add_argument("--raw", default="results")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    raw = os.path.join(args.raw, "runs.jsonl")
    if args.selftest:
        selftest()
        sys.exit()
    if args.analyse:
        analyse()
        sys.exit()
    if args.figure:
        figure()
        sys.exit()
    if args.compact:
        rows = [compact(r) for r in load(raw).values()]
        for name, blocks in (("demass_crossover.json", ("D", "L")), ("u_scan.json", ("U",))):
            sel = [r for r in rows if r["block"] in blocks]
            if sel:
                json.dump(sel, open(os.path.join(ROOT, "results", name), "w"), separators=(",", ":"))
                print(f"{len(sel)} rows -> results/{name}")
        sys.exit()
    js = all_jobs(set(args.only.split(",")))
    done = load(raw)
    todo = [j for j in js if key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(raw, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -j["ne"] * j["n"] ** 3 / j["nu"])]
        for fu in as_completed(futs):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            c = compact(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()
                              if k in ("block", "prec", "n", "omega", "U", "wide", "demass", "beta", "se",
                                       "seconds")}), flush=True)
