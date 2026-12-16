"""Short test 2 (v10 G4): the finite-difference control on a fine chi grid, compared with the LBM at equal Kn_Delta.

    uv run python scripts/ftcs_fine.py estimate                      # jobs and core-hour estimate
    uv run python scripts/ftcs_fine.py run [--jobs 6] [--raw DIR]    # -> DIR/short_tests_t2_runs.jsonl
    uv run python scripts/ftcs_fine.py compact [--raw DIR]           # -> results/short_tests_t2_runs.jsonl.gz
    uv run python scripts/ftcs_fine.py analyse [--boot 200]          # -> results/short_tests_t2.{md,json}
    uv run --with matplotlib python scripts/ftcs_fine.py figure      # -> results/fig_short_tests_t2.{pdf,png}

Kernel, rounding, replicas and window are those of results/ftcs_control.* (``ftcs_control.work``: explicit FTCS for
u_t = nu u_xx, periodic 1-D, u = U sin(k x) without background, every operation rounded once (RNE), nu rounded to
the format, 16 replicas from sub-ulp stochastic rounding of the exact initial state; beta = lambda / lambda_64 - 1
per replica over lambda_64 t in [0.2, 1], lambda_64 from the same FTCS in fp64).  Variant d (Croci-Giles first
differences, as in the manuscript); variant a (naive second difference) as a cross-check.  New seeds (block F, K).
chi = nu k_h^2 / eps_u with k_h^2 = 4 sin^2(pi / N) (the decay rate per step over eps_u); Kn_Delta = 3 nu.

Block G (the chi grid): chi on CHIS (0.4-3.5, ratio 1.099); for each target Kn in KNS and each chi the four integer
N nearest the exact N* (family j = 0..3: N = floor(N*) - 1 + j), nu = chi eps_u / k_h^2(N), so chi is exact and
Kn = 3 nu deviates from the target by the factor (N / N*)^2 (recorded).  Each family is a line at almost fixed Kn,
i.e. one realisation of the N sampling.  Specs: d at U = 1e-2 in both formats (r = 20.5 fp16, 2.56 bf16) and at
r = 20.5 in bf16 (U = 0.08); at Kn = 1/2 also variant a and U = 1e-2 x 2^(m/4), m = 1, 2, 3 (binade position).

Block K (Kn = 1/2 exactly): every integer N with 0.38 <= chi <= 3.7, variant d, U = 1e-2; it contains every N of the
LBM omega = 1 band (results/intmap_band.jsonl.gz: fp16 N 83-122, bf16 25-47).
"""
from __future__ import annotations

import argparse
import gzip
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
PRECS = ("fp16", "bf16")
KNS = (0.01, 0.03, 0.1, 0.25, 0.5, 0.75, 1.0, 1.35)
CHIS = tuple(float(f"{0.4 * 8.75 ** (k / 23):.4g}") for k in range(24))
U0 = 0.01
BINADE = tuple(2 ** (m / 4) for m in range(4))  # 1, 1.19, 1.41, 1.68
KNX = 0.5
KNB = 0.03  # second Kn of the binade test
NMIN = 8
LEVELS = (0.1, 0.05)
SEED = 2026
RAW = "short_tests_t2_runs.jsonl"


def kh2(n):
    return 4 * math.sin(math.pi / n) ** 2


def specs():
    """(block, prec, U, var, Kn list) of block G and K."""
    out = []
    for prec in PRECS:
        out.append(("G", prec, U0, "d", KNS))
    out.append(("G", "bf16", 20.48 * EPS["bf16"], "d", KNS))
    for prec in PRECS:
        out.append(("G", prec, U0, "a", (KNX,)))
        for m in (1, 2, 3):
            out.append(("G", prec, U0 * BINADE[m], "d", (KNB, KNX)))
        out.append(("K", prec, U0, "d", (KNX,)))
    return out


def jobs():
    out = []
    for block, prec, U, var, kns in specs():
        for kn in kns:
            nu0 = kn / 3
            if block == "K":
                for n in range(NMIN, 2000):
                    chi = nu0 * kh2(n) / EPS[prec]
                    if 0.38 <= chi <= 3.7:
                        out.append({"block": "K", "prec": prec, "U": U, "var": var, "kn0": kn, "fam": 0, "chi0": chi,
                                    "n": n, "nu": nu0})
                continue
            for chi in CHIS:
                s = chi * EPS[prec] / nu0 / 4
                if s >= 1:
                    continue
                nstar = math.pi / math.asin(math.sqrt(s))
                for fam in range(4):
                    n = math.floor(nstar) - 1 + fam
                    if n < NMIN:
                        continue
                    nu = chi * EPS[prec] / kh2(n)
                    if nu >= 0.5:
                        continue
                    out.append({"block": "G", "prec": prec, "U": U, "var": var, "kn0": kn, "fam": fam, "chi0": chi,
                                "n": n, "nu": nu, "nstar": nstar})
    return out


def jkey(j):
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


def cost(j):
    import ftcs_control as FC
    return FC.NE / (j["nu"] * kh2(j["n"])) * j["n"] * 17 * 2.5e-8


def work(j):
    """One configuration: 16 replicas in the format and the fp64 reference, beta per replica in the two windows."""
    import ftcs_control as FC
    t0 = time.time()
    blk = "F" if j["block"] == "G" else "K"
    fj = FC.job(blk, "1d", j["prec"], j["n"], j["nu"], j["U"], "rne", j["var"])
    rj = FC.job("R", "1d", "fp64", j["n"], j["nu"], j["U"], "rne", "a")
    a, r = FC.work(fj), FC.work(rj)
    out = {**j, "key": jkey(j), "kn": 3 * j["nu"], "chi": j["nu"] * kh2(j["n"]) / EPS[j["prec"]], "lam": a["lam"],
           "steps": a["steps"], "nu_used": a["nu_used"], "betas": {}}
    for name, w in (("w1", (0.2, 1.0)), ("late", (1.0, 2.0))):
        r64 = FC.sv_rates(r["t"], r["amp"], w, a["lam"])[0]
        b = FC.sv_rates(a["t"], a["amp"], w, a["lam"]) / r64 - 1
        out["betas"][name] = [None if not math.isfinite(x) else float(f"{x:.6g}") for x in b]
    amp = np.asarray(a["amp"])
    out["frozen"] = int(np.sum(amp[-1] == amp[-2]))
    out["seconds"] = time.time() - t0
    return out


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    return done


def run(raw, njobs):
    path = os.path.join(raw, RAW)
    js = jobs()
    done = load(path)
    todo = [j for j in js if jkey(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, {sum(cost(j) for j in todo) / 3600:.2f} core-h (estimate)", flush=True)
    with ProcessPoolExecutor(njobs) as ex, open(path, "a") as fh:
        futs = [ex.submit(work, j) for j in sorted(todo, key=lambda j: -cost(j))]
        for k, fu in enumerate(as_completed(futs)):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(k, r["prec"], r["block"], r["kn0"], r["n"], round(r["chi"], 3), round(r["seconds"], 2), flush=True)


def compact(raw):
    rows = sorted(load(os.path.join(raw, RAW)).values(),
                  key=lambda r: (r["block"], r["prec"], r["var"], r["U"], r["kn0"], r["fam"], r["chi0"], r["n"]))
    with gzip.open(os.path.join(ROOT, "results", RAW + ".gz"), "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"{len(rows)} rows -> results/{RAW}.gz")


# --- analysis -----------------------------------------------------------------------------------------------

def rows():
    out = []
    with gzip.open(os.path.join(ROOT, "results", RAW + ".gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            b = np.array([np.nan if x is None else x for x in r["betas"]["w1"]], float)
            ok = np.isfinite(b)
            if ok.any():
                out.append({**{k: v for k, v in r.items() if k != "betas"}, "reps": b[ok], "beta": float(b[ok].mean())})
    return out


def pct(v, lo, hi):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if len(v) else [math.nan, math.nan]


def step(rs, level=-0.5, absval=False, beta=None):
    """Along chi (ascending): the chi above which every row has beta > level (|beta| <= level if absval), by linear
    interpolation in beta (|beta|) against ln chi between the last failing row and the next; also the first such
    crossing and the number of crossings.  Returns (chi_last, chi_first, flag, ncross)."""
    rs = sorted(rs, key=lambda r: r["chi"])
    lc = np.log([r["chi"] for r in rs])
    b = np.array([r["beta"] for r in rs] if beta is None else beta, float)
    y = np.abs(b) if absval else b
    bad = y > level if absval else y <= level
    nx = int(np.sum(bad[1:] != bad[:-1]))
    if not bad.any():
        return math.nan, math.nan, "<min", nx
    if bad[-1]:
        return math.nan, math.nan, ">max", nx

    def interp(i):  # between row i (failing) and i + 1 (passing)
        f = min(max((level - y[i]) / (y[i + 1] - y[i]), 0.0), 1.0)
        return float(math.exp(lc[i] + f * (lc[i + 1] - lc[i])))

    up = np.where(bad[:-1] & ~bad[1:])[0]
    return interp(int(np.where(bad)[0][-1])), interp(int(up[0])), "ok", nx


_X0 = np.linspace(-2.0, 2.0, 321)
_P = np.exp(np.linspace(math.log(0.5), math.log(60.0), 30))


def logistic_x50(lchi, beta):
    """intmap.logistic_fit: beta = -1 / (1 + exp(p (ln chi - x0))) on the same grid; returns x0 (the -1/2 crossing)."""
    z = _P[:, None, None] * (lchi[None, None, :] - _X0[None, :, None])
    m = -1.0 / (1.0 + np.exp(np.clip(z, -50, 50)))
    ss = ((m - beta[None, None, :]) ** 2).sum(-1)
    i, k = np.unravel_index(int(np.argmin(ss)), ss.shape)
    return float(_X0[k]), float(_P[i]), float(math.sqrt(ss[i, k] / len(beta)))


def chi50(rs, nboot, rng, replicas=True):
    """Logistic chi50 over the rows (one per run) with a run bootstrap (as intmap.crossing) and, if the rows carry
    replicas, a replica bootstrap (replicas resampled within every run).  Returns the estimate and both arrays."""
    lc = np.log([r["chi"] for r in rs])
    be = np.array([r["beta"] for r in rs])
    if np.all(be <= -0.5) or np.all(be > -0.5):  # one-sided: no crossing within the rows
        side = ">max" if np.all(be <= -0.5) else "<min"
        return {"chi50": math.nan, "flag": side, "p": math.nan, "rms": math.nan, "run95": [math.nan] * 2,
                "rep95": None}, np.full(max(nboot, 1), math.nan), np.array([])
    x0 = logistic_x50(lc, be)
    if not lc.min() <= x0[0] <= lc.max():  # the fitted crossing lies outside the rows
        side = ">max" if x0[0] > lc.max() else "<min"
        return {"chi50": math.nan, "flag": side, "p": x0[1], "rms": x0[2], "run95": [math.nan] * 2,
                "rep95": None}, np.full(max(nboot, 1), math.nan), np.array([])
    br, bp = [], []
    for _ in range(nboot):
        ix = rng.integers(0, len(lc), len(lc))
        br.append(math.exp(logistic_x50(lc[ix], be[ix])[0]))
        if replicas:
            bb = np.array([r["reps"][rng.integers(0, len(r["reps"]), len(r["reps"]))].mean() for r in rs])
            bp.append(math.exp(logistic_x50(lc, bb)[0]))
    return {"chi50": math.exp(x0[0]), "flag": "ok", "p": x0[1], "rms": x0[2], "run95": pct(br, 2.5, 97.5),
            "rep95": pct(bp, 2.5, 97.5) if bp else None}, np.array(br), np.array(bp)


def family_steps(rs, nboot, rng):
    """Per family (one N sampling): the stall step and the accuracy steps; replica bootstrap of the stall step."""
    fams = {}
    for r in rs:
        fams.setdefault(r["fam"], []).append(r)
    out = []
    for f, fr in sorted(fams.items()):
        fr = sorted(fr, key=lambda r: r["chi"])
        rec = {"fam": f, "rows": len(fr), "kn": [min(r["kn"] for r in fr), max(r["kn"] for r in fr)],
               "n": [min(r["n"] for r in fr), max(r["n"] for r in fr)]}
        c, cf, flag, nx = step(fr)
        rec["stall"] = {"chi": c, "first": cf, "flag": flag, "nx": nx}
        bs = []
        for _ in range(nboot):
            bb = [r["reps"][rng.integers(0, len(r["reps"]), len(r["reps"]))].mean() for r in fr]
            bs.append(step(fr, beta=bb)[0])
        rec["stall"]["rep95"] = pct(bs, 2.5, 97.5)
        rec["_boot"] = bs
        for a in LEVELS:
            c, cf, flag, nx = step(fr, a, absval=True)
            rec[f"acc{a}"] = {"chi": c, "first": cf, "flag": flag, "nx": nx}
        out.append(rec)
    return out


def summarise(rs, nboot, rng):
    fam = family_steps(rs, nboot, rng)
    c50, br, bp = chi50(rs, nboot, rng)
    st = [f["stall"]["chi"] for f in fam if f["stall"]["flag"] == "ok"]
    allb = [x for f in fam for x in f["_boot"]]
    rec = {"rows": len(rs), "kn": [min(r["kn"] for r in rs), max(r["kn"] for r in rs)],
           "n": [min(r["n"] for r in rs), max(r["n"] for r in rs)], "chi_range": [min(r["chi"] for r in rs),
                                                                                  max(r["chi"] for r in rs)],
           "logistic": c50, "families": [{k: v for k, v in f.items() if k != "_boot"} for f in fam],
           "stall_fam": [min(st), max(st)] if st else [math.nan] * 2,
           "stall_median": float(np.median(st)) if st else math.nan,
           "stall_spread95": pct(allb, 2.5, 97.5), "flags": [f["stall"]["flag"] for f in fam]}
    for a in LEVELS:
        v = [f[f"acc{a}"]["chi"] for f in fam if f[f"acc{a}"]["flag"] == "ok"]
        fl = [f[f"acc{a}"]["flag"] for f in fam]
        rec[f"acc{a}"] = {"median": float(np.median(v)) if v else math.nan, "max": max(v) if v else math.nan,
                          "min": min(v) if v else math.nan, "flags": fl,
                          "all": (max(v) if len(v) == len(fam) else (math.inf if ">max" in fl else math.nan))}
    return rec, br


def lbm_band(prec, U, nboot, rng):
    """The LBM omega = 1 band (results/intmap_band.jsonl.gz, omega0 = 1): chi50 with the same estimator."""
    rs = []
    with gzip.open(os.path.join(ROOT, "results", "intmap_band.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["prec"] == prec and abs(r["omega0"] - 1) < 1e-12 and (U == "all" or abs(r["U"] - U) < 1e-12) \
                    and r["beta"] is not None:
                rs.append({"chi": r["chi"], "beta": r["beta"], "n": r["n"]})
    c, br, _ = chi50(rs, nboot, rng, replicas=False)
    return {**c, "runs": len(rs), "n": [min(r["n"] for r in rs), max(r["n"] for r in rs)]}, br


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def interp_kn(S, kn, key):
    """Log-log interpolation of an FTCS threshold over the Kn grid (nan outside it or where missing)."""
    pts = sorted((k, v) for k, v in S.items() if math.isfinite(v.get(key, math.nan) if isinstance(v, dict) else v))
    if not pts or kn < pts[0][0] * 0.999 or kn > pts[-1][0] * 1.001:
        return math.nan
    ks = np.log([p[0] for p in pts])
    vs = np.log([p[1][key] if isinstance(p[1], dict) else p[1] for p in pts])
    return float(math.exp(np.interp(math.log(kn), ks, vs)))


def equal_kn(f_lbm, F):
    """First Kn in 0.01-0.5 where an LBM threshold law f_lbm(Kn) equals the FTCS threshold interpolated from F
    ({Kn: chi}); nan if they do not cross."""
    G = {k: {"v": v} for k, v in F.items() if math.isfinite(v)}
    kn = np.geomspace(0.01, 0.5, 400)
    d = np.array([math.log(f_lbm(k) / interp_kn(G, k, "v")) if math.isfinite(interp_kn(G, k, "v")) else math.nan
                  for k in kn])
    ok = np.isfinite(d)
    kn, d = kn[ok], d[ok]
    i = np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0]
    if not len(i):
        return math.nan
    i = int(i[0])
    return float(math.exp(math.log(kn[i]) - d[i] * (math.log(kn[i + 1]) - math.log(kn[i])) / (d[i + 1] - d[i])))


def lbm_crossings(prec, ratio):
    """Measured LBM beta = -1/2 crossings (chi of the line, Kn*): WP2 and short test 1 designs (omega > 1), and the
    omega < 1 crossings of results/kinetic_collapse.json (U = 1e-2)."""
    pts = []
    for g in rj("amp_order_wp2.json")["t1win"]["groups"]:
        if g["prec"] == prec and abs(g["r"] - ratio) < 1e-6:
            pts += [("WP2", p[0], p[1]) for p in g["cross"]["points"] if p[2] == "ok"]
    p1 = os.path.join(ROOT, "results", "short_tests_t1.json")
    if os.path.exists(p1):
        for G in json.load(open(p1))["groups"]:
            if G["prec"] == prec and abs(G["r"] - ratio) < 1e-6:
                for d in G["designs"]:
                    if d["label"].startswith("SD") and d["cross"]:
                        pts += [(d["label"], p[0], p[1]) for p in d["cross"]["points"] if p[2] == "ok"]
    if abs(ratio * EPS[prec] - U0) < 1e-9:
        for c in rj("kinetic_collapse.json")["crossings"]:
            if c["prec"] == prec and c["omega"] < 1:
                pts.append(("kinetic omega<1" + ("" if c["rising"] else " (falling)"), c["chi"], 1 / c["omega"] - 0.5))
    return pts


def lbm_rule(prec, ratio):
    """LBM threshold rule at (prec, r): pooled short-test-1 fit if available, else the WP2 group (window 0.28-3.2)."""
    p1 = os.path.join(ROOT, "results", "short_tests_t1.json")
    if os.path.exists(p1):
        for G in json.load(open(p1))["groups"]:
            if G["prec"] == prec and abs(G["r"] - ratio) < 1e-6:
                d = G["pooled"]["pooled, WP2 kind"]["design"]
                return {"src": "short test 1 pooled", "X0": d["X0"], "X095": d["X095"], "q": d["q"], "xq": d["xq"]}
    for g in rj("amp_order_wp2.json")["t1win"]["groups"]:
        if g["prec"] == prec and abs(g["r"] - ratio) < 1e-6:
            d = g["design"]
            return {"src": "WP2", "X0": d["X0"], "X095": d["X095"], "q": d["q"], "xq": d["xq"]}
    return None


def analyse(nboot):
    rng = np.random.default_rng(SEED)
    R = rows()
    J = {"chis": CHIS, "kns": KNS, "groups": [], "band": {}, "ratio_kn05": [], "ratio_lines": [], "accuracy": []}
    L = ["# Short test 2: the FTCS control on a fine chi grid (scripts/ftcs_fine.py analyse)", "",
         "Kernel, rounding (RNE), nu rounding, replicas (16) and window ([0.2, 1] decay times) of results/ftcs_control.* "
         "(variant d unless stated), new seeds.  chi = nu k_h^2 / eps_u, Kn = 3 nu.  Block G: chi on 24 values "
         "0.4-3.5 (ratio 1.099), at each target Kn four families of integer N (N = floor(N*) - 1 + j), chi exact, Kn "
         "within the stated range.  Block K: Kn = 1/2 exactly, every integer N.", "",
         "* stall step: per family, the chi above which every row has beta > -1/2 (interpolated in beta against ln chi); "
         "'fam' = min-max over the families; '95 %' = 2.5-97.5 percentile of the replica bootstrap pooled over the "
         "families (spread over N and replicas);",
         "* chi50: logistic fit of beta against ln chi over all rows (the estimator of results/intmap_band), 95 % over "
         f"runs and over replicas ({nboot} resamples);",
         "* accuracy: per family the chi above which every row has |beta| <= a; 'all' = the largest over the families "
         "(the chi above which every N meets a), '>max' if some family never does within 3.5.", "",
         "| block | format | U | r | var | Kn target | Kn range | N range | rows | stall step fam | stall step 95 % | "
         "chi50 (run 95 %; replica 95 %) | multi-crossing families | |beta|<=0.1: median / all | |beta|<=0.05: median / all |",
         "|" + "---|" * 15]
    S = {}
    BR = {}
    for block, prec, U, var, kns in specs():
        for kn in kns:
            rs = [r for r in R if r["block"] == block and r["prec"] == prec and abs(r["U"] - U) < 1e-12
                  and r["var"] == var and abs(r["kn0"] - kn) < 1e-12]
            if len(rs) < 6:
                continue
            rec, br = summarise(rs, nboot, rng)
            rec.update({"block": block, "prec": prec, "U": U, "r": U / EPS[prec], "var": var, "kn0": kn})
            J["groups"].append(rec)
            S[(block, prec, round(U, 9), var, kn)] = rec
            BR[(block, prec, round(U, 9), var, kn)] = br
            c = rec["logistic"]
            f2 = lambda v: f"{v[0]:.3g}-{v[1]:.3g}" if all(map(math.isfinite, v)) else "-"  # noqa: E731
            acc = lambda a: f"{rec[f'acc{a}']['median']:.3g} / " + (  # noqa: E731
                f"{rec[f'acc{a}']['all']:.3g}" if math.isfinite(rec[f"acc{a}"]["all"]) else
                (">3.5" if rec[f"acc{a}"]["all"] == math.inf else "-"))
            L.append(f"| {block} | {prec} | {U:.4g} | {U / EPS[prec]:.3g} | {var} | {kn:g} | {rec['kn'][0]:.3g}-"
                     f"{rec['kn'][1]:.3g} | {rec['n'][0]}-{rec['n'][1]} | {len(rs)} | {f2(rec['stall_fam'])} | "
                     f"{f2(rec['stall_spread95'])} | "
                     + (f"{c['chi50']:.3g} ({f2(c['run95'])}; {f2(c['rep95'])})" if c["flag"] == "ok" else
                        f"{c['flag']} (chi {rec['chi_range'][0]:.2f}-{rec['chi_range'][1]:.2f})") + " | "
                     f"{sum(f['stall']['nx'] > 1 for f in rec['families'])} / {len(rec['families'])} | {acc(0.1)} | "
                     f"{acc(0.05)} |")
            print("t2", block, prec, U, var, kn, f"chi50 {c['chi50']:.3g}", flush=True)
    # Kn = 1/2: ratio to the LBM band at omega = 1
    L += ["", "## Kn = 1/2: LBM at omega = 1 against FTCS", "",
          "LBM: results/intmap_band.jsonl.gz, omega0 = 1, chi50 by the same logistic estimator (95 % over runs); "
          "1.33 / 1.44 of notes/integer-recursion.md Sec. 3 are the U-pooled values.  Ratio 95 %: independent run "
          "bootstraps of the two chi50.", "",
          "| format | LBM U | LBM runs (N) | LBM chi50 (95 %) | FTCS rows | FTCS chi50 (95 %) | ratio LBM / FTCS (95 %) | "
          "ratio to the FTCS stall step (fam range) |", "|---|---|---|---|---|---|---|---|"]
    for prec in PRECS:
        for U in (U0, "all"):
            lb, lbr = lbm_band(prec, U, nboot, rng)
            J["band"][f"{prec} {U}"] = lb
            for fk in (("K", prec, U0, "d", KNX), ("G", prec, U0, "d", KNX)):
                key = (fk[0], fk[1], round(fk[2], 9), fk[3], fk[4])
                if key not in S:
                    continue
                f = S[key]
                rb = lbr / BR[key][: len(lbr)]
                st = f["stall_fam"]
                rec = {"prec": prec, "lbm_U": U, "lbm": lb, "ftcs_block": fk[0], "ftcs": f["logistic"],
                       "ratio": lb["chi50"] / f["logistic"]["chi50"], "ratio95": pct(rb, 2.5, 97.5),
                       "ratio_step": [lb["chi50"] / st[1], lb["chi50"] / st[0]]}
                J["ratio_kn05"].append(rec)
                L.append(f"| {prec} | {U} | {lb['runs']} ({lb['n'][0]}-{lb['n'][1]}) | {lb['chi50']:.3f} "
                         f"({lb['run95'][0]:.3f}-{lb['run95'][1]:.3f}) | {fk[0]} {f['rows']} | {f['logistic']['chi50']:.3f} "
                         f"({f['logistic']['run95'][0]:.3f}-{f['logistic']['run95'][1]:.3f}) | {rec['ratio']:.2f} "
                         f"({rec['ratio95'][0]:.2f}-{rec['ratio95'][1]:.2f}) | {rec['ratio_step'][0]:.2f}-"
                         f"{rec['ratio_step'][1]:.2f} |")
    # binade position and variant a at Kn = 1/2
    L += ["", "## Kn = 1/2: position of the amplitude in its binade, and variant a", "",
          "| format | Kn | U | variant | chi50 (run 95 %) | stall step fam | |beta|<=0.1 all |", "|---|---|---|---|---|---|---|"]
    J["binade"] = []
    for prec in PRECS:
        for kn, U, var in [(kn, U0 * m, "d") for kn in (KNB, KNX) for m in BINADE] + [(KNX, U0, "a")]:
            key = ("G", prec, round(U, 9), var, kn)
            if key not in S:
                continue
            f = S[key]
            J["binade"].append({"prec": prec, "kn": kn, "U": U, "var": var, "chi50": f["logistic"]["chi50"],
                                "run95": f["logistic"]["run95"], "stall_fam": f["stall_fam"],
                                "acc0.1": f["acc0.1"]["all"]})
            L.append(f"| {prec} | {kn:g} | {U:.4g} | {var} | {f['logistic']['chi50']:.3f} ({f['logistic']['run95'][0]:.3f}-"
                     f"{f['logistic']['run95'][1]:.3f}) | {f['stall_fam'][0]:.3f}-{f['stall_fam'][1]:.3f} | "
                     f"{f['acc0.1']['all']:.3g} |")
    # LBM crossings against FTCS at the same Kn
    L += ["", "## LBM line crossings against the FTCS threshold at the same Kn", "",
          "LBM: measured beta = -1/2 crossings (chi of the line at Kn*) of WP2 and short test 1 (omega > 1) and of "
          "results/kinetic_collapse.json (omega < 1, U = 1e-2).  FTCS: chi50 and the stall step (median over families) "
          "of block G at the same amplitude, interpolated log-log in Kn (Kn 0.01-1.35).  Ratio = chi_LBM / chi_FTCS; "
          "the rule row is X0 Kn^(1/2) of the LBM fit.", "",
          "| format | r | source | lines | Kn* range | ratio to FTCS chi50: median (min-max) | ratio to FTCS step: median |",
          "|---|---|---|---|---|---|---|"]
    for prec, ratio in (("fp16", 20.48), ("bf16", 2.56), ("bf16", 20.48)):
        U = ratio * EPS[prec]
        F = {k[4]: v["logistic"]["chi50"] for k, v in S.items() if k[:4] == ("G", prec, round(U, 9), "d")}
        Fs = {k[4]: v["stall_median"] for k, v in S.items() if k[:4] == ("G", prec, round(U, 9), "d")}
        pts = lbm_crossings(prec, ratio)
        bysrc = {}
        for src, chi, kn in pts:
            s = "kinetic omega<1" if src.startswith("kinetic") else ("WP2" if src == "WP2" else "short test 1")
            f50 = interp_kn({k: {"v": v} for k, v in F.items()}, kn, "v")
            fst = interp_kn({k: {"v": v} for k, v in Fs.items()}, kn, "v")
            rec = {"prec": prec, "r": ratio, "src": src, "chi": chi, "kn": kn, "ftcs50": f50, "ftcs_step": fst,
                   "ratio50": chi / f50 if math.isfinite(f50) else math.nan,
                   "ratio_step": chi / fst if math.isfinite(fst) else math.nan}
            J["ratio_lines"].append(rec)
            bysrc.setdefault(s, []).append(rec)
        for s, recs in bysrc.items():
            v = [x["ratio50"] for x in recs if math.isfinite(x["ratio50"])]
            vs = [x["ratio_step"] for x in recs if math.isfinite(x["ratio_step"])]
            if not v:
                continue
            L.append(f"| {prec} | {ratio:.3g} | {s} | {len(v)} | {min(x['kn'] for x in recs):.3g}-"
                     f"{max(x['kn'] for x in recs):.3g} | {np.median(v):.2f} ({min(v):.2f}-{max(v):.2f}) | "
                     f"{np.median(vs):.2f} |")
        rule = lbm_rule(prec, ratio)
        if rule:
            J.setdefault("rule", []).append({"prec": prec, "r": ratio, **rule, "per_kn": [
                {"kn": kn, "lbm": rule["X0"] * kn ** 0.5, "lbm95": [x * kn ** 0.5 for x in rule["X095"]],
                 "lbm_qfree": rule["xq"] * kn ** rule["q"], "ftcs50": F.get(kn, math.nan)} for kn in KNS if kn <= 0.5]})
            eq = {"q = 1/2": equal_kn(lambda k: rule["X0"] * k ** 0.5, F),
                  "q = 1/2, X0 95 % low": equal_kn(lambda k: rule["X095"][0] * k ** 0.5, F),
                  "q = 1/2, X0 95 % high": equal_kn(lambda k: rule["X095"][1] * k ** 0.5, F),
                  f"q free ({rule['q']:.2f})": equal_kn(lambda k: rule["xq"] * k ** rule["q"], F)}
            J["rule"][-1]["equal_kn"] = eq
            L.append(f"| {prec} | {ratio:.3g} | rule X0 Kn^(1/2), {rule['src']} (X0 = {rule['X0']:.2f}) | | 0.01-0.5 | "
                     + ", ".join(f"Kn {kn:g}: {rule['X0'] * kn ** 0.5 / F[kn]:.2f}" for kn in KNS
                                 if kn <= 0.5 and math.isfinite(F.get(kn, math.nan))) + " | equal at Kn = "
                     + ", ".join(f"{v:.3g} ({k})" for k, v in eq.items()) + " |")
        rl = [x for x in J["ratio_lines"] if x["prec"] == prec and abs(x["r"] - ratio) < 1e-6
              and not x["src"].startswith("kinetic") and math.isfinite(x["ratio50"])]
        for lo, hi in ((0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 0.5)):
            v = [x["ratio50"] for x in rl if lo <= x["kn"] < hi]
            if v:
                J.setdefault("ratio_bins", []).append({"prec": prec, "r": ratio, "kn": [lo, hi], "n": len(v),
                                                       "median": float(np.median(v)), "range": [min(v), max(v)]})
                L.append(f"| {prec} | {ratio:.3g} | omega > 1 crossings, Kn in [{lo:g}, {hi:g}) | {len(v)} | | "
                         f"{np.median(v):.2f} ({min(v):.2f}-{max(v):.2f}) | |")
    # accuracy: LBM contours of WP4 against FTCS
    L += ["", "## Equal accuracy: LBM contours (results/amp_order_wp4.json) against FTCS", "",
          "LBM: per line the Kn below which |beta| exceeds a (scanning from omega = 1.99), i.e. the LBM needs chi >= chi0 "
          "at that Kn; contour law A Kn^q.  FTCS: the chi above which every N family has |beta| <= a, at each target "
          "Kn ('all'; median over families in brackets).  Ratio < 1: the LBM needs less chi than FTCS for this "
          "accuracy.", "",
          "| format | r | a | Kn | LBM chi_a = A Kn^q | FTCS chi_a all (median) | ratio LBM / FTCS all | ratio to median |",
          "|---|---|---|---|---|---|---|---|"]
    W4 = rj("amp_order_wp4.json")
    fmtr = lambda r: (f"{r['ratio']:.2f}" if math.isfinite(r["ratio"]) else  # noqa: E731
                      (f"<{r['ratio_upper']:.2f}" if math.isfinite(r.get("ratio_upper", math.nan)) else "-"))
    for prec, ratio in (("fp16", 20.48), ("bf16", 2.56)):
        U = ratio * EPS[prec]
        for a in LEVELS:
            c = [x for x in W4["contours"] if x["prec"] == prec and abs(x["r"] - ratio) < 1e-6
                 and abs(abs(x["level"]) - a) < 1e-9]
            if not c:
                continue
            A, q = c[0]["X0"], c[0]["q"]
            pk = [p[1] for p in c[0]["points"] if p[2] == "ok"]
            Fa, Fall = {}, {}
            for kn in KNS:
                key = ("G", prec, round(U, 9), "d", kn)
                if key not in S or kn > 0.5:
                    continue
                fa, fm = S[key][f"acc{a}"]["all"], S[key][f"acc{a}"]["median"]
                Fa[kn] = fm
                Fall[kn] = fa if math.isfinite(fa) else math.nan
                lbm = A * kn ** q
                inside = bool(pk) and min(pk) * 0.7 <= kn <= max(pk) * 1.4
                rec = {"prec": prec, "r": ratio, "a": a, "kn": kn, "lbm": lbm, "lbm_A": A, "lbm_q": q,
                       "lbm_in_range": inside, "ftcs_all": fa, "ftcs_median": fm,
                       "ratio": lbm / fa if math.isfinite(fa) else math.nan,
                       "ratio_upper": lbm / CHIS[-1] if fa == math.inf else math.nan,
                       "ratio_median": lbm / fm if math.isfinite(fm) else math.nan}
                J["accuracy"].append(rec)
                L.append(f"| {prec} | {ratio:.3g} | {a} | {kn:g} | {lbm:.3g}{'' if inside else ' (extrapolated)'} | "
                         + (f"{fa:.3g}" if math.isfinite(fa) else (">3.5" if fa == math.inf else "-"))
                         + f" ({fm:.3g}) | {fmtr(rec)} | {rec['ratio_median']:.2f} |")
            pts = []
            for p in c[0]["points"]:
                if p[2] != "ok":
                    continue
                fm = interp_kn({k: {"v": v} for k, v in Fa.items()}, p[1], "v")
                pts.append({"chi0": p[0], "kn": p[1], "ftcs_median": fm, "ratio_median": p[0] / fm})
            eq = {"FTCS median": equal_kn(lambda k: A * k ** q, Fa),
                  "FTCS all": equal_kn(lambda k: A * k ** q, Fall)}
            J.setdefault("accuracy_points", []).append({"prec": prec, "r": ratio, "a": a, "points": pts, "equal_kn": eq})
            L.append(f"| {prec} | {ratio:.3g} | {a} | equal at Kn = | " + ", ".join(
                f"{v:.3g} ({k})" for k, v in eq.items()) + " | | | |")
            L.append(f"| {prec} | {ratio:.3g} | {a} | LBM lines: | " + "; ".join(
                f"Kn {x['kn']:.3g}: chi {x['chi0']:g}" for x in pts) + " | | | " + "; ".join(
                f"{x['ratio_median']:.2f}" for x in pts) + " |")
    open(os.path.join(ROOT, "results", "short_tests_t2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "short_tests_t2.json"), "w"), indent=1, default=str)
    print("\n".join(L))


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0})
    COL = {"fp16": "#2a78d6", "bf16": "#eb6834"}
    J = rj("short_tests_t2.json")
    R = rows()
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    a = ax[0]
    for prec in PRECS:
        k = sorted((r for r in R if r["block"] == "K" and r["prec"] == prec), key=lambda r: r["chi"])
        a.plot([r["chi"] for r in k], [r["beta"] for r in k], "-", color=COL[prec], lw=0.7, label=f"FTCS {prec}")
        lb = []
        with gzip.open(os.path.join(ROOT, "results", "intmap_band.jsonl.gz"), "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["prec"] == prec and abs(r["omega0"] - 1) < 1e-12 and abs(r["U"] - U0) < 1e-12 and r["beta"] is not None:
                    lb.append((r["chi"], r["beta"]))
        lb.sort()
        a.plot(*zip(*lb), "o", color=COL[prec], ms=2.2, mfc="none", mew=0.6, label=f"LBM $\\omega=1$ {prec}")
    a.axhline(-0.5, color="0.6", lw=0.5, ls=":")
    a.set_xscale("log")
    a.set_xticks([0.5, 1, 2, 3])
    a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel(r"$\chi$")
    a.set_ylabel(r"$\beta$ ($U = 10^{-2}$, Kn$_\Delta = 1/2$)")
    a.legend(fontsize=5.5, frameon=False)
    for a, prec, ratio in ((ax[1], "fp16", 20.48), (ax[2], "bf16", 2.56)):
        U = ratio * EPS[prec]
        gs = sorted((g for g in J["groups"] if g["block"] == "G" and g["prec"] == prec and abs(g["U"] - U) < 1e-12
                     and g["var"] == "d"), key=lambda g: g["kn0"])
        kn = np.array([g["kn0"] for g in gs])
        a.fill_between(kn, [g["stall_spread95"][0] for g in gs], [g["stall_spread95"][1] for g in gs], color="0.8",
                       lw=0, label="FTCS step (N, replicas 95 %)")
        a.plot(kn, [g["logistic"]["chi50"] for g in gs], "k-", lw=0.9, label=r"FTCS $\chi_{50}$")
        acc = [(g["kn0"], g["acc0.1"]["all"]) for g in gs if math.isfinite(g["acc0.1"]["all"])]
        if acc:
            a.plot(*zip(*acc), "k--", lw=0.8, label=r"FTCS $|\beta|\leq0.1$")
        pts = [x for x in J["ratio_lines"] if x["prec"] == prec and abs(x["r"] - ratio) < 1e-6]
        for src, mk in (("WP2", "o"), ("SD", "o"), ("kinetic", "s")):
            p = [(x["kn"], x["chi"]) for x in pts if x["src"].startswith(src)]
            if p:
                a.plot(*zip(*p), mk, color=COL[prec], ms=2.5, mfc="none" if src != "kinetic" else COL[prec], mew=0.6,
                       label={"WP2": r"LBM crossings $\omega>1$", "kinetic": r"LBM crossings $\omega<1$"}.get(src))
        W4 = rj("amp_order_wp4.json")
        c = [x for x in W4["contours"] if x["prec"] == prec and abs(x["r"] - ratio) < 1e-6 and abs(abs(x["level"]) - 0.1) < 1e-9]
        if c:
            p = sorted((pp[1], pp[0]) for pp in c[0]["points"] if pp[2] == "ok")
            a.plot(*zip(*p), "^--", color=COL[prec], ms=2.8, lw=0.6, label=r"LBM $|\beta|\leq0.1$")
        bb = J["band"].get(f"{prec} {U0}")
        if bb:
            a.errorbar([0.5], [bb["chi50"]], yerr=[[bb["chi50"] - bb["run95"][0]], [bb["run95"][1] - bb["chi50"]]],
                       fmt="D", color=COL[prec], ms=3.5, capsize=2, label=r"LBM $\omega=1$ band")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_yticks([0.3, 0.5, 1, 2, 3])
        a.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel(r"Kn$_\Delta$")
        a.set_ylabel(r"$\chi$")
        a.set_title(f"{prec}, U = 1e-2 (r = {ratio:.3g})", fontsize=7.5)
        a.legend(fontsize=5, frameon=False, loc="upper left")
    plt.tight_layout()
    for e in ("pdf", "png"):
        plt.savefig(os.path.join(ROOT, "results", f"fig_short_tests_t2.{e}"), dpi=200, bbox_inches="tight")
    print("figure written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--raw", default="results")
    a = ap.parse_args()
    if a.cmd == "estimate":
        js = jobs()
        by = {}
        for j in js:
            k = (j["block"], j["prec"], round(j["U"], 5), j["var"])
            n, s = by.get(k, (0, 0.0))
            by[k] = (n + 1, s + cost(j))
        for k, (n, s) in sorted(by.items()):
            print(k, n, f"{s / 3600:.3f} core-h")
        print(len(js), f"{sum(cost(j) for j in js) / 3600:.2f} core-h")
    elif a.cmd == "run":
        run(a.raw, a.jobs)
    elif a.cmd == "compact":
        compact(a.raw)
    elif a.cmd == "analyse":
        analyse(a.boot)
    elif a.cmd == "figure":
        figure()
