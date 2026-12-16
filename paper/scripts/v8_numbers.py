"""Derived numbers of the v8 manuscript: configuration bootstrap of the crossover fits, TRT thresholds,
the unshifted-storage records, branch counts and the 2^10 range-shift check.  No simulation is run.

    uv run python paper/scripts/v8_numbers.py [--boot 1000] [--jobs 16]

Reads the committed records in results/ and writes paper/data/v8_numbers.md and paper/data/v8_numbers.json.
The bootstrap resamples configurations with replacement and refits each resample; q is profiled on the
unrestricted grid -2.5 ... 2.5 (step 0.05) as in scripts/lineq_crossover.py and scripts/tgv_crossover.py.
With --boot 1000 it takes about 30 core-min.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
QS = np.arange(-2.5, 2.51, 0.05)
SEED = 2026
LINES: list[str] = []
OUT: dict = {}


def note(s=""):
    LINES.append(s)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


# ----------------------------------------------------------------------------- fits
def floor_fit(x, b):
    """beta = -b_inf / (1 + (x/x0)^p), as scripts/tgv_crossover.py."""
    from theory_fit import fit
    best = None
    for binf in np.arange(0.2, 1.201, 0.01):
        f = fit(x, b / binf)
        rms = f["rms"] * binf
        if best is None or rms < best["rms"]:
            best = {**f, "rms": rms, "b_inf": float(binf)}
    return best


def stats(chi, nu, b, plateau):
    """q (Eq. (4), x = chi nu^-q), its threshold, and X0 at q = 1/2 (and the plateau for the TGV)."""
    from theory_fit import fit, scan_q
    f = scan_q(chi, nu, b, qs=QS)
    h = fit(chi / np.sqrt(nu), b)
    out = {"q": -f["q"], "q_lo": -f["q_hi"], "q_hi": -f["q_lo"], "xq": f["x0"], "p_q": f["p"], "rms_q": f["rms"],
           "X0": h["x0"], "p": h["p"], "rms_half": h["rms"]}
    if plateau:
        ff = floor_fit(chi / np.sqrt(nu), b)
        out.update({"b_inf": ff["b_inf"], "X0_pl": ff["x0"], "p_pl": ff["p"], "rms_pl": ff["rms"]})
    return out


def _resample(groups, rng):
    """Indices of a cluster bootstrap: draw the distinct groups (design points) with replacement."""
    ug = sorted(set(groups))
    pick = rng.integers(0, len(ug), len(ug))
    by = {}
    for i, g in enumerate(groups):
        by.setdefault(g, []).append(i)
    return np.array([i for k in pick for i in by[ug[k]]])


def _boot_chunk(a):
    chi, nu, b, groups, plateau, partner, seeds = a
    res = []
    for s in seeds:
        i = _resample(groups, np.random.default_rng(s))
        st = stats(chi[i], nu[i], b[i], plateau)
        r = {k: st[k] for k in ("q", "X0", "b_inf", "X0_pl") if k in st}
        if partner is not None:
            p2 = stats(chi[i], nu[i], partner[i], False)
            r["q2"], r["X02"] = p2["q"], p2["X0"]
        res.append(r)
    return res


def _boot_trt(a):
    chi, b, seeds = a
    from theory_fit import fit
    out = []
    for s in seeds:
        i = np.random.default_rng(s).integers(0, len(b), len(b))
        out.append(fit(chi[i], b[i])["x0"])
    return out


def pct(v, lo, hi):
    v = np.asarray(v, float)
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]


def key(r):
    return (r["prec"], r["n"], round(r["nu"], 12), r["U"])


# ----------------------------------------------------------------------------- data sets
def sets():
    """Fit sets.  All at U = 1e-2 (one row per design point), except 'S60 all U', which adds the FP16 amplitude
    scan (eight further U at three design points) and is bootstrapped over design points (N, nu)."""
    sv = rj("second_var.json")["points"]
    lq = rj("lineq_crossover.json")
    tg = rj("tgv_crossover.json")
    out = []
    for prec in ("fp16", "bf16"):
        rs = [p for p in sv if p["prec"] == prec and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3 and p["U"] == 0.01]
        out.append({"name": "shear S60, full", "prec": prec, "rows": rs, "plateau": False, "partner": None})
    rs = [p for p in sv if p["prec"] == "fp16" and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]
    out.append({"name": "shear S60 all U, full", "prec": "fp16", "rows": rs, "plateau": False, "partner": None})
    for prec in ("fp16", "bf16"):
        full = [r for r in lq if r["set"] in ("S60", "EXT") and not r["linear"] and r["prec"] == prec
                and r["U"] == 0.01]
        lin = {key(r): r for r in lq if r["set"] in ("S60", "EXT") and r["linear"] and r["prec"] == prec}
        full = [r for r in full if key(r) in lin]
        out.append({"name": "shear S60+EXT, full vs linear", "prec": prec, "rows": full, "plateau": False,
                    "partner": [lin[key(r)]["beta"] for r in full]})
    for prec in ("fp16", "bf16"):
        rs = [r for r in tg if r["prec"] == prec and classify(r) == "regular"]
        out.append({"name": "TGV regular", "prec": prec, "rows": rs, "plateau": True, "partner": None})
    return out


def classify(r):
    """As scripts/tgv_crossover.py: regular, over (decays too fast) or growth (beta < -1 or replicas lost)."""
    if r["beta"] is None or r["finite"] < r["reps"] or r["late"] is None:
        return "growth"
    if r["beta"] < -1 or r["late"] < -1:
        return "growth"
    if r["beta"] > 0.02 and (r["beta"] > 3 * r["se"] or r["beta"] > 0.1):
        return "over"
    return "regular"


def uscan_scatter():
    """sd of ln X0 over U and the slope of ln X0 on ln U in the overlap 2.56 <= U/eps_u <= 20.5 (results/u_scan.md)."""
    txt = open(os.path.join(ROOT, "results", "u_scan.md"), encoding="utf-8").read().splitlines()
    rows = []
    for ln in txt:
        m = re.match(r"\| (fp16|bf16) \| ([\d.]+) \| ([\d.]+) \| [\d.]+ \| \d+ \| ([\d.]+) \(", ln)
        if m:
            rows.append((m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    out = {}
    note("## Amplitude scan (results/u_scan.md), overlap 2.56 <= U/eps_u <= 20.5")
    note()
    for prec in ("fp16", "bf16"):
        s = [r for r in rows if r[0] == prec and 2.5 <= r[2] <= 21]
        lx = np.log([r[3] for r in s])
        lu = np.log([r[1] for r in s])
        slope = float(np.polyfit(lu, lx, 1)[0])
        sd = float(np.std(lx, ddof=1))
        allr = [r for r in rows if r[0] == prec]
        sd_all = float(np.std(np.log([r[3] for r in allr]), ddof=1))
        out[prec] = {"sd": sd, "slope": slope, "n": len(s), "sd_all": sd_all}
        note(f"* {prec}: {len(s)} amplitudes, sd ln X0 = {sd:.3f}, OLS slope d ln X0 / d ln U = {slope:+.3f}; "
             f"sd over all {len(allr)} amplitudes {sd_all:.3f}")
    note()
    OUT["uscan"] = out
    return out


# ----------------------------------------------------------------------------- sections
def crossover_boot(nboot, jobs, usd):
    note("## Crossover fits with a bootstrap over design points")
    note()
    note(f"Eq. (4), x = chi / nu^q; q on the grid -2.5 ... 2.5 (LR = 95 % likelihood-ratio interval, nominal), and "
         f"{nboot} resamples of the design points (16-84 % and 2.5-97.5 %).  X0 = chi*/sqrt(nu) at q = 1/2.  "
         "'X0 95 % with U' widens the bootstrap interval by the U-to-U scatter of ln X0 in quadrature.  "
         "'full vs linear': the same design points and seeds with both equilibria, resampled together.  TGV: regular "
         "rows of results/tgv_crossover.json, with the plateau form beta = -b_inf/(1 + (X/X0)^p).")
    note()
    note("| set | prec | n rows | design points | q (LR) | q boot 68 % | q boot 95 % | X0 | X0 boot 95 % | "
         "X0 95 % with U | p | rms q / 1/2 | rows beta > 0 |")
    note("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    OUT["crossover"] = []
    with ProcessPoolExecutor(jobs) as ex:
        for S in sets():
            rs = S["rows"]
            chi = np.array([r["chi"] for r in rs])
            nu = np.array([r["nu"] for r in rs])
            b = np.array([r["beta"] for r in rs])
            groups = [(r["n"], round(r["nu"], 12)) for r in rs]
            partner = None if S["partner"] is None else np.array(S["partner"], float)
            st = stats(chi, nu, b, S["plateau"])
            seeds = [SEED + k for k in range(nboot)]
            chunks = [seeds[k::jobs] for k in range(jobs)]
            res = [x for part in ex.map(_boot_chunk, [(chi, nu, b, groups, S["plateau"], partner, c)
                                                       for c in chunks]) for x in part]
            bq = [r["q"] for r in res]
            bx = np.array([r["X0"] for r in res])
            sdl = float(np.std(np.log(bx), ddof=1))
            su = usd.get(S["prec"], {}).get("sd", 0.0) if S["name"].startswith("shear") else 0.0
            tot = math.sqrt(sdl**2 + su**2)
            row = {"set": S["name"], "prec": S["prec"], "n": len(rs), "points": len(set(groups)), **st,
                   "q68": pct(bq, 16, 84), "q95": pct(bq, 2.5, 97.5),
                   "X068": pct(bx, 16, 84), "X095": pct(bx, 2.5, 97.5),
                   "X095U": [st["X0"] * math.exp(-1.96 * tot), st["X0"] * math.exp(1.96 * tot)],
                   "npos": int(sum(r["beta"] > 0 for r in rs))}
            if S["plateau"]:
                bb = [r["b_inf"] for r in res]
                bp = [r["X0_pl"] for r in res]
                row["binf68"], row["binf95"] = pct(bb, 16, 84), pct(bb, 2.5, 97.5)
                row["X0pl68"], row["X0pl95"] = pct(bp, 16, 84), pct(bp, 2.5, 97.5)
            if partner is not None:
                p2 = stats(chi, nu, partner, False)
                q2 = np.array([r["q2"] for r in res])
                x2 = np.array([r["X02"] for r in res])
                dq = np.array(bq) - q2
                rx = x2 / bx
                row["linear"] = {**p2, "q68": pct(q2, 16, 84), "q95": pct(q2, 2.5, 97.5),
                                 "X095": pct(x2, 2.5, 97.5), "dq": st["q"] - p2["q"], "dq95": pct(dq, 2.5, 97.5),
                                 "dq_pos": float(np.mean(dq > 0)), "ratio": p2["X0"] / st["X0"],
                                 "ratio95": pct(rx, 2.5, 97.5), "npos": int(sum(x > 0 for x in partner))}
            OUT["crossover"].append(row)
            note(f"| {S['name']} | {S['prec']} | {len(rs)} | {row['points']} | {st['q']:.2f} [{st['q_lo']:.2f}, "
                 f"{st['q_hi']:.2f}] | {row['q68'][0]:.2f}-{row['q68'][1]:.2f} | {row['q95'][0]:.2f}-"
                 f"{row['q95'][1]:.2f} | {st['X0']:.3g} | {row['X095'][0]:.3g}-{row['X095'][1]:.3g} | "
                 f"{row['X095U'][0]:.3g}-{row['X095U'][1]:.3g} | {st['p']:.2f} | {st['rms_q']:.3f} / "
                 f"{st['rms_half']:.3f} | {row['npos']} |")
            print(S["name"], S["prec"], "done", flush=True)
    note()
    for r in OUT["crossover"]:
        if "linear" in r:
            L = r["linear"]
            note(f"* linear, {r['prec']} ({r['n']} design points): q = {L['q']:.2f} (68 % {L['q68'][0]:.2f}-"
                 f"{L['q68'][1]:.2f}, 95 % {L['q95'][0]:.2f}-{L['q95'][1]:.2f}), X0 = {L['X0']:.3g} (95 % "
                 f"{L['X095'][0]:.3g}-{L['X095'][1]:.3g}), p {L['p']:.2f}, rms {L['rms_q']:.3f}, beta > 0 rows "
                 f"{L['npos']}; paired q_full - q_linear = {L['dq']:+.2f} (95 % {L['dq95'][0]:+.2f} ... "
                 f"{L['dq95'][1]:+.2f}; fraction > 0 {L['dq_pos']:.3f}); X0 linear / full at q = 1/2 = "
                 f"{L['ratio']:.2f} (95 % {L['ratio95'][0]:.2f}-{L['ratio95'][1]:.2f})")
        if "binf68" in r:
            note(f"* TGV {r['prec']}: plateau b_inf {r['b_inf']:.2f} (68 % {r['binf68'][0]:.2f}-{r['binf68'][1]:.2f}, "
                 f"95 % {r['binf95'][0]:.2f}-{r['binf95'][1]:.2f}; grid 0.2 ... 1.2), X0 {r['X0_pl']:.3g} "
                 f"(95 % {r['X0pl95'][0]:.3g}-{r['X0pl95'][1]:.3g}), p {r['p_pl']:.2f}, rms {r['rms_pl']:.3f} "
                 f"against {r['rms_half']:.3f} with b_inf = 1")
    f = {(r["set"], r["prec"]): r for r in OUT["crossover"]}
    a, c = f[("shear S60, full", "fp16")], f[("shear S60, full", "bf16")]
    note(f"* shear S60 at U = 1e-2: X0 bf16 / fp16 = {c['X0'] / a['X0']:.2f}")
    note()


def tgv_residual(nboot):
    """Mean of beta_TGV - shear law at the same X = chi/sqrt(nu), regular TGV rows; both sets resampled."""
    from theory_fit import fit
    sv = rj("second_var.json")["points"]
    tg = rj("tgv_crossover.json")
    note("## TGV against the shear law (q = 1/2, U = 1e-2)")
    note()
    OUT["tgv_resid"] = {}
    for prec in ("fp16", "bf16"):
        sh = [p for p in sv if p["prec"] == prec and p["flow"] == "shear" and 0.3 <= p["chi"] <= 3 and p["U"] == 0.01]
        rg = [r for r in tg if r["prec"] == prec and classify(r) == "regular"]
        xs = np.array([p["chi"] / math.sqrt(p["nu"]) for p in sh])
        bs = np.array([p["beta"] for p in sh])
        xt = np.array([r["chi"] / math.sqrt(r["nu"]) for r in rg])
        bt = np.array([r["beta"] for r in rg])

        def resid(i, j):
            f = fit(xs[i], bs[i])
            return float(np.mean(bt[j] + 1.0 / (1.0 + (xt[j] / f["x0"]) ** f["p"])))

        m0 = resid(np.arange(len(bs)), np.arange(len(bt)))
        rng = np.random.default_rng(SEED)
        bb = [resid(rng.integers(0, len(bs), len(bs)), rng.integers(0, len(bt), len(bt))) for _ in range(nboot)]
        low = [r for r in tg if r["prec"] == prec and r["chi"] / math.sqrt(r["nu"]) <= 1.42]
        lr = [r for r in low if classify(r) == "regular"]
        OUT["tgv_resid"][prec] = {"mean": m0, "ci95": pct(bb, 2.5, 97.5)}
        note(f"* {prec}: {len(rg)} regular TGV rows, mean beta - shear law = {m0:+.3f} (95 % {pct(bb, 2.5, 97.5)[0]:+.3f}"
             f" ... {pct(bb, 2.5, 97.5)[1]:+.3f}); X <= 1.41: {len(low)} rows, regular {len(lr)} with sigma "
             f"{min(2 - r['omega'] for r in lr):.2f} ... {max(2 - r['omega'] for r in lr):.2f} and beta "
             f"{min(r['beta'] for r in lr):+.2f} ... {max(r['beta'] for r in lr):+.2f}; excluded rows sigma up to "
             f"{max(2 - r['omega'] for r in low if classify(r) != 'regular'):.2f}")
        late = [r for r in rg if r["late"] is not None and r["late"] - r["beta"] < -0.3]
        note(f"  * regular rows whose [1, 2] window is lower by more than 0.3: {len(late)} ("
             + ", ".join(f"N={r['n']} omega={r['omega']:.3f} {r['beta']:+.2f}/{r['late']:+.2f}" for r in late) + ")")
    note()


def trt_boot(nboot, jobs):
    """chi* at fixed omega per sigma_m: full equilibrium (theory_runs block decouple, chi_h, as
    scripts/theory_fit.py), linear equilibrium (results/lineq_crossover.json, set TRT) and BGK through the same
    estimator (theory_runs block base at the same sigma); rows with beta <= 0.1."""
    from theory_fit import fit
    from theory_runs import load
    th = list(load().values())
    full = [r for r in th if r["block"] == "decouple" and r["beta"] <= 0.1]
    base = [r for r in th if r["block"] == "base" and r["beta"] <= 0.1]
    lin = [r for r in rj("lineq_crossover.json") if r["set"] == "TRT" and r["beta"] <= 0.1]
    series = []
    for prec in ("bf16", "fp16"):
        for om in (1.5, 1.9):
            for sm in sorted({r["sigma_m"] for r in full}):
                rs = [r for r in full if r["prec"] == prec and round(r["omega"], 3) == om and r["sigma_m"] == sm]
                if rs:
                    series.append(("full", prec, om, sm, np.array([r["chi_h"] for r in rs]),
                                   np.array([r["beta"] for r in rs])))
            rs = [r for r in base if r["prec"] == prec and abs(r["sigma"] - (2 - om)) < 1e-6]
            if len(rs) >= 4:
                series.append(("BGK", prec, om, round(2 - om, 3), np.array([r["chi_h"] for r in rs]),
                               np.array([r["beta"] for r in rs])))
        for sm in sorted({r["sigma_m"] for r in lin}):
            rs = [r for r in lin if r["prec"] == prec and r["sigma_m"] == sm]
            if rs:
                series.append(("linear", prec, 1.5, sm, np.array([r["chi"] for r in rs]),
                               np.array([r["beta"] for r in rs])))
    note("## TRT thresholds at fixed omega (bootstrap over the N of each scan)")
    note()
    note(f"chi* = x0 of beta = -1/(1 + (chi/x0)^p) over the N scan, rows with beta <= 0.1; {nboot} resamples.  "
         "Full: block decouple of results/theory_runs.jsonl (chi from the discrete wave number); BGK: block base at "
         "sigma = 2 - omega through the same estimator; linear: set TRT of results/lineq_crossover.json (continuum "
         "chi; at most 5 % apart at N = 8).  p = 6 is the grid edge (a step).")
    note()
    note("| equilibrium | prec | omega | sigma_m | rows | chi* | p | 68 % | 95 % |")
    note("|---|---|---|---|---|---|---|---|---|")
    OUT["trt"] = []
    seeds = [SEED + k for k in range(nboot)]
    with ProcessPoolExecutor(jobs) as ex:
        for eq, prec, om, sm, chi, b in series:
            f = fit(chi, b)
            parts = list(ex.map(_boot_trt, [(chi, b, seeds[k::jobs]) for k in range(jobs)]))
            order = [s for k in range(jobs) for s in seeds[k::jobs]]
            flat = [x for part in parts for x in part]
            bx = list(np.asarray(flat)[np.argsort(order)])
            row = {"eq": eq, "prec": prec, "omega": om, "sigma_m": sm, "rows": len(b), "chi_star": f["x0"],
                   "p": f["p"], "b68": pct(bx, 16, 84), "b95": pct(bx, 2.5, 97.5), "_boot": bx}
            OUT["trt"].append(row)
            note(f"| {eq} | {prec} | {om} | {sm} | {len(b)} | {f['x0']:.3g} | {f['p']:.2f} | "
                 f"{row['b68'][0]:.3g}-{row['b68'][1]:.3g} | {row['b95'][0]:.3g}-{row['b95'][1]:.3g} |")
    note()
    note("Endpoint ratio and slope of ln chi* on ln sigma_m per series (bootstrap pairs the resample index):")
    note()
    OUT["trt_summary"] = []
    for eq in ("full", "linear"):
        for prec in ("bf16", "fp16"):
            for om in (1.5, 1.9):
                s = sorted([r for r in OUT["trt"] if (r["eq"], r["prec"], r["omega"]) == (eq, prec, om)],
                           key=lambda r: r["sigma_m"])
                if len(s) < 2:
                    continue
                sm = np.log([r["sigma_m"] for r in s])
                B = np.log(np.array([r["_boot"] for r in s]))
                c = np.log([r["chi_star"] for r in s])
                sl = float(np.polyfit(sm, c, 1)[0])
                bsl = [float(np.polyfit(sm, B[:, k], 1)[0]) for k in range(B.shape[1])]
                end = s[-1]["chi_star"] / s[0]["chi_star"]
                bend = np.exp(B[-1] - B[0])
                out = {"eq": eq, "prec": prec, "omega": om, "range": [s[0]["sigma_m"], s[-1]["sigma_m"]],
                       "slope": sl, "slope95": pct(bsl, 2.5, 97.5), "end": end, "end95": pct(bend, 2.5, 97.5)}
                b01 = [r for r in s if r["sigma_m"] == 0.1]
                if eq == "full" and b01:
                    k0 = s.index(b01[0])
                    sm1 = sm[k0:]
                    out["slope01"] = float(np.polyfit(sm1, c[k0:], 1)[0])
                    out["slope01_95"] = pct([float(np.polyfit(sm1, B[k0:, k], 1)[0]) for k in range(B.shape[1])],
                                            2.5, 97.5)
                OUT["trt_summary"].append(out)
                extra = (f"; over 0.1 ... 1 slope {out['slope01']:+.2f} (95 % {out['slope01_95'][0]:+.2f} ... "
                         f"{out['slope01_95'][1]:+.2f})" if "slope01" in out else "")
                note(f"* {eq} {prec} omega {om}, sigma_m {s[0]['sigma_m']} ... {s[-1]['sigma_m']}: "
                     f"chi*({s[-1]['sigma_m']})/chi*({s[0]['sigma_m']}) = {end:.2f} (95 % {out['end95'][0]:.2f}-"
                     f"{out['end95'][1]:.2f}); slope {sl:+.2f} (95 % {out['slope95'][0]:+.2f} ... "
                     f"{out['slope95'][1]:+.2f})" + extra)
    for prec in ("bf16", "fp16"):
        for om in (1.5, 1.9):
            bg = [r for r in OUT["trt"] if (r["eq"], r["prec"], r["omega"]) == ("BGK", prec, om)]
            tr = [r for r in OUT["trt"] if (r["eq"], r["prec"], r["omega"]) == ("full", prec, om)
                  and abs(r["sigma_m"] - (2 - om)) < 1e-9]
            if bg and tr:
                q = np.array(tr[0]["_boot"]) / np.array(bg[0]["_boot"])
                note(f"* {prec} omega {om}: TRT with sigma_m = sigma chi* {tr[0]['chi_star']:.3g} against BGK "
                     f"{bg[0]['chi_star']:.3g} (same estimator), ratio {tr[0]['chi_star'] / bg[0]['chi_star']:.2f} "
                     f"(95 % {np.percentile(q, 2.5):.2f}-{np.percentile(q, 97.5):.2f})")
    for r in OUT["trt"]:
        r.pop("_boot")
    note()



def unshifted():
    """Run 4 (I1) of notes/mechanism-runs.md against the internal-dither reading."""
    rows = rj("mechanism_fit.json")["i1"]
    note("## Unshifted storage (results/mechanism_fit.json, block i1)")
    note()
    note("Shifted storage keeps G = 36(f - w); unshifted keeps 36 f, so the diagonal population is about 1 and its ulp "
         "is about 2 eps_u, against 2 eps_u |G_diag| = 2 eps_u 3|u| for the shifted deviation.  u_t = U e^-0.6 is the "
         "crest velocity in the middle of the fit window.  q_ulp = size of the quadratic term 3 U^2 of the diagonal "
         "equilibrium at the crest, |u| = U, in units of 2 eps_u times the stored value (U / (2 eps_u) shifted, "
         "3 U^2 / (2 eps_u) unshifted).  g_st = g in units of 2 eps_u times the stored value (= g, shifted; g 3 u_t, unshifted).  "
         "chi_bg = 3 U chi_h, the decrement per step in ulp of the stored background (single-field variable).")
    note()
    note("| prec | omega | N | chi_h | chi_bg | beta shifted | beta unshifted (s.d.) | finite | g shifted | "
         "g_st unshifted | q_ulp shifted / unshifted | mass drift |")
    note("|---|---|---|---|---|---|---|---|---|---|---|---|")
    OUT["unshifted"] = []
    U = 0.01
    ut = U * math.exp(-0.6)
    idx = {(r["prec"], r["n"], round(r["omega"], 3), r["shift"]): r for r in rows}
    for prec in ("fp16", "bf16"):
        e = EPS[prec]
        for om in (1.5, 1.8, 1.9, 1.99):
            for n in (16, 32, 64):
                a = idx.get((prec, n, om, True))
                o = idx.get((prec, n, om, False))
                if a is None or o is None:
                    continue
                row = {"prec": prec, "omega": om, "n": n, "chi_h": a["chi_h"], "chi_bg": 3 * U * a["chi_h"],
                       "beta_s": a["beta"], "beta_u": o["beta"], "sd_u": o["sd"], "finite_u": o["finite"],
                       "g_s": a["g_l"], "g_st_u": o["g_l"] * 3 * ut, "qulp_s": U / (2 * e),
                       "qulp_u": 3 * U**2 / (2 * e), "drift_u": o["mass_drift"]}
                OUT["unshifted"].append(row)
                bu = "-" if o["beta"] is None else f"{o['beta']:+.2f} ({o['sd'] if o['sd'] is not None else 0:.2f})"
                note(f"| {prec} | {om} | {n} | {a['chi_h']:.3g} | {row['chi_bg']:.3g} | {a['beta']:+.2f} | {bu} | "
                     f"{o['finite']} | {a['g_l']:.2f} | {row['g_st_u']:.2f} | {row['qulp_s']:.2f} / "
                     f"{row['qulp_u']:.3f} | {o['mass_drift']:.2g} |")
    note()
    for prec in ("fp16", "bf16"):
        for om in (1.5, 1.8, 1.9, 1.99):
            s = [r for r in OUT["unshifted"] if r["prec"] == prec and r["omega"] == om]
            if s:
                note(f"* {prec} omega {om}: g_st unshifted {min(r['g_st_u'] for r in s):.2f} ... "
                     f"{max(r['g_st_u'] for r in s):.2f}; g shifted {min(r['g_s'] for r in s):.2f} ... "
                     f"{max(r['g_s'] for r in s):.2f}; finite replicas unshifted "
                     f"{min(r['finite_u'] for r in s)} ... {max(r['finite_u'] for r in s)}")
    note()


def counts():
    note("## Branches outside the stagnation crossover")
    note()
    sv = [p for p in rj("second_var.json")["points"] if p["prec"] in EPS]
    s60 = [p for p in sv if p["flow"] == "shear" and 0.3 <= p["chi"] <= 3]
    for lab, rs in (("16-bit configurations of Fig. 1 (second_var)", sv), ("S60", s60)):
        over = [p for p in rs if p["beta"] > 3 * p["se"] and p["beta"] > 0.02]
        grow = [p for p in rs if p["beta"] < -1 - 3 * p["se"]]
        note(f"* {lab}: {len(rs)} configurations; beta > 0.02 and > 3 s.e.: {len(over)} "
             f"(omega {min(p['omega'] for p in over):.3f} ... {max(p['omega'] for p in over):.3f}, "
             f"max beta {max(p['beta'] for p in over):+.2f}); beta < -1 - 3 s.e.: {len(grow)}"
             + (f" (omega {min(p['omega'] for p in grow):.3f} ... {max(p['omega'] for p in grow):.3f}, "
                f"min beta {min(p['beta'] for p in grow):+.3f})" if grow else ""))
        for flow in ("shear", "tgv"):
            o = [p for p in over if p["flow"] == flow]
            g = [p for p in grow if p["flow"] == flow]
            note(f"  * {flow}: over {len(o)}, growth {len(g)}")
    tg = rj("tgv_crossover.json")
    for prec in ("fp16", "bf16"):
        rs = [r for r in tg if r["prec"] == prec]
        c = {k: [r for r in rs if classify(r) == k] for k in ("regular", "over", "growth")}
        irr = c["over"] + c["growth"]
        note(f"* TGV {prec}: {len(rs)} rows; regular {len(c['regular'])}, over {len(c['over'])}, growth "
             f"{len(c['growth'])}; irregular at sigma {min(2 - r['omega'] for r in irr):.3f} ... "
             f"{max(2 - r['omega'] for r in irr):.3f}; regular sigma down to "
             f"{min(2 - r['omega'] for r in c['regular']):.3f}")
    from theory_runs import load
    dec = [r for r in load().values() if r["block"] == "decouple"]
    g = [r for r in dec if r["beta"] < -1 - 3 * r["se"]]
    note(f"* TRT block decouple: {len(dec)} rows, beta < -1 - 3 s.e.: {len(g)} (min {min(r['beta'] for r in g):+.3f})")
    lq = rj("lineq_crossover.json")
    for lin in (False, True):
        rs = [r for r in lq if r["set"] in ("S60", "EXT") and r["linear"] == lin]
        g = [r for r in rs if r["beta"] < -1 - 3 * r["se"]]
        o = [r for r in rs if r["beta"] > 3 * r["se"] and r["beta"] > 0.02]
        note(f"* shear S60+EXT, {'linear' if lin else 'full'}: {len(rs)} rows, over {len(o)}, growth {len(g)}")
    note()


def range_shift():
    """The 2^10 check of results/second_var.md (block X; seeds differ between the two storages)."""
    txt = open(os.path.join(ROOT, "results", "second_var.md"), encoding="utf-8").read()
    blk = txt.split("### Range shift")[1].split("pairs: rms z")[0]
    rows = []
    for line in blk.splitlines():
        m = re.match(r"\| (shear|tgv) \| (\d+) \| ([\d.]+) \| ([\d.e-]+) \| ([\d.e-]+) \| .* \| ([+-][\d.]+) \|$", line)
        if m:
            rows.append((m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(6))))
    z = np.array([r[3] for r in rows])
    chi2 = float((z**2).sum())
    k = len(z)
    # Wilson-Hilferty upper tail
    w = ((chi2 / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    p = 0.5 * math.erfc(w / math.sqrt(2))
    big = [r for r in rows if abs(r[3]) > 3]
    hi = [r for r in rows if r[2] < 1.98]
    zh = np.array([r[3] for r in hi])
    note("## Range shift by 2^10 (results/second_var.md, block X)")
    note()
    note(f"* pairs {k}: sum z^2 = {chi2:.1f}, rms z = {math.sqrt(chi2 / k):.2f}, upper-tail P = {p:.1g} "
         f"(Wilson-Hilferty); |z| > 3: {len(big)} ({', '.join(f'{r[0]} N={r[1]} omega={r[2]} z={r[3]:+.1f}' for r in big)})")
    note(f"* omega < 1.98 only: {len(zh)} pairs, rms z {math.sqrt((zh**2).mean()):.2f}, mean z {zh.mean():+.2f}")
    note(f"* mean z over all pairs {z.mean():+.2f}")
    OUT["range_shift"] = {"pairs": k, "chi2": chi2, "p": p, "big": len(big), "rms_hi": float(math.sqrt((zh**2).mean())),
                          "n_hi": len(zh), "mean_z": float(z.mean())}
    note()


def ftcs():
    rs = [r for r in rj("ftcs_control.json")["rows"] if r["var"] == "d" and r["rounding"] == "rne"
          and r["flow"] == "1d" and r.get("U", 0.01) == 0.01 and r["beta"] == r["beta"] and r["prec"] in EPS]
    st = [r for r in rs if r["beta"] < -0.5]
    dc = [r for r in rs if r["beta"] >= -0.5]
    lo, hi = max(r["chi"] for r in st), min(r["chi"] for r in dc)
    nus = [r["nu"] for r in rs]
    note("## FTCS control, first-difference form, 16-bit RNE, row by row")
    note()
    note(f"* {len(rs)} rows; stagnating (beta < -0.5): {len(st)}, all beta = {max(r['beta'] for r in st):+.4f} or below, "
         f"chi up to {lo:.4f} ({sum(abs(r['chi'] - lo) < 1e-3 for r in st)} rows at that chi)")
    note(f"* decaying: {len(dc)}, chi from {hi:.4f}, beta {min(r['beta'] for r in dc):+.3f} ... "
         f"{max(r['beta'] for r in dc):+.3f}; rows strictly between: {sum(lo < r['chi'] < hi for r in rs)}")
    near = [r for r in dc if r["chi"] < 1]
    note(f"* {hi:.2f} <= chi < 1: {len(near)} rows, median beta {np.median([r['beta'] for r in near]):+.3f}")
    qb = math.log(hi / lo) / math.log(max(nus) / min(nus))
    note(f"* nu {min(nus):.3g} ... {max(nus):.3g}; a step anywhere in the gap allows |q| up to "
         f"ln({hi:.2f}/{lo:.2f}) / ln(nu range) = {qb:.2f}")
    OUT["ftcs"] = {"lo": lo, "hi": hi, "q_bound": qb}
    note()


def rounding_modes():
    """RNE, SR and RZ on the same grid (results/rz_scan.json): beta_1 from the first passage through e^-1."""
    runs = rj("rz_scan.json")["runs"]
    note("## Rounding modes (results/rz_scan.json, beta_1 from the first passage through e^-1)")
    note()
    out = {}
    for mode in ("rz", "sr", "rne"):
        rs = [r for r in runs if r["rounding"] == mode and r["beta_1"] is not None]
        b = np.array([r["beta_1"]["mean"] for r in rs])
        se = np.array([r["beta_1"].get("se", 0.0) or 0.0 for r in rs])
        chi = np.array([r["chi"] for r in rs])
        o = {"n": len(rs)}
        if mode == "rz":
            c = b * chi
            o.update({"pos": int((b > 0).sum()), "c_min": float(c.min()), "c_max": float(c.max())})
            note(f"* RZ: {len(rs)} runs, beta_1 > 0 in {o['pos']}; c = beta_1 chi = {c.min():.2f} ... {c.max():.2f}")
        else:
            hi = chi >= 0.03
            o.update({"hi_n": int(hi.sum()), "hi_maxabs": float(np.abs(b[hi]).max()),
                      "hi_beyond3": int((np.abs(b[hi]) > 3 * se[hi]).sum()),
                      "lo_n": int((~hi).sum()), "lo_min": float(b[~hi].min()), "lo_max": float(b[~hi].max())})
            om = sorted({r["omega"] for r, h in zip(rs, hi) if not h})
            note(f"* {mode.upper()}: chi >= 0.03: {o['hi_n']} runs, max |beta_1| {o['hi_maxabs']:.3f}, beyond 3 s.e. "
                 f"{o['hi_beyond3']}; chi < 0.03: {o['lo_n']} runs (omega {om}), beta_1 {o['lo_min']:+.2f} ... "
                 f"{o['lo_max']:+.2f}")
            if mode == "sr":
                sd = np.array([r["beta_1"].get("se", 0.0) for r in rs]) * 4
                note(f"  * SR replica s.d. of beta_1 (16 replicas: 4 s.e.) for chi >= 0.03: median {np.median(sd[hi]):.3f}")
        out[mode] = o
    OUT["modes"] = out
    note()


def derived():
    """Quantities that combine the FTCS bracket with the lattice Boltzmann thresholds."""
    lo, hi = OUT["ftcs"]["lo"], OUT["ftcs"]["hi"]
    f = {(r["set"], r["prec"]): r for r in OUT["crossover"]}
    note("## Derived from the FTCS bracket")
    note()
    for prec in ("fp16", "bf16"):
        X = f[("shear S60, full", prec)]["X0"]
        note(f"* {prec}: LBM threshold chi* = {X:.3g} sqrt(nu) meets the bracket {lo:.2f} ... {hi:.2f} at nu = "
             f"{(lo / X) ** 2:.4f} ... {(hi / X) ** 2:.4f}")
        L = f[("shear S60+EXT, full vs linear", prec)]["linear"]
    note()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    note("# Derived numbers of the v8 manuscript (paper/scripts/v8_numbers.py)")
    note()
    ftcs()
    range_shift()
    unshifted()
    counts()
    rounding_modes()
    usd = uscan_scatter()
    tgv_residual(a.boot)
    trt_boot(a.boot, a.jobs)
    crossover_boot(a.boot, a.jobs, usd)
    derived()
    d = os.path.join(HERE, "..", "data")
    open(os.path.join(d, "v8_numbers.md"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")
    json.dump(OUT, open(os.path.join(d, "v8_numbers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
