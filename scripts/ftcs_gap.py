"""Fill the FTCS gap 0.30 < chi < 0.95: where is the stall step, how sharp is it, and does it move with nu?

    uv run python scripts/ftcs_gap.py [--jobs 18] [--raw DIR]   # -> DIR/ftcs_gap.jsonl
    uv run python scripts/ftcs_gap.py --analyse [--raw DIR]     # -> results/ftcs_gap.md, results/ftcs_gap.json

results/ftcs_control.md has no 16-bit configuration between chi = 0.300 and 0.950, so the threshold is only
bracketed.  Block G adds, for fp16 and bf16, chi in CHIS (0.32 ... 0.90) at every N of block E of
scripts/ftcs_control.py (N = 8 ... 1024, 1e-4 <= nu <= 0.45, the same cost cap), U = 1e-2, RNE, 1-D, variants
d (a2, the Croci-Giles first-difference form of the manuscript), a (a1) and b, with the kernel, seeds
(crc32 of the ftcs_control key, block G), replicas (16), window (lambda_64 t in [0.2, 1]) and fp64 references of
scripts/ftcs_control.py (``work``, ``analyse_rows``).

Analysis, per (format, variant, N), i.e. along chi at fixed wavelength (nu proportional to chi): the last
chi with beta <= -0.9 and the first with beta >= -0.1 (old rows of blocks L and E included), the number of
rows in between, and chi* where beta crosses -1/2 (linear in ln chi between the bracketing rows); then the
slope q of ln chi* on ln nu* across N (OLS, bootstrap over N), and the collapse fits of ftcs_control.collapse
on all 16-bit rows with 0.25 <= chi <= 3.5.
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

import ftcs_control as FC  # noqa: E402

CHIS = (0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.55, 0.58, 0.62, 0.66, 0.70, 0.75,
        0.80, 0.85, 0.90)
NS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
VARS = ("d", "a", "b")
SEED = 2026


def jobs():
    out = []
    for prec in ("fp16", "bf16"):
        for chi in CHIS:
            for n in NS:
                nu = chi * FC.EPS[prec] / FC.kh2("1d", n)
                if 1e-4 <= nu <= 0.45 and n * (2 / (chi * FC.EPS[prec])) <= 4e8:
                    for var in VARS:
                        out.append(FC.job("G", "1d", prec, n, nu, 0.01, "rne", var))
    refs = {}
    for j in out:
        refs[(j["n"], j["nu"])] = FC.job("R", "1d", "fp64", j["n"], j["nu"], 0.01, "rne", "a")
    return list(refs.values()) + out


def load(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done[r["key"]] = r
    return done


def bracket(rows):
    """rows of one (format, variant, N), any order: (chi_lo, chi_hi, n_mid, chi*) along chi."""
    rows = sorted(rows, key=lambda r: r["chi"])
    lo = max((r["chi"] for r in rows if r["beta"] <= -0.9), default=None)
    hi = min((r["chi"] for r in rows if r["beta"] >= -0.1), default=None)
    mid = [r for r in rows if -0.9 < r["beta"] < -0.1]
    star = None
    for a, b in zip(rows, rows[1:]):
        if a["beta"] <= -0.5 < b["beta"]:
            t = (-0.5 - a["beta"]) / (b["beta"] - a["beta"])
            star = math.exp(math.log(a["chi"]) + t * (math.log(b["chi"]) - math.log(a["chi"])))
            break
    mono = all(b["beta"] >= a["beta"] - 0.05 for a, b in zip(rows, rows[1:]) if a["chi"] < 1.0)
    return lo, hi, mid, star, mono


def analyse(raw):
    new = FC.analyse_rows(list(load(os.path.join(raw, "ftcs_gap.jsonl")).values()))
    old = [r for r in json.load(open(os.path.join(ROOT, "results", "ftcs_control.json")))["rows"]
           if r["block"] in ("L", "E") and r["flow"] == "1d" and r["rounding"] == "rne" and r["U"] == 0.01
           and r["prec"] in ("fp16", "bf16") and r["var"] in VARS]
    rows = [r for r in old + new if r["beta"] is not None]
    J = {"rows": new, "series": [], "slope": [], "collapse": []}
    L = ["# FTCS gap 0.30 < chi < 0.95 (scripts/ftcs_gap.py)", "",
         f"Block G: {len(new)} new 16-bit configurations (chi = {CHIS[0]} ... {CHIS[-1]}, N = 8 ... 1024, "
         "1e-4 <= nu <= 0.45, U = 1e-2, RNE, 1-D), protocol of scripts/ftcs_control.py; combined with its blocks "
         "L and E.  d = a2 (Croci-Giles first-difference form, used in the manuscript), a = a1 (naive), b = update "
         "only.", ""]
    L += ["## Rows in the gap", ""]
    for prec in ("fp16", "bf16"):
        for var in VARS:
            g = [r for r in new if r["prec"] == prec and r["var"] == var]
            st = sum(r["beta"] <= -0.9 for r in g)
            dc = sum(r["beta"] >= -0.1 for r in g)
            L.append(f"* {prec} {var}: {len(g)} rows; beta <= -0.9: {st}, beta >= -0.1: {dc}, in between: "
                     f"{len(g) - st - dc}; beta range {min(r['beta'] for r in g):+.3f} ... "
                     f"{max(r['beta'] for r in g):+.3f}; max replica s.e. {max(r['se'] or 0 for r in g):.3f}")
    L.append("")
    L += ["## Step per N (along chi at fixed wavelength)", "",
          "chi_lo: last chi with beta <= -0.9; chi_hi: first chi with beta >= -0.1; mid: rows with -0.9 < beta < "
          "-0.1 (their beta); chi*: crossing of -1/2.  nu* = chi* eps_u / k_h^2.", "",
          "| prec | var | N | rows chi<1 | chi_lo | chi_hi | chi_hi/chi_lo | mid | chi* | nu* | monotone |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for prec in ("fp16", "bf16"):
        for var in VARS:
            for n in NS:
                g = [r for r in rows if r["prec"] == prec and r["var"] == var and r["n"] == n and 0.25 <= r["chi"]
                     <= 1.05]
                if len(g) < 3:
                    continue
                lo, hi, mid, star, mono = bracket(g)
                nus = star * FC.EPS[prec] / FC.kh2("1d", n) if star else None
                s = {"prec": prec, "var": var, "n": n, "rows": len(g), "chi_lo": lo, "chi_hi": hi,
                     "mid": [[r["chi"], r["beta"]] for r in mid], "chi_star": star, "nu_star": nus, "monotone": mono}
                J["series"].append(s)
                f = lambda x, fm: "-" if x is None else format(x, fm)  # noqa: E731
                L.append(f"| {prec} | {var} | {n} | {len(g)} | {f(lo, '.3f')} | {f(hi, '.3f')} | "
                         f"{f(hi / lo if lo and hi else None, '.3f')} | "
                         + (", ".join(f"{c:.2f}:{b:+.2f}" for c, b in s["mid"]) or "none")
                         + f" | {f(star, '.3f')} | {f(nus, '.3g')} | {'yes' if mono else 'no'} |")
    L.append("")
    L += ["## Does chi* move with nu?", "",
          "OLS of ln chi* on ln nu* over the N of each series (slope = q of x = chi / nu^q), 95 % bootstrap over N "
          "(2000 resamples); chi* range and its geometric s.d.", "",
          "| prec | var | N | chi* min-max | geo s.d. | q (OLS) | q 95 % | nu* range |", "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(SEED)
    for prec in ("fp16", "bf16", "both"):
        for var in VARS:
            s = [x for x in J["series"] if (prec == "both" or x["prec"] == prec) and x["var"] == var
                 and x["chi_star"]]
            if len(s) < 3:
                continue
            lc = np.log([x["chi_star"] for x in s])
            ln = np.log([x["nu_star"] for x in s])
            q = float(np.polyfit(ln, lc, 1)[0])
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(s), len(s))
                if np.ptp(ln[i]) > 0:
                    bs.append(np.polyfit(ln[i], lc[i], 1)[0])
            ci = np.percentile(bs, [2.5, 97.5]).tolist()
            J["slope"].append({"prec": prec, "var": var, "n": len(s), "q": q, "q95": ci,
                               "chi_star": [float(np.exp(lc.min())), float(np.exp(lc.max()))],
                               "geo_sd": float(np.std(lc, ddof=1)),
                               "nu_star": [float(np.exp(ln.min())), float(np.exp(ln.max()))]})
            L.append(f"| {prec} | {var} | {len(s)} | {np.exp(lc.min()):.3f}-{np.exp(lc.max()):.3f} | "
                     f"{np.exp(np.std(lc, ddof=1)):.3f} | {q:+.3f} | {ci[0]:+.3f} ... {ci[1]:+.3f} | "
                     f"{np.exp(ln.min()):.2g}-{np.exp(ln.max()):.2g} |")
    L.append("")
    L += ["## Collapse fits (ftcs_control.collapse), 16-bit, 0.25 <= chi <= 3.5, blocks L + E (+ G)", "",
          "beta = -1/(1 + exp(p (x - x0))), x = ln chi - q ln z, q on -3 ... 3 (step 0.05), likelihood-ratio 95 % "
          "interval (nominal; the replicas are nearly identical).  p is capped at 6 (a step).", "",
          "| rows | x | q (95 %) | rms | AIC | p | exp(x0) |", "|---|---|---|---|---|---|---|"]
    for var in VARS:
        for lab, blocks in (("L + E", ("L", "E")), ("L + E + G", ("L", "E", "G"))):
            sel = [r for r in rows if r["var"] == var and r["block"] in blocks and 0.25 <= r["chi"] <= 3.5]
            FC.collapse(sel, f"{var}, {lab}", L, J["collapse"])
    L.append("")
    open(os.path.join(ROOT, "results", "ftcs_gap.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(ROOT, "results", "ftcs_gap.json"), "w"), separators=(",", ":"))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--raw", default="results")
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.analyse:
        analyse(args.raw)
        sys.exit()
    log = os.path.join(args.raw, "ftcs_gap.jsonl")
    js = jobs()
    done = load(log)
    todo = [j for j in js if FC.key(j) not in done]
    print(f"{len(js)} jobs, {len(todo)} to run, ~{sum(map(FC.cost, todo)) / 3600:.2f} core-h "
          f"(longest {max(map(FC.cost, todo), default=0) / 60:.1f} min)", flush=True)
    os.makedirs(args.raw, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as ex, open(log, "a") as fh:
        futs = [ex.submit(FC.work, j) for j in sorted(todo, key=lambda j: -FC.cost(j))]
        for k, fu in enumerate(as_completed(futs)):
            fh.write(json.dumps(fu.result()) + "\n")
            fh.flush()
            if k % 100 == 0:
                print(k, flush=True)
    print("done", flush=True)
