"""v16: verdicts of notes/v16-prereg.md from results/v16_runs.jsonl.gz (written before any production record was read).

    uv run python scripts/v16_analysis.py        # -> results/v16.md, results/v16.json

Predictions use only the exact-ulp store floor (scripts/v16_stage1.py ``floor``) and the formulas of the registration;
nothing measured enters a prediction.  A block without records is skipped.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)
from v16_stage1 import floor  # noqa: E402

EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
OA_D, OB_D = 0.0203, 0.0501  # 2 - omega, rounded for the tables only


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def load(name):
    p = name if os.path.isabs(name) else os.path.join(RES, name)
    if not os.path.exists(p):
        return []
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh]


def final(r):
    th = np.unwrap(np.array(r["theta"], float), axis=0)
    dA = np.array(r["dA"], float)
    return th[-1], dA[-1]


def summary(r):
    th, a = final(r)
    return {"e_m": float(np.sqrt(np.mean(th**2) + np.mean(a**2))), "theta_rms": float(np.sqrt(np.mean(th**2))),
            "sd_a": float(np.std(a, ddof=1)), "mean_a": float(np.mean(a)), "se_a": float(np.std(a, ddof=1) / math.sqrt(a.size)),
            "nonfinite": int(max(r.get("nf", [0])))}


def kappa_mean(prec, n, U):
    return float(np.mean([floor(prec, n, U * math.exp(-lt))["kappa"] for lt in np.linspace(0, 1, 21)]))


def walk_pred(prec, n, U, om, t_end):
    """theta_rms of Eq. (walk), N_x = 1: (k eps / (36 N)) [sum_s D(s) (t - s + 1)^2]^(1/2), D(s) = d_y N A(s)^2."""
    lam = nu_of(om) * (2 * math.pi / n) ** 2
    s = np.linspace(0, t_end, 401)
    D = np.array([floor(prec, n, U * math.exp(-lam * x))["dy"] * n * (U * math.exp(-lam * x)) ** 2 for x in s])
    integ = np.trapezoid(D * (t_end - s + 1) ** 2, s)
    return (2 * math.pi / n) * EPS[prec] / (36 * n) * math.sqrt(integ)  # D in eps^2 already scaled by eps here


def frac(xs, lo, hi):
    xs = list(xs)
    return sum(lo <= x <= hi for x in xs), len(xs)


def fit_p(N, y):
    p, c = np.polyfit(np.log(N), np.log(y), 1)
    return float(p), float(math.exp(c))


def block_L(rows, out, md):
    L = [r for r in rows if r["spec"]["blk"] == "L"]
    if not L:
        return
    tab = []
    for r in L:
        s = r["spec"]
        arm = "mixed" if s.get("arith") else ("16-bit corr" if s.get("qcorr") else "16-bit uncorr")
        d = summary(r) | {"prec": s["prec"], "N": s["ny"], "om": s["om"], "arm": arm, "U": s["U"]}
        d["e_tr"] = (2 * math.pi / s["ny"]) ** 2 / 12
        if arm == "16-bit corr":
            d["sd_law"] = EPS[s["prec"]] * math.sqrt(kappa_mean(s["prec"], s["ny"], s["U"]) * s["ny"]
                                                     / (4 * math.pi**2 * nu_of(s["om"])))
        if arm == "16-bit uncorr":
            d["theta_walk"] = walk_pred(s["prec"], s["ny"], s["U"], s["om"], r["t"][-1])
        tab.append(d)
    out["L"] = {"rows": tab}
    v = {}
    c16 = [d for d in tab if d["arm"] == "16-bit corr"]
    ob = lambda d: abs(2 - d["om"] - OB_D) < 2e-3  # noqa: E731
    r1 = [d["sd_a"] / d["sd_law"] for d in c16]
    k, n = frac(r1, 0.7, 1.4)
    v["L1"] = {"pass": k >= 0.8 * n, "in": k, "n": n, "ratios": r1}
    v["L2"], v["L4"] = {}, {}
    nstar_pred = {"bf16": 15.0, "fp16": 34.0}
    for prec in ("bf16", "fp16"):
        sel = sorted((d for d in c16 if d["prec"] == prec and ob(d)), key=lambda d: d["N"])
        if len(sel) < 3:
            continue
        p, c = fit_p([d["N"] for d in sel], [d["e_m"] for d in sel])
        v["L2"][prec] = {"p": p, "pass": 0.35 <= p <= 0.65, "fail_flag": p < 0.25}
        ns = ((4 * math.pi**2 / 12) / c) ** (1 / (p + 2))
        R = {d["N"]: d["e_m"] / d["e_tr"] for d in sel}
        ok = nstar_pred[prec] / 1.3 <= ns <= nstar_pred[prec] * 1.3
        if prec == "bf16":
            ok = ok and all(R[x] > 1 for x in R if x >= 24)
        v["L4"][prec] = {"Nstar": ns, "pred": nstar_pred[prec], "R": R, "pass": ok}
    r3 = [d["theta_rms"] / d["sd_a"] for d in c16]
    k, n = frac(r3, 0.4, 1.0)
    v["L3"] = {"pass": k >= 0.8 * n, "in": k, "n": n, "ratios": r3}
    pairs = []
    for d in c16:
        m = [e for e in tab if e["arm"] == "mixed" and e["prec"] == d["prec"] and e["N"] == d["N"] and e["om"] == d["om"]]
        if m:
            pairs.append((d, d["e_m"] / m[0]["e_m"]))
    pr = [x for d, x in pairs if ob(d)]
    if pr:
        g = float(np.exp(np.mean(np.log(pr))))
        v["L5"] = {"pooled": g, "pass": 0.9 <= g <= 1.25, "ratios": pr,
                   "ratios_0.02": [x for d, x in pairs if not ob(d)]}
    un = [d for d in tab if d["arm"] == "16-bit uncorr"]
    r6 = [d["theta_rms"] / d["theta_walk"] for d in un]
    k, n = frac(r6, 1 / 1.5, 1.5)
    red = []
    for d in un:
        c = [e for e in c16 if e["prec"] == d["prec"] and e["N"] == d["N"] and ob(e)]
        if c and d["N"] >= 48:
            red.append(d["theta_rms"] / c[0]["theta_rms"])
    v["L6"] = {"pass": k >= 0.8 * n and all(x >= 5 for x in red), "in": k, "n": n, "ratios": r6, "reduction": red}
    nu_r = math.sqrt(nu_of(2 - OB_D) / nu_of(2 - OA_D))
    r7 = []
    for d in c16:
        if not ob(d) and d["prec"] == "bf16":
            e = [x for x in c16 if ob(x) and x["prec"] == "bf16" and x["N"] == d["N"]]
            if e:
                r7.append(d["sd_a"] / e[0]["sd_a"])
    if r7:
        k, n = frac(r7, nu_r / 1.25, nu_r * 1.25)
        v["L7"] = {"pass": k >= 3 if n == 4 else k >= 0.75 * n, "in": k, "n": n, "ratios": r7, "pred": nu_r}
    out["L"]["verdicts"] = v
    md += ["## Block L: the corrected scheme on 1 × N", "",
           "| format | 2 − ω | N | arm | e_m | θ_rms | sd(a) | mean a (se) | sd law | θ walk | e_tr |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in sorted(tab, key=lambda d: (d["prec"], -d["om"], d["arm"], d["N"])):
        md.append(f"| {d['prec'].upper()} | {2 - d['om']:.4f} | {d['N']} | {d['arm']} | {d['e_m']:.3g} | "
                  f"{d['theta_rms']:.3g} | {d['sd_a']:.3g} | {d['mean_a']:.2g} ({d['se_a']:.1g}) | "
                  f"{d.get('sd_law', float('nan')):.3g} | {d.get('theta_walk', float('nan')):.3g} | {d['e_tr']:.3g} |")
    md += [""] + [f"- **{k}**: {json.dumps(x, default=float)}" for k, x in v.items()] + [""]


def block_M(rows, out, md):
    M = [r for r in rows if r["spec"]["blk"] == "M"]
    if not M:
        return
    tab = []
    for r in M:
        s = r["spec"]
        n, eps = s["ny"], EPS[s["prec"]]
        t = np.array(r["t"], float)
        th = np.unwrap(np.array(r["theta"], float), axis=0)[-1]
        dm = np.array(r["dM"], float) * eps
        integ = ((dm[1:] + dm[:-1]) / 2 * np.diff(t)[:, None]).sum(0)
        pred = -2 * math.pi / n * s["U0y"] * integ / (36 * n)
        tab.append({"prec": s["prec"], "N": n, "U0y": s["U0y"], "arm": "both" if s.get("qmass") else "momentum",
                    "theta_rms": float(np.sqrt(np.mean(th**2))), "pred_rms": float(np.sqrt(np.mean(pred**2))),
                    "corr": float(np.corrcoef(pred, th)[0, 1]) if s.get("qmass") is None else None,
                    "slope": float((pred * th).sum() / (pred**2).sum()) if not s.get("qmass") else None,
                    "_th": th.tolist(), "_pred": pred.tolist()})
    mom8 = [d for d in tab if d["arm"] == "momentum" and d["U0y"] == 0.08]
    P = np.concatenate([d["_pred"] for d in mom8])
    T = np.concatenate([d["_th"] for d in mom8])
    slope, corr = float((P * T).sum() / (P**2).sum()), float(np.corrcoef(P, T)[0, 1])
    red = []
    for d in mom8:
        b = [e for e in tab if e["arm"] == "both" and e["U0y"] == 0.08 and e["N"] == d["N"] and e["prec"] == d["prec"]]
        red.append(b[0]["theta_rms"] / d["theta_rms"])
    v = {"M1": {"slope": slope, "corr": corr, "pass": 0.9 <= slope <= 1.1 and corr >= 0.9},
         "M2": {"ratios": red, "pass": all(x <= 0.3 for x in red)}}
    for d in tab:
        d.pop("_th")
        d.pop("_pred")
    out["M"] = {"rows": tab, "verdicts": v}
    md += ["## Block M: the mass lag with a flow along y", "", "| format | N | U0y | arm | θ_rms | predicted rms | slope |",
           "|---|---|---|---|---|---|---|"]
    for d in sorted(tab, key=lambda d: (d["prec"], -d["U0y"], d["N"], d["arm"])):
        md.append(f"| {d['prec'].upper()} | {d['N']} | {d['U0y']} | {d['arm']} | {d['theta_rms']:.3g} | "
                  f"{d['pred_rms']:.3g} | {d['slope'] if d['slope'] is None else round(d['slope'], 3)} |")
    md += [""] + [f"- **{k}**: {json.dumps(x)}" for k, x in v.items()] + [""]


def rate_ratio(r):
    """Decay rate of the 16-bit amplitude over the companion's, over the second half of the run (per replica mean)."""
    t = np.array(r["t"], float)
    a = np.log1p(np.array(r["dA"], float))
    h = t >= t[-1] / 2
    sl = np.polyfit(t[h], a[h], 1)[0]
    return float(np.mean(1 - sl * r["T"]))


def nxn_rtn_ref():
    ref = {}
    for fn, blk in (("v15_1_runs.jsonl.gz", "C4"), ("v15_2_runs.jsonl.gz", "R")):
        for r in load(fn):
            s = r["spec"]
            if s["blk"] == blk and s["nx"] > 1 and not s.get("U0y") and not s.get("U0x") and not s.get("qcorr") \
                    and s["rounding"] == "rne" and abs(2 - s["om"] - OB_D) < 2e-3:
                ref[(s["prec"], s["ny"])] = float(np.mean(np.array(r["dA"], float)[-1]))
    return ref


def block_R(rows, out, md):
    R = [r for r in rows if r["spec"]["blk"] == "R"]
    if not R:
        return
    tab = [{"prec": r["spec"]["prec"], "N": r["spec"]["ny"], "bias": summary(r)["mean_a"], "rate": rate_ratio(r),
            "chi": nu_of(r["spec"]["om"]) * (2 * math.pi / r["spec"]["ny"]) ** 2 / EPS[r["spec"]["prec"]]}
           for r in R]
    bf = sorted((d for d in tab if d["prec"] == "bf16"), key=lambda d: d["N"])
    p, _ = fit_p([d["N"] for d in bf], [abs(d["bias"]) for d in bf])
    ref = nxn_rtn_ref()
    r3 = {}
    b = {d["N"]: d["bias"] for d in bf}
    if ("bf16", 24) in ref and 24 in b:
        r3[24] = b[24] / ref[("bf16", 24)]
    if ("bf16", 96) in ref and 96 in b:
        r3[96] = b[96] / ref[("bf16", 96)]
    if ("bf16", 24) in ref and ("bf16", 66) in ref and 48 in b:
        q = math.log(ref[("bf16", 66)] / ref[("bf16", 24)]) / math.log(66 / 24)
        r3[48] = b[48] / (ref[("bf16", 24)] * (48 / 24) ** q)
    fp = {d["N"]: d["bias"] for d in tab if d["prec"] == "fp16"}
    r4 = {n: abs(fp[n] / b[n]) for n in fp if n >= 48 and n in b}
    v = {"R1": {"p": p, "pass": 1.5 <= p <= 2.5},
         "R2": {"rates": [d["rate"] for d in tab], "pass": all(d["rate"] >= 0.5 for d in tab)},
         "R3": {"ratios": r3, "nxn": {f"{k[0]} {k[1]}": x for k, x in ref.items()},
                "pass": len(r3) == 3 and all(0.5 <= x <= 2 for x in r3.values())},
         "R4": {"ratios": r4, "pass": all(x <= 1 / 20 for x in r4.values())}}
    out["R"] = {"rows": tab, "verdicts": v}
    md += ["## Block R: RtN on 1 × N, at rest", "", "| format | N | χ | mean amplitude error | rate / companion |",
           "|---|---|---|---|---|"]
    for d in sorted(tab, key=lambda d: (d["prec"], d["N"])):
        md.append(f"| {d['prec'].upper()} | {d['N']} | {d['chi']:.3g} | {d['bias']:.4g} | {d['rate']:.3f} |")
    md += [""] + [f"- **{k}**: {json.dumps(x)}" for k, x in v.items()] + [""]


def block_W(rows, out, md):
    Wr = [r for r in rows if r["spec"]["blk"] == "W"]
    if not Wr:
        return
    tab = []
    for r in Wr:
        s = r["spec"]
        arm = ("mixed " if s.get("arith") else "") + f"{s['coll']}/{s['rates']}"
        for x in r["rows"]:
            tab.append({"prec": s["prec"], "om": s["om"], "arm": arm, **x})
    inc = [d for d in tab if d["arm"] in ("irb/bgk", "proj/bgk")]
    q1 = [d[a] / d[b] for d in inc for a, b in (("Dy", "floor_y"), ("Dx", "floor_x"), ("Dm", "floor_m"),
                                               ("kappa", "kappa_floor"))]
    k1, n1 = frac(q1, 0.9, 1.1)
    sl = {}
    for prec in ("bf16", "fp16"):
        for lt in (0.0, 0.6):
            sel = sorted((d for d in tab if d["arm"] == "std/bgk" and d["prec"] == prec and d["lamt"] == lt),
                         key=lambda d: d["om"])
            om = np.array([d["om"] for d in sel])
            for a, b in (("Dy", "floor_y"), ("Dx", "floor_x"), ("kappa", "kappa_floor")):
                ex = np.array([d[a] - d[b] for d in sel])
                sl[f"{prec} {lt} {a}"] = float(np.polyfit(np.log(om), np.log(np.maximum(ex, 1e-300)), 1)[0])
    mx = [d for d in tab if d["arm"] == "mixed std/bgk"]
    q3 = [d[a] / d[b] for d in mx for a, b in (("Dy", "floor_y"), ("Dx", "floor_x"), ("Dm", "floor_m"),
                                              ("kappa", "kappa_floor"))]
    k3, n3 = frac(q3, 0.9, 1.25)
    w2 = [x for k, x in sl.items() if " 0.0 " in k]
    v = {"W1": {"in": k1, "n": n1, "pass": k1 >= 0.8 * n1, "range": [min(q1), max(q1)]},
         "W2": {"slopes": sl, "pass": all(1.8 <= x <= 2.2 for x in w2)},
         "W3": {"in": k3, "n": n3, "pass": k3 >= 0.8 * n3, "range": [min(q3), max(q3)]}}
    out["W"] = {"rows": tab, "verdicts": v}
    md += ["## Block W: one SR step against ω, 1 × 96, U = 0.08", "",
           "| format | ω | arm | λt | D_y/floor | D_x/floor | D_M/floor | κ | κ/floor |", "|---|---|---|---|---|---|---|---|---|"]
    for d in sorted(tab, key=lambda d: (d["prec"], d["arm"], d["lamt"], d["om"])):
        md.append(f"| {d['prec'].upper()} | {d['om']} | {d['arm']} | {d['lamt']} | {d['Dy'] / d['floor_y']:.3g} | "
                  f"{d['Dx'] / d['floor_x']:.3g} | {d['Dm'] / d['floor_m']:.3g} | {d['kappa']:.3g} | "
                  f"{d['kappa'] / d['kappa_floor']:.3g} |")
    md += [""] + [f"- **{k}**: {json.dumps(x)}" for k, x in v.items()] + [""]


def main():
    test = len(sys.argv) > 1  # a path to other records (the smoke test): print only
    rows = load(sys.argv[1] if test else "v16_runs.jsonl.gz")
    out = {"n_records": len(rows), "core_h": sum(r.get("seconds", 0) for r in rows) / 3600,
           "nonfinite": sum(1 for r in rows if r["spec"]["blk"] != "W" and max(r.get("nf", [0])) > 0)}
    md = ["# v16: registered runs on 1 × N nodes (notes/v16-prereg.md)", "",
          f"{out['n_records']} records, {out['core_h']:.1f} core-hours, {out['nonfinite']} runs with a non-finite replica.",
          ""]
    for f in (block_L, block_M, block_R, block_W):
        f(rows, out, md)
    if test:
        print("\n".join(md))
        return
    with open(os.path.join(RES, "v16.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(RES, "v16.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
