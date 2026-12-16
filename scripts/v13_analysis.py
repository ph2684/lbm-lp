"""Analysis of ``scripts/v13_mrt.py`` against notes/v13-mrt-prereg.md (P1-P5) -> results/v13_{M1,M2,M3,M4}.md, v13.json.

    uv run python scripts/v13_mrt.py analyse
"""
from __future__ import annotations

import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v11_analysis as va  # noqa: E402
import v13_mrt as vm  # noqa: E402

RES = vm.RES
EPS = vm.EPS
CR = [(c, r) for r in vm.RATES for c in vm.COLLS]  # column order of the tables
NEW = ("imx", "irb")
LOST_MAX = 0.10


def lab(c, r):
    return f"{c}/{r}"


def within(x, lo, hi):
    return bool(np.isfinite(x) and lo <= x <= hi)


def f3(x):
    return va.f3(x)


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |"
                                                                          for r in rows]


def write(name, lines):
    with open(os.path.join(RES, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# --- M1 -------------------------------------------------------------------------------------------------------------

def m1():
    rows = json.load(open(os.path.join(RES, "v13_momentum.json")))["rows"]
    d = {(r["prec"], r["om"], r["coll"], r["rates"]): r for r in rows}
    out, L = {"checks": []}, ["# M1: total momentum and mass change in one SR step (N 32, 1024 replicas, U 0.01)", "",
                              "rms over replicas of the change of sum_y J_x and sum_y M, units eps.  Sampling error of "
                              "an rms about 2.2 %.", ""]
    fits = {}
    for prec in vm.PRECS:  # std/l4 model: rms^2 = p^2 + C omega_-^2, C from std/bgk^2 - proj/bgk^2 = C omega^2
        x = np.array([om for om in vm.OMS])
        y = np.array([d[(prec, om, "std", "bgk")]["rms_dJ"] ** 2 - d[(prec, om, "proj", "bgk")]["rms_dJ"] ** 2
                      for om in vm.OMS])
        fits[prec] = float((x ** 2 @ y) / (x ** 4).sum())
    for q, name in (("rms_dJ", "J_x"), ("rms_dM", "mass")):
        body = []
        for prec in vm.PRECS:
            for om in vm.OMS:
                body.append([prec, om] + [f3(d[(prec, om, c, r)][q]) if (prec, om, c, r) in d else "-" for c, r in CR])
        L += [f"## {name}", ""] + table(["format", "omega"] + [lab(c, r) for c, r in CR], body) + [""]
    chk = []
    for prec in vm.PRECS:
        for om in vm.OMS:
            pb = d[(prec, om, "proj", "bgk")]
            for c, r in [("imx", "bgk"), ("irb", "bgk"), ("imx", "l4"), ("irb", "l4"), ("proj", "l4")]:
                if (prec, om, c, r) not in d:
                    continue
                for q in ("rms_dJ", "rms_dM"):
                    x = d[(prec, om, c, r)][q] / pb[q]
                    chk.append({"P": "P1", "prec": prec, "om": om, "coll": lab(c, r), "q": q, "ratio": x,
                                "ok": within(x, 0.67, 1.5)})
            if (prec, om, "std", "l4") in d:
                omm = 2 - om
                pred = math.sqrt(pb["rms_dJ"] ** 2 + fits[prec] * omm ** 2)
                x = d[(prec, om, "std", "l4")]["rms_dJ"] / pred
                chk.append({"P": "P1", "prec": prec, "om": om, "coll": "std/l4", "q": "rms_dJ vs model", "ratio": x,
                            "pred": pred, "ok": within(x, 0.75, 1.25)})
    out["checks"] = chk
    out["C"] = fits
    nok = sum(c["ok"] for c in chk)
    L += [f"P1: {nok}/{len(chk)} checks pass (ratios to proj/bgk in [0.67, 1.5]; std/l4 within ±25 % of sqrt(p^2 + C "
          f"omega_-^2), C = " + ", ".join(f"{p} {v:.3g}" for p, v in fits.items()) + ").", ""]
    bad = [c for c in chk if not c["ok"]]
    if bad:
        L += ["Failing checks:", ""] + table(["format", "omega", "collision", "quantity", "ratio"],
                                              [[c["prec"], c["om"], c["coll"], c["q"], f3(c["ratio"])] for c in bad])
    stdl4 = [c for c in chk if c["coll"] == "std/l4"]
    L += ["", "std/l4 against the model: " + ", ".join(f"{c['prec']} {c['om']}: {f3(c['ratio'])}" for c in stdl4)]
    write("v13_M1", L)
    return out


# --- runs and predictions ---------------------------------------------------------------------------------------

def load_runs():
    out = []
    with gzip.open(os.path.join(RES, "v13_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            r["b"] = np.array([x for x in r["beta"] if x is not None], float)
            out.append(r)
    return out


def load_pred():
    return {r["key"]: r for r in json.load(open(os.path.join(RES, "v13_pred.json")))}


def pair_key(r):
    """Same point for every collision: format, block, N, omega, rate set."""
    return (r["prec"], r["block"], r["n"], r["om"], r["rates"])


def sr_table(runs, P):
    rng = np.random.default_rng(va.SEED)
    out = []
    for r in runs:
        if r["kind"] != "sr":
            continue
        b = r["b"]
        sd, ci = va.sd_ci(b, rng)
        eps = EPS[r["prec"]]
        p = P.get(r["key"])
        rec = {k: r[k] for k in ("prec", "block", "n", "om", "rates", "coll", "chi", "chi_t", "reps")}
        lost = r["reps"] - len(b)
        rec.update({"sd": sd, "sd95": ci, "lost": int(lost), "mean": float(b.mean()) if len(b) else math.nan,
                    "se": float(b.std(ddof=1) / math.sqrt(len(b))) if len(b) > 2 else math.nan,
                    "kappa_eff": sd ** 2 * r["n"] * r["chi"] / (1.5 * eps),
                    "kappa_eff95": [c ** 2 * r["n"] * r["chi"] / (1.5 * eps) for c in ci],
                    "ghosts": r["ghosts"]})
        if p:
            rec.update({"kappa": float(np.mean(p["kappa"])), "sd_pred": p["beta_sd"], "bias_pred": p["beta_bias"],
                        "ratio": sd / p["beta_sd"]})
            rec["z_bias"] = (rec["mean"] - p["beta_bias"]) / rec["se"]
            rec["in_band"] = bool(within(rec["ratio"], 0.8, 1.25) and lost <= LOST_MAX * r["reps"])
        out.append(rec)
    return out


def m2(sr):
    """Sampled kappa (single steps) per point; P2."""
    idx = {(pair_key(r), r["coll"]): r for r in sr}
    L = ["# M2: sampled kick variance kappa (units eps^2 / N; 512 single SR steps at 0.2, 0.6, 1 decay times, mean)",
         "", "## chi = 0.3 lines (the v12 Lambda = 1/4 comparison)", ""]
    body = []
    for prec in vm.PRECS:
        for om in vm.OMS:
            row = [prec, om]
            n = None
            for c, rt in CR:
                hit = [r for r in sr if r["prec"] == prec and r["om"] == om and r["coll"] == c and r["rates"] == rt
                       and r["block"] == "Mc" and r["chi_t"] == 0.3]
                row.append(f3(hit[0]["kappa"]) if hit else "-")
                n = hit[0]["n"] if hit else n
            body.append(row[:2] + [n] + row[2:])
    L += table(["format", "omega_+", "N"] + [lab(c, r) for c, r in CR], body) + [""]
    chk = []
    for r in sr:
        if "kappa" not in r:
            continue
        pk = pair_key(r)
        if r["coll"] in NEW:
            pr = idx.get((pk, "proj"))
            sb = idx.get(((r["prec"], r["block"], r["n"], r["om"], "bgk"), "std"))
            if pr and r["om"] >= 1.5:
                chk.append({"P": "P2a", "pt": pk, "coll": lab(r["coll"], r["rates"]), "ratio": r["kappa"] / pr["kappa"],
                            "ok": within(r["kappa"] / pr["kappa"], 0.67, 1.5)})
            if sb and r["om"] >= 1.9:
                chk.append({"P": "P2b", "pt": pk, "coll": lab(r["coll"], r["rates"]), "ratio": r["kappa"] / sb["kappa"],
                            "ok": r["kappa"] / sb["kappa"] <= 0.1})
        if r["coll"] == "std" and r["rates"] == "l4":
            bk = (r["prec"], r["block"], r["n"], r["om"], "bgk")
            pl, sb, pb = idx.get((pk, "proj")), idx.get((bk, "std")), idx.get((bk, "proj"))
            if pl and sb and pb:
                pred = pl["kappa"] + (sb["kappa"] - pb["kappa"]) * ((2 - r["om"]) / r["om"]) ** 2
                chk.append({"P": "P2c", "pt": pk, "coll": "std/l4", "ratio": r["kappa"] / pred, "pred": pred,
                            "ok": within(r["kappa"] / pred, 0.67, 1.5)})
    res = {}
    for P, need in (("P2a", 0.9), ("P2b", 1.0), ("P2c", 0.8)):
        for coll in sorted({c["coll"] for c in chk if c["P"] == P}):
            cs = [c for c in chk if c["P"] == P and c["coll"] == coll]
            frac = sum(c["ok"] for c in cs) / len(cs)
            rr = [c["ratio"] for c in cs]
            res[f"{P} {coll}"] = {"n": len(cs), "frac": frac, "pass": frac >= need - 1e-12,
                                  "ratio_range": [min(rr), max(rr)]}
    L += ["## P2", "", "P2a: kappa / kappa_proj (same rates) in [0.67, 1.5] at >= 90 % of points, omega >= 1.5; "
          "P2b: kappa / kappa_std/bgk <= 0.1 at every point with omega >= 1.9; P2c: std/l4 against kappa_proj/l4 + D "
          "(omega_-/omega)^2 within [0.67, 1.5] at >= 80 %.", ""]
    L += table(["test", "points", "fraction met", "ratio range", "verdict"],
               [[k, v["n"], f"{v['frac']:.2f}", f"{f3(v['ratio_range'][0])}-{f3(v['ratio_range'][1])}",
                 "pass" if v["pass"] else "fail"] for k, v in res.items()])
    kr = {}
    for c, rt in CR:
        ks = [r["kappa"] for r in sr if r["coll"] == c and r["rates"] == rt and r["om"] >= 1.9 and "kappa" in r]
        if ks:
            kr[lab(c, rt)] = [min(ks), max(ks)]
    L += ["", "kappa range at omega >= 1.9 (all points): " + "; ".join(f"{k} {f3(v[0])}-{f3(v[1])}" for k, v in
                                                                      kr.items())]
    write("v13_M2", L)
    return {"checks": res, "kappa_hi": kr}


def m3(sr):
    """SR runs: the law with the sampled kappa (P3), the slope in omega, Lambda = 1/4 over a decay time (P4)."""
    L = ["# M3: SR runs (64 replicas), sd(beta) against the sampled-kappa prediction", ""]
    body = []
    for r in sorted(sr, key=lambda r: (r["rates"], r["coll"], r["prec"], r["block"], str(r["chi_t"]), r["om"])):
        body.append([lab(r["coll"], r["rates"]), r["prec"], r["block"], r["om"], r["n"], f3(r["chi"]), f3(r["sd"]),
                     f3(r.get("sd_pred", math.nan)), f3(r.get("ratio", math.nan)), r["lost"], f3(r["kappa_eff"]),
                     f3(r.get("kappa", math.nan)), f3(r.get("z_bias", math.nan))])
    L += table(["coll", "format", "block", "omega_+", "N", "chi", "sd", "pred", "ratio", "lost", "kappa_eff",
                "kappa (M2)", "z mean"], body) + [""]
    res = {"P3": {}, "slope": {}, "P4": {}, "ghost": {}}
    for c, rt in CR:
        pts = [r for r in sr if r["coll"] == c and r["rates"] == rt and "in_band" in r]
        if pts:
            k = sum(r["in_band"] for r in pts)
            gm = math.exp(np.mean(np.log([r["ratio"] for r in pts])))
            res["P3"][lab(c, rt)] = {"n": len(pts), "in": k, "pass": k >= 0.8 * len(pts), "gm": gm,
                                     "lost_pts": sum(r["lost"] > 0 for r in pts)}
        lines = []
        for prec in vm.PRECS:
            for blk, lk in (("Mc", "chi_t"), ("Mn", "n")):
                for v in sorted({r[lk] for r in pts if r["block"] == blk and r["prec"] == prec}):
                    ln = [r for r in pts if r["block"] == blk and r["prec"] == prec and r[lk] == v]
                    if len(ln) >= 3:
                        lines.append(ln)
        if lines:
            s = va.pooled_slope(lines, "om")
            res["slope"][lab(c, rt)] = s
    L += ["## P3: sd / predicted sd in [0.8, 1.25] (a point losing > 10 % of replicas fails), >= 80 % per collision", ""]
    L += table(["collision", "points", "in band", "geo-mean ratio", "points with lost replicas", "verdict"],
               [[k, v["n"], v["in"], f3(v["gm"]), v["lost_pts"], "pass" if v["pass"] else "fail"]
                for k, v in res["P3"].items()])
    L += ["", "Pooled d ln kappa_eff / d ln omega over all omega (lines: format x chi or N), 95 %:", ""]
    L += table(["collision", "slope", "95 %", "points", "inside [-0.7, 0.7]"],
               [[k, f3(v["s"]), va.ci(v["s95"]), v["npts"],
                 "yes" if -0.7 <= v["s95"][0] and v["s95"][1] <= 0.7 else "no"] for k, v in res["slope"].items()])
    # P4
    idx = {(pair_key(r), r["coll"]): r for r in sr}
    p4 = [r for r in sr if r["rates"] == "l4" and r["om"] >= 1.9]
    rows4 = []
    for r in sorted(p4, key=lambda r: (r["coll"], r["prec"], r["block"], str(r["chi_t"]), r["om"])):
        sb = idx.get(((r["prec"], r["block"], r["n"], r["om"], "bgk"), "std"))
        same = idx.get(((r["prec"], r["block"], r["n"], r["om"], "bgk"), r["coll"]))
        q = {g["lamt"]: g["rms"][4] for g in r["ghosts"]}
        qb = {g["lamt"]: g["rms"][4] for g in same["ghosts"]} if same else {}
        rec = {"coll": r["coll"], "prec": r["prec"], "block": r["block"], "n": r["n"], "om": r["om"],
               "ratio_std_bgk": r["kappa_eff"] / sb["kappa_eff"] if sb else math.nan,
               "in_band": r.get("in_band"), "lost": r["lost"],
               "q1": q.get(1.0), "q_growth": q.get(1.0) / q.get(0.25) if q.get(0.25) else math.nan,
               "q_ratio_bgk": q.get(1.0) / qb.get(1.0) if qb.get(1.0) else math.nan}
        rows4.append(rec)
    res["P4"]["rows"] = rows4
    for coll in vm.COLLS:
        rs = [x for x in rows4 if x["coll"] == coll]
        if not rs:
            continue
        band = sum(bool(x["in_band"]) for x in rs) / len(rs)
        rat = [x["ratio_std_bgk"] for x in rs]
        if band >= 0.8 and max(rat) <= 0.1:
            v = "advantage holds"
        elif band < 0.6 or max(rat) > 0.2:
            v = "advantage does not hold"
        else:
            v = "inconclusive"
        flag = any(x["lost"] > 0 for x in rs) or any(np.isfinite(x["q_ratio_bgk"]) and x["q_ratio_bgk"] > 10
                                                     for x in rs) or any(np.isfinite(x["q_growth"]) and
                                                                         x["q_growth"] > 2 for x in rs)
        qr = [x["q_ratio_bgk"] for x in rs if np.isfinite(x["q_ratio_bgk"])]
        res["P4"][coll] = {"band_frac": band, "kappa_eff_ratio_range": [min(rat), max(rat)], "verdict": v,
                           "goes_wrong_flag": bool(flag), "q_ratio_range": [min(qr), max(qr)] if qr else None,
                           "q_ratio_in_0.5_2": sum(0.5 <= x <= 2 for x in qr), "n": len(rs)}
    L += ["", "## P4: Lambda = 1/4 over a decay time (omega_+ >= 1.9)", "",
          "kappa_eff ratio = kappa_eff(coll/l4) / kappa_eff(std/bgk) at the same point; q_x: rms of the q_x moment of "
          "(SR - fp64 companion) at 1 decay time (units eps), its growth from 0.25 to 1 decay time and its ratio to "
          "the same collision with bgk rates.", ""]
    L += table(["collision", "format", "block", "N", "omega_+", "in band", "lost", "kappa_eff / std-bgk", "q_x(1)",
                "q growth", "q l4 / bgk"],
               [[x["coll"], x["prec"], x["block"], x["n"], x["om"], x["in_band"], x["lost"], f3(x["ratio_std_bgk"]),
                 f3(x["q1"]), f3(x["q_growth"]), f3(x["q_ratio_bgk"])] for x in rows4])
    L += ["", "Per collision:", ""]
    L += table(["collision", "points", "band fraction", "kappa_eff ratio range", "q l4/bgk range",
                "q ratio in [0.5, 2]", "flag", "verdict"],
               [[c, v["n"], f"{v['band_frac']:.2f}", va.ci(v["kappa_eff_ratio_range"]),
                 va.ci(v["q_ratio_range"]) if v["q_ratio_range"] else "-", v["q_ratio_in_0.5_2"],
                 "yes" if v["goes_wrong_flag"] else "no", v["verdict"]]
                for c, v in res["P4"].items() if c != "rows"])
    # ghost moments for every collision at chi 0.3, 1 decay time (descriptive)
    names = ["rho", "e", "eps", "j_x", "q_x", "j_y", "q_y", "p_xx", "p_xy"]
    gb = []
    for r in sorted(sr, key=lambda r: (r["prec"], r["om"], r["rates"], r["coll"])):
        if r["block"] == "Mc" and r["chi_t"] == 0.3 and r["om"] >= 1.5:
            g = [x for x in r["ghosts"] if x["lamt"] == 1.0]
            if g:
                gb.append([r["prec"], r["om"], lab(r["coll"], r["rates"])] + [f3(v) for v in g[0]["rms"]])
    L += ["", "## Moments of (SR - fp64 companion) at 1 decay time, chi = 0.3, rms (units eps)", ""]
    L += table(["format", "omega_+", "collision"] + names, gb)
    write("v13_M3", L)
    return res


def m4(runs, P):
    rz = [r for r in runs if r["kind"] == "rz"]
    rec = []
    for r in rz:
        b = [x for x in r["beta_1"] if x is not None]
        p = P.get(r["key"], {})
        rec.append({"prec": r["prec"], "om": r["om"], "coll": r["coll"], "rates": r["rates"], "n": r["n"],
                    "chi": r["chi"], "c": float(np.mean(b)) * r["chi"], "c_pred": p.get("c", math.nan),
                    "lost": r["reps"] - len(b)})
    d = {(x["prec"], x["om"], x["coll"], x["rates"]): x for x in rec}
    L = ["# M4: RZ, c = mean(beta_1) chi (first passage; fp32 chi = 300, 4 replicas; fp16 / bf16 N = 12, 8 replicas)",
         "", "Measured c, single-step sampled c in parentheses.", ""]
    body = []
    for prec in ("fp32", "fp16", "bf16"):
        for om in vm.OMS:
            row = [prec, om]
            for c, rt in CR:
                x = d.get((prec, om, c, rt))
                row.append(f"{x['c']:.3g} ({x['c_pred']:.3g})" if x else "-")
            body.append(row)
    L += table(["format", "omega_+"] + [lab(c, r) for c, r in CR], body) + [""]
    chk = []
    for prec in ("fp32", "fp16", "bf16"):
        for c in NEW:
            for rt in vm.RATES:
                for om in vm.OMS:
                    x, pr = d.get((prec, om, c, rt)), d.get((prec, om, "proj", rt))
                    if x and pr:
                        chk.append({"P": "P5a", "prec": prec, "coll": lab(c, rt), "om": om, "ratio": x["c"] / pr["c"],
                                    "ok": within(x["c"] / pr["c"], 0.67, 1.5)})
                lo, hi = d.get((prec, 0.6, c, rt)), d.get((prec, 1.98, c, rt))
                if lo and hi:
                    chk.append({"P": "P5b", "prec": prec, "coll": lab(c, rt), "om": "1.98/0.6", "ratio": hi["c"] / lo["c"],
                                "ok": within(hi["c"] / lo["c"], 0.67, 1.5)})
        for om in vm.OMS:
            x = d.get((prec, om, "std", "l4"))
            if not x:
                continue
            omm = 2 - om
            if prec == "fp32":
                pred, tol = 0.76 + 6.5 * omm, 0.2
            else:
                pl, sb, pb = d.get((prec, om, "proj", "l4")), d.get((prec, om, "std", "bgk")), d.get((prec, om, "proj",
                                                                                                         "bgk"))
                pred, tol = pl["c"] + (sb["c"] - pb["c"]) * omm / om, 0.25
            chk.append({"P": "P5c", "prec": prec, "coll": "std/l4", "om": om, "ratio": x["c"] / pred, "pred": pred,
                        "ok": within(x["c"] / pred, 1 - tol, 1 + tol)})
    res = {}
    for P in ("P5a", "P5b", "P5c"):
        for coll in sorted({c["coll"] for c in chk if c["P"] == P}):
            cs = [c for c in chk if c["P"] == P and c["coll"] == coll]
            rr = [c["ratio"] for c in cs]
            res[f"{P} {coll}"] = {"n": len(cs), "ok": sum(c["ok"] for c in cs), "ratio_range": [min(rr), max(rr)]}
    L += ["## P5", "", "P5a: c / c_proj (same rates, format, omega) in [0.67, 1.5]; P5b: c(1.98) / c(0.6) in [0.67, "
          "1.5]; P5c: std/l4 against 0.76 + 6.5 omega_- (fp32, ±20 %) or c_proj/l4 + (c_std/bgk - c_proj/bgk) "
          "omega_-/omega (16-bit, ±25 %).", ""]
    L += table(["test", "checks", "met", "ratio range"],
               [[k, v["n"], v["ok"], f"{f3(v['ratio_range'][0])}-{f3(v['ratio_range'][1])}"] for k, v in res.items()])
    bad = [c for c in chk if not c["ok"]]
    if bad:
        L += ["", "Failing checks:", ""] + table(["test", "format", "collision", "omega", "ratio"],
                                                  [[c["P"], c["prec"], c["coll"], c["om"], f3(c["ratio"])] for c in bad])
    lost = [x for x in rec if x["lost"] > 0]
    L += ["", f"Replicas lost in RZ runs: {sum(x['lost'] for x in lost)} at {len(lost)} points."]
    write("v13_M4", L)
    return {"checks": res, "rows": rec}


def m3g():
    """Non-equilibrium odd content q + j of (SR - companion) (``v13_mrt.py ghost``), with the registered P4 flags
    applied to it in place of the q_x rms (which is the hydrodynamic amplitude error)."""
    path = os.path.join(RES, "v13_ghost.jsonl.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    g = {}
    for r in rows:
        gg = {x["lamt"]: x for x in r["ghost"]}
        g[(r["prec"], r["block"], r["n"], r["om"], r["coll"], r["rates"])] = gg
    pts = sorted({k[:4] for k in g})
    L = ["# M3 ghost: non-equilibrium q + j of (SR - fp64 companion), omega_+ >= 1.9 (N = 64 lines not run)", "",
         "rms over replicas and nodes of (q_x + j_x) at 1 decay time, units eps (q_eq = -j in the Lallemand-Luo basis).",
         ""]
    L += table(["format", "block", "N", "omega_+"] + [lab(c, r) for c, r in CR],
               [[p[0], p[1], p[2], p[3]] + [f3(g[p + cr][1.0]["gx"]) for cr in CR] for p in pts])
    summ, rec = [], {}
    for c, r in CR:
        g1 = [g[p + (c, r)][1.0]["gx"] for p in pts]
        gr = [g[p + (c, r)][1.0]["gx"] / g[p + (c, r)][0.25]["gx"] for p in pts]
        nf = sum(g[p + (c, r)][t]["nonfinite"] for p in pts for t in vm.GHOST_LT)
        row = {"gx1": [min(g1), max(g1)], "growth": [min(gr), max(gr)], "nonfinite": nf}
        if r == "l4":
            q = [g[p + (c, r)][1.0]["gx"] / g[p + (c, "bgk")][1.0]["gx"] for p in pts]
            row["l4_bgk"] = [min(q), max(q)]
            row["in_band"] = sum(within(x, 0.5, 2.0) for x in q)
            row["flag"] = bool(nf or max(q) > 10 or max(gr) > 2)
        rec[lab(c, r)] = row
        summ.append([lab(c, r), len(pts), f"{f3(min(g1))}-{f3(max(g1))}", f"{f3(min(gr))}-{f3(max(gr))}",
                     f"{f3(row['l4_bgk'][0])}-{f3(row['l4_bgk'][1])}" if "l4_bgk" in row else "-",
                     f"{row['in_band']}" if "in_band" in row else "-", nf,
                     ("yes" if row["flag"] else "no") if "flag" in row else "-"])
    L += ["", "Per collision: range of (q + j)_x at 1 decay time, its growth from 0.25 to 1 decay time, ratio l4/bgk "
          "(registered band [0.5, 2]; flag: non-finite value, ratio > 10, or growth > 2x).", ""]
    L += table(["collision", "points", "(q+j)_x at 1", "growth", "l4 / bgk", "in [0.5, 2]", "non-finite", "flag"], summ)
    write("v13_M3_ghost", L)
    return rec


M5_CR = [(c, r) for c, r in vm.M5_COLLS]


def _gz(name):
    path = os.path.join(RES, name + ".jsonl.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def _bstats(b, bias, pred):
    v = np.array([x for x in b if x is not None], float)
    n = len(v)
    if n < 3:
        return {"valid": n, "lost": len(b) - n}
    sd = float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    return {"valid": n, "lost": len(b) - n, "mean": float(v.mean()), "se": se, "sd": sd, "ratio": sd / pred,
            "z": (float(v.mean()) - bias) / se, "in_band": bool(0.8 <= sd / pred <= 1.25 and (len(b) - n) <= 0.1 * len(b))}


def _walk(t, v):
    t, v = np.array(t, float), np.array([np.nan if x is None else x for x in v], float)
    s = (t > 1) & np.isfinite(v)
    D = float((v[s] * t[s]).sum() / (t[s] ** 2).sum())
    te = t[s][-1]
    ih = int(np.argmin(np.abs(t - te / 2)))
    return {"D": D, "v1": float(v[1]), "lin": float(v[s][-1] / v[ih])}


def m5a():
    runs = _gz("v13_m5")
    if runs is None:
        return None
    pred = {p["key"]: p for p in _gz("v13_m5_pred")}
    wp2 = {r["key"]: r for r in _gz("sr_law_runs") if r["set"] == "WP2"}
    wpt = {(p["prec"], p["n"], p["r"]): p for p in json.load(open(os.path.join(RES, "sr_law_wp2.json")))["points"]}
    mom = {(r["prec"], r["om"], r["coll"], r["rates"]): r["rms_dJ"]
           for r in json.load(open(os.path.join(RES, "v13_momentum.json")))["rows"]}
    rows = {}
    for r in runs:
        base = {k: r[k] for k in ("set", "prec", "chi0", "n", "nu", "U", "r", "reps", "rounding", "variant")}
        w = wp2.get(vm.sl.jkey(base))
        p = pred[vm.sl.jkey(dict(base, reps=1, m5=1, coll=r["coll"], rates=r["rates"]))]  # predictions: 1 replica
        x = {"prec": r["prec"], "r": r["r"], "chi0": r["chi0"], "n": r["n"], "om": r["omega_hat"],
             "coll": r["coll"], "rates": r["rates"], "reps": r["reps"], "nonfinite": r["nonfinite"],
             "sd_pred": p["beta_sd"], "bias": p["beta_bias"], "kappa": float(np.mean(p["kappa"])),
             "sin": _bstats(r["beta"], p["beta_bias"], p["beta_sd"]),
             "mod": _bstats(r["beta_mod"], p["beta_bias"], p["beta_sd"]),
             "wx": _walk(r["k0_t"], r["k0_var_x"]), "wy": _walk(r["k0_t"], r["k0_var_y"])}
        if r["coll"] == "std" and r["rates"] == "bgk":
            x["repro"] = w is not None and w["beta"] == r["beta"]
            wp = wpt.get((r["prec"], r["n"], r["r"]))
            x["sd_pred_wp2"] = wp["sd_pred"] if wp else None
        rows[(r["prec"], r["r"], r["chi0"], r["n"], r["coll"], r["rates"])] = x
    pts = sorted({k[:4] for k in rows}, key=lambda k: (k[0], -k[1], k[2], k[3]))
    cells = [("bf16", 20.48), ("bf16", 2.56), ("fp16", 20.48)]
    L = ["# M5: the WP2 corner (omega >= 1.7, chi <= 0.1), four collisions", "",
         "sd ratio = sd(beta) / sampled-kappa prediction (sin: the WP2 estimator; mod: modulus of the Fourier "
         "coefficient); z = (mean beta - predicted bias) / se; lost = replicas with beta undefined; D_y, D_x = per-step "
         "growth of the variance over replicas of the k = 0 momentum of (SR - companion), eps^2.", ""]
    head = ["format", "r", "chi", "N", "omega", "collision", "reps", "lost sin/mod", "sd ratio sin", "sd ratio mod",
            "mean beta sin (se)", "z sin", "mean beta mod (se)", "z mod", "D_y", "D_x", "var lin"]
    tb = []
    for pt in pts:
        for c, ra in M5_CR:
            x = rows[pt + (c, ra)]
            s, m = x["sin"], x["mod"]
            tb.append([pt[0], pt[1], pt[2], pt[3], f3(x["om"]), lab(c, ra), x["reps"], f"{s['lost']}/{m['lost']}",
                       f3(s.get("ratio", math.nan)), f3(m.get("ratio", math.nan)),
                       f"{f3(s.get('mean', math.nan))} ({f3(s.get('se', math.nan))})", f3(s.get("z", math.nan)),
                       f"{f3(m.get('mean', math.nan))} ({f3(m.get('se', math.nan))})", f3(m.get("z", math.nan)),
                       f3(x["wy"]["D"]), f3(x["wx"]["D"]), f3(x["wy"]["lin"])])
    L += table(head, tb)
    res = {"Q1": {}, "Q2": {}, "Q3": {}, "Q4": {}, "Q5": {}, "F": {}}
    rp = [rows[pt + ("std", "bgk")].get("repro") for pt in pts]
    res["Q1"] = {"points": len(rp), "reproduced": sum(bool(x) for x in rp)}
    cell = [pt for pt in pts if (pt[0], pt[1]) == cells[0]]

    def nearest(om):
        return min(vm.OMS, key=lambda o: abs(o - om))
    q2 = []
    for c, ra in M5_CR[1:]:
        for pt in cell:
            x, s0 = rows[pt + (c, ra)], rows[pt + ("std", "bgk")]
            o = nearest(x["om"])
            pr = (mom[(pt[0], o, c, ra)] / mom[(pt[0], o, "std", "bgk")]) ** 2
            for comp in ("wx", "wy"):
                q = x[comp]["D"] / s0[comp]["D"]
                q2.append({"coll": lab(c, ra), "pt": pt, "comp": comp, "ratio": q, "pred": pr,
                           "ok": bool(pr / 3 <= q <= 3 * pr)})
    lin = [rows[pt + ("std", "bgk")][comp]["lin"] for pt in cell for comp in ("wx", "wy")]
    res["Q2"] = {"std_lin": [min(lin), max(lin)], "std_lin_ok": sum(1.6 <= v <= 2.5 for v in lin), "n_lin": len(lin),
                 "rows": q2}
    for c, ra in M5_CR:
        xs = [rows[pt + (c, ra)] for pt in cell]
        for est in ("sin", "mod"):
            res["Q3"][f"{lab(c, ra)}|{est}"] = {
                "in_band": sum(x[est].get("in_band", False) for x in xs),
                "z3": sum(abs(x[est].get("z", math.inf)) <= 3 for x in xs),
                "lost": sum(x[est]["lost"] for x in xs), "points": len(xs),
                "ratio": [min(x[est].get("ratio", math.nan) for x in xs), max(x[est].get("ratio", math.nan) for x in xs)],
                "mean": [min(x[est].get("mean", math.nan) for x in xs), max(x[est].get("mean", math.nan) for x in xs)]}
    for cl in cells[1:]:
        cp = [pt for pt in pts if (pt[0], pt[1]) == cl]
        for c, ra in M5_CR:
            for est in ("sin", "mod"):
                xs = [rows[pt + (c, ra)][est] for pt in cp]
                res["Q5"][f"{cl[0]} r{cl[1]}|{lab(c, ra)}|{est}"] = {"in_band": sum(x.get("in_band", False) for x in xs),
                                                                    "points": len(xs), "lost": sum(x["lost"] for x in xs)}
    L += ["", "## Verdicts (cell: BF16 r 20.48, 12 points)", "",
          f"Q1 std reproduces WP2 beta: {res['Q1']['reproduced']} / {res['Q1']['points']} points.", "",
          f"Q2 std k = 0 variance var(t_end)/var(t_end/2): {f3(res['Q2']['std_lin'][0])}-{f3(res['Q2']['std_lin'][1])} "
          f"({res['Q2']['std_lin_ok']} / {res['Q2']['n_lin']} in [1.6, 2.5]).", ""]
    tq = []
    for c, ra in M5_CR[1:]:
        for comp in ("wx", "wy"):
            qq = [q for q in q2 if q["coll"] == lab(c, ra) and q["comp"] == comp]
            tq.append([lab(c, ra), comp[1], f"{f3(min(q['ratio'] for q in qq))}-{f3(max(q['ratio'] for q in qq))}",
                       f"{f3(min(q['pred'] for q in qq))}-{f3(max(q['pred'] for q in qq))}",
                       f"{sum(q['ok'] for q in qq)} / {len(qq)}"])
    L += table(["collision", "component", "D / D(std)", "predicted (M1 dJ ratio)^2", "within x3"], tq)
    L += [""]
    tq = []
    for c, ra in M5_CR:
        for est in ("sin", "mod"):
            q = res["Q3"][f"{lab(c, ra)}|{est}"]
            tq.append([lab(c, ra), est, f"{q['in_band']} / {q['points']}", f"{q['z3']} / {q['points']}", q["lost"],
                       f"{f3(q['ratio'][0])}-{f3(q['ratio'][1])}", f"{f3(q['mean'][0])}-{f3(q['mean'][1])}"])
    L += table(["collision", "estimator", "sd ratio in band", "|z| <= 3", "lost replicas", "sd ratio range",
                "mean beta range"], tq)
    L += ["", "## Contrasts", ""]
    L += table(["cell", "collision", "estimator", "in band", "lost"],
               [[k.split("|")[0], k.split("|")[1], k.split("|")[2], f"{v['in_band']} / {v['points']}", v["lost"]]
                for k, v in res["Q5"].items()])
    # post hoc: rms phase shift of the wave implied by the measured k = 0 walk, theta = k * rms(int du_y dt),
    # du_y = eps dJ_y / (36 N) (column-mean velocity), Var(int) = sum over increments dv(s) (T - s)^2
    th = []
    for r in runs:
        t = np.array(r["k0_t"], float)
        v = np.array([np.nan if x is None else x for x in r["k0_var_y"]], float)
        T = t[-1]
        vy = float(np.nansum(np.diff(v) * (T - t[1:]) ** 2) + v[0] * T**2)
        theta = 2 * math.pi / r["n"] * EPS[r["prec"]] * math.sqrt(max(vy, 0.0)) / (36 * r["n"])
        b = [x for x in r["beta"] if x is not None]
        bm = [x for x in r["beta_mod"] if x is not None]
        th.append((theta, float(np.mean(b) - np.mean(bm)), sum(x is None for x in r["beta"]), lab(r["coll"], r["rates"])))
    edges = (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0, 10.0)
    tb = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = [x for x in th if lo <= x[0] < hi]
        if s:
            tb.append([f"[{lo}, {hi})", len(s), f3(np.mean([x[1] for x in s])), f3(max(x[1] for x in s)),
                       sum(x[2] for x in s), ", ".join(sorted({x[3] for x in s}))])
    L += ["", "## Post hoc: phase shift from the k = 0 walk (all 112 runs)", "",
          "theta = k rms(integral of the column-mean u_y of (SR - companion)), from the measured var J_y(t); excess = "
          "mean beta (sin) - mean beta (modulus).", ""]
    L += table(["theta (rad)", "runs", "mean excess", "max excess", "lost (sin)", "collisions"], tb)
    res["theta"] = [{"theta": x[0], "excess": x[1], "lost": x[2], "coll": x[3]} for x in th]
    write("v13_M5", L)
    res["rows"] = [{"pt": list(k), **v} for k, v in rows.items()]
    return res


def analyse():
    out = {"M1": m1(), "M3_ghost": m3g(), "M5": m5a()}
    runs, P = load_runs(), load_pred()
    sr = sr_table(runs, P)
    out["M2"] = m2(sr)
    out["M3"] = m3(sr)
    out["M4"] = m4(runs, P)
    with open(os.path.join(RES, "v13.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("written results/v13_M1..M4.md, v13.json")
