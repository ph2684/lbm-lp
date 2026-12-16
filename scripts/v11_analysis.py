"""Analysis and figures of ``scripts/v11_controls.py`` (tests K1-K7; registered in notes/v11-controls-prereg.md).

    uv run python scripts/v11_controls.py analyse --test K1          # -> results/v11_K1.{md,json}
    uv run --with matplotlib python scripts/v11_controls.py figure --test K1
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
import ftcs_fine as ff  # noqa: E402
import v11_controls as vc  # noqa: E402

RES = vc.RES
SEED = 20261114
NBOOT = 500
GRID_LO, GRID_HI = math.exp(ff._X0[0]), math.exp(ff._X0[-1])
LOST_MAX = 0.10  # a point that lost more than 10 % of its replicas fails every sd criterion (registered)


def runs(test=None):
    out = []
    p = os.path.join(RES, "v11_runs.jsonl.gz")
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if test is None or r["test"] == test:
                r["b"] = np.array([x for x in r["beta"] if x is not None], float)
                r["bl"] = np.array([x for x in r.get("beta_lin", []) if x is not None], float)
                out.append(r)
    return out


def preds(test):
    p = os.path.join(RES, f"v11_pred_{test}.json")
    return {r["key"]: r for r in json.load(open(p))} if os.path.exists(p) else {}


def pkey(r):
    if r.get("test") == "K5":
        r = dict(r, reps=0)
    return vc.jkey({k: v for k, v in r.items() if k in ("test", "kind", "rounding", "prec", "scheme", "n", "U", "reps",
                                                        "om", "om_m", "coll", "block", "chi_t", "d", "d_t", "nu",
                                                        "kn_t")})


def sd_ci(b, rng, nb=1000):
    if len(b) < 3:
        return math.nan, [math.nan, math.nan]
    idx = rng.integers(0, len(b), (nb, len(b)))
    s = b[idx].std(axis=1, ddof=1)
    return float(b.std(ddof=1)), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def sr_rows(test, ptest=None):
    rng = np.random.default_rng(SEED)
    P = preds(ptest or test)
    out = []
    for r in runs(test):
        if r["kind"] != "sr":
            continue
        b = r["b"]
        sd, ci = sd_ci(b, rng)
        eps = vc.EPS[r["prec"]]
        rec = {k: r.get(k) for k in ("test", "block", "prec", "scheme", "coll", "n", "om", "om_m", "d", "d_t", "nu", "U",
                                     "chi_t", "reps")}
        lost = r["reps"] - len(b)
        rec.update({"chi": r["chi"], "mean": float(b.mean()), "se": float(b.std(ddof=1) / math.sqrt(len(b))),
                    "sd": sd, "sd95": ci, "nfin": int(len(b)), "lost": int(lost),
                    "sd_lin": float(r["bl"].std(ddof=1)) if len(r["bl"]) > 2 else math.nan,
                    "mean_lin": float(r["bl"].mean()) if len(r["bl"]) else math.nan,
                    "kappa_eff": sd**2 * r["n"] * r["chi"] / (1.5 * eps),
                    "kappa_eff95": [c**2 * r["n"] * r["chi"] / (1.5 * eps) for c in ci]})
        p = P.get(pkey(r))
        if p:
            rec.update({"sd_pred": p["beta_sd"], "bias_pred": p["beta_bias"], "kappa_pred": p["kappa"],
                        "ratio": sd / p["beta_sd"], "z_bias": (rec["mean"] - p["beta_bias"]) / rec["se"]})
            rec["in_band"] = bool(0.8 <= rec["ratio"] <= 1.25 and lost <= LOST_MAX * r["reps"])
        out.append(rec)
    return out


def slope(pts, xkey, key="kappa_eff", nb=1000, rng=None):
    """OLS slope of ln kappa on ln x with a bootstrap from the per-point sd intervals (lognormal), as
    ``counterexamples_analysis.kappa_slope``."""
    pts = [p for p in pts if np.isfinite(p[key]) and p[key] > 0]
    if len(pts) < 3:
        return {"s": math.nan, "s95": [math.nan, math.nan], "npts": len(pts)}
    x = np.log([p[xkey] for p in pts])
    y = np.log([p[key] for p in pts])
    s = float(np.polyfit(x, y, 1)[0])
    sig = np.array([(math.log(p["kappa_eff95"][1]) - math.log(p["kappa_eff95"][0])) / 3.92 for p in pts])
    rng = rng or np.random.default_rng(SEED)
    ss = [np.polyfit(x, y + sig * rng.standard_normal(len(y)), 1)[0] for _ in range(nb)]
    return {"s": s, "s95": ff.pct(ss, 2.5, 97.5), "npts": len(pts)}


def pooled_slope(lines, xkey, nb=1000):
    """Pooled slope over lines (each line: its own intercept), bootstrap from per-point intervals."""
    xs, ys, gs, sg = [], [], [], []
    for gi, pts in enumerate(lines):
        for p in pts:
            if np.isfinite(p["kappa_eff"]) and p["kappa_eff"] > 0:
                xs.append(math.log(p[xkey]))
                ys.append(math.log(p["kappa_eff"]))
                gs.append(gi)
                sg.append((math.log(p["kappa_eff95"][1]) - math.log(p["kappa_eff95"][0])) / 3.92)
    xs, ys, gs, sg = map(np.array, (xs, ys, gs, sg))

    def fit(y):
        xc, yc = xs.copy(), y.copy()
        for g in np.unique(gs):
            m = gs == g
            xc[m] -= xs[m].mean()
            yc[m] -= y[m].mean()
        return float((xc @ yc) / (xc @ xc))
    rng = np.random.default_rng(SEED)
    s = fit(ys)
    ss = [fit(ys + sg * rng.standard_normal(len(ys))) for _ in range(nb)]
    return {"s": s, "s95": ff.pct(ss, 2.5, 97.5), "npts": int(len(xs))}


def f3(x):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.3g}"


def ci(v):
    return f"{f3(v[0])}-{f3(v[1])}"


def write(name, res, lines):
    json.dump(res, open(os.path.join(RES, f"v11_{name}.json"), "w", encoding="utf-8"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(RES, f"v11_{name}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# --- RtN thresholds ---------------------------------------------------------------------------------------------

def rtn_groups(test, keys=("block", "prec", "scheme", "coll", "om")):
    rng = np.random.default_rng(SEED)
    G = {}
    for r in runs(test):
        if r["kind"] != "rtn" or len(r["b"]) == 0:
            continue
        G.setdefault(tuple(r.get(k) for k in keys), []).append(
            {"chi": r["chi"], "beta": float(r["b"].mean()), "reps": r["b"], "n": r["n"]})
    out = []
    for gk, rs in sorted(G.items(), key=str):
        rs.sort(key=lambda x: x["chi"])
        c, br, bp = ff.chi50(rs, NBOOT, rng)
        if c["flag"] == "ok" and c["chi50"] <= GRID_LO * 1.001:
            c = {**c, "flag": f"<={GRID_LO:.3g}"}
        elif c["flag"] == "ok" and c["chi50"] >= GRID_HI / 1.001:
            c = {**c, "flag": f">={GRID_HI:.3g}"}
        if c["flag"] == ">max":
            c["flag"] = f">{rs[-1]['chi']:.3g}"
        elif c["flag"] == "<min":
            c["flag"] = f"<{rs[0]['chi']:.3g}"
        out.append({**dict(zip(keys, gk)), "nruns": len(rs), "chirange": [rs[0]["chi"], rs[-1]["chi"]], **c,
                    "boot": [float(x) for x in br]})
    return out


def chi50_txt(r):
    return (f"{f3(r['chi50'])} (run {ci(r['run95'])}; rep {ci(r['rep95']) if r.get('rep95') else '-'})"
            if r["flag"] == "ok" else r["flag"])


def ratio_ci(a, b):
    if a["flag"] != "ok" or b["flag"] != "ok":
        return {"ratio": math.nan, "r95": [math.nan, math.nan]}
    ra = np.array(a["boot"]) / np.array(b["boot"])
    return {"ratio": a["chi50"] / b["chi50"], "r95": ff.pct(ra, 2.5, 97.5)}


# --- K1 -----------------------------------------------------------------------------------------------------------

def analyse_K1():
    res, L = {}, ["# K1: momentum-conserving collisions (scripts/v11_controls.py; notes/v11-controls-prereg.md)", ""]
    rows = sr_rows("K1")
    res["sr"] = rows
    bgk = [r for r in rows if r["block"] in ("K1c", "K1n")]
    L += ["## SR, BGK: kappa_eff per point", "",
          "| coll | prec | block | omega | N | chi | sd | sd 95 | pred | ratio | lost | kappa_eff | kappa_pred(0.6) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(bgk, key=lambda r: (r["coll"], r["prec"], r["block"], str(r["chi_t"]) if r["block"] == "K1c"
                                        else r["n"], r["om"])):
        L.append(f"| {r['coll']} | {r['prec']} | {r['block']} | {r['om']} | {r['n']} | {f3(r['chi'])} | {f3(r['sd'])} "
                 f"| {ci(r['sd95'])} | {f3(r.get('sd_pred'))} | {f3(r.get('ratio'))} | {r['lost']} | "
                 f"{f3(r['kappa_eff'])} | {f3(r['kappa_pred'][1]) if r.get('kappa_pred') else '-'} |")
    L += ["", "## K1-SR-1: the law with the sampled kick, per collision", "",
          "| coll | points | in 0.8-1.25 (lost <= 10 %) | fraction | gm ratio | verdict (>= 80 %) |", "|---|---|---|---|---|---|"]
    res["sr1"] = {}
    for coll in vc.COLLS:
        pts = [r for r in rows if r["coll"] == coll and "ratio" in r]
        k = sum(r["in_band"] for r in pts)
        gm = float(np.exp(np.mean(np.log([r["ratio"] for r in pts])))) if pts else math.nan
        fr = k / len(pts) if pts else math.nan
        res["sr1"][coll] = {"n": len(pts), "in": k, "frac": fr, "gm": gm}
        L.append(f"| {coll} | {len(pts)} | {k} | {fr:.2f} | {gm:.3f} | {'pass' if fr >= 0.8 else 'fail'} |")
    # K1-SR-2: slopes of kappa_eff in omega
    L += ["", "## K1-SR-2: d ln kappa_eff / d ln omega (BGK) and kappa_eff(1.98) / kappa_eff(0.6)", "",
          "| coll | prec | line | slope | 95 % | ratio 1.98 / 0.6 | in [0.5, 2] |", "|---|---|---|---|---|---|---|"]
    res["sr2"] = {}
    for coll in vc.COLLS:
        for prec in vc.PRECS:
            lines, okl, tot = [], 0, 0
            for blk, lk in (("K1c", "chi_t"), ("K1n", "n")):
                for lv in sorted({r[lk] for r in bgk if r["block"] == blk}):
                    pts = [r for r in bgk if r["coll"] == coll and r["prec"] == prec and r["block"] == blk and
                           r[lk] == lv]
                    if len(pts) < 3:
                        continue
                    lines.append(pts)
                    s = slope(pts, "om")
                    d = {r["om"]: r["kappa_eff"] for r in pts}
                    rr = d[1.98] / d[0.6] if 1.98 in d and 0.6 in d else math.nan
                    if np.isfinite(rr):
                        tot += 1
                        okl += 0.5 <= rr <= 2
                    L.append(f"| {coll} | {prec} | {blk} {lk}={lv} | {s['s']:.2f} | {ci(s['s95'])} | {f3(rr)} | "
                             f"{'yes' if 0.5 <= rr <= 2 else ('-' if not np.isfinite(rr) else 'no')} |")
            ps = pooled_slope(lines, "om")
            res["sr2"][f"{coll}|{prec}"] = {**ps, "lines_ratio_ok": okl, "lines_ratio_n": tot}
            L.append(f"| **{coll}** | **{prec}** | pooled ({ps['npts']} pts) | **{ps['s']:.2f}** | {ci(ps['s95'])} | "
                     f"lines in [0.5, 2]: {okl}/{tot} | |")
    # pooled over formats per collision (the registered statistic: pooled per collision and format; also both)
    L += ["", "## K1-TRT: kappa_eff ∝ omega_+^a omega_-^b (chi = 0.3)", "",
          "| coll | prec | a | b | points |", "|---|---|---|---|---|"]
    res["trt"] = {}
    trt = [r for r in rows if r["block"] == "K1t"]
    for coll in vc.COLLS:
        for prec in vc.PRECS + ("both",):
            pts = [r for r in trt if r["coll"] == coll and (prec == "both" or r["prec"] == prec)
                   and np.isfinite(r["kappa_eff"]) and r["kappa_eff"] > 0]
            if len(pts) < 4:
                continue
            X = np.column_stack([np.ones(len(pts)), np.log([r["om"] for r in pts]), np.log([r["om_m"] for r in pts])]
                                + ([np.array([r["prec"] == "bf16" for r in pts], float)] if prec == "both" else []))
            y = np.log([r["kappa_eff"] for r in pts])
            sig = np.array([(math.log(r["kappa_eff95"][1]) - math.log(r["kappa_eff95"][0])) / 3.92 for r in pts])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            rng = np.random.default_rng(SEED)
            bs = np.array([np.linalg.lstsq(X, y + sig * rng.standard_normal(len(y)), rcond=None)[0] for _ in range(1000)])
            a95, b95 = ff.pct(bs[:, 1], 2.5, 97.5), ff.pct(bs[:, 2], 2.5, 97.5)
            res["trt"][f"{coll}|{prec}"] = {"a": float(beta[1]), "a95": a95, "b": float(beta[2]), "b95": b95,
                                           "n": len(pts)}
            L.append(f"| {coll} | {prec} | {beta[1]:.2f} ({ci(a95)}) | {beta[2]:.2f} ({ci(b95)}) | {len(pts)} |")
    L += ["", "| coll | prec | omega_+ | omega_- | N | kappa_eff | 95 % | ratio |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(trt, key=lambda r: (r["coll"], r["prec"], r["om"], r["om_m"])):
        L.append(f"| {r['coll']} | {r['prec']} | {r['om']} | {r['om_m']} | {r['n']} | {f3(r['kappa_eff'])} | "
                 f"{ci(r['kappa_eff95'])} | {f3(r.get('ratio'))} |")
    # RZ
    rz = [r for r in runs("K1") if r["kind"] == "rz"]
    if rz:
        P = preds("K1rz")
        L += ["", "## K1-RZ: c = beta chi (window fit and first passage), single-step prediction", "",
              "| coll | prec | omega | N | chi | c (window) | c (passage) | c pred | lost |", "|---|---|---|---|---|---|---|---|---|"]
        res["rz"] = []
        for r in sorted(rz, key=lambda r: (r["coll"], r["prec"], r["om"])):
            b1 = np.array([x for x in r.get("beta_1", []) if x is not None], float)
            p = P.get(pkey(r), {})
            rec = {k: r[k] for k in ("coll", "prec", "om", "n", "chi")}
            rec.update({"c": float(r["b"].mean() * r["chi"]), "c1": float(b1.mean() * r["chi"]) if len(b1) else math.nan,
                        "c_pred": p.get("c", math.nan), "lost": r["reps"] - len(r["b"])})
            res["rz"].append(rec)
            L.append(f"| {r['coll']} | {r['prec']} | {r['om']} | {r['n']} | {f3(r['chi'])} | {f3(rec['c'])} | "
                     f"{f3(rec['c1'])} | {f3(rec['c_pred'])} | {rec['lost']} |")
        L += ["", "| coll | prec | c(1.9) / c(0.6), passage | in [0.67, 1.5] |", "|---|---|---|---|"]
        for coll in vc.COLLS:
            for prec in ("fp32",) + vc.PRECS:
                d = {x["om"]: x["c1"] for x in res["rz"] if x["coll"] == coll and x["prec"] == prec}
                if 0.6 in d and 1.9 in d:
                    q = d[1.9] / d[0.6]
                    L.append(f"| {coll} | {prec} | {q:.2f} | {'yes' if 0.67 <= q <= 1.5 else 'no'} |")
    # RtN
    g = rtn_groups("K1")
    if g:
        res["rtn"] = g
        L += ["", "## K1-RtN: chi* per collision (dense N scan, chi in [0.1, 6])", "",
              "| prec | omega | coll | chi* | runs | ratio to std | 95 % | changed (excl. [0.8, 1.25]) |",
              "|---|---|---|---|---|---|---|---|"]
        idx = {(x["prec"], x["om"], x["coll"]): x for x in g}
        for (prec, om, coll), x in sorted(idx.items(), key=str):
            rc = ratio_ci(x, idx[(prec, om, "std")]) if coll != "std" and (prec, om, "std") in idx else None
            ch = "-" if rc is None or not np.isfinite(rc["ratio"]) else \
                ("yes" if rc["r95"][1] < 0.8 or rc["r95"][0] > 1.25 else "no")
            L.append(f"| {prec} | {om} | {coll} | {chi50_txt(x)} | {x['nruns']} | "
                     f"{f3(rc['ratio']) if rc else '-'} | {ci(rc['r95']) if rc else '-'} | {ch} |")
    write("K1", res, L)


# --- K2 -----------------------------------------------------------------------------------------------------------

def analyse_K2():
    rows = sr_rows("K2")
    res, L = {"sr": rows}, ["# K2: finite differences in relaxation form", ""]
    ref = {(r["prec"], r["d_t"], r["chi_t"]): r for r in rows if r["scheme"] == "ftcs_d"}
    L += ["| prec | d | chi | omega | N | sd | pred | ratio | kappa_eff | kappa / kappa_d | omega^2 + [omega != 1] | "
          "within x1.33 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ok = tot = 0
    for r in sorted(rows, key=lambda r: (r["prec"], r["d_t"], r["chi_t"], r.get("om") or 0)):
        if r["scheme"] != "fd_relax":
            continue
        k0 = ref[(r["prec"], r["d_t"], r["chi_t"])]["kappa_eff"]
        q = r["kappa_eff"] / k0
        pr = r["om"] ** 2 + (0.0 if r["om"] == 1.0 else 1.0)
        w = 1 / 1.33 <= q / pr <= 1.33
        r["ratio_d"], r["pred_d"] = q, pr
        tot += 1
        ok += w
        L.append(f"| {r['prec']} | {r['d_t']} | {r['chi_t']} | {r['om']} | {r['n']} | {f3(r['sd'])} | "
                 f"{f3(r.get('sd_pred'))} | {f3(r.get('ratio'))} | {f3(r['kappa_eff'])} | {q:.2f} | {pr:.2f} | "
                 f"{'yes' if w else 'no'} |")
    lines = []
    for key in sorted({(r["prec"], r["d_t"], r["chi_t"]) for r in rows}):
        pts = [r for r in rows if r["scheme"] == "fd_relax" and (r["prec"], r["d_t"], r["chi_t"]) == key and
               r["om"] != 1.0]
        lines.append(pts)
    ps = pooled_slope(lines, "om")
    k = sum(r.get("in_band", False) for r in rows if "ratio" in r)
    n = sum("ratio" in r for r in rows)
    res.update({"within": ok, "tot": tot, "slope": ps, "law_in": k, "law_n": n})
    L += ["", f"K2-1: {ok}/{tot} within a factor 1.33 of omega^2 + [omega != 1] (criterion >= 75 %: "
              f"{'met' if ok >= 0.75 * tot else 'not met'}); pooled slope over omega != 1: {ps['s']:.2f} "
              f"({ci(ps['s95'])}), criterion >= 0.8.", f"Sampled-kick law: {k}/{n} points within 0.8-1.25."]
    write("K2", res, L)


# --- K3 -----------------------------------------------------------------------------------------------------------

def analyse_K3():
    d = json.load(open(os.path.join(RES, "v11_K3_samples.json")))
    res, L = {"rows": []}, ["# K3: the sampled kick decomposed, and the second-moment per-operation count", ""]
    L += ["## (a) J / ghost and group decomposition at 0.6 decay times", "",
          "| prec | eq | N | omega | kappa | J | ghost | cross | J frac | EQ | REL | STO | sum / all |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    jf = []
    for r in d:
        s = [x for x in r["snaps"] if x["lamt"] == 0.6][0]
        jfrac = s["kappa_J"] / s["kappa"]
        sm = (s["kappa_m1"] + s["kappa_m2"] + s["kappa_m4"]) / s["kappa"]
        res["rows"].append({k: r[k] for k in ("prec", "variant", "n", "om")} | {"kappa": s["kappa"], "J_frac": jfrac,
                                                                              "eq": s["kappa_m1"], "rel": s["kappa_m2"],
                                                                              "sto": s["kappa_m4"]})
        if r["n"] >= 32:
            jf.append(jfrac)
        L.append(f"| {r['prec']} | {r['variant']} | {r['n']} | {r['om']} | {s['kappa']:.3f} | {s['kappa_J']:.3f} | "
                 f"{s['kappa_G']:.3f} | {s['kappa_JG']:+.3f} | {jfrac:.3f} | {s['kappa_m1']:.3f} | {s['kappa_m2']:.3f} | "
                 f"{s['kappa_m4']:.3f} | {sm:.3f} |")
    jf = np.array(jf)
    res["J_frac_ge08"] = float(np.mean(jf >= 0.8))
    L += ["", f"K3-a: J fraction >= 0.8 at {np.mean(jf >= 0.8) * 100:.0f} % of the {len(jf)} N >= 32 configurations "
              f"(range {jf.min():.3f}-{jf.max():.3f}); criterion 80 %.", ""]
    # fit kappa = omega^2 kappa_eq + kappa_store per (prec, variant, N)
    L += ["## Fit kappa = omega^2 kappa_eq + kappa_store (0.6 decay times, 8 omegas)", "",
          "| prec | eq | N | kappa_eq | kappa_store | max rel. residual | kappa / omega^2 range |", "|---|---|---|---|---|---|---|"]
    res["fit"] = []
    for prec in vc.PRECS:
        for var in ("horner", "split", "linear"):
            for n in vc.K3_N:
                pts = [x for x in res["rows"] if x["prec"] == prec and x["variant"] == var and x["n"] == n]
                om = np.array([x["om"] for x in pts])
                k = np.array([x["kappa"] for x in pts])
                X = np.column_stack([om**2, np.ones_like(om)])
                (ke, ks), *_ = np.linalg.lstsq(X, k, rcond=None)
                resid = float(np.max(np.abs(X @ [ke, ks] / k - 1)))
                rr = k / om**2
                res["fit"].append({"prec": prec, "variant": var, "n": n, "kappa_eq": float(ke), "kappa_store": float(ks),
                                   "resid": resid, "k_om2": [float(rr.min()), float(rr.max())]})
                L.append(f"| {prec} | {var} | {n} | {ke:.3f} | {ks:.3f} | {resid:.3f} | {rr.min():.2f}-{rr.max():.2f} |")
    # count
    L += ["", "## (b) Second-moment count against the sampled kappa", "",
          "| prec | eq | N | omega | decay t | sampled | count exact-p | a priori (reg.) | a priori (corr.) | a priori f=0 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    cr = []
    for r in d:
        for s in r["snaps"]:
            if "count_apriori" not in s:
                continue
            cr.append({"prec": r["prec"], "variant": r["variant"], "n": r["n"], "om": r["om"], "lamt": s["lamt"],
                       "kappa": s["kappa"], "exact_p": s["count_exact_p"], "apriori": s["count_apriori"],
                       "apriori_c": s["count_apriori_c"],
                       "f0": s["count_apriori_f0"], "groups": s["count_groups"]})
            L.append(f"| {r['prec']} | {r['variant']} | {r['n']} | {r['om']} | {s['lamt']} | {s['kappa']:.3f} | "
                     f"{s['count_exact_p']:.3f} | {s['count_apriori']:.3f} | {s['count_apriori_c']:.3f} | {s['count_apriori_f0']:.3f} |")
    res["count"] = cr
    for key, lab in (("exact_p", "exact-p"), ("apriori", "a priori (registered <1/m^2> = 1/(2 ln 2))"),
                     ("apriori_c", "a priori (<1/m^2> = 3/(8 ln 2))"), ("f0", "a priori, f = 0")):
        q = np.array([c[key] / c["kappa"] for c in cr])
        res[f"count_{key}"] = {"within10": float(np.mean(np.abs(q - 1) <= 0.1)),
                               "within25": float(np.mean(np.abs(q - 1) <= 0.25)), "gm": float(np.exp(np.mean(np.log(q)))),
                               "range": [float(q.min()), float(q.max())]}
        L.append(f"\n{lab}: count / sampled gm {res[f'count_{key}']['gm']:.3f}, range {q.min():.2f}-{q.max():.2f}, "
                 f"within 10 %: {np.mean(np.abs(q - 1) <= 0.1) * 100:.0f} %, within 25 %: "
                 f"{np.mean(np.abs(q - 1) <= 0.25) * 100:.0f} % of {len(q)}")
    # (c) kappa along the run and in N
    L += ["", "## (c) kappa / omega^2 along the run (horner, N = 32 and 128)", "",
          "| prec | N | omega | t=0 | 0.2 | 0.6 | 1 | 2 |", "|---|---|---|---|---|---|---|---|"]
    for r in d:
        if r["variant"] == "horner" and r["n"] in (32, 128):
            L.append(f"| {r['prec']} | {r['n']} | {r['om']} | " +
                     " | ".join(f"{s['kappa'] / r['om'] ** 2:.2f}" for s in r["snaps"]) + " |")
    write("K3", res, L)


# --- K4 -----------------------------------------------------------------------------------------------------------

def analyse_K4():
    d = json.load(open(os.path.join(RES, "v11_K4_pred.json")))
    L = ["# K4: the 2D axis and oblique SR points re-scored with kappa sampled at the 2D state", "",
         "| block | prec | k | omega | N | chi | sd meas | 95 % | pred (registered) | ratio | pred (2D sampled) | ratio |"
         " kappa_2D (0.2, 0.6, 1) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    res = {"rows": d}
    for blk, lo, hi, need in (("D2S", 0.8, 1.25, 5), ("DOS", 0.67, 1.5, 5)):
        pts = [r for r in d if r["block"] == blk]
        for r in pts:
            L.append(f"| {blk} | {r['prec']} | {r['kvec']} | {r['om']} | {r['n']} | {f3(r['chi'])} | {f3(r['sd'])} | "
                     f"{ci(r['sd95'])} | {f3(r['sd_pred'])} | {f3(r['sd'] / r['sd_pred'])} | {f3(r['sd_pred2d'])} | "
                     f"{f3(r['ratio2d'])} | {', '.join(f3(x) for x in r['kappa2d'])} |")
        k_old = sum(lo <= r["sd"] / r["sd_pred"] <= hi for r in pts)
        k_new = sum(lo <= r["ratio2d"] <= hi for r in pts)
        res[blk] = {"old": k_old, "new": k_new, "n": len(pts)}
        L.append(f"| **{blk}** | in {lo}-{hi}: registered {k_old}/{len(pts)}, 2D-sampled {k_new}/{len(pts)} "
                 f"(criterion >= {need}/6: {'pass' if k_new >= need else 'fail'}) | | | | | | | | | | | |")
    write("K4", res, L)


# --- K5 -----------------------------------------------------------------------------------------------------------

def mc_model(Vs=(0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0), nw=100000, seed=1):
    """Gaussian random walk of the relative amplitude (variance V at one decay time), window fit of ln(1 + delta)
    over [0.2, 1] with 100 samples per decay time; returns sd / sqrt(1.5 V), mean / (V / 2), censored fraction, and
    the same for the linear estimator."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 101)
    sel = (t >= 0.2 - 1e-12) & (t <= 1 + 1e-12)
    g = vc.sl.ols_weights(t[sel])
    out = []
    for V in Vs:
        inc = rng.standard_normal((nw, 100)) * math.sqrt(V / 100)
        dl = np.concatenate([np.zeros((nw, 1)), np.cumsum(inc, 1)], 1)
        x = 1 + dl
        ok = np.all(x[:, sel] > 0, axis=1)
        b = -(np.log(np.where(x[:, sel] > 0, x[:, sel], 1.0)) @ g)  # in units of the decay rate
        bl = -(dl[:, sel] @ g)
        bb = b[ok]
        out.append({"V": V, "sd_ratio": float(bb.std() / math.sqrt(1.5 * V)), "mean_ratio": float(bb.mean() / (V / 2)),
                    "censored": float(1 - ok.mean()), "sd_lin_ratio": float(bl.std() / math.sqrt(1.5 * V)),
                    "mean_lin": float(bl.mean())})
    return out


def k5c():
    """Registered SR sd / mean criteria re-scored with every point that lost > 10 % of its replicas as a failure."""
    import counterexamples_analysis as can
    lost_raw = {}
    with gzip.open(os.path.join(RES, "sr_law_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("rounding") == "sr" and "beta" in r:
                lost_raw[(r["set"], r["prec"], r["n"], r.get("variant", "horner"), round(r["U"] / vc.EPS[r["prec"]], 2),
                          round(3 * r["nu"], 3))] =                     (sum(x is None for x in r["beta"]), len(r["beta"]))
    out = []
    d = json.load(open(os.path.join(RES, "sr_law_wp2.json")))["points"]
    for crit, ok in (("T6 sd in 0.8-1.25 (>= 80 %)", lambda p: 0.8 <= p["ratio_sd"] <= 1.25),
                     ("T7 |mean - pred| <= 3 se (>= 90 %)", lambda p: abs(p["z_bias"]) <= 3)):
        a = sum(ok(p) for p in d)
        b = sum(ok(p) and p["nan"] <= LOST_MAX * p["reps"] for p in d)
        out.append({"test": "WP2 " + crit, "n": len(d), "as_recorded": a, "censored_fail": b,
                    "lost_points": sum(p["nan"] > 0 for p in d)})
    F = json.load(open(os.path.join(RES, "sr_law_wp3.json")))["F_points"]
    for var in ("horner", "split", "linear"):
        pts = [p for p in F if p["variant"] == var]
        lo = [lost_raw.get(("WP3F", p["prec"], p["n"], var, round(p["r"], 2), round(p["kn"], 3)), (0, 1)) for p in pts]
        a = sum(0.8 <= p["ratio"] <= 1.25 for p in pts)
        b = sum(0.8 <= p["ratio"] <= 1.25 and l[0] <= LOST_MAX * l[1] for p, l in zip(pts, lo))
        out.append({"test": f"WP3 F1 {var} sd in band (>= 80 %)", "n": len(pts), "as_recorded": a, "censored_fail": b,
                    "lost_points": sum(l[0] > 0 for l in lo)})
    for t in ("A", "C", "D", "E", "F", "R"):
        pts = [p for p in can.sr_table(t) if "ratio_sd" in p]
        for blk in sorted({p["block"] for p in pts}):
            q = [p for p in pts if p["block"] == blk]
            lo, hi = (0.67, 1.5) if blk == "DOS" else (0.8, 1.25)
            a = sum(lo <= p["ratio_sd"] <= hi for p in q)
            b = sum(lo <= p["ratio_sd"] <= hi and p["reps"] - p["nfin"] <= LOST_MAX * p["reps"] for p in q)
            out.append({"test": f"{t} {blk} sd in {lo}-{hi}", "n": len(q), "as_recorded": a, "censored_fail": b,
                        "lost_points": sum(p["reps"] > p["nfin"] for p in q)})
    wp1 = [(k, v) for k, v in lost_raw.items() if k[0] == "WP1" and v[0] > 0]
    return out, wp1


def analyse_K5():
    res, L = {}, ["# K5: the SR mean and the estimator", ""]
    c, wp1 = k5c()
    res["c"] = c
    L += ["## (c) Registered SR criteria with censored points (> 10 % replicas lost) counted as failures", "",
          "| test | points | points with lost replicas | pass as recorded | pass, censored = fail |", "|---|---|---|---|---|"]
    for x in c:
        L.append(f"| {x['test']} | {x['n']} | {x['lost_points']} | {x['as_recorded']} ({x['as_recorded'] / x['n'] * 100:.1f} %) | "
                 f"{x['censored_fail']} ({x['censored_fail'] / x['n'] * 100:.1f} %) |")
    L += ["", "WP1 runs with lost replicas (used by the WP3 slope tests): " +
          ", ".join(f"{k[1]} N {k[2]}: {v[0]}/{v[1]}" for k, v in wp1), ""]
    allr = sr_rows("K5")
    rows = [r for r in allr if r["block"] == "K5a"]
    if rows:
        L += ["## (a) Powered mean test (bias predicted V/2 by the sampled kick)", "",
              "| prec | N | omega | chi | replicas | mean | se | bias pred | z(mean - pred) | z(mean) | sd ratio |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        num = den = 0.0
        for r in sorted(rows, key=lambda r: (r["prec"], r["n"], r["om"])):
            b, se = r["bias_pred"], r["se"]
            num += r["mean"] * b / se**2
            den += b**2 / se**2
            L.append(f"| {r['prec']} | {r['n']} | {r['om']} | {f3(r['chi'])} | {r['nfin']} | {r['mean']:.3e} | "
                     f"{se:.2e} | {b:.3e} | {r['z_bias']:+.2f} | {r['mean'] / se:+.2f} | {f3(r['ratio'])} |")
        g, gse = num / den, 1 / math.sqrt(den)
        res["a"] = {"rows": rows, "g": g, "g_se": gse}
        L.append(f"\nPooled g = mean / predicted bias = {g:.3f} ± {1.96 * gse:.3f} (95 %); V/3 would give 0.667, zero 0.")
    # WP2 pooled g outside the drift corner
    d = json.load(open(os.path.join(RES, "sr_law_wp2.json")))
    num = den = 0.0
    for p in d["points"]:
        if p["prec"] == "bf16" and p["omega"] >= 1.7 and p["chi0"] <= 0.1:
            continue
        num += p["mean"] * p["bias_pred"] / p["se"] ** 2
        den += p["bias_pred"] ** 2 / p["se"] ** 2
    res["wp2_g"] = {"g": num / den, "g_se": 1 / math.sqrt(den)}
    L.append(f"WP2 outside the drift corner: pooled g = {num / den:.2f} ± {1.96 / math.sqrt(den):.2f} (95 %).")
    # (b) Monte Carlo of the registered model
    mc = mc_model()
    res["mc"] = mc
    L += ["", "## (b) Monte Carlo of the registered model (log fit vs linear estimator)", "",
          "| V | sd / sqrt(1.5 V) (log) | mean / (V/2) (log) | censored | sd ratio (linear) | mean (linear) |",
          "|---|---|---|---|---|---|"]
    for m in mc:
        L.append(f"| {m['V']} | {m['sd_ratio']:.3f} | {m['mean_ratio']:.3f} | {m['censored']:.4f} | "
                 f"{m['sd_lin_ratio']:.3f} | {m['mean_lin']:+.4f} |")
    # (b) re-runs of the WP2 points above the band / with lost replicas, against the WP2 predicted sd
    wp2 = {(p["prec"], p["n"], round(p["omega"], 2), round(p["r"], 2)): p for p in d["points"]}
    lv = np.log([m["V"] for m in mc])
    rb = []
    for r in sorted([r for r in allr if r["block"] == "K5b"], key=lambda r: (r["prec"], -r["om"], r["n"])):
        p = wp2[(r["prec"], r["n"], round(r["om"], 2), round(r["U"] / vc.EPS[r["prec"]], 2))]
        V = p["V_pred"]
        f_mc = float(np.interp(math.log(V), lv, [m["sd_ratio"] for m in mc]))
        c_mc = float(np.interp(math.log(V), lv, [m["censored"] for m in mc]))
        q = r["sd"] / p["sd_pred"]
        rb.append({"prec": r["prec"], "n": r["n"], "om": r["om"], "r": round(r["U"] / vc.EPS[r["prec"]], 2), "V": V,
                   "wp2_ratio": p["ratio_sd"], "wp2_lost": f"{p['nan']}/{p['nan'] + p['reps']}", "ratio": q,
                   "ratio95": [c / p["sd_pred"] for c in r["sd95"]], "lost": r["lost"], "reps": r["reps"],
                   "lost_mc": c_mc, "ratio_lin": r["sd_lin"] / p["sd_pred"], "f_mc": f_mc,
                   "explained": (f_mc - 1) / (q - 1) if q > 1 else math.nan})
    res["b"] = rb
    L += ["", "## (b) Re-runs of the WP2 points above the band or with lost replicas (64 new replicas)", "",
          "Reference: the WP2 predicted sd.  ratio = sd / sd_pred (log fit, finite replicas); linear = sd(beta_lin) / "
          "sd_pred (every replica); MC = the registered model's sd ratio of the log fit at the point's V; explained = "
          "(MC - 1) / (ratio - 1), the part of the excess attributed to the logarithm.", "",
          "| prec | N | omega | U/eps | V | WP2 ratio (lost) | ratio (95 %) | lost (MC frac) | linear | MC | explained |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rb:
        L.append(f"| {x['prec']} | {x['n']} | {x['om']} | {x['r']} | {x['V']:.3f} | {x['wp2_ratio']:.2f} ({x['wp2_lost']}) | "
                 f"{x['ratio']:.2f} ({x['ratio95'][0]:.2f}-{x['ratio95'][1]:.2f}) | {x['lost']}/{x['reps']} "
                 f"({x['lost_mc']:.3f}) | {x['ratio_lin']:.2f} | {x['f_mc']:.2f} | {f3(x['explained'])} |")
    write("K5", res, L)


# --- K6 -----------------------------------------------------------------------------------------------------------

def sig_bits(x, p=24):
    """Number of significant bits of the fp32 value x (1 for a power of two)."""
    m, e = math.frexp(x)
    k = int(round(m * 2**p))
    tz = (k & -k).bit_length() - 1
    return p - tz


def analyse_K6():
    res, L = {}, ["# K6: rounding toward zero", ""]
    rows = [r for r in runs("K6") if r["kind"] == "rz"]
    ops = {round(o["omega"], 6): o for o in json.load(open(os.path.join(RES, "v11_K6_ops.json")))} \
        if os.path.exists(os.path.join(RES, "v11_K6_ops.json")) else {}
    a = sorted([r for r in rows if r["block"] == "K6a"], key=lambda r: r["om"])
    from lbmlp.precision import Arith
    ar = Arith("fp32")
    L += ["## (a) fp32, chi = 300", "", "| omega | sigma_hat bits | N | c (window) | c (passage) | kappa_post | B (count) | "
          "B = (c_passage - kappa_post) / omega | c_count |", "|---|---|---|---|---|---|---|---|---|"]
    tab = []
    for r in a:
        b1 = np.array([x for x in r.get("beta_1", []) if x is not None], float)
        c, c1 = float(r["b"].mean() * r["chi"]), float(b1.mean() * r["chi"])
        sh = float(ar.const(2 - r["om"]))
        o = ops.get(round(r["om"], 6), {})
        kp = o.get("kappa_post", math.nan)
        om_eff = 2 - sh
        tab.append({"om": r["om"], "bits": sig_bits(sh), "c": c, "c1": c1, "kappa_post": kp, "B_count": o.get("B"),
                    "B": (c1 - kp) / om_eff, "c_count": o.get("c_total", math.nan)})
        t = tab[-1]
        L.append(f"| {r['om']} | {t['bits']} | {r['n']} | {c:.3f} | {c1:.3f} | {f3(kp)} | {f3(t['B_count'])} | "
                 f"{f3(t['B'])} | {f3(t['c_count'])} |")
    res["a"] = tab
    if tab:
        om = np.array([t["om"] for t in tab])
        c1 = np.array([t["c1"] for t in tab])
        X = np.column_stack([np.ones_like(om), om])
        coef, *_ = np.linalg.lstsq(X, c1, rcond=None)
        rs = X @ coef / c1 - 1
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(2000):
            ix = rng.integers(0, len(om), len(om))
            bs.append(np.linalg.lstsq(X[ix], c1[ix], rcond=None)[0])
        bs = np.array(bs)
        prop = float(om @ c1 / (om @ om))
        rp = prop * om / c1 - 1
        Bs = np.array([t["B"] for t in tab if np.isfinite(t["B"])])
        res["fits"] = {"affine": coef.tolist(), "affine_int95": ff.pct(bs[:, 0], 2.5, 97.5),
                       "affine_resid": float(np.abs(rs).max()), "prop": prop, "prop_resid": float(np.abs(rp).max()),
                       "B_range": [float(Bs.min()), float(Bs.max())] if len(Bs) else None,
                       "B_dev": float((Bs.max() - Bs.min()) / (Bs.max() + Bs.min())) if len(Bs) else None}
        L.append(f"\nLiteral affine fit c = {coef[0]:.3f} + {coef[1]:.3f} omega (intercept 95 % {ci(res['fits']['affine_int95'])}, "
                 f"max residual {np.abs(rs).max() * 100:.1f} %); proportional c = {prop:.3f} omega (max residual "
                 f"{np.abs(rp).max() * 100:.1f} %).")
        if len(Bs):
            L.append(f"B = (c - kappa_post) / omega: {Bs.min():.3f}-{Bs.max():.3f} (±{res['fits']['B_dev'] * 100:.1f} %; "
                     "criterion ±10 %).")
    # (b)
    b = [r for r in rows if r["block"] == "K6b"]
    if b:
        L += ["", "## (b) FD forms under RZ (H2 design)", "", "| prec | Kn | chi | N | c_d | c_w | c_a | c_w / c_d | c_a / c_d | c_LBM | c_w / c_LBM |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        oms = [t["om"] for t in tab]
        G = {}
        for r in b:
            b1 = np.array([x for x in r.get("beta_1", []) if x is not None], float)
            G.setdefault((r["prec"], r["kn_t"], r["chi_t"], r["n"]), {})[r["scheme"]] = float(b1.mean() * r["chi"])
        res["b"] = []
        for k, v in sorted(G.items()):
            cd, cw, ca = v.get("ftcs_d", math.nan), v.get("ftcs_w", math.nan), v.get("ftcs_a", math.nan)
            cl = float(np.interp(1 / (k[1] + 0.5), oms, [t["c1"] for t in tab]))  # fp32 K6a, omega = 1/(Kn + 1/2)
            res["b"].append({"key": k, "c_d": cd, "c_w": cw, "c_a": ca, "c_lbm": cl})
            L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {f3(cd)} | {f3(cw)} | {f3(ca)} | {f3(cw / cd)} | {f3(ca / cd)} | "
                     f"{f3(cl)} | {f3(cw / cl)} |")
        q = [x["c_w"] / x["c_lbm"] for x in res["b"]]
        L.append(f"\nc_w / c_LBM >= 0.3 at {sum(v >= 0.3 for v in q)} of {len(q)} points (range {min(q):.2f}-{max(q):.2f}; "
                 f"criterion: at >= half → L124 is a delta-form contrast).")
    # (c)
    c = [r for r in rows if r["block"] in ("K6c32", "K6c16")]
    if c:
        L += ["", "## (c) TRT under RZ", "", "| prec | omega_+ | omega_- | N | c (passage) | c (window) |", "|---|---|---|---|---|---|"]
        res["c"] = []
        for r in sorted(c, key=lambda r: (r["prec"], r["om"], r["om_m"])):
            b1 = np.array([x for x in r.get("beta_1", []) if x is not None], float)
            rec = {"prec": r["prec"], "op": r["om"], "om": r["om_m"], "c1": float(b1.mean() * r["chi"]),
                   "c": float(r["b"].mean() * r["chi"])}
            res["c"].append(rec)
            L.append(f"| {r['prec']} | {r['om']} | {r['om_m']} | {r['n']} | {rec['c1']:.3f} | {rec['c']:.3f} |")
        dec = os.path.join(RES, "v11_K6_dec.json")
        if os.path.exists(dec):
            dd = json.load(open(dec))
            res["c_dec"] = dd
            L += ["", "Single-step decomposition (c by group; exponents of ln c_eq on ln omega_+, ln omega_-):", "",
                  "| prec | omega_+ | omega_- | all | eq | rel | sto |", "|---|---|---|---|---|---|---|"]
            for prec in ("fp32", "fp16"):
                pts = [x for x in dd if x["prec"] == prec]
                for x in sorted(pts, key=lambda x: (x["om"], x["om_m"])):
                    q = x["c_dec"]
                    L.append(f"| {prec} | {x['om']} | {x['om_m']} | {q['all']:.3f} | {q['eq']:.3f} | {q['rel']:.3f} | {q['sto']:.3f} |")
                if len(pts) >= 4:
                    X = np.column_stack([np.ones(len(pts)), np.log([x["om"] for x in pts]), np.log([x["om_m"] for x in pts])])
                    for comp in ("eq", "all"):
                        y = np.log([x["c_dec"][comp] - (x["c_dec"]["sto"] if comp == "all" else 0.0) for x in pts])
                        be = np.linalg.lstsq(X, y, rcond=None)[0]
                        res[f"c_dec_exp_{prec}_{comp}"] = be[1:].tolist()
                        L.append(f"\n{prec}: ln(c_{comp}{' - c_sto' if comp == 'all' else ''}) = const + {be[1]:.2f} ln omega_+ "
                                 f"+ {be[2]:.2f} ln omega_-")
    write("K6", res, L)


# --- K7 -----------------------------------------------------------------------------------------------------------

def analyse_K7():
    g = rtn_groups("K7")
    L = ["# K7: RtN thresholds at generic relaxation rates (one design, no exponents)", "",
         "| prec | scheme | omega | chi* (run; replica 95 %) | runs | chi range |", "|---|---|---|---|---|---|"]
    for x in sorted(g, key=lambda x: (x["prec"], x["scheme"], x["om"])):
        L.append(f"| {x['prec']} | {x['scheme']} | {x['om']} | {chi50_txt(x)} | {x['nruns']} | "
                 f"{f3(x['chirange'][0])}-{f3(x['chirange'][1])} |")
    write("K7", {"rtn": g}, L)


def analyse(t):
    {"K1": analyse_K1, "K2": analyse_K2, "K3": analyse_K3, "K4": analyse_K4, "K5": analyse_K5, "K6": analyse_K6,
     "K7": analyse_K7}[t]()


# --- figures ------------------------------------------------------------------------------------------------------

def figure(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"std": "#3b6fb6", "mrt": "#d9822b", "proj": "#3a9a5b", "fp16": "#3b6fb6", "bf16": "#c4453c"}
    if t == "K1":
        d = json.load(open(os.path.join(RES, "v11_K1.json")))
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
        for k, prec in enumerate(vc.PRECS):
            for coll in vc.COLLS:
                pts = [r for r in d["sr"] if r["block"] in ("K1c", "K1n") and r["coll"] == coll and r["prec"] == prec]
                ax[k].scatter([r["om"] for r in pts], [r["kappa_eff"] for r in pts], s=14, color=col[coll], label=coll)
                pp = [r for r in pts if r.get("kappa_pred")]
                ax[k].scatter([r["om"] for r in pp], [r["kappa_pred"][1] for r in pp], s=30, facecolors="none",
                              edgecolors=col[coll], lw=0.6)
            om = np.linspace(0.6, 1.98, 50)
            ax[k].plot(om, 2.95 * om**2, "k:", lw=0.8, label="2.95 ω²")
            ax[k].set(xscale="log", yscale="log", xlabel="ω", ylabel="κ_eff (filled) / sampled κ (open)", title=prec)
            ax[k].legend(fontsize=7)
        for coll in vc.COLLS:
            pts = [r for r in d["sr"] if r["block"] == "K1t" and r["coll"] == coll]
            ax[2].scatter([r["om_m"] for r in pts], [r["kappa_eff"] for r in pts], s=14, color=col[coll], label=coll)
        ax[2].set(yscale="log", xlabel="ω₋ (TRT, three ω₊ each)", ylabel="κ_eff", title="TRT, χ = 0.3")
        ax[2].legend(fontsize=7)
        mk = {"fp32": "o", "fp16": "s", "bf16": "^"}
        for r in d["rz"]:
            ax[3].scatter(r["om"], r["c1"], s=16, marker=mk[r["prec"]], color=col[r["coll"]])
        ax[3].set(yscale="log", xlabel="ω", ylabel="c = β χ (first passage)", title="RZ (o fp32, □ fp16, △ bf16)")
    elif t == "K2":
        d = json.load(open(os.path.join(RES, "v11_K2.json")))
        fig, ax = plt.subplots(figsize=(5, 3.8))
        pts = [r for r in d["sr"] if r["scheme"] == "fd_relax"]
        ax.scatter([r["om"] for r in pts], [r["ratio_d"] for r in pts], s=14, c=[col[r["prec"]] for r in pts])
        om = np.linspace(0.6, 1.98, 100)
        ax.plot(om, om**2 + 1, "k:", lw=0.8, label="ω² + 1 (identity)")
        ax.scatter([1.0], [1.0], marker="x", color="k", label="ω = 1: 1")
        ax.set(xlabel="ω", ylabel="κ_relax / κ_first-difference", title="FD in relaxation form (fp16 blue, bf16 red)")
        ax.legend(fontsize=7)
    elif t == "K3":
        d = json.load(open(os.path.join(RES, "v11_K3.json")))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for r in d["rows"]:
            if r["variant"] == "horner":
                ax[0].scatter(r["om"], r["J_frac"], s=10 + r["n"] / 4, color=col[r["prec"]], alpha=0.7)
        ax[0].set(xlabel="ω", ylabel="J share of κ", title="momentum share of the sampled kick (size: N)")
        for c in d["count"]:
            ax[1].scatter(c["kappa"], c["apriori"], s=8, color=col[c["prec"]], alpha=0.6)
            ax[1].scatter(c["kappa"], c["exact_p"], s=8, marker="x", color="k", alpha=0.4)
        lim = [0.05, 30]
        ax[1].plot(lim, lim, "k-", lw=0.6)
        ax[1].set(xscale="log", yscale="log", xlabel="sampled κ", ylabel="count (dots a priori, x exact-p)")
    elif t == "K4":
        d = json.load(open(os.path.join(RES, "v11_K4.json")))
        fig, ax = plt.subplots(figsize=(5, 3.8))
        for i, r in enumerate(d["rows"]):
            ax.scatter(i, r["sd"] / r["sd_pred"], marker="o", facecolors="none", edgecolors="grey")
            ax.scatter(i, r["ratio2d"], marker="o", color="#3b6fb6" if r["block"] == "D2S" else "#c4453c")
        ax.axhspan(0.67, 1.5, color="0.9")
        ax.axhspan(0.8, 1.25, color="0.8")
        ax.set(xlabel="point (axis blue, oblique red)", ylabel="sd measured / predicted", yscale="log",
               title="open: registered prediction; filled: 2D-sampled κ")
    elif t == "K5":
        d = json.load(open(os.path.join(RES, "v11_K5.json")))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        if "a" in d:
            for r in d["a"]["rows"]:
                ax[0].errorbar(r["bias_pred"], r["mean"], yerr=1.96 * r["se"], fmt="o", ms=4, color=col[r["prec"]])
            x = np.array([0, max(r["bias_pred"] for r in d["a"]["rows"]) * 1.2])
            ax[0].plot(x, x, "k-", lw=0.6, label="V/2")
            ax[0].plot(x, 2 * x / 3, "k:", lw=0.6, label="V/3")
            ax[0].axhline(0, color="grey", lw=0.5)
            ax[0].set(xlabel="predicted mean (V/2)", ylabel="measured mean of β", title="powered mean test")
            ax[0].legend(fontsize=7)
        mc = d["mc"]
        ax[1].plot([m["V"] for m in mc], [m["sd_ratio"] for m in mc], "o-", label="log fit sd / sqrt(1.5V)")
        ax[1].plot([m["V"] for m in mc], [m["sd_lin_ratio"] for m in mc], "s-", label="linear estimator")
        ax[1].plot([m["V"] for m in mc], [m["censored"] for m in mc], "^-", label="censored fraction")
        ax[1].set(xscale="log", xlabel="V", title="registered model, Monte Carlo")
        ax[1].legend(fontsize=7)
    elif t == "K6":
        d = json.load(open(os.path.join(RES, "v11_K6.json")))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        a = d["a"]
        ax[0].plot([x["om"] for x in a], [x["c1"] for x in a], "o-", label="c (fp32)")
        ax[0].plot([x["om"] for x in a], [x["c1"] - x["kappa_post"] for x in a], "s--", label="c − κ_post")
        om = np.linspace(0.6, 1.95, 10)
        ax[0].plot(om, d["fits"]["prop"] * om, "k:", lw=0.8, label="proportional fit")
        ax[0].set(xlabel="ω", ylabel="c", title="RZ, fp32, χ = 300")
        ax[0].legend(fontsize=7)
        ax[1].scatter([x["bits"] for x in a], [x["kappa_post"] for x in a], color="#3b6fb6")
        for x in a:
            ax[1].annotate(f"{x['om']}", (x["bits"], x["kappa_post"]), fontsize=6)
        ax[1].set(xlabel="significant bits of σ̂ (fp32)", ylabel="κ_post")
    elif t == "K7":
        d = json.load(open(os.path.join(RES, "v11_K7.json")))
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        mk = {"lbm": "o", "lbm_linear": "s", "d1q3": "^"}
        for k, prec in enumerate(("bf16", "fp16")):
            for x in d["rtn"]:
                if x["prec"] != prec or x["flag"] != "ok":
                    continue
                ax[k].errorbar(x["om"], x["chi50"], yerr=[[x["chi50"] - x["run95"][0]], [x["run95"][1] - x["chi50"]]],
                               fmt=mk[x["scheme"]], ms=4, label=x["scheme"],
                               color={"lbm": "#3b6fb6", "lbm_linear": "#d9822b", "d1q3": "#3a9a5b"}[x["scheme"]])
            h, lab = ax[k].get_legend_handles_labels()
            u = dict(zip(lab, h))
            ax[k].legend(u.values(), u.keys(), fontsize=7)
            ax[k].set(yscale="log", xlabel="ω", ylabel="χ*", title=prec)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RES, f"fig_v11_{t}.{ext}"), dpi=150)
