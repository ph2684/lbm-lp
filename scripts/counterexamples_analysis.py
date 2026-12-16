"""Analysis and figures of ``scripts/counterexamples.py`` (tests A-F; registered in notes/counterexamples-prereg.md).

    uv run python scripts/counterexamples.py analyse --test A
    uv run --with matplotlib python scripts/counterexamples.py figure --test A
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
sys.path.insert(0, HERE)
import counterexamples as cx  # noqa: E402
import ftcs_fine as ff  # noqa: E402

RES = os.path.join(ROOT, "results")
SEED = 20261113
NBOOT = 500
GRID_LO, GRID_HI = math.exp(ff._X0[0]), math.exp(ff._X0[-1])


def chi_eff_ratio(r):
    """FTCS w only: the decrement of the scheme with its stored c0 = fl(1 - 2 nu), relative to the nominal chi
    (deviation, post hoc: the non-delta form is not consistent where chi eps is below the spacing of c0)."""
    if r["scheme"] != "ftcs_w":
        return 1.0
    f = cx.FCol(r["prec"], r["n"], r["nu"], r["U"], 1, "sr", "ftcs_w")
    return (1.0 - f.a) / (r["nu"] * cx.kh2(r["n"]))


def rows(test):
    path = os.path.join(RES, "counterexamples_runs.jsonl.gz")
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["test"] == test:
                b = np.array([x for x in r["beta"] if x is not None], float)
                r["b"] = b
                r["chi_ratio"] = chi_eff_ratio(r)
                r["chi_nominal"] = r["chi"]
                r["chi"] = r["chi"] * r["chi_ratio"]
                out.append(r)
    return out


def preds(test):
    p = os.path.join(RES, f"counterexamples_pred_{test}.json")
    if not os.path.exists(p):
        return {}
    return {cx.jkey({k: v for k, v in r.items() if k in KEYS_OF[r["key_fields"]]} if "key_fields" in r else
                    strip_pred(r)): r for r in json.load(open(p))}


PRED_FIELDS = ("chi", "beta_sd", "beta_bias", "V_end", "kappa", "lamts", "from_column_n", "c", "c_snaps", "beta_pred")
KEYS_OF = {}


def strip_pred(r):
    # replicas do not enter a prediction; test D's replicas were cut after the predictions were registered
    return {k: (tuple(v) if k == "kvec" else v) for k, v in r.items() if k not in PRED_FIELDS and k != "reps"}


def run_key(r):
    drop = ("key", "chi", "kn", "beta", "r64", "dA_1", "steps", "seconds", "b", "chi_ratio", "beta_1", "reps",
            "chi_nominal")
    return cx.jkey({k: (tuple(v) if k == "kvec" else v) for k, v in r.items() if k not in drop})


def sd_ci(b, rng, nb=1000):
    if len(b) < 3:
        return math.nan, [math.nan, math.nan]
    idx = rng.integers(0, len(b), (nb, len(b)))
    s = b[idx].std(axis=1, ddof=1)
    return float(b.std(ddof=1)), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def sr_table(test):
    """Per SR point: mean, sd (replica bootstrap 95 %), prediction, kappa_eff = Var(beta) N chi / (1.5 eps)."""
    rng = np.random.default_rng(SEED)
    P = preds(test)
    out = []
    for r in rows(test):
        if r["kind"] != "sr":
            continue
        if not 0.8 <= r["chi_ratio"] <= 1.25:  # FTCS w: not a consistent solver at this point (window and chi off)
            continue
        b = r["b"]
        sd, ci = sd_ci(b, rng)
        eps = cx.EPS[r["prec"]]
        nn = r["n"] ** 2 if r["scheme"] == "l2d" else r["n"]
        rec = {k: r.get(k) for k in ("test", "block", "prec", "scheme", "n", "om", "om_m", "nu", "case", "kvec", "m2",
                                     "tf", "ratio", "kn_t", "chi_t", "reps")}
        rec.update({"chi": r["chi"], "kn": r["kn"], "mean": float(b.mean()), "se": float(b.std(ddof=1) / math.sqrt(len(b))),
                    "sd": sd, "sd95": ci, "nfin": int(len(b)),
                    "kappa_eff": sd**2 * nn * r["chi"] / (1.5 * eps),
                    "kappa_eff95": [c**2 * nn * r["chi"] / (1.5 * eps) for c in ci]})
        p = P.get(run_key(r))
        if p:
            rec.update({"sd_pred": p["beta_sd"], "bias_pred": p["beta_bias"], "kappa_pred": p["kappa"],
                        "ratio_sd": sd / p["beta_sd"], "z_bias": (rec["mean"] - p["beta_bias"]) / rec["se"]})
        out.append(rec)
    return out


def group_key(r):
    return tuple((k, json.dumps(r.get(k), sort_keys=True)) for k in
                 ("block", "prec", "scheme", "om", "om_m", "nu", "case", "kvec", "m2", "ratio", "U", "tf"))


def rtn_groups(test, nboot=NBOOT):
    """chi50 per scan (one fixed-rate group), run and replica bootstrap (``ftcs_fine.chi50``)."""
    rng = np.random.default_rng(SEED)
    G = {}
    for r in rows(test):
        if r["kind"] != "rtn" or len(r["b"]) == 0:
            continue
        G.setdefault(group_key(r), []).append({"chi": r["chi"], "beta": float(r["b"].mean()), "reps": r["b"],
                                               "n": r["n"], "kn": r["kn"]})
    out = []
    for gk, rs in G.items():
        rs.sort(key=lambda x: x["chi"])
        c, br, bp = ff.chi50(rs, nboot, rng)
        # the logistic grid of ftcs_fine spans ln chi in [-2, 2]: a crossing on its edge is a bound, not an estimate
        if c["flag"] == "ok" and c["chi50"] <= GRID_LO * 1.001:
            c = {**c, "flag": f"<={GRID_LO:.3g}"}
        elif c["flag"] == "ok" and c["chi50"] >= GRID_HI / 1.001:
            c = {**c, "flag": f">={GRID_HI:.3g}"}
        rec = {k: json.loads(v) for k, v in gk}
        rec.update({"kn": rs[0]["kn"], "nruns": len(rs), "nrange": [min(x["n"] for x in rs), max(x["n"] for x in rs)],
                    "chirange": [rs[0]["chi"], rs[-1]["chi"]], **c,
                    "boot": [float(x) for x in br], "frac_stall": float(np.mean([x["beta"] <= -0.5 for x in rs]))})
        out.append(rec)
    return out


def slope_q(recs, nb=NBOOT):
    """OLS slope of ln chi50 against ln Kn over the records (one per omega), with the bootstrap from the per-record
    run bootstrap (independent per record)."""
    ok = [r for r in recs if r["flag"] == "ok"]
    if len(ok) < 2:
        return {"q": math.nan, "q95": [math.nan, math.nan], "npts": len(ok)}
    x = np.log([r["kn"] for r in ok])
    y = np.log([r["chi50"] for r in ok])
    q = float(np.polyfit(x, y, 1)[0])
    qs = []
    for i in range(nb):
        yb = np.log([r["boot"][i] for r in ok])
        if np.all(np.isfinite(yb)):
            qs.append(np.polyfit(x, yb, 1)[0])
    return {"q": q, "q95": ff.pct(qs, 2.5, 97.5), "npts": len(ok),
            "X0": float(np.exp(np.mean(y - 0.5 * x)))}


def ratio_ci(a, b):
    """chi50 ratio a / b with the 95 % interval from the independent run bootstraps."""
    if a["flag"] != "ok" or b["flag"] != "ok":
        return {"ratio": math.nan, "r95": [math.nan, math.nan], "flags": [a["flag"], b["flag"]]}
    ra = np.array(a["boot"]) / np.array(b["boot"])
    return {"ratio": a["chi50"] / b["chi50"], "r95": ff.pct(ra, 2.5, 97.5), "flags": ["ok", "ok"]}


def f3(x):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.3g}"


def ci(v):
    return f"{f3(v[0])}-{f3(v[1])}"


def write(test, res, lines):
    json.dump(res, open(os.path.join(RES, f"counterexamples_{test}.json"), "w", encoding="utf-8"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(RES, f"counterexamples_{test}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def chi50_line(r):
    return (f"{f3(r['chi50'])} (run {ci(r['run95'])}; rep {ci(r['rep95']) if r.get('rep95') else '-'})"
            if r["flag"] == "ok" else r["flag"])


# --- test A ---------------------------------------------------------------------------------------------------

def kappa_slope(pts, key="kappa_eff", nb=1000, rng=None):
    """OLS slope of ln kappa against ln(Kn + 1/2) (LBM BGK: -2), bootstrap over the per-point replica resamples
    (approximated by the per-point sd interval as lognormal)."""
    pts = [p for p in pts if np.isfinite(p[key]) and p[key] > 0]
    if len(pts) < 3:
        return {"s": math.nan, "s95": [math.nan, math.nan], "npts": len(pts)}
    x = np.log([p["kn"] + 0.5 for p in pts])
    y = np.log([p[key] for p in pts])
    s = float(np.polyfit(x, y, 1)[0])
    if key != "kappa_eff":
        return {"s": s, "s95": [s, s], "npts": len(pts)}
    sig = np.array([(math.log(p["kappa_eff95"][1]) - math.log(p["kappa_eff95"][0])) / 3.92 for p in pts])
    rng = rng or np.random.default_rng(SEED)
    ss = [np.polyfit(x, y + sig * rng.standard_normal(len(y)), 1)[0] for _ in range(nb)]
    return {"s": s, "s95": ff.pct(ss, 2.5, 97.5), "npts": len(pts)}


def lbm_wp2():
    """LBM D2Q9 BGK points of sr_law WP2 (U = 0.01 subset r = 20.48 fp16 / 2.56 bf16): kappa_eff measured."""
    d = json.load(open(os.path.join(RES, "sr_law_wp2.json")))
    out = []
    for p in d["points"]:
        if abs(p.get("U", 0.01) - 0.01) > 1e-9 and "U" in p:
            continue
        out.append(p)
    return out


def analyse_A():
    T = sr_table("A")
    rng = np.random.default_rng(SEED)
    L = ["# Test A: finite differences under SR (scripts/counterexamples.py)", "",
         "kappa_eff = Var(beta) N chi / (1.5 eps): the LBM law is kappa = c omega^2 = c / (Kn + 1/2)^2, i.e. slope "
         "s = d ln kappa / d ln(Kn + 1/2) = -2.  Registered: notes/counterexamples-prereg.md, test A.", ""]
    res = {"points": T, "lines": []}
    L += ["## Measured against the sampled-kick prediction", "",
          "| scheme | prec | points | gm sd/sd_pred | within 0.8-1.25 | |mean - bias_pred| <= 3 se |", "|---|---|---|---|---|---|"]
    for s in ("ftcs_d", "ftcs_a", "ftcs_w", "d1q3"):
        for prec in cx.PRECS:
            pp = [p for p in T if p["scheme"] == s and p["prec"] == prec and "ratio_sd" in p]
            if not pp:
                continue
            rr = np.array([p["ratio_sd"] for p in pp])
            zz = np.array([abs(p["z_bias"]) for p in pp])
            L.append(f"| {s} | {prec} | {len(pp)} | {np.exp(np.mean(np.log(rr))):.3f} | "
                     f"{100 * np.mean((rr >= 0.8) & (rr <= 1.25)):.0f} % | {100 * np.mean(zz <= 3):.0f} % |")
    L += ["", "## kappa against Kn at fixed chi (block AC)", "",
          "| scheme | prec | chi | Kn: kappa_eff (95 %) | kappa_pred | slope s (95 %) | pred slope |", "|---|---|---|---|---|---|---|"]
    for s in ("ftcs_d", "ftcs_a", "ftcs_w", "d1q3"):
        for prec in cx.PRECS:
            for chi in cx.CHI_A:
                pp = sorted([p for p in T if p["scheme"] == s and p["prec"] == prec and p["block"] == "AC"
                             and p["chi_t"] == chi], key=lambda p: p["kn"])
                if not pp:
                    continue
                for p in pp:
                    if "kappa_pred" in p:
                        p["kappa_pred_mean"] = float(np.mean(p["kappa_pred"]))
                sl_ = kappa_slope(pp, rng=rng)
                sp = kappa_slope([p for p in pp if "kappa_pred_mean" in p], key="kappa_pred_mean")
                cells = "; ".join(f"{p['kn']:.3g}: {f3(p['kappa_eff'])} ({ci(p['kappa_eff95'])})" for p in pp)
                kp = "; ".join(f3(p.get("kappa_pred_mean")) for p in pp)
                L.append(f"| {s} | {prec} | {chi} | {cells} | {kp} | {f3(sl_['s'])} ({ci(sl_['s95'])}) | {f3(sp['s'])} |")
                res["lines"].append({"scheme": s, "prec": prec, "chi": chi, "slope": sl_, "slope_pred": sp,
                                     "kn": [p["kn"] for p in pp], "kappa": [p["kappa_eff"] for p in pp]})
    # pooled slope per scheme: lines combined with a per-line intercept
    L += ["", "## Pooled slope per scheme (per-line intercepts, both formats, block AC)", "",
          "| scheme | lines | pooled s (95 %) | LBM BGK |", "|---|---|---|---|"]
    res["pooled"] = {}
    for s in ("ftcs_d", "ftcs_a", "ftcs_w", "d1q3"):
        ls = [l_ for l_ in res["lines"] if l_["scheme"] == s and np.isfinite(l_["slope"]["s"])]
        if not ls:
            continue
        x, y, gid, sig = [], [], [], []
        for i, l_ in enumerate(ls):
            pp = [p for p in T if p["scheme"] == s and p["prec"] == l_["prec"] and p["block"] == "AC"
                  and p["chi_t"] == l_["chi"] and p["kappa_eff"] > 0]
            for p in pp:
                x.append(math.log(p["kn"] + 0.5))
                y.append(math.log(p["kappa_eff"]))
                gid.append(i)
                sig.append((math.log(p["kappa_eff95"][1]) - math.log(p["kappa_eff95"][0])) / 3.92)
        x, y, gid, sig = map(np.array, (x, y, gid, sig))

        def fit(yy):
            xc = x.copy()
            yc = yy.copy()
            for g in np.unique(gid):
                m = gid == g
                xc[m] -= xc[m].mean()
                yc[m] -= yc[m].mean()
            return float((xc * yc).sum() / (xc * xc).sum())
        s0 = fit(y)
        bs = [fit(y + sig * rng.standard_normal(len(y))) for _ in range(1000)]
        res["pooled"][s] = {"s": s0, "s95": ff.pct(bs, 2.5, 97.5), "lines": len(ls)}
        L.append(f"| {s} | {len(ls)} | {s0:.3f} ({ci(ff.pct(bs, 2.5, 97.5))}) | -2 |")
    # LBM reference from WP2
    L += ["", "## Block AN (fixed N; chi follows Kn)", "", "| scheme | prec | N | Kn: sd (95 %), sd_pred |",
          "|---|---|---|---|"]
    for s in ("ftcs_d", "d1q3"):
        for prec in cx.PRECS:
            for n in cx.N_A:
                pp = sorted([p for p in T if p["scheme"] == s and p["prec"] == prec and p["block"] == "AN"
                             and p["n"] == n], key=lambda p: p["kn"])
                if pp:
                    L.append(f"| {s} | {prec} | {n} | " + "; ".join(
                        f"{p['kn']:.3g}: {f3(p['sd'])} ({ci(p['sd95'])}), {f3(p.get('sd_pred'))}" for p in pp) + " |")
    write("A", res, L)
    return res


# --- test B ---------------------------------------------------------------------------------------------------

def analyse_B():
    G = rtn_groups("B")
    res = {"groups": G}
    L = ["# Test B: the factor at omega = 1 (scripts/counterexamples.py)", "",
         "RtN, U = 0.01, every integer N with chi in [0.4, 3.5]; chi50 = logistic -1/2 crossing (ftcs_fine.chi50), "
         "run and replica bootstrap (500).  Ratio = chi50 / chi50(ftcs_d) of the same format (independent "
         "bootstraps).", "", "## B1: omega = 1 (nu = 1/6)", "",
         "| prec | scheme | runs | N | chi50 | / ftcs_d (95 %) | stalled runs |", "|---|---|---|---|---|---|---|"]
    res["B1"] = {}
    for prec in cx.PRECS:
        g1 = {g["scheme"]: g for g in G if g["block"] == "B1" and g["prec"] == prec}
        ref = g1.get("ftcs_d")
        for s in cx.B_SCHEMES:
            g = g1.get(s)
            if not g:
                continue
            rc = ratio_ci(g, ref) if ref else {"ratio": math.nan, "r95": [math.nan] * 2}
            res["B1"][f"{prec}|{s}"] = {"chi50": g["chi50"], "run95": g["run95"], "rep95": g.get("rep95"), **rc}
            L.append(f"| {prec} | {s} | {g['nruns']} | {g['nrange'][0]}-{g['nrange'][1]} | {chi50_line(g)} | "
                     f"{f3(rc['ratio'])} ({ci(rc['r95'])}) | {100 * g['frac_stall']:.0f} % |")
    L += ["", "## B2: off omega = 1 (chi50 per omega; q = OLS slope of ln chi50 on ln Kn over omega 1, 1.2, 1.5, 1.9)",
          "", "| prec | scheme | omega 1 | 1.2 | 1.5 | 1.9 | q (95 %) | X0 at q = 1/2 |", "|---|---|---|---|---|---|---|---|"]
    res["B2"] = {}
    for prec in cx.PRECS:
        for s in ("d1q3", "lbm_linear", "lbm"):
            recs = [g for g in G if g["prec"] == prec and g["scheme"] == s and (g["block"] == "B2" or g["block"] == "B1")]
            recs.sort(key=lambda g: -g["kn"])
            sq = slope_q(recs)
            res["B2"][f"{prec}|{s}"] = {"q": sq, "chi50": {f"{g['om']}": g["chi50"] for g in recs}}
            byom = {g["om"]: g for g in recs}
            L.append(f"| {prec} | {s} | " + " | ".join(chi50_line(byom[o]) if o in byom else "-" for o in (1.0, 1.2, 1.5, 1.9))
                     + f" | {f3(sq['q'])} ({ci(sq['q95'])}) | {f3(sq.get('X0'))} |")
    write("B", res, L)
    return res


# --- test C ---------------------------------------------------------------------------------------------------

def analyse_C():
    G = [g for g in rtn_groups("C")]
    T = sr_table("C")
    res = {"groups": G, "sr": T}
    L = ["# Test C: TRT, which rate carries the omega dependence (scripts/counterexamples.py)", "",
         "omega+ (even, sets nu) and omega- (odd, free); RtN chi50 per pair (dense N scan, U = 0.01); SR sd against "
         "the sampled-kick prediction with the TRT linear model.", "", "## RtN chi50", ""]
    res["rtn"] = {}
    for prec in cx.PRECS:
        L += [f"### {prec}", "", "| omega+ \\ omega- | " + " | ".join(str(o) for o in cx.C_OMS) + " |",
              "|---|" + "---|" * len(cx.C_OMS)]
        M = np.full((3, 3), np.nan)
        B = np.full((3, 3, NBOOT), np.nan)
        for i, op in enumerate(cx.C_OMS):
            cells = []
            for k, om in enumerate(cx.C_OMS):
                g = [x for x in G if x["prec"] == prec and x["om"] == op and x["om_m"] == om]
                if g and g[0]["flag"] == "ok":
                    M[i, k] = math.log(g[0]["chi50"])
                    B[i, k] = np.log(g[0]["boot"])
                cells.append(chi50_line(g[0]) if g else "-")
            L.append(f"| {op} | " + " | ".join(cells) + " |")
        # spans: along omega- at fixed omega+ (row ranges) and along omega+ at fixed omega- (column ranges)
        def spans(m):
            return np.nanmax(m, 1) - np.nanmin(m, 1), np.nanmax(m, 0) - np.nanmin(m, 0)
        rs, cs = spans(M)
        rb = np.array([spans(B[:, :, b])[0] for b in range(NBOOT)])
        cb = np.array([spans(B[:, :, b])[1] for b in range(NBOOT)])
        # two-way additive fit: effect of omega+ (row means) and omega- (column means)
        rowm, colm = np.nanmean(M, 1), np.nanmean(M, 0)
        res["rtn"][prec] = {"lnchi50": M.tolist(), "span_along_om_minus": rs.tolist(),
                            "span_along_om_plus": cs.tolist(),
                            "span_minus95": [ff.pct(rb[:, i], 2.5, 97.5) for i in range(3)],
                            "span_plus95": [ff.pct(cb[:, i], 2.5, 97.5) for i in range(3)],
                            "row_effect": (rowm.max() - rowm.min()), "col_effect": (colm.max() - colm.min())}
        L += ["", f"* ln chi50 span along omega- at fixed omega+ = {', '.join(f3(x) for x in rs)} "
                  f"(95 %: {', '.join(ci(ff.pct(rb[:, i], 2.5, 97.5)) for i in range(3))})",
              f"* ln chi50 span along omega+ at fixed omega- = {', '.join(f3(x) for x in cs)} "
              f"(95 %: {', '.join(ci(ff.pct(cb[:, i], 2.5, 97.5)) for i in range(3))})",
              f"* additive effects: omega+ (row means) {f3(rowm.max() - rowm.min())}, "
              f"omega- (column means) {f3(colm.max() - colm.min())}", ""]
    L += ["## SR", "", "| prec | omega+ | omega- | chi | N | sd (95 %) | sd_pred | ratio | kappa_eff | kappa_pred |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(T, key=lambda p: (p["prec"], p["chi_t"], p["om"], p["om_m"])):
        L.append(f"| {p['prec']} | {p['om']} | {p['om_m']} | {p['chi_t']} | {p['n']} | {f3(p['sd'])} ({ci(p['sd95'])}) | "
                 f"{f3(p.get('sd_pred'))} | {f3(p.get('ratio_sd'))} | {f3(p['kappa_eff'])} | "
                 f"{f3(np.mean(p['kappa_pred'])) if 'kappa_pred' in p else '-'} |")
    # fit kappa = c om+^a om-^b (measured and predicted)
    res["kappa_fit"] = {}
    for key in ("kappa_eff", "kappa_pred"):
        pp = [p for p in T if key in p]
        if len(pp) < 4:
            continue
        X = np.column_stack([np.ones(len(pp)), np.log([p["om"] for p in pp]), np.log([p["om_m"] for p in pp])])
        y = np.log([np.mean(p[key]) for p in pp])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        res["kappa_fit"][key] = {"a_plus": float(coef[1]), "b_minus": float(coef[2])}
    L += ["", "* kappa = c omega+^a omega-^b: " + "; ".join(
        f"{k}: a = {v['a_plus']:.2f}, b = {v['b_minus']:.2f}" for k, v in res["kappa_fit"].items())]
    rr = np.array([p["ratio_sd"] for p in T if "ratio_sd" in p])
    if len(rr):
        L.append(f"* sd/sd_pred: gm {np.exp(np.mean(np.log(rr))):.3f}, within 0.8-1.25 at "
                 f"{100 * np.mean((rr >= 0.8) & (rr <= 1.25)):.0f} % of {len(rr)}")
    write("C", res, L)
    return res


# --- tests D, E, F -------------------------------------------------------------------------------------------

def _q_by(G, sel, label):
    recs = sorted([g for g in G if sel(g)], key=lambda g: -g["kn"])
    return slope_q(recs), {g["om"]: g for g in recs}


def analyse_D():
    G = rtn_groups("D")
    T = sr_table("D")
    res = {"groups": G, "sr": T, "q": {}}
    L = ["# Test D: geometry (scripts/counterexamples.py)", "",
         "RtN chi50 per omega (dense N scan, N <= 96, U = 0.01): 2D N x N with every node dithered, against the column "
         "on the same N; oblique waves k = (1, 1), (1, 2).  SR: sd against the column law with N -> N^2 "
         "(axis) or the isotropic extension (oblique).", "",
         "| prec | geometry | omega 1.2 | 1.5 | 1.9 | q (95 %) | X0 |", "|---|---|---|---|---|---|---|"]
    geoms = (("column", lambda g: g["block"] == "D1R"), ("2D axis", lambda g: g["block"] == "D2R"),
             ("2D (1,1)", lambda g: g["block"] == "DOR" and g["kvec"] == [1, 1]),
             ("2D (1,2)", lambda g: g["block"] == "DOR" and g["kvec"] == [1, 2]))
    for prec in cx.PRECS:
        for name, f in geoms:
            sq, byom = _q_by(G, lambda g: g["prec"] == prec and f(g), name)
            if not byom:
                continue
            res["q"][f"{prec}|{name}"] = {"q": sq, "chi50": {str(o): byom[o]["chi50"] for o in byom},
                                         "run95": {str(o): byom[o]["run95"] for o in byom},
                                         "flags": {str(o): byom[o]["flag"] for o in byom}}
            L.append(f"| {prec} | {name} | " + " | ".join(chi50_line(byom[o]) if o in byom else "-" for o in cx.B_OMS)
                     + f" | {f3(sq['q'])} ({ci(sq['q95'])}) | {f3(sq.get('X0'))} |")
    L += ["", "## 2D / column chi50 ratio (same N list)", "", "| prec | omega | 2D axis / column (95 %) |", "|---|---|---|"]
    res["ratio"] = {}
    for prec in cx.PRECS:
        for om in cx.B_OMS:
            a = [g for g in G if g["prec"] == prec and g["block"] == "D2R" and g["om"] == om]
            b = [g for g in G if g["prec"] == prec and g["block"] == "D1R" and g["om"] == om]
            if a and b:
                rc = ratio_ci(a[0], b[0])
                res["ratio"][f"{prec}|{om}"] = rc
                L.append(f"| {prec} | {om} | {f3(rc['ratio'])} ({ci(rc['r95'])}) {rc.get('flags')} |")
    L += ["", "## SR", "", "| block | prec | kvec | omega | chi | N | sd (95 %) | sd_pred | ratio | mean | bias_pred |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(T, key=lambda p: (p["block"], p["prec"], str(p.get("kvec")), p["om"])):
        L.append(f"| {p['block']} | {p['prec']} | {p.get('kvec') or '-'} | {p['om']} | {f3(p['chi'])} | {p['n']} | "
                 f"{f3(p['sd'])} ({ci(p['sd95'])}) | {f3(p.get('sd_pred'))} | {f3(p.get('ratio_sd'))} | "
                 f"{f3(p['mean'])} | {f3(p.get('bias_pred'))} |")
    write("D", res, L)
    return res


def analyse_E():
    G = rtn_groups("E")
    T = sr_table("E")
    res = {"groups": G, "sr": T, "q": {}}
    L = ["# Test E: background state (scripts/counterexamples.py)", "",
         "Column, U = 0.01 wave on a background: U0x (across k), U0y (along k), rho0.  RtN chi50 per omega; SR sd "
         "against the sampled-kick prediction at the background state.", "",
         "| prec | case | omega 1.2 | 1.5 | 1.9 | q (95 %) | X0 |", "|---|---|---|---|---|---|---|"]
    for prec in cx.PRECS:
        for case in cx.E_CASES:
            sq, byom = _q_by(G, lambda g: g["prec"] == prec and g["case"] == case, case)
            res["q"][f"{prec}|{case}"] = {"q": sq, "chi50": {str(o): byom[o]["chi50"] for o in byom},
                                         "flags": {str(o): byom[o]["flag"] for o in byom}}
            L.append(f"| {prec} | {case} | " + " | ".join(chi50_line(byom[o]) if o in byom else "-" for o in cx.B_OMS)
                     + f" | {f3(sq['q'])} ({ci(sq['q95'])}) | {f3(sq.get('X0'))} |")
    L += ["", "## SR (omega 1.5, chi 0.3)", "",
          "| prec | case | N | sd (95 %) | sd_pred | ratio | kappa_eff | kappa_pred | kappa / rest (meas) |",
          "|---|---|---|---|---|---|---|---|---|"]
    rest = {p["prec"]: p for p in T if p["case"] == "rest"}
    for p in sorted(T, key=lambda p: (p["prec"], p["case"])):
        L.append(f"| {p['prec']} | {p['case']} | {p['n']} | {f3(p['sd'])} ({ci(p['sd95'])}) | {f3(p.get('sd_pred'))} | "
                 f"{f3(p.get('ratio_sd'))} | {f3(p['kappa_eff'])} | "
                 f"{f3(np.mean(p['kappa_pred'])) if 'kappa_pred' in p else '-'} | "
                 f"{f3(p['kappa_eff'] / rest[p['prec']]['kappa_eff']) if p['prec'] in rest else '-'} |")
    write("E", res, L)
    return res


def analyse_F():
    G = rtn_groups("F")
    GE = [g for g in rtn_groups("E") if g["case"] == "rest"]  # the single-mode reference (same design)
    T = sr_table("F")
    res = {"groups": G, "sr": T, "ratio": {}}
    L = ["# Test F: a second mode (scripts/counterexamples.py)", "",
         "Column, slow mode U1 = 0.01 sin(k y) plus U2 sin(m k y), m in {3, 8, N/4}, U2/U1 in {0.1, 1, 10}; beta of the "
         "slow mode (sin projection).  RtN chi50 per omega against the single mode (test E 'rest', same design).", "",
         "| prec | m | U2/U1 | omega 1.2: chi50, ratio (95 %) | 1.5 | 1.9 | q |", "|---|---|---|---|---|---|---|"]
    for prec in cx.PRECS:
        ref = {g["om"]: g for g in GE if g["prec"] == prec}
        L.append(f"| {prec} | single | - | " + " | ".join(chi50_line(ref[o]) if o in ref else "-" for o in cx.B_OMS)
                 + f" | {f3(slope_q(sorted(ref.values(), key=lambda g: -g['kn']))['q'])} |")
        for m in cx.F_M:
            for rr in cx.F_RATIO:
                recs = {g["om"]: g for g in G if g["prec"] == prec and g["m2"] == str(m) and g["ratio"] == rr}
                cells = []
                for o in cx.B_OMS:
                    if o in recs and o in ref:
                        rc = ratio_ci(recs[o], ref[o])
                        res["ratio"][f"{prec}|{m}|{rr}|{o}"] = {**rc, "chi50": recs[o]["chi50"], "flag": recs[o]["flag"]}
                        cells.append(f"{chi50_line(recs[o])}, {f3(rc['ratio'])} ({ci(rc['r95'])})")
                    else:
                        cells.append("-")
                sq = slope_q(sorted(recs.values(), key=lambda g: -g["kn"]))
                L.append(f"| {prec} | {m} | {rr} | " + " | ".join(cells) + f" | {f3(sq['q'])} |")
    L += ["", "## SR (omega 1.5, chi 0.3)", "", "| prec | m | U2/U1 | N | sd (95 %) | sd_pred | ratio |",
          "|---|---|---|---|---|---|---|"]
    for p in T:
        L.append(f"| {p['prec']} | {p['m2']} | {p['ratio']} | {p['n']} | {f3(p['sd'])} ({ci(p['sd95'])}) | "
                 f"{f3(p.get('sd_pred'))} | {f3(p.get('ratio_sd'))} |")
    write("F", res, L)
    return res


def analyse_H():
    P = preds("H")
    ops = {(r["prec"], r["omega"]): r for r in json.load(open(os.path.join(RES, "counterexamples_pred_H_ops.json")))}
    pts = []
    for r in rows("H"):
        bw = np.array([x for x in r["beta"] if x is not None], float)
        b1 = np.array([x for x in r.get("beta_1", []) if x is not None and np.isfinite(x)], float)
        p = P.get(run_key(r), {})
        rec = {k: r.get(k) for k in ("block", "prec", "scheme", "n", "om", "nu", "kn_t", "chi_t")}
        rec.update({"chi": r["chi"], "kn": r["kn"], "beta_w": float(bw.mean()) if len(bw) else math.nan,
                    "beta_1": float(b1.mean()) if len(b1) else math.nan, "c_pred": p.get("c", math.nan)})
        rec["c_w"] = rec["beta_w"] * r["chi"]
        rec["c_1"] = rec["beta_1"] * r["chi"]
        bp = rec["c_pred"] / r["chi"]
        rec["beta_pred"] = bp
        rec["win_ok"] = 0.01 < bp < 0.5
        rec["fp_ok"] = bp < 3
        pts.append(rec)
    res = {"points": pts}
    L = ["# Test H: rounding toward zero (scripts/counterexamples.py)", "",
         "c_w = beta (window [0.2, 1]) chi, c_1 = beta_1 (first passage through e^-1) chi, c_pred = single-step RZ bias "
         "(sample_c).  Window evaluated where the predicted beta is in 0.01-0.5, first passage where it is < 3.", "",
         "## Points", "", "| block | prec | scheme | omega / Kn | N | chi | beta_pred | c_pred | c_w | c_1 | c_w / c_pred | "
         "c_1 / c_pred |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for q in sorted(pts, key=lambda q: (q["block"], q["prec"], q["scheme"], q["om"] or 0, q["kn_t"] or 0, q["n"])):
        cw = q["c_w"] if q["win_ok"] else math.nan
        c1 = q["c_1"] if q["fp_ok"] else math.nan
        L.append(f"| {q['block']} | {q['prec']} | {q['scheme']} | {q['om'] or q['kn_t']} | {q['n']} | {f3(q['chi'])} | "
                 f"{f3(q['beta_pred'])} | {f3(q['c_pred'])} | {f3(cw)} | {f3(c1)} | {f3(cw / q['c_pred'])} | "
                 f"{f3(c1 / q['c_pred'])} |")
    # H1 count check
    def within(v):
        v = np.array([x for x in v if np.isfinite(x)])
        return (100 * np.mean((v >= 0.9) & (v <= 1.1)) if len(v) else math.nan), len(v),             (float(np.exp(np.mean(np.log(v)))) if len(v) else math.nan)
    L += ["", "## Summary", ""]
    for blk in ("H1", "H3", "H2", "H4"):
        sel = [q for q in pts if q["block"] == blk]
        w = within([q["c_w"] / q["c_pred"] for q in sel if q["win_ok"]])
        f = within([q["c_1"] / q["c_pred"] for q in sel if q["fp_ok"]])
        a = within([q["c_w"] / q["c_1"] for q in sel if q["win_ok"] and q["fp_ok"]])
        res[f"{blk}_count"] = {"window": w, "passage": f, "window_vs_passage": a}
        L.append(f"* {blk}: c_w / c_pred within 0.9-1.1 at {f3(w[0])} % of {w[1]} (gm {f3(w[2])}); c_1 / c_pred at "
                 f"{f3(f[0])} % of {f[1]} (gm {f3(f[2])}); c_w / c_1 at {f3(a[0])} % of {a[1]} (gm {f3(a[2])})")
    # H1 + H4: c(omega), proportional and affine
    L += ["", "## c(omega): proportional against affine (fp32, and 16-bit points with the window valid)", "",
          "| prec | omega | c (estimator, points) | c / omega | kappa_post (count) | B = (c - kappa_post) / omega |",
          "|---|---|---|---|---|---|"]
    res["comega"] = []
    for prec in ("fp16", "bf16", "fp32"):
        for om in cx.H_OMS:
            sel = [q for q in pts if q["prec"] == prec and q["om"] == om and q["scheme"] == "lbm" and
                   (q["win_ok"] if prec != "fp32" else True)]
            if not sel:
                continue
            c = float(np.mean([q["c_w"] for q in sel]))
            kp = ops.get((prec if prec != "fp32" else "fp16", om), {}).get("kappa_post", math.nan)
            kp32 = float(np.mean([ops[(pp, om)]["kappa_post"] for pp in cx.PRECS])) if prec == "fp32" else kp
            B = (c - kp32) / om
            res["comega"].append({"prec": prec, "om": om, "c": c, "c_over_om": c / om, "kappa_post": kp32, "B": B,
                                  "npts": len(sel)})
            L.append(f"| {prec} | {om} | {f3(c)} (window, {len(sel)}) | {f3(c / om)} | {f3(kp32)} | {f3(B)} |")
    for prec in ("fp16", "bf16", "fp32"):
        cc = [x for x in res["comega"] if x["prec"] == prec]
        if len(cc) >= 2:
            co = np.array([x["c_over_om"] for x in cc])
            BB = np.array([x["B"] for x in cc if np.isfinite(x["B"])])
            L.append(f"* {prec}: c / omega {co.min():.2f}-{co.max():.2f} (spread +-{50 * (co.max() / co.min() - 1):.0f} %"
                     f" around the midpoint, omega {cc[0]['om']}-{cc[-1]['om']}); B {BB.min():.2f}-{BB.max():.2f} "
                     f"(+-{50 * (BB.max() / BB.min() - 1):.0f} %)")
    # H3 ratios
    L += ["", "## H3: equilibrium form (ratio to horner on the same point)", "",
          "| prec | omega | N | form | measured c_w ratio | c_1 ratio | predicted ratio |", "|---|---|---|---|---|---|---|"]
    H1 = {(q["prec"], q["om"], q["n"]): q for q in pts if q["block"] == "H1"}
    res["H3"] = []
    for q in sorted([q for q in pts if q["block"] == "H3"], key=lambda q: (q["prec"], q["om"], q["n"], q["scheme"])):
        h = H1.get((q["prec"], q["om"], q["n"]))
        if not h:
            continue
        rw = q["c_w"] / h["c_w"] if q["win_ok"] and h["win_ok"] else math.nan
        r1 = q["c_1"] / h["c_1"] if q["fp_ok"] and h["fp_ok"] else math.nan
        rp = q["c_pred"] / h["c_pred"]
        res["H3"].append({"prec": q["prec"], "om": q["om"], "n": q["n"], "form": q["scheme"], "rw": rw, "r1": r1,
                          "rp": rp})
        L.append(f"| {q['prec']} | {q['om']} | {q['n']} | {q['scheme']} | {f3(rw)} | {f3(r1)} | {f3(rp)} |")
    # H2 FTCS
    L += ["", "## H2: FTCS d under RZ (c_FD against Kn per chi line; LBM count c at omega = 1/(Kn + 1/2) for "
          "comparison)", "", "| prec | chi | Kn: c_FD (passage) | slope d ln c / d ln(Kn + 1/2) |", "|---|---|---|---|"]
    res["H2"] = []
    for prec in cx.PRECS:
        for chi in cx.H_CHI_FD:
            sel = sorted([q for q in pts if q["block"] == "H2" and q["prec"] == prec and q["chi_t"] == chi],
                         key=lambda q: q["kn"])
            if not sel:
                continue
            cs = [q["c_1"] for q in sel]
            sl_ = float(np.polyfit(np.log([q["kn"] + 0.5 for q in sel]), np.log(cs), 1)[0]) if len(sel) >= 2 else math.nan
            res["H2"].append({"prec": prec, "chi": chi, "kn": [q["kn"] for q in sel], "c": cs, "slope": sl_})
            L.append(f"| {prec} | {chi} | " + "; ".join(f"{q['kn']:.3g}: {f3(q['c_1'])}" for q in sel)
                     + f" | {f3(sl_)} |")
    write("H", res, L)
    return res


def analyse_R():
    G = rtn_groups("R")
    T = sr_table("R")
    R_ = rows("R")
    P = preds("R")
    res = {"groups": G, "sr": T}
    L = ["# Test R: rotated and reflected wave, same kernel and index order (scripts/counterexamples.py)", "",
         "col: u_x(y) on NX = 1, NY = N; rot: u_y(x) on NX = N, NY = 1; ref: y -> -y.  Same dithered state mapped "
         "exactly, lbmlp.fast for all three; beta measured after mapping back.", "",
         "## R1 / R5: RtN chi50 and paired beta", "",
         "| prec | omega | col chi50 | rot chi50 | rot / col (95 %) | ref chi50 | ref / col (95 %) |", "|---|---|---|---|---|---|---|"]
    res["ratio"] = {}
    for prec in cx.PRECS:
        for om in cx.R_OMS:
            g = {x["tf"]: x for x in G if x["prec"] == prec and x["om"] == om}
            if "col" not in g:
                continue
            cells = []
            for tf in ("rot", "ref"):
                rc = ratio_ci(g[tf], g["col"]) if tf in g else {"ratio": math.nan, "r95": [math.nan] * 2}
                res["ratio"][f"{prec}|{om}|{tf}"] = {**rc, "chi50": g[tf]["chi50"] if tf in g else None}
                cells.append(f"{chi50_line(g[tf]) if tf in g else '-'} | {f3(rc['ratio'])} ({ci(rc['r95'])})")
            L.append(f"| {prec} | {om} | {chi50_line(g['col'])} | " + " | ".join(cells) + " |")
    # paired beta per configuration
    by = {}
    for r in R_:
        if r["kind"] != "rtn":
            continue
        by.setdefault((r["prec"], r["om"], r["n"]), {})[r["tf"]] = r["b"]
    L += ["", "| prec | omega | transformation | configs | median |d beta| | max |d beta| | beyond 2 se | "
          "|d beta| > 0.1 |", "|---|---|---|---|---|---|---|---|"]
    res["paired"] = {}
    for prec in cx.PRECS:
        for om in cx.R_OMS:
            for tf in ("rot", "ref"):
                ds, beyond = [], []
                for (p_, o_, n_), v in by.items():
                    if p_ != prec or o_ != om or "col" not in v or tf not in v:
                        continue
                    a, b = v[tf], v["col"]
                    if len(a) < 2 or len(b) < 2:
                        continue
                    d = float(a.mean() - b.mean())
                    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                    ds.append(abs(d))
                    beyond.append(abs(d) > 2 * se if se > 0 else abs(d) > 0)
                if ds:
                    ds = np.array(ds)
                    res["paired"][f"{prec}|{om}|{tf}"] = {"n": len(ds), "median": float(np.median(ds)),
                                                         "max": float(ds.max()), "beyond": float(np.mean(beyond)),
                                                         "gt01": float(np.mean(ds > 0.1))}
                    L.append(f"| {prec} | {om} | {tf} | {len(ds)} | {f3(np.median(ds))} | {f3(ds.max())} | "
                             f"{100 * np.mean(beyond):.0f} % | {100 * np.mean(ds > 0.1):.0f} % |")
    L += ["", "## R2: SR", "", "| prec | omega | N | sd col (95 %) | sd rot (95 %) | rot / col | pred rot / col |",
          "|---|---|---|---|---|---|---|"]
    res["sr_ratio"] = []
    for prec in cx.PRECS:
        for om in cx.R_OMS:
            pp = {p["tf"]: p for p in T if p["prec"] == prec and p["om"] == om}
            if "col" in pp and "rot" in pp:
                rr = pp["rot"]["sd"] / pp["col"]["sd"]
                rp = pp["rot"].get("sd_pred", math.nan) / pp["col"].get("sd_pred", math.nan)
                res["sr_ratio"].append({"prec": prec, "om": om, "ratio": rr, "pred": rp})
                L.append(f"| {prec} | {om} | {pp['col']['n']} | {f3(pp['col']['sd'])} ({ci(pp['col']['sd95'])}) | "
                         f"{f3(pp['rot']['sd'])} ({ci(pp['rot']['sd95'])}) | {f3(rr)} | {f3(rp)} |")
    L += ["", "## R3: RZ (fp16)", "", "| omega | N | c_w col | c_w rot | rot / col | c_1 col | c_1 rot | rot / col | "
          "pred rot / col |", "|---|---|---|---|---|---|---|---|---|"]
    res["rz"] = []
    rz = {}
    for r in R_:
        if r["kind"] == "rz":
            bw = np.array([x for x in r["beta"] if x is not None], float)
            b1 = np.array([x for x in r.get("beta_1", []) if x is not None and np.isfinite(x)], float)
            rz[(r["om"], r["n"], r["tf"])] = (bw.mean() * r["chi"], b1.mean() * r["chi"],
                                              P.get(run_key(r), {}).get("c", math.nan))
    for (om, n, tf), v in sorted(rz.items()):
        if tf != "col" or (om, n, "rot") not in rz:
            continue
        w = rz[(om, n, "rot")]
        res["rz"].append({"om": om, "n": n, "cw": [v[0], w[0]], "c1": [v[1], w[1]], "pred": [v[2], w[2]]})
        L.append(f"| {om} | {n} | {f3(v[0])} | {f3(w[0])} | {f3(w[0] / v[0])} | {f3(v[1])} | {f3(w[1])} | "
                 f"{f3(w[1] / v[1])} | {f3(w[2] / v[2])} |")
    write("R", res, L)
    return res


def analyse(test):
    return {"R": analyse_R, "A": analyse_A, "B": analyse_B, "C": analyse_C, "D": analyse_D, "E": analyse_E, "F": analyse_F,
            "H": analyse_H}[test]()


def figure(test):
    import counterexamples_figures as cf
    cf.figure(test)
