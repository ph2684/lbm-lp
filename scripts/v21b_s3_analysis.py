"""v21b stage 3: the registered criteria of notes/v21b-prereg.md section 11.10 (with the predictions of 11.4 that it
keeps), evaluated on the stage-3 records and the stage-1 records that the design reuses (G2, the walk arms of G3).

    uv run --no-project --with numpy python scripts/v21b_s3_analysis.py
        reads results/v21b_s3.jsonl.gz (stage 3) and results/v21b_runs.jsonl.gz (stages 1-2)
        -> results/v21b_s3.md, results/v21b_s3.json

Committed before any stage-3 record was read.  Nothing is fitted to the runs: every prediction is computed from the
kick records (G11k, G13k) by the formulas of section 11.10, and every other value uses the estimator of its older
analysis (cited per block).  ``compute()`` returns the values; ``paper/scripts/v21_numbers.py`` formats the macros
from them.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")

EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
O95, O98, O99 = 1.9498533478, 1.9796908076, 1.99  # 2 - omega = 0.0501, 0.0203, 0.01 (OB, OA, OC of v21b_runs)
REST, CROSS, ALONG = (0.0, 0.0), (0.0, 0.08), (0.08, 0.0)
FMTS = ("bf16", "fp16")
NN = [(n, O95) for n in (24, 38, 66, 96)] + [(n, O98) for n in (24, 38, 66)]  # the N x N cells of G13
LINE = [(n, O95) for n in (16, 24, 48, 96, 192)] + [(n, O98) for n in (16, 24, 48, 96)]  # the 1 x N cells of G11


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def near(a, b, tol=2e-4):
    return abs(a - b) < tol


def flow(s):
    return (s.get("U0x", 0.0), s.get("U0y", 0.0))


def load(name):
    p = os.path.join(RES, name)
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


class Rec:
    def __init__(self, rows):
        self.rows = rows

    def get(self, blk, prec, nx, ny, om, fl=REST, coll="proj", arith=None, rnd="sr", drv=None, **kw):
        out = []
        for r in self.rows:
            s = r["spec"]
            if (s["blk"], s["prec"], s["nx"], s["ny"], s["coll"], s.get("arith"), s["rounding"]) != \
                    (blk, prec, nx, ny, coll, arith, rnd) or not near(s["om"], om) or flow(s) != fl:
                continue
            if drv and s["drv"] != drv:
                continue
            if all(s.get(k) == v for k, v in kw.items()):
                out.append(r)
        assert len(out) == 1, (blk, prec, nx, ny, om, fl, coll, arith, rnd, kw, len(out))
        return out[0]


def arr(v):
    return np.array([[np.nan if a is None else a for a in row] for row in v], float)


def theta_end(r):
    """Unwrapped phase of each replica at one decay time (the last record)."""
    return np.unwrap(arr(r["theta"]), axis=0)[-1]


def rms(x):
    return float(np.sqrt(np.nanmean(np.asarray(x, float) ** 2)))


def theta_rms(r):
    return rms(theta_end(r))


def dA_end(r):
    return arr(r["dA"])[-1]


def var_theta(nx, ny, om, prec, lamts, D, T):
    """v13_square.var_theta: Var theta at step T = (k eps / 36 N_x N_y)^2 sum_{s<=T} D(s) (T - s + 1)^2, D linear in
    lambda s between the snapshots."""
    k = 2 * math.pi / ny
    lam = nu_of(om) * k * k
    s = np.arange(1, T + 1, dtype=float)
    ds = np.interp(lam * s, lamts, D)
    kc = k * EPS[prec] / (36.0 * nx * ny)
    return float(kc * kc * np.sum(ds * (T - s + 1) ** 2))


def kick(R, prec, nx, ny, om, coll, arith=None, blk=None):
    r = R.get(blk or ("G11k" if nx == 1 else "G13k"), prec, nx, ny, om, coll=coll, arith=arith, drv="v14c")
    return r["rows"]


def theta_pred(r, K):
    s = r["spec"]
    return math.sqrt(var_theta(s["nx"], s["ny"], s["om"], s["prec"], [x["lamt"] for x in K], [x["D"] for x in K],
                               int(r["steps"])))


def frac(xs, lo, hi):
    return sum(lo <= x <= hi for x in xs), len(xs)


# ------------------------------------------------------------------------------------------ G11: the walk on 1 x N --

def line_rec(R, prec, n, om, coll):
    """The walk record of a G11 cell: proj at 1.95 with N <= 96 is the walk arm of G3 (stage 1)."""
    blk = "G3" if (coll == "proj" and near(om, O95) and n < 192) else "G11"
    return R.get(blk, prec, 1, n, om, coll=coll, drv="line", marks=100, qcorr=None), blk


def kx_end(r):
    """k X_r at one decay time per replica: X_r(t_m) the trapezoid sum over the records of V = dJ_y eps / (36 N_x N_y)
    (the estimator change of \\vxTcorr)."""
    s = r["spec"]
    t = np.array(r["t"], float)
    V = arr(r["dJy"]) * EPS[s["prec"]] / (36.0 * s["nx"] * s["ny"])
    X = np.concatenate([np.zeros((1, V.shape[1])), np.cumsum(0.5 * (V[1:] + V[:-1]) * np.diff(t)[:, None], axis=0)])
    return 2 * math.pi / s["ny"] * X[-1]


def walk_line(R):
    """G11 (and the walk arms of G3 at 1.95): the predicted phase, the correlation of theta and k X, T6."""
    pts = []
    cor = {}
    for prec in FMTS:
        for n, om in LINE:
            for coll in ("std", "proj"):
                r, blk = line_rec(R, prec, n, om, coll)
                K = kick(R, prec, 1, n, om, coll)
                th, tp = theta_rms(r), theta_pred(r, K)
                c = cor.setdefault(coll, [[], []])
                c[0] += list(theta_end(r))
                c[1] += list(kx_end(r))
                # not registered (added after the records were read): T6 on the modulus ln(1 + dA) alone
                mod = t6_cell(dict(r, theta=[[0.0] * len(x) for x in r["theta"]]), K)
                pts.append({"prec": prec, "N": n, "om": om, "coll": coll, "blk": blk, "reps": r["spec"]["reps"],
                            "theta_rms": th, "theta_pred": tp, "ratio": th / tp, "t6": t6_cell(r, K), "t6_mod": mod})
    win = [p for p in pts if 0.05 <= p["theta_pred"] <= 2]
    k3, n3 = frac([p["ratio"] for p in win], 1 / 1.5, 1.5)
    corr = {c: float(np.corrcoef(np.array(v[0]), np.array(v[1]))[0, 1]) for c, v in cor.items()}
    std = [p["ratio"] for p in win if p["coll"] == "std"]
    out = {"points": pts, "window_n": n3, "within_1.5": k3,
           "T3_pass": k3 >= 0.9 * n3,
           "Tstd_range": [min(std), max(std)], "Tstd_pass": all(1.0 <= x <= 1.6 for x in std),
           "corr": corr, "Tcorr": min(corr.values()), "Tcorr_pass": min(corr.values()) >= 0.99,
           "reps": sum(p["reps"] for p in pts)}
    out["T6"] = t6_summary(pts)
    out["T6_mod"] = t6_summary([dict(p, t6=p["t6_mod"]) for p in pts])  # not registered
    return out


def t6_cell(r, K):
    """T6 on one G11 cell: beta_hat = -T x the least-squares slope of ln[(1 + dA) cos theta] over 0.2 <= t/T <= 1, per
    replica; sd_pred^2 = T^2 sum_s q(s) G(s)^2, q = kappa eps^2 / (N_x N_y), G(s) = sum_{t_m >= s} g_m."""
    s = r["spec"]
    T = float(r["T"])
    t = np.array(r["t"], float)
    w = (t / T >= 0.2 - 1e-9) & (t / T <= 1 + 1e-9)
    a = (1 + arr(r["dA"])) * np.cos(arr(r["theta"]))
    a = a[w]
    ok = np.all(a > 0, axis=0) & np.all(np.isfinite(a), axis=0)
    tw = t[w]
    g = (tw - tw.mean()) / np.sum((tw - tw.mean()) ** 2)
    y = np.log(a[:, ok])
    beta = -T * (g[:, None] * y).sum(0)
    lam = 1.0 / T
    steps = np.arange(1, int(round(tw[-1])) + 1, dtype=float)
    kap = np.interp(lam * steps, [x["lamt"] for x in K], [x["kappa"] for x in K])
    q = kap * EPS[s["prec"]] ** 2 / (s["nx"] * s["ny"])
    cg = np.concatenate([[0.0], np.cumsum(g)])  # tw ascending: G(s) = sum of g over the marks with t_m >= s
    G = cg[-1] - cg[np.searchsorted(tw, steps, side="left")]
    sd_pred = T * math.sqrt(float(np.sum(q * G * G)))
    sd = float(np.std(beta, ddof=1))
    return {"sd": sd, "sd_pred": sd_pred, "ratio": sd / sd_pred, "left_out": int((~ok).sum()),
            "mean_beta": float(beta.mean())}


def t6_summary(pts):
    out = {}
    for coll in ("std", "proj"):
        for prec in FMTS:
            for om in (O95, O98):
                v = [p["t6"]["ratio"] for p in pts if (p["coll"], p["prec"]) == (coll, prec) and near(p["om"], om)
                     and math.isfinite(p["t6"]["ratio"])]  # a cell with < 2 replicas kept has no sd
                k, n = frac(v, 0.8, 1.25)
                out[f"{coll} {prec} {om:.2f}"] = {"gm": float(np.exp(np.mean(np.log(v)))), "in": k, "n": n,
                                                  "range": [min(v), max(v)]}
        v = [p["t6"]["ratio"] for p in pts if p["coll"] == coll and math.isfinite(p["t6"]["ratio"])]
        k, n = frac(v, 0.8, 1.25)
        out[f"{coll} all"] = {"gm": float(np.exp(np.mean(np.log(v)))), "in": k, "n": n}
    # registered predictions: BF16 at both omega geometric mean above 1.25 (fails); FP16 within 0.9-1.11 with >= 80 %
    # within 0.8-1.25
    out["pred"] = {}
    for coll in ("std", "proj"):
        for om in (O95, O98):
            b, f = out[f"{coll} bf16 {om:.2f}"], out[f"{coll} fp16 {om:.2f}"]
            out["pred"][f"{coll} {om:.2f}"] = {"bf16_gm_above_1.25": b["gm"] > 1.25,
                                               "fp16_as_predicted": 0.9 <= f["gm"] <= 1.11 and f["in"] >= 0.8 * f["n"]}
    out["left_out"] = sum(p["t6"]["left_out"] for p in pts)
    out["no_sd"] = [f"{p['coll']} {p['prec']} {p['N']} {p['om']:.2f}" for p in pts if not math.isfinite(p["t6"]["ratio"])]
    return out


# --------------------------------------------------------------------------- G13 (+ G2): the walk on N x N ----------

def walk_square(R, L):
    rows = []
    for prec in FMTS:
        for n, om in NN:
            for coll in ("std", "proj"):
                if coll == "proj" and near(om, O95):
                    r = R.get("G2", prec, n, n, om, coll="proj", qcorr=None)  # the uncorrected arm of G2 (stage 1)
                else:
                    r = R.get("G13", prec, n, n, om, coll=coll, qcorr=None)
                K = kick(R, prec, n, n, om, coll)
                th, tp = theta_rms(r), theta_pred(r, K)
                rows.append({"prec": prec, "N": n, "om": om, "coll": coll, "theta_rms": th, "theta_pred": tp,
                             "ratio": th / tp})
    rat = [x["ratio"] for x in rows]
    k, n = frac(rat, 1 / 1.5, 1.5)
    pj = [x for x in rows if x["coll"] == "proj"]
    kp, np_ = frac([x["ratio"] for x in pj], 1 / 1.5, 1.5)
    bfp = [x for x in pj if x["prec"] == "bf16"]
    out = {"rows": rows, "in": k, "n": n, "proj_in": kp, "proj_n": np_,
           "pass": k >= 0.8 * n and all(1 / 1.5 <= x["ratio"] <= 1.5 for x in bfp)}
    # \vxAa: ln[theta_rms(N x N) / theta_rms(1 x N)] / ln N at N = 24, 96 (1.95) and 24 (1.98)
    lt = {(p["prec"], p["N"], round(p["om"], 2), p["coll"]): p["theta_rms"] for p in L["points"]}
    sq = {(x["prec"], x["N"], round(x["om"], 2), x["coll"]): x["theta_rms"] for x in rows}
    sl = []
    for prec in FMTS:
        for coll in ("std", "proj"):
            for n, om in ((24, 1.95), (96, 1.95), (24, 1.98)):
                k_ = (prec, n, om, coll)
                sl.append({"prec": prec, "coll": coll, "N": n, "om": om,
                           "slope": math.log(sq[k_] / lt[k_]) / math.log(n)})
    out["Aa"] = sl
    out["Aa_pass"] = all(-0.6 <= x["slope"] <= -0.4 for x in sl)
    return out


# ------------------------------------------------------------------------- G13k: the kicks on N x N (v14 V c, P1) --

def kicks_square(R):
    rows = []
    for prec in FMTS:
        for n, om in NN:
            b, c, p = (kick(R, prec, n, n, om, *a) for a in (("std",), ("proj", "fp32"), ("proj",)))
            for xb, xc, xp in zip(b, c, p):
                rows.append({"prec": prec, "N": n, "om": om, "lamt": xc["lamt"],
                             "kapR": xp["kappa"] / xc["kappa"], "DR": xp["D"] / xc["D"],
                             "kapB": xb["kappa"] / xc["kappa"], "DB": xb["D"] / xc["D"],
                             "PD": xc["D"] / xc["floor_y"] if xc["lamt"] == 0.0 else None})
    out = {"rows": rows}
    for q in ("kapR", "DR", "kapB", "DB"):
        v = [x[q] for x in rows]
        out[q] = [min(v), max(v)]
    pd = [x["PD"] for x in rows if x["PD"] is not None]
    out["PD"] = [min(pd), max(pd)]
    out["PD_n"] = len(pd)
    out["Vc1_kap"] = frac([x["kapR"] for x in rows], 0.7, 1.4)
    out["Vc1_D"] = frac([x["DR"] for x in rows], 0.7, 1.4)
    out["Vc2"] = all(x["kapB"] >= 5 and x["DB"] >= 5 for x in rows)
    out["P1_in"] = frac(pd, 0.8, 1.25)
    return out


# ----------------------------------------------------------------- G14: attribution and RtN on N x N (v14 V b, M T) --

def attribution(R):
    acc = []
    for prec in FMTS:
        for n, om in NN:  # at rest: the uncorrected fully 16-bit proj of G2 (1.95) and G13 (1.98)
            a = R.get("G2" if near(om, O95) else "G13", prec, n, n, om, coll="proj", qcorr=None)
            c = R.get("G14", prec, n, n, om, arith="fp32", qcorr=None)
            acc.append({"prec": prec, "N": n, "om": om, "flow": REST, "ratio": theta_rms(a) / theta_rms(c)})
        for n in (24, 38):
            for om in (O95, O98):
                for fl in (CROSS, ALONG):
                    a = R.get("G14", prec, n, n, om, fl, qcorr=None)
                    c = R.get("G14", prec, n, n, om, fl, arith="fp32", qcorr=None)
                    acc.append({"prec": prec, "N": n, "om": om, "flow": fl, "ratio": theta_rms(a) / theta_rms(c)})
    v = [x["ratio"] for x in acc]
    k, n = frac(v, 0.7, 1.4)
    med = statistics.median(v)
    out = {"acc": acc, "range": [min(v), max(v)], "in": k, "n": n, "median": med,
           "pass": k >= 13 / 15 * n and 0.9 <= med <= 1.15}
    # \vyCorr: momentum only over uncorrected (proj fully 16-bit), at rest (G2) and across (G2 over G14 i)
    cr = []
    for prec in FMTS:
        for n_ in (24, 38, 66, 96):
            k_ = R.get("G2", prec, n_, n_, O95, qcorr=1, qmass=None)
            u = R.get("G2", prec, n_, n_, O95, qcorr=None)
            cr.append(_corr_row(prec, n_, REST, k_, u))
        for n_ in (24, 38):
            k_ = R.get("G2", prec, n_, n_, O95, CROSS, qcorr=1, qmass=None)
            u = R.get("G14", prec, n_, n_, O95, CROSS, qcorr=None)
            cr.append(_corr_row(prec, n_, CROSS, k_, u))
    out["corr"] = cr
    out["corr_range"] = [min(x["ratio"] for x in cr), max(x["ratio"] for x in cr)]
    out["corr_Vb3"] = all(x["ratio"] <= 0.3 and abs(x["z"]) <= 3 for x in cr)
    # (iii) BGK fully 16-bit RtN, BF16, across and along: the amplitude removed within a decay time
    bg = []
    for n_ in (24, 38):
        for om in (O95, O98):
            for fl in (CROSS, ALONG):
                r = R.get("G14", "bf16", n_, n_, om, fl, coll="std", rnd="rne", ysh=1)
                bg.append({"N": n_, "om": om, "flow": fl, "loss_pct": -100 * float(np.nanmean(dA_end(r))),
                           "nf": max(r.get("nf", [0]))})
    out["rtn_bgk"] = bg
    # (iv) the mixed arm with an RtN store at rest: the mean amplitude error at one decay time
    st = []
    for prec in FMTS:
        for n_, om in [(n_, O95) for n_ in (24, 38, 66, 96)] + [(24, O98), (38, O98)]:
            r = R.get("G14", prec, n_, n_, om, arith="fp32", rnd="rne", ysh=1)
            st.append({"prec": prec, "N": n_, "om": om, "loss_pct": -100 * float(np.nanmean(dA_end(r)))})
    out["store"] = st
    b = [x["loss_pct"] for x in st if x["prec"] == "bf16"]
    h_ = max(abs(x["loss_pct"]) for x in st if x["prec"] == "fp16")
    out["store_bf16"] = [min(b), max(b)]
    out["store_fp16_max"] = h_
    out["store_rat"] = min(b) / h_
    return out


def _corr_row(prec, n, fl, k, u):
    dk, du = dA_end(k), dA_end(u)
    se = math.hypot(np.nanstd(dk, ddof=1) / math.sqrt(np.isfinite(dk).sum()),
                    np.nanstd(du, ddof=1) / math.sqrt(np.isfinite(du).sum()))
    return {"prec": prec, "N": n, "flow": fl, "ratio": theta_rms(k) / theta_rms(u),
            "z": float((np.nanmean(dk) - np.nanmean(du)) / se)}


# -------------------------------------------------------------------------- G15, G15m: single SR steps (v16 W) ------

def single_steps(R):
    tab = []
    for r in R.rows:
        s = r["spec"]
        if s["blk"] not in ("G15", "G15m"):
            continue
        arm = ("mixed " if s.get("arith") else "") + f"{s['coll']}/{s['rates']}"
        for x in r["rows"]:
            tab.append({"blk": s["blk"], "prec": s["prec"], "om": s["om"], "U": s["U"], "arm": arm, **x})
    w = [d for d in tab if d["blk"] == "G15"]
    pairs = (("Dy", "floor_y"), ("Dx", "floor_x"), ("Dm", "floor_m"), ("kappa", "kappa_floor"))
    q1 = [d[a] / d[b] for d in w if d["arm"] == "proj/bgk" for a, b in pairs]
    k1, n1 = frac(q1, 0.9, 1.1)
    hi = [d for d in w if d["om"] >= 1.9]

    def rr(arm, a, b):
        v = [d[a] / d[b] for d in hi if d["arm"] == arm]
        return [min(v), max(v)]
    mx = [d for d in w if d["arm"] == "mixed proj/bgk"]

    def q(ds):
        v = [d[a] / d[b] for d in ds for a, b in pairs]
        return [min(v), max(v)]
    q3 = [d[a] / d[b] for d in mx for a, b in pairs]
    k3, n3 = frac(q3, 0.9, 1.25)
    out = {"rows": tab, "W1": {"in": k1, "n": n1, "range": [min(q1), max(q1)], "pass": k1 >= 0.8 * n1},
           "W3": {"in": k3, "n": n3, "range": [min(q3), max(q3)], "pass": k3 >= 0.8 * n3},
           "bgkD": rr("std/bgk", "Dy", "floor_y"), "bgkM": rr("std/bgk", "Dm", "floor_m"),
           "bgkK": rr("std/bgk", "kappa", "kappa_floor"), "trtD": rr("std/l4w", "Dy", "floor_y"),
           "trtM": rr("std/l4w", "Dm", "floor_m"), "trtK": rr("std/l4w", "kappa", "kappa_floor"),
           "ctlLate": q([d for d in mx if d["lamt"] == 0.6]), "ctlHi": q([d for d in mx if d["om"] >= 1.9])}
    # the BGK excess against omega (v16 W2 form, reported: D7 dropped the sentence and its macro)
    sl = {}
    for prec in FMTS:
        for lt in (0.0, 0.6):
            sel = sorted((d for d in w if d["arm"] == "std/bgk" and d["prec"] == prec and d["lamt"] == lt),
                         key=lambda d: d["om"])
            om = np.array([d["om"] for d in sel])
            for a, b in pairs[:2] + pairs[3:]:
                ex = np.array([d[a] - d[b] for d in sel])
                sl[f"{prec} {lt} {a}"] = float(np.polyfit(np.log(om), np.log(np.maximum(ex, 1e-300)), 1)[0])
    out["W2_slopes"] = sl
    # \vxkgrow: kappa on the trajectory (lambda t = 0.6) at 1.98 over that at 1.0, per format; std 3-5, proj 0.8-1.25
    g = {}
    for arm in ("std/bgk", "proj/bgk"):
        for prec in FMTS:
            k = {round(d["om"], 2): d["kappa"] for d in w if d["arm"] == arm and d["prec"] == prec and d["lamt"] == 0.6}
            g[f"{arm} {prec}"] = k[1.98] / k[1.0]
    out["kgrow"] = g
    out["kgrow_pass"] = all(3 <= g[f"std/bgk {p}"] <= 5 for p in FMTS) and \
        all(0.8 <= g[f"proj/bgk {p}"] <= 1.25 for p in FMTS)
    # \vvTrtK: kappa / (2 - omega) of TRT at U = 0.01, rows lambda t = 0 and 0.6
    t = [d for d in tab if d["blk"] == "G15m"]
    lo = [d["kappa"] / (2 - d["om"]) for d in t if d["om"] < 1.985]
    top = [d["kappa"] / (2 - d["om"]) for d in t if d["om"] > 1.985]
    out["trtK_U01"] = {"le198": [min(lo), max(lo)], "at199": [min(top), max(top)],
                   "pass": all(0.66 <= x <= 0.79 for x in lo) and all(0.6 <= x <= 0.9 for x in top)}
    return out


# ------------------------------------------------------------------------------------------------------- main -------

def compute():
    R = Rec(load("v21b_s3.jsonl.gz") + load("v21b_runs.jsonl.gz"))
    s3 = [r for r in R.rows if r["spec"]["blk"] in ("G11", "G11k", "G13", "G13k", "G14", "G15", "G15m")]
    nf = sum(1 for r in s3 if max(r.get("nf", [0])) > 0)
    jit = sorted({x for r in s3 for x in r.get("jit", [])})
    L = walk_line(R)
    return {"records": len(s3), "core_h": sum(r["seconds"] for r in s3) / 3600, "nonfinite_records": nf, "jit": jit,
            "G11": L, "G13": walk_square(R, L), "G13k": kicks_square(R), "G14": attribution(R),
            "G15": single_steps(R)}


def pf(b):
    return "pass" if b else "fail"


def rg(v, f="{:.3g}"):
    return f.format(v[0]) + "–" + f.format(v[1])


def report(X):
    L, S, K, A, W = X["G11"], X["G13"], X["G13k"], X["G14"], X["G15"]
    o = ["# v21b stage 3: registered criteria (notes/v21b-prereg.md section 11.10)", "",
         f"{X['records']} stage-3 records, {X['core_h']:.1f} core-h; records with a non-finite replica: "
         f"{X['nonfinite_records']}; compiled in a worker: {', '.join(X['jit']) or 'none'}.", "",
         "## G11: the walk on 1 × N (with the walk arms of G3 at 1.95)", "",
         "| format | N | ω | collision | θ_rms | θ_pred | ratio | T6 sd/sd_pred | left out |", "|---|---|---|---|---|---|---|---|---|"]
    for p in L["points"]:
        o.append(f"| {p['prec'].upper()} | {p['N']} | {p['om']:.2f} | {p['coll']} | {p['theta_rms']:.3g} | "
                 f"{p['theta_pred']:.3g} | {p['ratio']:.3f} | {p['t6']['ratio']:.3f} | {p['t6']['left_out']} |")
    o += ["", f"- **\\vxTthree** (≥ 90 % of the points with 0.05 ≤ θ_pred ≤ 2 within a factor of 1.5): "
          f"{L['within_1.5']} of {L['window_n']}, {pf(L['T3_pass'])}",
          f"- **\\vxTstd** (BGK ratios within 1.0–1.6): {rg(L['Tstd_range'])}, {pf(L['Tstd_pass'])}",
          f"- **\\vxTcorr** (≥ 0.99, the smaller of the two collisions): "
          + ", ".join(f"{c} {v:.4f}" for c, v in L["corr"].items()) + f", {pf(L['Tcorr_pass'])}",
          f"- replicas: {L['reps']}", "", "### T6: the variance law of the decay rate", "",
          "| collision | format | ω | geometric mean | within 0.8–1.25 | range |", "|---|---|---|---|---|---|"]
    for k, v in L["T6"].items():
        if k in ("pred", "left_out", "no_sd") or k.endswith(" all"):
            continue
        c, p, om = k.split()
        w = L["T6_mod"][k]
        o.append(f"| {c} | {p.upper()} | {om} | {v['gm']:.3f} | {v['in']} of {v['n']} | {rg(v['range'])} |"
                 f" {w['gm']:.3f}, {w['in']} of {w['n']} |")
    o[-10] = o[-10] + " not registered: modulus ln(1 + dA) only, gm and within |"
    o[-9] = o[-9] + "---|"
    o.append(f"- cells with fewer than 2 replicas kept (no sd; left out of the summary): "
             f"{', '.join(L['T6']['no_sd']) or 'none'}")
    o += [""] + [f"- {c}: geometric mean {L['T6'][c + ' all']['gm']:.3f}, {L['T6'][c + ' all']['in']} of "
                 f"{L['T6'][c + ' all']['n']} within 0.8–1.25" for c in ("std", "proj")]
    o += [f"- prediction {k}: BF16 geometric mean above 1.25 (registered failure): "
          f"{'yes' if v['bf16_gm_above_1.25'] else 'no'}; FP16 within 0.9–1.11 with ≥ 80 % in 0.8–1.25: "
          f"{'yes' if v['fp16_as_predicted'] else 'no'}" for k, v in L["T6"]["pred"].items()]
    o += [f"- replicas left out (projected amplitude not positive in the window): {L['T6']['left_out']}", "",
          "## G13: the walk on N × N (proj at 1.95 from the uncorrected arm of G2)", "",
          "| format | N | ω | collision | θ_rms | θ_pred | ratio |", "|---|---|---|---|---|---|---|"]
    for x in S["rows"]:
        o.append(f"| {x['prec'].upper()} | {x['N']} | {x['om']:.2f} | {x['coll']} | {x['theta_rms']:.3g} | "
                 f"{x['theta_pred']:.3g} | {x['ratio']:.3f} |")
    o += ["", f"- **\\vxSqpass** (≥ 80 % of the 28 pairs within 1/1.5–1.5, every BF16 proj pair): {S['in']} of "
          f"{S['n']}; proj {S['proj_in']} of {S['proj_n']}; {pf(S['pass'])}",
          "- **\\vxAa** (all 12 slopes within −0.6 to −0.4): "
          + ", ".join(f"{x['prec']} {x['coll']} {x['N']} {x['om']}: {x['slope']:.3f}" for x in S["Aa"])
          + f"; {pf(S['Aa_pass'])}", "",
          "## G13k: the kicks on N × N, against the mixed arm (v14 V c and P1)", "",
          f"- **\\vyKapR**, **\\vyDR** (proj fully 16-bit / mixed; older 0.91–1.29, 0.92–1.21): {rg(K['kapR'])}, "
          f"{rg(K['DR'])}; within 0.7–1.4: κ {K['Vc1_kap'][0]} of {K['Vc1_kap'][1]}, D {K['Vc1_D'][0]} of "
          f"{K['Vc1_D'][1]}",
          f"- **\\vyKapB**, **\\vyDB** (BGK fully 16-bit / mixed; older 63–116, 13–17): {rg(K['kapB'], '{:.0f}')}, "
          f"{rg(K['DB'], '{:.0f}')}; all ≥ 5: {'yes' if K['Vc2'] else 'no'}",
          f"- **\\vyPD** (mixed D / floor at λt = 0; older 0.83–0.96): {rg(K['PD'])} on {K['PD_n']} conditions; within "
          f"0.8–1.25: {K['P1_in'][0]} of {K['P1_in'][1]}", "",
          "## G14: attribution and RtN on N × N", "",
          "| format | N | ω | flow | θ_rms 16-bit / mixed |", "|---|---|---|---|---|"]
    for x in A["acc"]:
        o.append(f"| {x['prec'].upper()} | {x['N']} | {x['om']:.2f} | {x['flow']} | {x['ratio']:.3f} |")
    o += ["", f"- **\\vyAccTh** (13 of 15 within 0.7–1.4 as before, median within 0.9–1.15): {rg(A['range'])}, "
          f"{A['in']} of {A['n']} within 0.7–1.4, median {A['median']:.3f}; {pf(A['pass'])}",
          "- **\\vyCorr** (momentum only over uncorrected; older 0.04–0.15): "
          + ", ".join(f"{x['prec']} {x['N']} {x['flow']}: {x['ratio']:.3f} (z {x['z']:+.1f})" for x in A["corr"])
          + f"; range {rg(A['corr_range'])}; v14 Vb3 (≤ 0.3, |z| ≤ 3): {pf(A['corr_Vb3'])}",
          "- **\\vyRtnBgkA** (BGK RtN, BF16, with a uniform flow; older 95–99): "
          + ", ".join(f"{x['N']} {x['om']:.2f} {x['flow']}: {x['loss_pct']:.1f} % (nf {x['nf']})" for x in A["rtn_bgk"]),
          "- **\\vyStoreAmp** (the mixed arm with an RtN store, at rest; predicted 1.6–1.9 in BF16): "
          + ", ".join(f"{x['prec']} {x['N']} {x['om']:.2f}: {x['loss_pct']:.2f} %" for x in A["store"])
          + f"; BF16 {rg(A['store_bf16'])}; FP16 at most {A['store_fp16_max']:.3f}; ratio {A['store_rat']:.0f}", "",
          "## G15, G15m: single SR steps (v16 W)", "",
          "| format | ω | arm | λt | D_y/floor | D_x/floor | D_M/floor | κ | κ/floor |", "|---|---|---|---|---|---|---|---|---|"]
    for d in sorted(W["rows"], key=lambda d: (d["blk"], d["prec"], d["arm"], d["lamt"], d["om"])):
        o.append(f"| {d['prec'].upper()}{' (U 0.01)' if d['blk'] == 'G15m' else ''} | {d['om']:.2f} | {d['arm']} | "
                 f"{d['lamt']} | {d['Dy'] / d['floor_y']:.3g} | {d['Dx'] / d['floor_x']:.3g} | "
                 f"{d['Dm'] / d['floor_m']:.3g} | {d['kappa']:.3g} | {d['kappa'] / d['kappa_floor']:.3g} |")
    o += ["", f"- **\\vuWinc**, **\\vuWin** (proj 0.84–1.20, 92 of 112 within 0.9–1.1 before; W1: ≥ 80 %): "
          f"{rg(W['W1']['range'])}, {W['W1']['in']} of {W['W1']['n']}; {pf(W['W1']['pass'])}",
          f"- mixed arm (W3: ≥ 80 % within 0.9–1.25): {W['W3']['in']} of {W['W3']['n']}, {rg(W['W3']['range'])}; "
          f"{pf(W['W3']['pass'])}; \\vuWctlLate {rg(W['ctlLate'])}, \\vuWctlHi {rg(W['ctlHi'])}",
          f"- BGK at ω ≥ 1.9: D {rg(W['bgkD'], '{:.0f}')}, κ {rg(W['bgkK'], '{:.0f}')}, mass {rg(W['bgkM'], '{:.0f}')}; "
          f"TRT: D {rg(W['trtD'], '{:.2g}')}, κ {rg(W['trtK'], '{:.2g}')}, mass {rg(W['trtM'], '{:.0f}')}",
          "- BGK excess against ω (log-log slope, reported): "
          + ", ".join(f"{k} {v:.2f}" for k, v in W["W2_slopes"].items()),
          "- **\\vxkgrow** (std 3–5, proj 0.8–1.25): " + ", ".join(f"{k} {v:.2f}" for k, v in W["kgrow"].items())
          + f"; {pf(W['kgrow_pass'])}",
          f"- **\\vvTrtK** (0.66–0.79 at 1.9–1.98; 0.6–0.9 at 1.99): {rg(W['trtK_U01']['le198'])}, at 1.99 "
          f"{rg(W['trtK_U01']['at199'])}; {pf(W['trtK_U01']['pass'])}", ""]
    return "\n".join(o)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    X = compute()
    with open(os.path.join(RES, "v21b_s3.json"), "w", encoding="utf-8") as fh:
        json.dump(X, fh, indent=1, default=float)
    with open(os.path.join(RES, "v21b_s3.md"), "w", encoding="utf-8") as fh:
        fh.write(report(X))
    print(report(X))


if __name__ == "__main__":
    main()
