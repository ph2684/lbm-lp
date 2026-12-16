"""Does the shear-wave stagnation threshold collapse on one kinetic variable over omega < 1 and omega >= 1?

    uv run --with matplotlib python scripts/kinetic_collapse.py [--boot 1000]
        -> results/kinetic_collapse.{md,json}, results/fig_kinetic_collapse.{pdf,png}
    uv run --with matplotlib python scripts/kinetic_collapse.py --figure   # redraw the figure only
    uv run python scripts/kinetic_collapse.py --runs [--raw DIR] [--jobs 6]
        -> DIR/kinetic_runs.jsonl (the direct check of Sec. 6, committed as results/kinetic_runs.jsonl)

Re-analysis only: every row is a committed full-equilibrium BGK column shear wave at U = 1e-2 (RNE, shifted
storage, 16 replicas, beta over lambda_64 t in [0.2, 1]) from results/q_pin.json (sets Q, R),
results/second_var.json (the Table I design points), results/lineq_crossover.json (EXT, full equilibrium) and
results/omega_one.json (variant 'full').  A design point is (format, N, chi to 0.01); duplicates (reruns with
the same or another seed) keep the first source in that order.  omega = 1 exactly is excluded everywhere and
listed separately.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
PRECS = ("fp16", "bf16")
CHI_RANGE = (0.3, 3.0)  # the fit range of the manuscript; chi < 0.3 is the fp16 positive-beta branch
BAND = (-0.9, -0.1)  # rows that carry threshold information when inverted
NEAR1 = 0.05  # crossings with |1 - omega| < NEAR1 are flagged (the isolated omega = 1 stall)


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


# --- data ---------------------------------------------------------------------------------------------------

def load():
    rows, seen, dup = [], set(), {}

    def add(src, prec, n, nu, beta, se, r64=None, line=None, extra=None):
        k = 2 * math.pi / n
        chi = nu * k * k / EPS[prec]
        key = (prec, n, round(chi, 3))
        if key in seen:
            dup[src] = dup.get(src, 0) + 1
            return
        seen.add(key)
        om = 1 / (3 * nu + 0.5)
        r = {"src": src, "prec": prec, "n": n, "nu": nu, "k": k, "chi": chi, "omega": om, "tau": 1 / om,
             "beta": beta, "se": se, "r64": r64, "line": line if line is not None else round(chi, 2),
             "omega1": abs(om - 1) < 1e-9, "omega_half": abs(om - 0.5) < 1e-9}
        r.update(extra or {})
        rows.append(r)

    for r in rj("q_pin.json"):
        add("q_pin " + r["set"], r["prec"], r["n"], r["nu"], r["beta"], r["se"], r["r64"][0])
    for p in rj("second_var.json")["points"]:
        if p["flow"] == "shear" and p["U"] == 0.01 and p["prec"] in EPS:
            add("second_var", p["prec"], p["n"], p["nu"], p["beta"], p["se"])
    for r in rj("lineq_crossover.json"):
        if not r["linear"] and r["U"] == 0.01 and r["set"] in ("S60", "EXT"):
            add("lineq " + r["set"], r["prec"], r["n"], r["nu"], r["beta"], r["se"], r["r64"][0])
    for r in rj("omega_one.json")["rows"]:
        if r["var"] == "full":
            add("omega_one", r["prec"], r["n"], r["nu"], r["beta"], r["se"], r["r64"], line=r["chi0"],
                extra={"gP": r["gP"], "gQ": r["gQ"]})
    return rows, dup


def crossings(rows):
    """Model-free thresholds: along each fixed-chi line (>= 3 rows, chi in CHI_RANGE, omega = 1 excluded), sorted
    by omega, every sign change of beta + 1/2; ln nu, ln N and ln chi interpolated linearly in beta."""
    lines = defaultdict(list)
    for r in rows:
        if not r["omega1"] and CHI_RANGE[0] <= r["line"] <= CHI_RANGE[1]:
            lines[(r["prec"], r["line"])].append(r)
    out = []
    for (prec, line), L in sorted(lines.items()):
        if len(L) < 3:
            continue
        L.sort(key=lambda r: r["omega"])
        for a, b in zip(L, L[1:]):
            if (a["beta"] + 0.5) * (b["beta"] + 0.5) < 0:
                t = (-0.5 - a["beta"]) / (b["beta"] - a["beta"])
                li = {v: math.exp(math.log(a[v]) + t * math.log(b[v] / a[v])) for v in ("nu", "n", "chi")}
                om = 1 / (3 * li["nu"] + 0.5)
                out.append({"prec": prec, "line": line, "nu": li["nu"], "n": li["n"], "k": 2 * math.pi / li["n"],
                            "chi": li["chi"], "omega": om, "tau": 1 / om, "near1": abs(1 - om) < NEAR1,
                            "side": "lo" if om < 1 else "hi",
                            "rising": b["beta"] > a["beta"], "pair": [(a["n"], a["beta"]), (b["n"], b["beta"])]})
    return out


# --- candidate variables ------------------------------------------------------------------------------------
# Every candidate is V(r) with stall for V < V0 (per format).  g2 = 1 / (omega (2 - omega)) = 1 / (1 - (1 - omega)^2)
# is the AR(1) variance factor of a free mode with eigenvalue 1 - omega (flipping for omega > 1, not for omega < 1).

def g2(r):
    return 1 / (r["omega"] * (2 - r["omega"]))


# name: (V, a) with a the exponent of chi in V at fixed nu (k = (chi eps / nu)^(1/2)); log scatters are divided by
# a so that every candidate is scored in ln chi* at fixed nu.  a = 0: V cannot place a threshold in chi.
VARS = {
    # baseline family chi / nu^q = chi^(1-q) (k^2/eps)^q
    "chi (q = 0)": (lambda r: r["chi"], 1),
    "chi/sqrt(nu)": (lambda r: r["chi"] / math.sqrt(r["nu"]), 1),
    "chi/nu (q = 1)": (lambda r: r["chi"] / r["nu"], 1),
    # nu alone, L alone
    "|1 - omega|": (lambda r: abs(1 - r["omega"]), 0),
    "k = 2 pi/N": (lambda r: r["k"], 0.5),
    # cell Knudsen number (nu and L, no eps): tau k = (6 eps chi g2)^(1/2)
    "tau k": (lambda r: r["tau"] * r["k"], 0.5),
    # chi g(tau) from the collision arithmetic
    "chi g2^(1/2) (OU rms)": (lambda r: r["chi"] * math.sqrt(g2(r)), 1),
    "chi g2 (OU variance)": (lambda r: r["chi"] * g2(r), 1),
    "chi (2 sigma)^-1/2": (lambda r: r["chi"] / math.sqrt(2 * (2 - r["omega"])), 1),
    "chi / |1 - omega|": (lambda r: r["chi"] / abs(1 - r["omega"]), 1),
    "chi tau": (lambda r: r["chi"] * r["tau"], 1),
}
# Geometric-mean forms: sqrt(chi k^2/eps) = chi/sqrt(nu) exactly; with tau k in place of k,
# sqrt(chi (tau k)^2/eps) = 6^(1/2) chi g2^(1/2), the OU rms form.  Both are listed once.
BASE = "chi/sqrt(nu)"


def family(r, p, kind):
    """kind 'nu': chi^(1-p) (k^2/eps)^p = chi / nu^p; kind 'kin': chi^(1-p) ((tau k)^2/eps)^p = chi (6 g2)^p."""
    if kind == "nu":
        return r["chi"] / r["nu"] ** p
    return r["chi"] * (6 * g2(r)) ** p


# --- scoring ------------------------------------------------------------------------------------------------

def xscatter(xs, f, a):
    """rms over crossings of (ln V - <ln V>_format) / a: scatter of ln chi* at fixed nu, one threshold per
    format."""
    res = []
    for prec in PRECS:
        lv = np.array([math.log(f(x)) for x in xs if x["prec"] == prec])
        if len(lv):
            res.append(lv - lv.mean())
    res = np.concatenate(res) / a
    return float(np.sqrt(np.mean(res**2)))


def model(lx, l0, p):
    return -1 / (1 + np.exp(np.clip(p * (lx - l0), -50, 50)))


def bfit(lx, b):
    """beta = -1/(1 + (x/x0)^p), 0.3 <= p <= 8: grid least squares over (ln x0, p), refined twice."""
    L = np.linspace(lx.min() - 0.5, lx.max() + 0.5, 81)
    P = np.linspace(0.3, 8.0, 78)
    for _ in range(3):
        s = ((model(lx[None, None], L[:, None, None], P[None, :, None]) - b) ** 2).mean(-1)
        i, j = np.unravel_index(np.argmin(s), s.shape)
        best = (float(L[i]), float(P[j]), float(s[i, j]))
        dL, dP = L[1] - L[0], P[1] - P[0]
        L = np.linspace(L[i] - 2 * dL, L[i] + 2 * dL, 21)
        P = np.clip(np.linspace(P[j] - 2 * dP, P[j] + 2 * dP, 21), 0.3, 8.0)
    return best


def fitscore(rows, f, a=1.0):
    """Per-format crossover fit; pooled rms of beta and the rms of the inverted log thresholds of rows with beta
    in BAND, ln V0_i = ln V_i - ln(-1/beta_i - 1)/p."""
    sq, inv, par = [], [], {}
    for prec in PRECS:
        rs = [r for r in rows if r["prec"] == prec]
        lx = np.array([math.log(f(r)) for r in rs])
        b = np.array([r["beta"] for r in rs])
        l0, p, ms = bfit(lx, b)
        sq.append(ms * len(rs))
        sel = (b > BAND[0]) & (b < BAND[1])
        inv.append(lx[sel] - np.log(-1 / b[sel] - 1) / p - l0)
        par[prec] = {"V0": float(math.exp(l0)), "p": float(p), "n": len(rs)}
    inv = np.concatenate(inv)
    rinv = float(np.sqrt(np.mean(inv**2))) / a if a else None
    return {"rms_beta": float(math.sqrt(sum(sq) / len(rows))), "rms_inv": rinv, "n_inv": int(len(inv)), "par": par}


# --- direct check: round-off kicks and free-mode amplitudes through omega = 1 (scripts/mechanism_runs.run) ---

RUN_CHIS = (0.7, 1.0, 1.4, 2.0)
RUN_OMEGAS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0, 1.02, 1.05, 1.1, 1.2, 1.3, 1.5, 1.7, 1.9)


def run_jobs():
    """The omega_one design (same N rounding, tag N: the same initial states and seeds as results/omega_one.json)
    extended to omega = 1.5, 1.7, 1.9."""
    out = []
    for prec in PRECS:
        for chi in RUN_CHIS:
            for om in RUN_OMEGAS:
                nu = (1.0 / om - 0.5) / 3.0
                n = round(2 * math.pi * math.sqrt(nu / (chi * EPS[prec])))
                out.append({"block": "kin", "tag": "N", "prec": prec, "n": n, "nu": nu, "chi0": chi, "omega0": om})
    return out


def run_one(j):
    import mechanism_runs as M
    r = M.compact(M.run(j))
    keep = {k: r[k] for k in ("prec", "n", "nu", "chi0", "omega0", "omega", "chi", "lam", "r64", "beta", "se",
                              "finite", "gP", "gQ", "gP_pre", "gQ_pre", "seconds", "key")}
    keep["windows"] = {}
    for w, st in r["windows"].items():
        keep["windows"][w] = {"lt": [st["lt0"], st["lt1"]], "kick": st["kick"]["rms"],
                              **{f"{m}_{v}": st[m][v] for m in ("Pi", "Q")
                                 for v in ("s", "m", "g_hd", "r1", "var_ratio", "vd_ratio")}}
        for v in ("modes", "lin"):
            if v in st:
                keep["windows"][w][v] = st[v]
    return M._round_floats(keep)


def runs(raw, jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    path = os.path.join(raw, "kinetic_runs.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(x)["key"] for x in open(path)}
    import mechanism_runs as M
    todo = [j for j in run_jobs() if M.key(j) not in done]
    print(f"{len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(jobs) as ex, open(path, "a") as fh:
        for fu in as_completed([ex.submit(run_one, j) for j in sorted(todo, key=lambda j: -j["n"])]):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["prec"], r["chi0"], r["omega0"], r["beta"], r["seconds"], flush=True)


# --- fp64 reference: does omega < 1 still decay at the Navier-Stokes rate? ---------------------------------

_CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
_CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
_W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
_E = _W[:, None] * (1 + 3 * (np.outer(_CX, _CX) + np.outer(_CY, _CY)))  # linearised equilibrium (rho, j)


def lam_exact(k, om):
    """Decay rate per step of the shear mode of the linear D2Q9 BGK collide-stream map for exp(i k y)."""
    M = np.diag(np.exp(-1j * k * _CY)) @ (np.eye(9) - om * (np.eye(9) - _E))
    mu, V = np.linalg.eig(M)
    ov = np.abs(_CX @ V) / np.linalg.norm(V, axis=0) * (np.abs(mu) > 0.5)
    return -math.log(abs(mu[int(np.argmax(ov))]))


def ns_check(rows):
    """Relative deviation of the decay rate from nu k^2: exact linear eigenvalue (and its leading k^2 term
    tau (1 - tau) k^2 / 3, checked here) and the measured fp64 rate of the runs (window lambda t in [0.2, 1])."""
    out = []
    for r in rows:
        le = lam_exact(r["k"], r["omega"])
        o = {"prec": r["prec"], "n": r["n"], "omega": r["omega"], "tauk": r["tau"] * r["k"],
             "eig": le / (r["nu"] * r["k"] ** 2) - 1, "lead": r["tau"] * (1 - r["tau"]) * r["k"] ** 2 / 3}
        if r["r64"]:
            o["meas"] = r["r64"] / (r["nu"] * r["k"] ** 2) - 1
            o["meas_vs_eig"] = r["r64"] / le - 1
        out.append(o)
    return out


# --- the window is pinned to omega, not to N ----------------------------------------------------------------

def window_centres(rows):
    """For every fixed-chi line with a stall window (beta <= -1/2 at >= 2 rows on both sides of omega = 1 or
    reaching it), the beta-weighted centre of the stalled rows in ln omega and in ln N (omega = 1 excluded)."""
    lines = defaultdict(list)
    for r in rows:
        if not r["omega1"] and CHI_RANGE[0] <= r["line"] <= CHI_RANGE[1]:
            lines[(r["prec"], r["line"])].append(r)
    out = []
    for (prec, line), L in sorted(lines.items()):
        st = [r for r in L if r["beta"] <= -0.5]
        if len(st) < 2 or not any(r["omega"] < 1 for r in L) or not any(r["omega"] > 1 for r in L):
            continue
        w = np.array([-0.5 - r["beta"] for r in st]) + 1e-3
        lo = sum(wi * math.log(r["omega"]) for wi, r in zip(w, st)) / w.sum()
        ln = sum(wi * math.log(r["n"]) for wi, r in zip(w, st)) / w.sum()
        out.append({"prec": prec, "line": line, "rows": len(st), "omega_c": math.exp(lo), "n_c": math.exp(ln),
                    "omega_range": [min(r["omega"] for r in st), max(r["omega"] for r in st)],
                    "n_range": [min(r["n"] for r in st), max(r["n"] for r in st)],
                    "n_at_omega1": 2 * math.pi * math.sqrt((1 / 6) / (line * EPS[prec]))})
    return out


# --- bootstrap ----------------------------------------------------------------------------------------------

def boot_x(xs, cands, nb, rng):
    """Crossing scatter (ln chi* at fixed nu) per candidate, resampling crossings within each format."""
    idx = {p: [i for i, x in enumerate(xs) if x["prec"] == p] for p in PRECS}
    out = {c: [] for c in cands}
    for _ in range(nb):
        sel = [xs[i] for p in PRECS for i in rng.choice(idx[p], len(idx[p]))]
        for c, (f, a) in cands.items():
            out[c].append(xscatter(sel, f, a))
    return {c: np.array(v) for c, v in out.items()}


def boot_fit(rows, cands, nb, rng):
    """beta rms and inverted log-threshold scatter per candidate, resampling design points within each format."""
    idx = {p: [i for i, r in enumerate(rows) if r["prec"] == p] for p in PRECS}
    out = {c: {"rms_beta": [], "rms_inv": []} for c in cands}
    for _ in range(nb):
        sel = [rows[i] for p in PRECS for i in rng.choice(idx[p], len(idx[p]))]
        for c, (f, a) in cands.items():
            s = fitscore(sel, f, a)
            out[c]["rms_beta"].append(s["rms_beta"])
            out[c]["rms_inv"].append(s["rms_inv"] if s["rms_inv"] is not None else np.nan)
    return {c: {k: np.array(v) for k, v in d.items()} for c, d in out.items()}


def ci(v, q=(2.5, 97.5)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, q)] if len(v) else [None, None]


def profile(xs, rows, kind, ps, nb, rng):
    """Crossing scatter and beta rms along a one-exponent family, with the bootstrap distribution of the best
    exponent (crossings resampled within format).  This is the adjusted (fitted) version, reported apart."""
    xsc = [xscatter(xs, lambda r, p=p: family(r, p, kind), 1) for p in ps]
    rb = [fitscore(rows, lambda r, p=p: family(r, p, kind))["rms_beta"] for p in ps]
    idx = {p: [i for i, x in enumerate(xs) if x["prec"] == p] for p in PRECS}
    best = []
    for _ in range(nb):
        sel = [xs[i] for p in PRECS for i in rng.choice(idx[p], len(idx[p]))]
        best.append(ps[int(np.argmin([xscatter(sel, lambda r, p=p: family(r, p, kind), 1) for p in ps]))])
    i = int(np.argmin(xsc))
    return {"p": [float(p) for p in ps], "xscatter": xsc, "rms_beta": rb, "best": float(ps[i]),
            "best_ci": ci(best), "best_rms_beta_p": float(ps[int(np.argmin(rb))])}


# --- where the kick comes from: one collision with each group of roundings switched on alone -------------------
# Groups (BGK sequence of theory_lab.run_col): 1 = G_eq (moment sums, R, rho, u, u^2, P, f_eq), 2 = the subtraction
# neq = rnd(G - G_eq), 4 = the bracket rnd(rnd(sigma neq) - neq), 8 = the final rnd(G_eq + bracket).  A group that is
# off is evaluated in fp64.  Streaming is exact, so the kick per level is the post-collision level moment minus that
# of the all-fp64 collision of the same stored state.  The part of group X is the change of the kick when only X is
# evaluated in fp64 and the others stay rounded (leave one out): switching a group on alone would be wrong at
# sigma = 1, where with an exact G_eq the bracket acts on a non-format neq and stops being exactly zero.

SPLIT_MASKS = (0, 15, 14, 13, 11, 7)
SPLIT_NAMES = ("exact", "all", "G_eq", "neq", "bracket", "final")
SPLIT_OMEGAS = (0.5, 0.51, 0.6, 0.8, 0.9, 0.98, 1.0, 1.02, 1.1, 1.3, 1.5, 1.9)


def _split_kernel():
    import numba as nb
    from lbmlp.fast import _FMT, _round
    f64 = _FMT["fp64"]

    @nb.njit(cache=False)
    def collide(f, fm, K, sigma, c45, c15, R_ref, st, masks, out):
        nR, NY = f.shape[1], f.shape[2]
        cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
        cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
        fi = np.empty(9)
        feq = np.empty(9)
        for v in range(len(masks)):
            mk = masks[v]
            g = fm if mk & 1 else f64
            gn = fm if mk & 2 else f64
            gb = fm if mk & 4 else f64
            gf = fm if mk & 8 else f64
            for r in range(nR):
                for y in range(NY):
                    for i in range(9):
                        fi[i] = f[i, r, y]
                    m = fi[0]
                    for i in range(1, 9):
                        m = _round(m + fi[i], g, False, st)
                    jx = fi[1]
                    jx = _round(jx - fi[3], g, False, st)
                    jx = _round(jx + fi[5], g, False, st)
                    jx = _round(jx - fi[6], g, False, st)
                    jx = _round(jx - fi[7], g, False, st)
                    jx = _round(jx + fi[8], g, False, st)
                    jy = fi[2]
                    jy = _round(jy - fi[4], g, False, st)
                    jy = _round(jy + fi[5], g, False, st)
                    jy = _round(jy + fi[6], g, False, st)
                    jy = _round(jy - fi[7], g, False, st)
                    jy = _round(jy - fi[8], g, False, st)
                    R = _round(R_ref + m, g, False, st)
                    drho = _round(m / 36.0, g, False, st)
                    rho = _round(R / 36.0, g, False, st)
                    ux = _round(jx / R, g, False, st)
                    uy = _round(jy / R, g, False, st)
                    usq = _round(_round(ux * ux, g, False, st) + _round(uy * uy, g, False, st), g, False, st)
                    b = _round(c15 * usq, g, False, st)
                    for i in range(9):
                        if cx[i] == 0:
                            c = cy[i] * uy
                        elif cy[i] == 0:
                            c = cx[i] * ux
                        else:
                            c = _round(cx[i] * ux + cy[i] * uy, g, False, st)
                        a = _round(_round(c45 * c, g, False, st) + 3.0, g, False, st)
                        a = _round(a * c, g, False, st)
                        P = _round(a - b, g, False, st)
                        feq[i] = _round(K[i] * _round(drho + _round(rho * P, g, False, st), g, False, st), g, False, st)
                    for i in range(9):
                        nq = _round(fi[i] - feq[i], gn, False, st)
                        w = _round(_round(sigma * nq, gb, False, st) - nq, gb, False, st)
                        out[v, i, r, y] = _round(feq[i] + w, gf, False, st)
        return 0

    return collide


def split_one(j):
    """Kick per level (rms of a+ and a-, ulp of the crest diagonal) from each group of roundings, pooled over 16
    states spread over lambda t in [0.05, 0.2] of the run (tag N, the omega_one design)."""
    from theory_lab import Col
    collide = _split_kernel()
    c = Col(j["prec"], j["n"], j["nu"], tag="N")
    masks = np.array(SPLIT_MASKS, dtype=np.int64)
    acc = np.zeros(len(masks))
    acc0 = np.zeros(len(masks))
    cnt = 0
    for lt in np.linspace(0.05, 0.2, 16):
        t = int(round(lt / c.lam))
        if t > c.t:
            c.step(t - c.t)
        out = np.empty((len(masks),) + c.f.shape)
        collide(c.f, c.fm, c.K, c.sigma, c.c45, c.c15, c.R_ref, c.st, masks, out)
        J = (c.f[1] - c.f[3] + c.f[5] - c.f[6] - c.f[7] + c.f[8])
        ulp = 2 * c.eps * np.abs(J).max(axis=-1, keepdims=True) / 12
        d = out - out[0]
        d[2:] = d[1] - d[2:]  # leave-one-out part of each group
        ap = (d[:, 5] - d[:, 6]) / ulp
        am = (d[:, 8] - d[:, 7]) / ulp
        a0 = (d[:, 1] - d[:, 3]) / ulp
        acc += 0.5 * (np.mean(ap**2, axis=(1, 2)) + np.mean(am**2, axis=(1, 2)))
        acc0 += np.mean(a0**2, axis=(1, 2))
        cnt += 1
    res = {k: j[k] for k in ("prec", "n", "nu", "chi0", "omega0")}
    res["sigma_stored"] = c.sigma
    res["s"] = {nm: float(math.sqrt(acc[i] / cnt)) for i, nm in enumerate(SPLIT_NAMES) if i}
    res["s0"] = {nm: float(math.sqrt(acc0[i] / cnt)) for i, nm in enumerate(SPLIT_NAMES) if i}
    return res


def split_jobs():
    out = []
    for prec in PRECS:
        for chi in (0.7, 1.0, 1.4):
            for om in SPLIT_OMEGAS:
                nu = (1.0 / om - 0.5) / 3.0
                n = round(2 * math.pi * math.sqrt(nu / (chi * EPS[prec])))
                out.append({"prec": prec, "n": n, "nu": nu, "chi0": chi, "omega0": om})
    return out


def split_runs(jobs):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(split_one, split_jobs()))
    with open(os.path.join(ROOT, "results", "kinetic_kick_split.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=0)
    for r in res:
        print(r["prec"], r["chi0"], r["omega0"], {k: round(v, 3) for k, v in r["s"].items()}, flush=True)


# --- arithmetic points: omega = 0.5 and 1.5 exactly (sigma = 1.5, 0.5) against their neighbours ----------------

POINT_OMEGAS = (0.49, 0.5, 0.51, 1.45, 1.49, 1.5, 1.51, 1.55)


def point_jobs():
    """Same design, seeds and protocol as run_jobs (tag N, N rounded at chi0), omega around 0.5 and 1.5."""
    return [j for j in (dict(jj, omega0=om, nu=(1.0 / om - 0.5) / 3.0) for jj in run_jobs() if jj["omega0"] == 1.0
                        for om in POINT_OMEGAS)]


def point_one(j):
    j = dict(j)
    j["n"] = round(2 * math.pi * math.sqrt(j["nu"] / (j["chi0"] * EPS[j["prec"]])))
    r = run_one(j)
    r["split"] = split_one(j)["s"]
    return r


def point_runs(raw, jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    path = os.path.join(raw, "kinetic_points.jsonl")
    with ProcessPoolExecutor(jobs) as ex, open(path, "w") as fh:
        for fu in as_completed([ex.submit(point_one, j) for j in point_jobs()]):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["prec"], r["chi0"], r["omega0"], r["n"], r["beta"], flush=True)


# --- adaptive map of beta(omega): loss-based 1-D refinement (as adaptive.Learner1D), blind to sigma binades ------

ADAPT_RANGE = (0.3, 1.99)
ADAPT_INIT = 24  # evenly spaced start grid (not aligned with any binade family)
ADAPT_BATCH = 32  # new points per line and batch
ADAPT_MIN_DOM = 1e-3  # do not create intervals narrower than this
ADAPT_BUDGET = 400  # runs per line
ADAPT_LINES = [("fp16", 0.7), ("fp16", 1.4), ("bf16", 0.7), ("bf16", 1.4), ("fp16", 1.0), ("fp16", 2.0), ("bf16", 1.0),
               ("bf16", 2.0)]


ADAPT_TAG = "N"


def adapt_job(prec, chi0, om, tag=None):
    nu = (1.0 / om - 0.5) / 3.0
    j = {"prec": prec, "chi0": chi0, "omega0": om, "nu": nu,
         "n": round(2 * math.pi * math.sqrt(nu / (chi0 * EPS[prec])))}
    if (tag or ADAPT_TAG) != "N":
        j["tag"] = tag or ADAPT_TAG
    return j


def beta_one(j):
    """beta over lambda t in [0.2, 1] against fp64, 16 replicas, tag N: the amplitude sampling of
    mechanism_runs.run, so that the result equals run_one / kinetic_points for the same (prec, N, nu)."""
    import time
    import mechanism_runs as M
    from theory_lab import Col
    t0 = time.time()
    c = Col(j["prec"], j["n"], j["nu"], tag=j.get("tag", "N"))
    lam = c.lam
    steps = math.ceil(1.0 / lam)
    every = max(2, math.ceil(1 / lam) // M.SAMPLES)
    samp = list(range(every, steps + 1, every))
    if samp[-1] != steps:
        samp.append(steps)
    ts, amps = [0], [c.amp()]
    for tt in samp:
        c.step(tt - c.t)
        ts.append(tt)
        amps.append(c.amp())
    r64 = M.ref64({"prec": j["prec"], "n": j["n"], "nu": j["nu"], "tag": j.get("tag", "N")})
    b = M.rates(ts, np.array(amps), 0.2, 1.0, lam) / r64 - 1
    f = b[np.isfinite(b)]
    return {**j, "omega": 1 / (3 * j["nu"] + 0.5), "chi": j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[j["prec"]],
            "sigma_stored": c.sigma, "beta": float(f.mean()), "se": float(f.std(ddof=1) / math.sqrt(len(f))),
            "finite": int(len(f)), "seconds": time.time() - t0}


def adapt_load(path):
    rows = defaultdict(list)
    if os.path.exists(path):
        for x in open(path):
            r = json.loads(x)
            rows[(r["prec"], r["chi0"])].append(r)
    return rows


def adapt_propose(pts, nbatch=ADAPT_BATCH):
    """Midpoints of the nbatch intervals with the largest loss, loss = length of the segment between neighbours in
    the (omega, beta) plane with both axes scaled to their range on this line.  Intervals that would split below
    ADAPT_MIN_DOM are not refined."""
    if not pts:
        return list(np.linspace(*ADAPT_RANGE, ADAPT_INIT))
    pts = sorted(pts, key=lambda r: r["omega0"])
    om = np.array([r["omega0"] for r in pts])
    be = np.array([r["beta"] for r in pts])
    sb = max(be.max() - be.min(), 1e-3)
    so = ADAPT_RANGE[1] - ADAPT_RANGE[0]
    loss = np.hypot(np.diff(om) / so, np.diff(be) / sb)
    loss[np.diff(om) < 2 * ADAPT_MIN_DOM] = -1
    order = [i for i in np.argsort(-loss) if loss[i] > 0][:nbatch]
    return [float(0.5 * (om[i] + om[i + 1])) for i in order]


def adapt_next(path, out):
    """Write the next batch (all lines below budget) to `out`; print how many."""
    rows = adapt_load(path)
    batch = []
    for prec, chi in ADAPT_LINES:
        pts = rows.get((prec, chi), [])
        left = ADAPT_BUDGET - len(pts)
        if left <= 0:
            continue
        batch += [adapt_job(prec, chi, om) for om in adapt_propose(pts, min(ADAPT_BATCH, left))]
    with open(out, "w") as fh:
        json.dump(batch, fh)
    print(len(batch))


def adapt_run(batch, path, jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    js = json.load(open(batch))
    with ProcessPoolExecutor(jobs) as ex, open(path, "a") as fh:
        for fu in as_completed([ex.submit(beta_one, j) for j in js]):
            fh.write(json.dumps(fu.result()) + "\n")
            fh.flush()


# --- preregistered confirmation of the sigma = k/4 teeth (notes/kinetic-prereg.md) ----------------------------

PREREG_LINES = [(p_, c_) for p_ in ("fp16", "bf16") for c_ in (0.85, 1.2, 1.7, 2.8)]
PREREG_TAG = "P"  # new seeds (the seed is crc32 of the job key, which contains the tag)
PREREG_SEED = 20261111
PREREG_TEETH = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)  # sigma = k/4, omega = 1.75 ... 0.5
PREREG_K16 = tuple(k / 16 for k in range(9, 28, 2))  # odd k/16 with 4-5 significant bits
PREREG_EXTRA = (0.1875, 0.375, 0.3125, 0.4375, 0.625, 0.875)  # 2-bit (3/16, 3/8) and 3-bit (5/16, 7/16, 5/8, 7/8)
PREREG_STENCIL = (-5e-3, -2e-3, -1e-3, 0.0, 1e-3, 2e-3, 5e-3)  # outside the stored-sigma plateau; 0 = omega0
PREREG_NCTRL = 6  # per line and control kind
PREREG_BUDGET = 150  # adaptive runs per line (overall shape only)


def stored_sigma(prec, om):
    from lbmlp.precision import round_scalar
    nu = (1.0 / om - 0.5) / 3.0
    return float(round_scalar(12.0 * nu / (6.0 * nu + 1.0), prec))


def plateau(prec, om0):
    """omega interval [a, b] over which the stored sigma equals its value at om0 (steps of 1e-6)."""
    s0 = stored_sigma(prec, om0)
    a = b = om0
    while stored_sigma(prec, a - 1e-6) == s0 and om0 - a < 0.02:
        a -= 1e-6
    while stored_sigma(prec, b + 1e-6) == s0 and b - om0 < 0.02:
        b += 1e-6
    return a, b, s0


def few_bits(sig, maxbits=3):
    return sig_bits(sig) <= maxbits


def prereg_positions():
    """Positions per line: the 6 teeth, 6 odd-k/16 controls and 6 random-omega controls (drawn with PREREG_SEED;
    random omega uniform in [0.35, 1.95], rejected within 0.01 of any sigma with <= 3 significant bits), and the
    6 extra 2- and 3-bit positions of the secondary analysis."""
    out = []
    for li, (prec, chi) in enumerate(PREREG_LINES):
        rng = np.random.default_rng([PREREG_SEED, li])
        k16 = sorted(rng.choice(PREREG_K16, PREREG_NCTRL, replace=False).tolist())
        short = [m * 2.0**e for m in (1, 3, 5, 7) for e in range(-8, 2)]
        rnd = []
        while len(rnd) < PREREG_NCTRL:
            om = float(rng.uniform(0.35, 1.95))
            if min(abs((2 - om) - d) for d in short) > 0.01:
                rnd.append(round(om, 6))
        pos = ([("tooth", d, 2 - d) for d in PREREG_TEETH] + [("k16", d, 2 - d) for d in k16]
               + [("random", 2 - om, om) for om in sorted(rnd)] + [("extra", d, 2 - d) for d in PREREG_EXTRA])
        for kind, d, om in pos:
            out.append({"prec": prec, "chi0": chi, "kind": kind, "sigma0": d, "omega0": om, "bits": sig_bits(d)
                        if kind != "random" else None})
    return out


def prereg_jobs():
    js = []
    for p_ in prereg_positions():
        a, b, s0 = plateau(p_["prec"], p_["omega0"])
        for off in PREREG_STENCIL:
            om = p_["omega0"] if off == 0 else (a + off if off < 0 else b + off)
            j = adapt_job(p_["prec"], p_["chi0"], om, tag=PREREG_TAG)
            j.update(kind=p_["kind"], sigma0=p_["sigma0"], pos_omega=p_["omega0"], offset=off, plateau=[a, b],
                     sigma_plateau=s0)
            js.append(j)
    return js


# --- kinetic runs: kick size and free-mode amplitude through omega = 1 --------------------------------------

def load_runs():
    out = []
    for x in open(os.path.join(ROOT, "results", "kinetic_runs.jsonl")):
        r = json.loads(x)
        w = r["windows"].get("early")
        if not w:
            continue
        om = r["omega"]
        s = 0.5 * (w["kick"][1] + w["kick"][2])
        out.append({"prec": r["prec"], "n": r["n"], "nu": r["nu"], "chi": r["chi"], "chi0": r["chi0"], "omega": om,
                    "tau": 1 / om, "k": 2 * math.pi / r["n"], "beta": r["beta"], "omega1": abs(om - 1) < 1e-9,
                    "s": s, "s0": w["kick"][0], "m": math.hypot(w["Pi_m"], w["Q_m"]),
                    "mlin": math.hypot(w["lin"]["mP"], w["lin"]["mQ"]) if "lin" in w else None,
                    "D": s / math.sqrt(om * (2 - om))})
    return out


def kick_law(runs):
    """ln s = a + b ln omega per format (BGK: post = omega G_eq + (1 - omega) G, so the round-off of G_eq enters
    the post-collision populations with weight omega)."""
    out = {}
    for p in PRECS:
        rs = [r for r in runs if r["prec"] == p]
        b, a = np.polyfit([math.log(r["omega"]) for r in rs], [math.log(r["s"]) for r in rs], 1)
        res = [math.log(r["s"]) - a - b * math.log(r["omega"]) for r in rs]
        out[p] = {"b": float(b), "s_at_1": float(math.exp(a)), "rms": float(np.sqrt(np.mean(np.square(res)))),
                  "n": len(rs)}
    return out


# --- two-stage bookkeeping ----------------------------------------------------------------------------------
# Per step the momentum of the mode falls by chi (units eps J).  Streaming the post-collision populations
# G* = G_eq + (1 - omega) G_neq splits it exactly into the part carried by G_eq and the part carried by the
# post-collision non-equilibrium (1 - omega) G_neq, |G_neq| = tau k |G_eq| at the crest phase:
#     E = chi omega / sigma = k^2 / (6 eps),      N = 2 chi (1 - omega) / sigma = (tau - 1) k^2 / (3 eps),
# E + N = chi.  For omega > 1 they have opposite signs (E -> -N -> chi/(6 nu) as omega -> 2); for omega < 1 both
# decrease J and both are smaller than chi.  Croci-Giles applied to each stage: stage 1 (gradient -> G_neq) is lost
# when tau k |G| < ulp/2, i.e. tau k < ~eps; stage 2 (pathway increments) when the increment of each pathway is
# below half an ulp of its carrier.  The prediction is chi* = c sigma / max(omega, 2 |1 - omega|) with one constant
# per format (no exponent).


def two_stage(x):
    om = x["omega"]
    return {"E": x["chi"] * om / (2 - om), "N": 2 * x["chi"] * (1 - om) / (2 - om),
            "stage1_ulps": x["tau"] * x["k"] / (2 * EPS[x["prec"]])}


MODELS = {
    # first principles, one constant per format, no exponent
    "two-stage Croci-Giles: chi max(omega, 2|1-omega|)/sigma":
        (lambda r: r["chi"] * max(r["omega"], 2 * abs(1 - r["omega"])) / (2 - r["omega"]), 1),
    "OU dither, constant kick: chi [omega(2-omega)]^-1/2":
        (lambda r: r["chi"] * math.sqrt(g2(r)), 1),
    "OU dither, measured kick s ~ omega^b: chi omega^b [omega(2-omega)]^-1/2": None,  # filled from the runs
}


def points_section(L):
    """Exact omega = 0.5 / 1.5 against omega -+ 0.01 (and 1.45, 1.55), same design and seeds (results/kinetic_points.jsonl)."""
    path = os.path.join(ROOT, "results", "kinetic_points.jsonl")
    if not os.path.exists(path):
        return None
    P = [json.loads(x) for x in open(path)]
    idx = {(r["prec"], r["chi0"], r["omega0"]): r for r in P}
    L += ["### Arithmetic points: omega = 0.5 and 1.5 exactly against their neighbours", "",
          "Same design, seeds and protocol as Sec. 6 (tag N, N rounded at chi0, 16 replicas, beta over lambda t in "
          "[0.2, 1]); `results/kinetic_points.jsonl`.  d = beta(exact) - mean of beta at omega -+ 0.01; 'lower' when "
          "beta(exact) is below both neighbours by more than 3 combined s.e.  Kick parts (ulp per level) at the exact "
          "point and its neighbours: bracket / final.", ""]
    out = {}
    for centre, nb_ in ((0.5, (0.49, 0.51)), (1.5, (1.49, 1.51))):
        L += [f"omega = {centre}:", "", "| format | chi0 | beta at " + ", ".join(
            f"{o:g}" for o in (POINT_OMEGAS[:3] if centre == 0.5 else POINT_OMEGAS[3:])) +
              " | d | lower | bracket (exact; neighbours) | final (exact; neighbours) |", "|---|---|---|---|---|---|---|"]
        res = []
        for prec in PRECS:
            for chi in RUN_CHIS:
                oms = POINT_OMEGAS[:3] if centre == 0.5 else POINT_OMEGAS[3:]
                rs = [idx.get((prec, chi, o)) for o in oms]
                if any(r is None for r in rs):
                    continue
                c, a, b = idx[(prec, chi, centre)], idx[(prec, chi, nb_[0])], idx[(prec, chi, nb_[1])]
                d = c["beta"] - 0.5 * (a["beta"] + b["beta"])
                low = all(c["beta"] < x["beta"] - 3 * math.hypot(c["se"] or 0, x["se"] or 0) for x in (a, b))
                res.append({"prec": prec, "chi0": chi, "d": d, "lower": low, "betas": [r["beta"] for r in rs],
                            "split": {o: r["split"] for o, r in zip(oms, rs)}})
                L.append(f"| {prec} | {chi:g} | {' '.join(format(r['beta'], '+.3f') for r in rs)} | {d:+.3f} | "
                         f"{'yes' if low else ''} | {c['split']['bracket']:.3f}; {a['split']['bracket']:.3f}, "
                         f"{b['split']['bracket']:.3f} | {c['split']['final']:.3f}; {a['split']['final']:.3f}, "
                         f"{b['split']['final']:.3f} |")
        nl = sum(r["lower"] for r in res)
        L += ["", f"omega = {centre}: exact point lower than both neighbours on {nl} of {len(res)} lines; "
              f"median d = {np.median([r['d'] for r in res]):+.3f}, range {min(r['d'] for r in res):+.3f} to "
              f"{max(r['d'] for r in res):+.3f}.", ""]
        out[str(centre)] = res
    return out


# --- adaptive map: analysis ---------------------------------------------------------------------------------

STEP_DOM = 3e-3  # a step: neighbours closer than this in omega
STEP_DB = 0.1  # with a beta jump at least this
STEP_Z = 5.0  # and at least this many combined replica s.e.


def families(prec):
    """Binade boundaries inside ADAPT_RANGE.  The collision uses the stored sigma = rnd(2 - omega), which leaves the
    binade [2^-n, 2^-n+1) where 2 - omega = 2^-n (1 + 2^-p) (round half to even keeps 2^-n), p the significand
    bits; the exact 2 - omega = 2^-n is listed as well."""
    lo, hi = ADAPT_RANGE
    p = {"fp16": 11, "bf16": 8}[prec]
    ins = lambda xs: sorted({round(x, 12) for x in xs if lo < x < hi})  # noqa: E731
    return {
        "stored sigma": ins(2 - 2.0**-n * (1 + 2.0**-p) for n in range(0, 12)),
        "exact sigma = 2 - omega": ins(2 - 2.0**-n for n in range(0, 12)),
        "omega (= tau)": ins(2.0**-n for n in range(0, 3)),
        "abs(1 - omega)": ins([1 + s_ * 2.0**-n for n in range(1, 11) for s_ in (-1, 1)]),
        "nu": ins(1 / (3 * 2.0**n + 0.5) for n in range(-12, 2)),
    }


def find_steps(pts):
    """Adjacent pairs (sorted by omega) closer than STEP_DOM with abs(d beta) >= STEP_DB and > STEP_Z s.e.;
    chains of such pairs merge into one step."""
    pts = sorted(pts, key=lambda r: r["omega0"])
    flag = []
    for a, b in itertools.pairwise(pts):
        db = b["beta"] - a["beta"]
        z = abs(db) / max(math.hypot(a["se"], b["se"]), 1e-9)
        flag.append(b["omega0"] - a["omega0"] <= STEP_DOM and abs(db) >= STEP_DB and z > STEP_Z)
    steps, i = [], 0
    while i < len(flag):
        if not flag[i]:
            i += 1
            continue
        k = i
        while k + 1 < len(flag) and flag[k + 1]:
            k += 1
        a, b = pts[i], pts[k + 1]
        steps.append({"lo": a["omega0"], "hi": b["omega0"], "beta_lo": a["beta"], "beta_hi": b["beta"],
                      "jump": b["beta"] - a["beta"], "se": math.hypot(a["se"], b["se"]), "n_lo": a["n"],
                      "n_hi": b["n"], "pairs": k + 1 - i, "sig_lo": 2 - a["omega0"], "sig_hi": 2 - b["omega0"],
                      "ss_lo": a["sigma_stored"], "ss_hi": b["sigma_stored"],
                      "ss_binade": math.ceil(math.log2(a["sigma_stored"])) != math.ceil(math.log2(b["sigma_stored"])),
                      "om_lo_side": a["omega0"], "om_hi_side": b["omega0"]})
        i = k + 1
    return steps


def hit_test(steps, rng, nsim=20000):
    """Observed hits (a boundary inside [lo - h, hi + h], h = ADAPT_MIN_DOM / 2) per family (format-specific
    boundaries), against the chance of the same intervals placed uniformly in ADAPT_RANGE (Monte Carlo)."""
    lo, hi = ADAPT_RANGE
    h = ADAPT_MIN_DOM / 2
    names = list(families("fp16"))
    hit = {f: [] for f in names}
    sims = {f: np.zeros(nsim) for f in names}
    for st in steps:
        w = st["hi"] - st["lo"] + 2 * h
        x0 = rng.uniform(lo, hi - w, size=nsim)
        for f, bs in families(st["prec"]).items():
            bs = np.array(bs)
            hit[f].append(bool(np.any((bs >= st["lo"] - h) & (bs <= st["hi"] + h))))
            sims[f] += ((bs[None, :] >= x0[:, None]) & (bs[None, :] <= x0[:, None] + w)).any(-1)
    out = {}
    for f in names:
        nh = sum(hit[f])
        out[f] = {"boundaries": len(families("fp16")[f]), "hits": nh, "expected": float(sims[f].mean()),
                  "p": float(np.mean(sims[f] >= nh)), "hit_each": hit[f]}
    return out


def flatness(pts, edges):
    """Leave-one-out prediction rms of beta: (a) the mean of the other points in the same segment between edges
    (piecewise constant), (b) the median of the 3 nearest points on each side (smooth plus steps)."""
    pts = sorted(pts, key=lambda r: r["omega0"])
    om = np.array([r["omega0"] for r in pts])
    be = np.array([r["beta"] for r in pts])
    seg = np.searchsorted(np.array(edges), om)
    pc, rm = [], []
    for i in range(len(be)):
        same = (seg == seg[i]) & (np.arange(len(be)) != i)
        pc.append(be[same].mean() if same.any() else np.nan)
        nb_ = np.r_[be[max(0, i - 3):i], be[i + 1:i + 4]]
        rm.append(np.median(nb_))
    pc, rm = np.array(pc), np.array(rm)
    ok = np.isfinite(pc)
    return {"piecewise_const": float(np.sqrt(np.mean((be[ok] - pc[ok]) ** 2))),
            "neighbour_median": float(np.sqrt(np.mean((be - rm) ** 2))), "n": len(pts)}


def boundary_table(per):
    """For every stored-sigma boundary and line: the nearest sampled points on each side, their distance and the
    beta jump across (resolved when both lie within STEP_DOM of the boundary)."""
    out = []
    for (prec, chi), pts in per.items():
        pts = sorted(pts, key=lambda r: r["omega0"])
        om = np.array([r["omega0"] for r in pts])
        for b in families(prec)["stored sigma"]:
            i = int(np.searchsorted(om, b))
            if i == 0 or i == len(om):
                continue
            a, c = pts[i - 1], pts[i]
            out.append({"prec": prec, "chi0": chi, "b": b, "gap": c["omega0"] - a["omega0"],
                        "resolved": c["omega0"] - a["omega0"] <= STEP_DOM, "jump": c["beta"] - a["beta"],
                        "z": (c["beta"] - a["beta"]) / max(math.hypot(a["se"], c["se"]), 1e-9),
                        "beta_lo": a["beta"], "beta_hi": c["beta"]})
    return out


def adapt_split(jobs):
    """Kick split (split_one) on both sides of every detected step -> results/kinetic_adaptive_split.json."""
    from concurrent.futures import ProcessPoolExecutor
    S = rj("kinetic_adaptive_summary.json")["steps"]
    js, seen = [], set()
    for st in S:
        for om in (st["om_lo_side"], st["om_hi_side"]):
            if (st["prec"], st["chi0"], om) not in seen:
                seen.add((st["prec"], st["chi0"], om))
                js.append(adapt_job(st["prec"], st["chi0"], om))
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(split_one, js))
    with open(os.path.join(ROOT, "results", "kinetic_adaptive_split.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=0)


def sig_bits(x):
    """Significant bits of a finite binary value (1 for a power of two)."""
    m, _ = math.frexp(x)
    b = 1
    while m * 2**b != math.floor(m * 2**b):
        b += 1
    return b


def pair_tests(per, steps):
    """Conditional chance baseline: over all neighbour pairs closer than STEP_DOM (the same sampling), the fraction
    whose stored sigma (a) changes binade, (b) enters or leaves a value with <= 3 significant bits (post hoc, from
    looking at the steps); against the fraction among the detected steps."""
    close = [(a, b) for pts in per.values() for a, b in itertools.pairwise(sorted(pts, key=lambda r: r["omega0"]))
             if b["omega0"] - a["omega0"] <= STEP_DOM]
    # binade index with the power of two itself on the lower side: the steps sit where stored sigma reaches 2^-n
    binade = lambda x, y: math.ceil(math.log2(x)) != math.ceil(math.log2(y))  # noqa: E731
    short = lambda x, y: (sig_bits(x) <= 3) != (sig_bits(y) <= 3)  # noqa: E731
    out = {}
    for name, f in (("stored sigma reaches or crosses 2^-n", binade), ("stored sigma enters/leaves <= 3 bits (post hoc)", short)):
        base = np.array([f(a["sigma_stored"], b["sigma_stored"]) for a, b in close])
        hit = np.array([f(st["ss_lo"], st["ss_hi"]) for st in steps])
        q = base.mean()
        from math import comb
        k, n = int(hit.sum()), len(hit)
        pval = sum(comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k, n + 1))
        out[name] = {"pairs": len(close), "base_rate": float(q), "steps_hit": k, "steps": n, "p_binomial": float(pval),
                     "hit_each": hit.tolist()}
    return out


DYADIC = {  # sigma values by number of significant bits; omega = 2 - sigma in ADAPT_RANGE
    "2^-n (binade edges)": [2.0**-n for n in range(0, 7)],
    "3/4, 5/4, 3/2 (2 bits)": [0.75, 1.25, 1.5],
    "odd k/8 (3-4 bits)": [k / 8 for k in range(3, 14, 2)],
    "odd k/16 (4-5 bits)": [k / 16 for k in range(3, 28, 2)],
}


def jump_at(pts, om_c, w, reach=STEP_DOM):
    """beta jump across [om_c - w, om_c + w]: nearest sampled point at or below om_c - w and at or above om_c + w,
    each within `reach` of that edge; None when not resolved."""
    om = np.array([r["omega0"] for r in pts])
    lo = np.where((om <= om_c - w) & (om >= om_c - w - reach))[0]
    hi = np.where((om >= om_c + w) & (om <= om_c + w + reach))[0]
    if not len(lo) or not len(hi):
        return None
    a, b = pts[lo[-1]], pts[hi[0]]
    return {"jump": b["beta"] - a["beta"], "z": (b["beta"] - a["beta"]) / max(math.hypot(a["se"], b["se"]), 1e-9)}


def dyadic_table(per, rng, nrand=400):
    """Jump of beta across every dyadic sigma value (width: the stored-sigma spacing at that value, at least 1e-3)
    on every line, against the same statistic at random omega (control)."""
    rows, rand = [], []
    for (prec, chi), pts in per.items():
        pts = sorted(pts, key=lambda r: r["omega0"])
        pbits = {"fp16": 11, "bf16": 8}[prec]
        for lev, ds in DYADIC.items():
            for d in sorted(set(ds)):
                oc = 2 - d
                if not (ADAPT_RANGE[0] + 0.01 < oc < ADAPT_RANGE[1] - 0.005):
                    continue
                w = max(2.0 ** (math.floor(math.log2(d)) - pbits + 1), ADAPT_MIN_DOM / 2)
                j = jump_at(pts, oc, w)
                rows.append({"prec": prec, "chi0": chi, "level": lev, "sigma": d, "omega": oc,
                             "resolved": j is not None, **(j or {})})
        w = max(2.0 ** (-pbits + 1), ADAPT_MIN_DOM / 2)
        for oc in rng.uniform(ADAPT_RANGE[0] + 0.01, ADAPT_RANGE[1] - 0.005, nrand):
            j = jump_at(pts, oc, w)
            if j:
                rand.append({"prec": prec, "chi0": chi, **j})
    return rows, rand


def adaptive_section(nb=1000):
    rng = np.random.default_rng(7)
    rows = adapt_load(os.path.join(ROOT, "results", "kinetic_adaptive.jsonl"))
    fams = families("fp16")
    J = rj("kinetic_collapse.json")
    ou = J["scores"]["chi g2^(1/2) (OU rms)"]["par"]
    L = ["# Adaptive map of beta(omega) (scripts/kinetic_collapse.py --adapt-*)", "",
         "Loss-based 1-D refinement as in adaptive.Learner1D: start from "
         f"{ADAPT_INIT} evenly spaced omega in [{ADAPT_RANGE[0]}, {ADAPT_RANGE[1]}], then in batches of "
         f"{ADAPT_BATCH} per line split the intervals with the largest loss = length of the segment between "
         "neighbours in the (omega, beta) plane, both axes scaled to their range on the line; no interval below "
         f"{ADAPT_MIN_DOM} in omega, at most {ADAPT_BUDGET} runs per line.  Blind: no sigma = 2^-n (or other) "
         "value is seeded.  Protocol of results/kinetic_points.jsonl (tag N, N rounded at chi0, 16 replicas, beta "
         "over lambda t in [0.2, 1] against fp64; beta_one reproduces those rows exactly).  One tsp job per batch "
         "on host A.", "",
         f"Steps: neighbours closer than {STEP_DOM} in omega with abs(d beta) >= {STEP_DB} and > {STEP_Z} replica "
         "s.e.; chains merge.", ""]
    L += ["## Lines", "", "| format | chi0 | runs | smallest interval | steps |", "|---|---|---|---|---|"]
    allsteps = []
    per = {}
    for prec, chi in ADAPT_LINES:
        pts = rows.get((prec, chi), [])
        if not pts:
            continue
        st = find_steps(pts)
        for s in st:
            s.update(prec=prec, chi0=chi)
        allsteps += st
        om = np.sort([r["omega0"] for r in pts])
        per[(prec, chi)] = pts
        L.append(f"| {prec} | {chi:g} | {len(pts)} | {np.diff(om).min():.1e} | {len(st)} |")
    L += ["", "## Steps", "",
          "| format | chi0 | omega interval | stored sigma | beta below -> above | jump | s.e. | N change | "
          "stored sigma | exact sigma | omega/tau | abs(1-omega) | nu |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ht = hit_test(allsteps, rng) if allsteps else {}
    for i, s in enumerate(allsteps):
        hs = [("x" if ht[f]["hit_each"][i] else "") for f in fams]
        L.append(f"| {s['prec']} | {s['chi0']:g} | {s['lo']:.4f}-{s['hi']:.4f} | {s['ss_lo']:.6g} -> {s['ss_hi']:.6g} | "
                 f"{s['beta_lo']:+.3f} -> {s['beta_hi']:+.3f} | {s['jump']:+.3f} | {s['se']:.3f} | "
                 f"{'' if s['n_lo'] == s['n_hi'] else str(s['n_lo']) + '->' + str(s['n_hi'])} | " + " | ".join(hs) + " |")
    nchg = sum(s["n_lo"] != s["n_hi"] for s in allsteps)
    close = [(a, b) for pts in per.values() for a, b in itertools.pairwise(sorted(pts, key=lambda r: r["omega0"]))
             if b["omega0"] - a["omega0"] <= STEP_DOM]
    base_n = float(np.mean([a["n"] != b["n"] for a, b in close])) if close else float("nan")
    L += ["", f"{len(allsteps)} steps; {nchg} of them span a change of N, against {base_n:.0%} of all "
          f"{len(close)} neighbour pairs closer than {STEP_DOM} (the chance rate).", "",
          "## Hit rate against chance", "",
          "A step hits a family when one of its boundaries lies in the step interval widened by "
          f"{ADAPT_MIN_DOM / 2} on each side.  Expected: the same intervals placed uniformly in the range "
          "(20000 Monte Carlo draws); p = P(chance hits >= observed).", "",
          "| family | boundaries in range | hits | expected by chance | p |", "|---|---|---|---|---|"]
    for f, v in ht.items():
        if v["boundaries"]:
            L.append(f"| {f} | {v['boundaries']} | {v['hits']} of {len(allsteps)} | {v['expected']:.2f} | {v['p']:.3g} |")
    pt = pair_tests(per, allsteps)
    L += ["", "Conditional baseline: the same test on all neighbour pairs closer than "
          f"{STEP_DOM} (same sampling density; pairs near steps are over-represented, so this is conservative).  "
          "The <= 3-bit family (sigma = 2^-n x {1, 1.25, 1.5, 1.75}) was chosen after seeing the step list and is "
          "exploratory.", "", "| test | pairs | base rate | steps hit | p (binomial) |", "|---|---|---|---|---|"]
    for k_, v in pt.items():
        L.append(f"| {k_} | {v['pairs']} | {v['base_rate']:.3f} | {v['steps_hit']} of {v['steps']} | {v['p_binomial']:.2g} |")
    L += ["", "Boundaries (fp16; bf16 differs only for the stored sigma): " + "; ".join(
        f"{f}: {', '.join(f'{b:.5g}' for b in bs)}" for f, bs in fams.items()),
        "bf16 stored sigma: " + ", ".join(f"{b:.5g}" for b in families("bf16")["stored sigma"]), ""]
    bt = boundary_table(per)
    L += ["## Every stored-sigma boundary on every line", "",
          "Nearest sampled points on each side of the boundary; 'resolved' when both are within "
          f"{STEP_DOM} of it.", "", "| format | chi0 | boundary omega | gap | resolved | beta below -> above | jump | z |",
          "|---|---|---|---|---|---|---|---|"]
    for t in bt:
        L.append(f"| {t['prec']} | {t['chi0']:g} | {t['b']:.5g} | {t['gap']:.1e} | {'yes' if t['resolved'] else 'no'} | "
                 f"{t['beta_lo']:+.3f} -> {t['beta_hi']:+.3f} | {t['jump']:+.3f} | {t['z']:+.1f} |")
    L.append("")
    dy, rand = dyadic_table(per, rng)
    ra = np.abs([r["jump"] for r in rand])
    rz = np.abs([r["z"] for r in rand])
    L += ["## Jumps at dyadic sigma (exploratory: the pattern sigma = k/4 was seen in the figure)", "",
          "Jump of beta across each dyadic value of sigma on each line (width = stored-sigma spacing there, at least "
          f"{ADAPT_MIN_DOM / 2}), resolved when sampled points lie within {STEP_DOM} outside that width.  Control: "
          f"the same statistic at {len(rand)} resolved random positions (uniform in omega).", "",
          "| sigma family | values x lines | resolved | median abs(jump) | jumps > +0.05 | jumps < -0.05 | abs(z) > 5 |",
          "|---|---|---|---|---|---|---|"]
    J_dy = {}
    for lev in DYADIC:
        g = [r for r in dy if r["level"] == lev]
        rs = [r for r in g if r["resolved"]]
        if not g:
            continue
        aj = np.array([r["jump"] for r in rs]) if rs else np.array([])
        az = np.abs([r["z"] for r in rs]) if rs else np.array([])
        J_dy[lev] = {"n": len(g), "resolved": len(rs), "median_abs": float(np.median(np.abs(aj))) if rs else None,
                     "pos": int(np.sum(aj > 0.05)), "neg": int(np.sum(aj < -0.05)), "z5": int(np.sum(az > 5))}
        L.append(f"| {lev} | {len(g)} | {len(rs)} | {f3(J_dy[lev]['median_abs'])} | {J_dy[lev]['pos']} | {J_dy[lev]['neg']} | "
                 f"{J_dy[lev]['z5']} |")
    L.append(f"| random omega (control) | {len(rand)} | {len(rand)} | {np.median(ra):.3f} | "
             f"{int(np.sum(np.array([r['jump'] for r in rand]) > 0.05))} | "
             f"{int(np.sum(np.array([r['jump'] for r in rand]) < -0.05))} | {int(np.sum(rz > 5))} |")
    L += ["", "| format | chi0 | sigma | omega | jump | z |", "|---|---|---|---|---|---|"]
    for r in dy:
        if r["resolved"]:
            L.append(f"| {r['prec']} | {r['chi0']:g} | {r['sigma']:g} | {r['omega']:.4f} | {r['jump']:+.3f} | {r['z']:+.1f} |")
    L.append("")
    sp_path = os.path.join(ROOT, "results", "kinetic_adaptive_split.json")
    if os.path.exists(sp_path):
        sp = {(r["prec"], r["chi0"], round(r["omega0"], 9)): r["s"] for r in json.load(open(sp_path))}
        L += ["## Kick split on both sides of each step (ulp per level; below -> above)", "",
              "| format | chi0 | omega interval | stored sigma | G_eq | bracket | final | all |",
              "|---|---|---|---|---|---|---|---|"]
        for st in allsteps:
            a = sp.get((st["prec"], st["chi0"], round(st["om_lo_side"], 9)))
            b = sp.get((st["prec"], st["chi0"], round(st["om_hi_side"], 9)))
            if a and b:
                L.append(f"| {st['prec']} | {st['chi0']:g} | {st['lo']:.4f}-{st['hi']:.4f} | {st['ss_lo']:.6g} -> "
                         f"{st['ss_hi']:.6g} | " + " | ".join(f"{a[k]:.3f} -> {b[k]:.3f}" for k in
                                                              ("G_eq", "bracket", "final", "all")) + " |")
        L.append("")
    # flatness and envelope
    L += ["## Flat between steps?  Envelope?", "",
          "Leave-one-out prediction rms of beta from the other points of the same sigma binade (piecewise constant in "
          "sigma), of the same nu binade (control), and from the median of the 3 nearest points on each side (smooth "
          "plus steps).  OU curve: "
          "beta = -1/(1 + (V/V0)^p), V = chi [omega(2-omega)]^-1/2 with the per-format V0, p of "
          "results/kinetic_collapse.md (fitted to the earlier rows, not to these).", "",
          "| format | chi0 | piecewise const in sigma binades | in nu binades | neighbour median | rms about OU curve | "
          "below / above OU curve |", "|---|---|---|---|---|---|---|"]
    flat = {}
    for (prec, chi), pts in per.items():
        fs = flatness(pts, families(prec)["stored sigma"])
        fn = flatness(pts, fams["nu"])
        V = np.array([r["chi"] / math.sqrt(r["omega0"] * (2 - r["omega0"])) for r in pts])
        be = np.array([r["beta"] for r in pts])
        pr = -1 / (1 + (V / ou[prec]["V0"]) ** ou[prec]["p"])
        rr = float(np.sqrt(np.mean((be - pr) ** 2)))
        flat[f"{prec} {chi}"] = {"sigma": fs, "nu": fn, "ou_rms": rr, "below": int(np.sum(be < pr)),
                                 "above": int(np.sum(be > pr))}
        L.append(f"| {prec} | {chi:g} | {fs['piecewise_const']:.3f} | {fn['piecewise_const']:.3f} | "
                 f"{fs['neighbour_median']:.3f} | {rr:.3f} | {int(np.sum(be < pr))} / {int(np.sum(be > pr))} |")
    L.append("")
    with open(os.path.join(ROOT, "results", "kinetic_adaptive.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    out = {"steps": allsteps, "boundaries": bt, "hits": ht, "pair_tests": pt, "dyadic": dy, "dyadic_summary": J_dy,
           "random_jumps": rand, "flat": flat, "families": {p_: families(p_) for p_ in PRECS},
           "n_change_base": base_n}
    with open(os.path.join(ROOT, "results", "kinetic_adaptive_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"), default=float)
    return per, allsteps, fams, ou


def adaptive_figure(per, steps, fams, ou):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    keys = [k for k in ADAPT_LINES if k in per]
    nr = (len(keys) + 1) // 2
    fig, ax = plt.subplots(nr, 2, figsize=(7.0, 1.9 * nr), sharex=True, squeeze=False)
    om = np.linspace(ADAPT_RANGE[0], ADAPT_RANGE[1], 600)
    for a, (prec, chi) in zip(ax.ravel(), keys):
        pts = sorted(per[(prec, chi)], key=lambda r: r["omega0"])
        for b in families(prec)["stored sigma"]:
            a.axvline(b, color="0.55", lw=0.6, ls="--")
        for d in DYADIC["3/4, 5/4, 3/2 (2 bits)"]:
            a.axvline(2 - d, color="0.7", lw=0.6, ls=(0, (1, 2)))
        for s in steps:
            if s["prec"] == prec and s["chi0"] == chi:
                a.axvspan(s["lo"], s["hi"], color="#CC79A7", alpha=0.6, lw=0)
        x = np.array([r["omega0"] for r in pts])
        y = np.array([r["beta"] for r in pts])
        a.plot(x, y, "-", color=COL[prec], lw=0.5, alpha=0.6)
        a.plot(x, y, "o", color=COL[prec], ms=1.6, mew=0)
        n_eff = np.array([r["chi"] for r in pts]).mean()
        V = n_eff / np.sqrt(om * (2 - om))
        a.plot(om, -1 / (1 + (V / ou[prec]["V0"]) ** ou[prec]["p"]), ":", color="0.2", lw=0.8)
        a.set_ylim(-1.08, 0.3)
        a.set_ylabel(r"$\beta$")
        a.set_title(rf"{prec}, $\chi_0={chi:g}$: {len(pts)} runs", fontsize=7, loc="left")
    for a in ax[-1]:
        a.set_xlabel(r"$\omega$")
    for a in ax.ravel()[len(keys):]:
        a.axis("off")
    ax[0, 0].plot([], [], "--", color="0.55", lw=0.6, label=r"$\sigma=2-\omega=2^{-n}$")
    ax[0, 0].plot([], [], ls=(0, (1, 2)), color="0.7", lw=0.6, label=r"$\sigma=3/4,\ 5/4,\ 3/2$")
    ax[0, 0].plot([], [], ":", color="0.2", lw=0.8, label=r"OU form, $\chi[\omega(2-\omega)]^{-1/2}$ fit")
    ax[0, 0].fill_between([], [], color="#CC79A7", alpha=0.6, label="detected step")
    ax[0, 0].legend(fontsize=5.5, loc="lower left", framealpha=0.9, edgecolor="none")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_kinetic_adaptive.{ext}"), dpi=200)


# --- preregistered analysis (notes/kinetic-prereg.md) -------------------------------------------------------

def fisher_one_sided(a, b, c, d):
    """P(X >= a) for the 2x2 table [[a, b], [c, d]] (rows: teeth, controls; columns: positive, not)."""
    n1, n2, k = a + b, c + d, a + c
    tot = math.comb(n1 + n2, k)
    return sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / tot


def prereg_positions_scored(rows, off):
    """One record per position: jump across the plateau from the points at -off / +off outside it."""
    idx = defaultdict(dict)
    for r in rows:
        idx[(r["prec"], r["chi0"], r["kind"], round(r["pos_omega"], 9))][round(r["offset"], 6)] = r
    out = []
    for (prec, chi, kind, pom), d in idx.items():
        lo, hi, mid = d.get(round(-off, 6)), d.get(round(off, 6)), d.get(0.0)
        if lo is None or hi is None:
            continue
        jump = hi["beta"] - lo["beta"]
        se = math.hypot(lo["se"], hi["se"])
        sat = (lo["beta"] <= -0.95 and hi["beta"] <= -0.95) or (lo["beta"] >= -0.02 and hi["beta"] >= -0.02)
        out.append({"prec": prec, "chi0": chi, "kind": kind, "omega0": pom, "sigma0": mid["sigma0"] if mid else 2 - pom,
                    "bits": sig_bits(mid["sigma0"]) if mid and kind != "random" else None,
                    "beta_lo": lo["beta"], "beta_hi": hi["beta"], "jump": jump, "se": se,
                    "positive": jump > 0.05 and jump > 3 * se, "saturated": sat, "n_change": lo["n"] != hi["n"],
                    "left_plateau": lo["sigma_stored"] != lo["sigma_plateau"] and hi["sigma_stored"] != hi["sigma_plateau"],
                    "centre_stored_is_nominal": mid is not None and (kind == "random" or mid["sigma_stored"] == mid["sigma0"])})
    return sorted(out, key=lambda r: (r["prec"], r["chi0"], r["kind"], r["omega0"]))


def verdict(pos, prec, teeth=None):
    T = [r for r in pos if r["prec"] == prec and r["kind"] == "tooth" and not r["saturated"]
         and (teeth is None or r["sigma0"] in teeth)]
    C = [r for r in pos if r["prec"] == prec and r["kind"] in ("k16", "random") and not r["saturated"]]
    a, c = sum(r["positive"] for r in T), sum(r["positive"] for r in C)
    ft = a / len(T) if T else float("nan")
    fc = c / len(C) if C else float("nan")
    p = fisher_one_sided(a, len(T) - a, c, len(C) - c) if T and C else float("nan")
    if ft >= 0.75 and ft - fc >= 0.5 and p < 0.01:
        v = "confirmed"
    elif ft - fc >= 0.25 and p < 0.05:
        v = "partly confirmed"
    else:
        v = "refuted"
    return {"T": len(T), "T_pos": a, "C": len(C), "C_pos": c, "F_T": ft, "F_C": fc, "p": p, "verdict": v}


def prereg_analyse():
    rng = np.random.default_rng(PREREG_SEED)
    rows = [json.loads(x) for x in open(os.path.join(ROOT, "results", "kinetic_prereg_stencil.jsonl"))]
    pos = prereg_positions_scored(rows, 1e-3)
    pos2 = prereg_positions_scored(rows, 2e-3)
    J = {"positions": pos, "positions_2e-3": pos2}
    L = ["# Preregistered test of the sigma = k/4 teeth (scripts/kinetic_collapse.py --prereg-analyse)", "",
         "Registration: `notes/kinetic-prereg.md`, commit 82a0bf3 (pushed 2026-11-11T13:38+09:00) before any run.  "
         f"Stencil runs: `results/kinetic_prereg_stencil.jsonl` ({len(rows)} runs, host A tsp 107); adaptive runs: "
         "`results/kinetic_prereg_adaptive.jsonl`.", "", "## Primary test (as registered)", "",
         "| format | teeth (non-saturated) | positive | F_T | controls | positive | F_C | F_T - F_C | p (Fisher, one-sided) | "
         "verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    J["verdict"] = {}
    for prec in PRECS:
        v = verdict(pos, prec)
        J["verdict"][prec] = v
        L.append(f"| {prec} | {v['T']} | {v['T_pos']} | {v['F_T']:.2f} | {v['C']} | {v['C_pos']} | {v['F_C']:.2f} | "
                 f"{v['F_T'] - v['F_C']:+.2f} | {v['p']:.2g} | **{v['verdict']}** |")
    vs = [J["verdict"][p]["verdict"] for p in PRECS]
    overall = ("confirmed" if all(x == "confirmed" for x in vs) else
               "partly confirmed" if any(x != "refuted" for x in vs) else "refuted")
    J["overall"] = overall
    L += ["", f"**Overall (registered rule): {overall}.**", "",
          "Registered side results (not used for the verdict):", "",
          "| variant | format | F_T | F_C | p | verdict under the rule |", "|---|---|---|---|---|---|"]
    J["side"] = {}
    for lab, P_, teeth in (("2e-3 points (robustness)", pos2, None),
                           ("bf16 without sigma = 1/4", pos, (0.5, 0.75, 1.0, 1.25, 1.5)),
                           ("1- and 2-bit teeth only (0.25, 0.5, 0.75, 1, 1.5)", pos, (0.25, 0.5, 0.75, 1.0, 1.5))):
        for prec in PRECS:
            if lab.startswith("bf16") and prec != "bf16":
                continue
            v = verdict(P_, prec, teeth)
            J["side"][f"{lab} {prec}"] = v
            L.append(f"| {lab} | {prec} | {v['F_T']:.2f} ({v['T_pos']}/{v['T']}) | {v['F_C']:.2f} ({v['C_pos']}/{v['C']}) | "
                     f"{v['p']:.2g} | {v['verdict']} |")
    sat = sum(r["saturated"] for r in pos)
    L += ["", f"Saturated positions left out: {sat} of {len(pos)}.  Positions whose two statistic points differ in N: "
          f"{sum(r['n_change'] for r in pos)}; whose two points both left the stored-sigma plateau: "
          f"{sum(r['left_plateau'] for r in pos)} of {len(pos)}; whose centre has stored sigma equal to the nominal "
          f"dyadic value: {sum(r['centre_stored_is_nominal'] for r in pos)} of {len(pos)}.", "",
          "## Per position", "",
          "| format | chi0 | kind | sigma0 | omega0 | bits | beta below -> above | jump | s.e. | positive | saturated | "
          "N change |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in pos:
        L.append(f"| {r['prec']} | {r['chi0']:g} | {r['kind']} | {r['sigma0']:.5g} | {r['omega0']:.5f} | "
                 f"{r['bits'] if r['bits'] else ''} | {r['beta_lo']:+.3f} -> {r['beta_hi']:+.3f} | {r['jump']:+.3f} | "
                 f"{r['se']:.3f} | {'yes' if r['positive'] else ''} | {'yes' if r['saturated'] else ''} | "
                 f"{'yes' if r['n_change'] else ''} |")
    # secondary 1: bits
    B = [r for r in pos if r["kind"] != "random" and not r["saturated"]]
    L += ["", "## Secondary 1 (registered): jump vs significant bits of sigma", "",
          "| bits | positions | median jump | fraction positive |", "|---|---|---|---|"]
    J["bits"] = {}
    for lo_, hi_, lab in ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5")):
        g = [r for r in B if lo_ <= r["bits"] <= hi_]
        if g:
            J["bits"][lab] = {"n": len(g), "median": float(np.median([r["jump"] for r in g])),
                              "frac_pos": float(np.mean([r["positive"] for r in g]))}
            L.append(f"| {lab} | {len(g)} | {J['bits'][lab]['median']:+.3f} | {J['bits'][lab]['frac_pos']:.2f} |")
    bits = np.array([min(r["bits"], 4) for r in B], float)
    jumps = np.array([r["jump"] for r in B])

    def spearman(x, y):
        rx = np.argsort(np.argsort(x + 1e-9 * np.arange(len(x)))).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])
    rho = spearman(bits, jumps)
    perm = np.array([spearman(bits, rng.permutation(jumps)) for _ in range(10000)])
    p_rho = float(np.mean(perm <= rho))
    J["spearman"] = {"rho": rho, "p_one_sided": p_rho, "n": len(B)}
    L += ["", f"Spearman rho(jump, bits) = {rho:+.3f} over {len(B)} positions; one-sided permutation p (rho < 0) = "
          f"{p_rho:.3g} (10000 permutations).  Registered expectation: negative, p < 0.05: "
          f"{'met' if rho < 0 and p_rho < 0.05 else 'not met'}."]
    # secondary 2: drift
    ad = adapt_load(os.path.join(ROOT, "results", "kinetic_prereg_adaptive.jsonl"))
    edges = [ADAPT_RANGE[0]] + sorted(2 - d for d in PREREG_TEETH) + [ADAPT_RANGE[1]]
    segs = []
    for (prec, chi), pts in ad.items():
        for a, b in itertools.pairwise(edges):
            g = [r for r in pts if a + 0.01 < r["omega0"] < b - 0.01]
            if len(g) < 5 or np.median([r["beta"] for r in g]) <= -0.9:
                continue
            sl = float(np.polyfit([r["omega0"] for r in g], [r["beta"] for r in g], 1)[0])
            segs.append({"prec": prec, "chi0": chi, "a": a, "b": b, "n": len(g), "slope": sl})
    nneg = sum(s_["slope"] < 0 for s_ in segs)
    pb = sum(math.comb(len(segs), i) for i in range(nneg, len(segs) + 1)) / 2 ** len(segs) if segs else float("nan")
    J["drift"] = {"segments": segs, "negative": nneg, "p": pb}
    L += ["", "## Secondary 2 (registered): sign of the drift between teeth", "",
          f"{len(segs)} segments (adaptive runs, >= 5 points, median beta > -0.9, 0.01 from teeth): {nneg} with a "
          f"negative slope; binomial p (against 1/2, one-sided) = {pb:.3g}.  Registered expectation: negative, "
          f"p < 0.05: {'met' if nneg > len(segs) / 2 and pb < 0.05 else 'not met'}.", "",
          "| format | chi0 | segment (omega) | points | slope |", "|---|---|---|---|---|"]
    for s_ in segs:
        L.append(f"| {s_['prec']} | {s_['chi0']:g} | {s_['a']:.2f}-{s_['b']:.2f} | {s_['n']} | {s_['slope']:+.2f} |")
    NS = [r for r in pos if not r["saturated"]]
    ex = [r for r in NS if r["kind"] == "extra"]
    s1 = [r for r in pos if r["kind"] == "tooth" and r["sigma0"] == 1.0]
    nc = {(k, c): (sum(1 for r in NS if r["kind"] in k and r["n_change"] == c),
                   sum(1 for r in NS if r["kind"] in k and r["n_change"] == c and r["positive"]))
          for k in (("tooth",), ("k16", "random")) for c in (True, False)}
    b25 = [r for r in pos if r["prec"] == "bf16" and r["kind"] == "tooth" and r["sigma0"] == 0.25]
    L += ["", "## Deviations from the registration", "",
          "* None in sampling or in the primary rule.  All 1344 stencil runs and 1200 adaptive runs (150 per line) "
          "completed.",
          "* Secondary 1: the registration said 'Spearman, one-sided' without a method; p is from 10000 "
          "permutations of the jumps (seed 20261111), and bits 4 and 5 are pooled as registered ('4-5 bits').", "",
          "## Exploratory (not registered)", "",
          f"* The 2- and 3-bit values that are not multiples of 1/4 (3/16, 3/8, 5/16, 7/16, 5/8, 7/8) are positive "
          f"in {sum(r['positive'] for r in ex)} of {len(ex)} non-saturated cases.  The secondary bit trend comes "
          "from the teeth themselves (0.75 and 1.5 among the 2-bit, 1.25 among the 3-bit values).  The property "
          "that matters is sigma (equivalently omega) being a multiple of 1/4, not a short significand as such.",
          f"* sigma = 1 (omega = 1) is never positive.  It is saturated on "
          f"{sum(r['saturated'] for r in s1)} of {len(s1)} lines; where testable the jumps are "
          + ", ".join(f"{r['jump']:+.3f}" for r in s1 if not r["saturated"])
          + ".  omega = 1 behaves as the isolated lock, not as a tooth.",
          "* bf16 sigma = 1/4 is null again: jumps " + ", ".join(f"{r['jump']:+.3f}" for r in b25) + ".",
          f"* N change does not make steps.  Controls whose two points differ in N: {nc[(('k16', 'random'), True)][1]} "
          f"positive of {nc[(('k16', 'random'), True)][0]}.  Teeth: {nc[(('tooth',), True)][1]} of "
          f"{nc[(('tooth',), True)][0]} with an N change and {nc[(('tooth',), False)][1]} of "
          f"{nc[(('tooth',), False)][0]} without.", ""]
    with open(os.path.join(ROOT, "results", "kinetic_prereg.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "kinetic_prereg.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"), default=float)
    print("\n".join(L))
    return pos, ad


def prereg_figure(pos, ad):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(4, 2, figsize=(7.0, 7.6), sharex=True)
    for a, (prec, chi) in zip(ax.T.ravel(), PREREG_LINES):
        pts = sorted(ad.get((prec, chi), []), key=lambda r: r["omega0"])
        for d in PREREG_TEETH:
            a.axvline(2 - d, color="0.6", lw=0.6, ls="--")
        a.plot([r["omega0"] for r in pts], [r["beta"] for r in pts], "-", color=COL[prec], lw=0.5, alpha=0.5)
        a.plot([r["omega0"] for r in pts], [r["beta"] for r in pts], "o", color=COL[prec], ms=1.4, mew=0)
        for r in pos:
            if r["prec"] == prec and r["chi0"] == chi:
                mk = {"tooth": "^", "k16": "s", "random": "D", "extra": "v"}[r["kind"]]
                fc = "0.75" if r["saturated"] else (COL[prec] if r["positive"] else "white")
                a.plot([r["omega0"]], [r["beta_hi"]], mk, ms=3.2, mec="0.15", mfc=fc, mew=0.6)
        a.set_ylim(-1.08, 0.3)
        a.set_ylabel(r"$\beta$")
        a.set_title(rf"{prec}, $\chi_0={chi:g}$", fontsize=7, loc="left")
    for a in ax[-1]:
        a.set_xlabel(r"$\omega$")
    h = [plt.Line2D([], [], ls="--", color="0.6", lw=0.6, label=r"$\sigma=k/4$")] + [
        plt.Line2D([], [], ls="", marker=m, mec="0.15", mfc="0.6", ms=3.2, label=l) for m, l in
        (("^", "tooth"), ("s", "odd k/16"), ("D", "random"), ("v", "2-3 bit extra"))] + [
        plt.Line2D([], [], ls="", marker="o", mec="0.15", mfc="white", ms=3.2, label="open: not positive"),
        plt.Line2D([], [], ls="", marker="o", mec="0.15", mfc="0.75", ms=3.2, label="grey: saturated (left out)")]
    ax[0, 0].legend(handles=h, fontsize=5.2, loc="lower left", framealpha=0.9, edgecolor="none", ncol=2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_kinetic_prereg.{ext}"), dpi=200)


# --- analysis -----------------------------------------------------------------------------------------------

def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def analyse(nb):
    rng = np.random.default_rng(2026)
    rows, dup = load()
    fitrows = [r for r in rows if not r["omega1"] and CHI_RANGE[0] <= r["chi"] <= CHI_RANGE[1]]
    xs = crossings(rows)
    xs_far = [x for x in xs if not x["near1"]]
    runs = load_runs()
    kl = kick_law(runs)
    bkick = float(np.mean([kl[p]["b"] for p in PRECS]))
    models = dict(MODELS)
    models["OU dither, measured kick s ~ omega^b: chi omega^b [omega(2-omega)]^-1/2"] = (
        lambda r: r["chi"] * r["omega"] ** bkick * math.sqrt(g2(r)), 1)
    J = {"dedup": dup, "kick_law": kl, "b_kick": bkick}
    L = ["# Kinetic collapse of the shear-wave stagnation threshold (scripts/kinetic_collapse.py)", "",
         "Re-analysis of committed rows (full equilibrium, BGK, U = 1e-2, shifted storage, RNE, 16 replicas, beta over "
         "lambda_64 t in [0.2, 1]) plus one direct check (136 short column runs, `results/kinetic_runs.jsonl`: the "
         "omega_one design and seeds, extended to omega = 1.5, 1.7, 1.9; host A tsp 84, 91 s wall).  omega = 1 exactly "
         "is excluded from every fit and listed separately.", ""]

    # 1. coverage
    L += ["## 1. Data and coverage", "",
          f"Design points: {len(rows)} (duplicates dropped: {dup}); in the fits (0.3 <= chi <= 3, omega != 1): "
          f"{len(fitrows)}.", "",
          "| format | rows | chi lines (>= 3 rows) | nu range | N range | omega range | corr(ln nu, ln k) |",
          "|---|---|---|---|---|---|---|"]
    J["coverage"] = {}
    for p in PRECS:
        rs = [r for r in fitrows if r["prec"] == p]
        cnt = defaultdict(int)
        for r in rs:
            cnt[r["line"]] += 1
        lines = sorted(k for k, v in cnt.items() if v >= 3)
        c = float(np.corrcoef([math.log(r["nu"]) for r in rs], [math.log(r["k"]) for r in rs])[0, 1])
        cov = {"rows": len(rs), "lines": lines, "nu": [min(r["nu"] for r in rs), max(r["nu"] for r in rs)],
               "n": [min(r["n"] for r in rs), max(r["n"] for r in rs)],
               "omega": [min(r["omega"] for r in rs), max(r["omega"] for r in rs)], "corr": c}
        J["coverage"][p] = cov
        L.append(f"| {p} | {len(rs)} | {', '.join(f'{x:g}' for x in lines)} | {cov['nu'][0]:.2g}-{cov['nu'][1]:.2g} | "
                 f"{cov['n'][0]}-{cov['n'][1]} | {cov['omega'][0]:.3f}-{cov['omega'][1]:.3f} | {c:+.2f} |")
    nd = [(a, b) for i, a in enumerate(rows) for b in rows[i + 1:]
          if a["prec"] == b["prec"] and a["n"] == b["n"] and abs(a["chi"] / b["chi"] - 1) < 0.01]
    J["near_duplicates"] = [{"prec": a["prec"], "n": a["n"], "chi": [a["chi"], b["chi"]], "src": [a["src"], b["src"]],
                             "beta": [a["beta"], b["beta"]]} for a, b in nd]
    dbeta = sorted(abs(a["beta"] - b["beta"]) for a, b in nd)
    L += ["", f"Near-duplicate design points (same N, chi within 1 %, nu different by < 1 %, different seeds; both "
          f"kept): {len(nd)} pairs, median abs(beta difference) {np.median(dbeta):.3f}, largest {dbeta[-1]:.2f} "
          "(at omega ~ 0.5)."]
    L += ["", "nu and k vary independently: every fixed-chi line sweeps nu over 1.5-3 decades and the lines span a "
          "factor 10 in chi, so (nu, k) fill a two-dimensional band.  On a shear wave chi = nu k^2/eps by definition, "
          "so within one format any function of (chi, nu) is also a function of (chi, N); Sec. 5 says what separates "
          "nu from L anyway.", "", "omega = 1 exactly (excluded, marked):", "",
          "| format | chi | N | beta |", "|---|---|---|---|"]
    o1 = sorted([r for r in rows if r["omega1"]], key=lambda r: (r["prec"], r["chi"]))
    L += [f"| {r['prec']} | {r['chi']:.3g} | {r['n']} | {r['beta']:+.3f} |" for r in o1]
    L.append("")
    J["omega1"] = [{k: r[k] for k in ("prec", "chi", "n", "beta")} for r in o1]

    # 2. NS check
    ns = ns_check(rows)
    J["ns"] = ns
    nlo = [o for o in ns if o["omega"] < 1]
    nhi = [o for o in ns if o["omega"] >= 1]
    lead_err = max(abs(o["eig"] - o["lead"]) for o in ns)
    meas = [o for o in ns if "meas" in o]
    xns = [lam_exact(x["k"], x["omega"]) / (x["nu"] * x["k"] ** 2) - 1 for x in xs]
    J["ns_crossings"] = xns
    L += ["## 2. Does omega < 1 leave the Navier-Stokes regime?  No.", "",
          "Exact decay rate of the shear mode of the linear D2Q9 BGK collide-stream map (9x9 eigenproblem per k) "
          "against nu k^2.  To leading order its deviation is tau (1 - tau) k^2 / 3 = (tau k)^2 (1/tau - 1) / 3 "
          f"(largest abs(eigenvalue deviation - this term) over the {len(ns)} design points: {lead_err:.1e}): zero at "
          "omega = 1, slower than nu k^2 below, faster above.", "",
          "| set | rows | max abs(rate / nu k^2 - 1) | tau k up to |", "|---|---|---|---|",
          f"| exact eigenvalue, omega < 1 | {len(nlo)} | {max(abs(o['eig']) for o in nlo):.2e} | "
          f"{max(o['tauk'] for o in nlo):.3f} |",
          f"| exact eigenvalue, omega >= 1 | {len(nhi)} | {max(abs(o['eig']) for o in nhi):.2e} | "
          f"{max(o['tauk'] for o in nhi):.3f} |",
          f"| exact eigenvalue at the {len(xs)} beta = -1/2 crossings | {len(xs)} | {max(abs(v) for v in xns):.2e} | "
          f"{max(x['tau'] * x['k'] for x in xs):.3f} |",
          f"| measured fp64 rate (window [0.2, 1]) / nu k^2 - 1 | {len(meas)} | {max(abs(o['meas']) for o in meas):.2e} | "
          f"{max(o['tauk'] for o in meas):.3f} |",
          f"| measured fp64 rate / exact eigenvalue - 1 | {len(meas)} | {max(abs(o['meas_vs_eig']) for o in meas):.2e} | |",
          ""]

    # 3. crossings
    L += ["## 3. Thresholds: beta = -1/2 crossings along fixed-chi lines", "",
          f"{len(xs)} crossings ({len(xs_far)} with abs(1 - omega) >= {NEAR1}); lines with 0.3 <= chi <= 3.", "",
          "| format | chi line | omega | nu | N | tau k | chi/sqrt(nu) | chi [omega(2-omega)]^-1/2 | near 1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in xs:
        L.append(f"| {x['prec']} | {x['line']:g} | {x['omega']:.3f} | {x['nu']:.4f} | {x['n']:.1f} | "
                 f"{x['tau'] * x['k']:.4f} | {x['chi'] / math.sqrt(x['nu']):.2f} | {x['chi'] * math.sqrt(g2(x)):.3f} | "
                 f"{'yes' if x['near1'] else ''} |")
    L.append("")
    J["crossings"] = xs

    # 4. scores
    cand = dict(VARS)
    scored = {c: v for c, v in cand.items() if v[1]}
    bx = boot_x(xs, scored, nb, rng)
    hi = [r for r in fitrows if r["omega"] > 1]
    lo = [r for r in fitrows if r["omega"] < 1]
    nbf = max(100, nb // 5)
    bf = boot_fit(fitrows, cand, nbf, rng)
    J["scores"] = {}
    rows_out = []
    for c, (f, a) in cand.items():
        xsc = xscatter(xs, f, a) if a else None
        fs = fitscore(fitrows, f, a)
        d = bx[c] - bx[BASE] if c in bx else None
        rb = ci(bf[c]["rms_beta"])
        sc = {"a": a, "xscatter": xsc, "xscatter_ci": ci(bx[c]) if c in bx else None,
              "xscatter_far": xscatter(xs_far, f, a) if a else None,
              "diff_vs_base_ci": ci(d) if d is not None else None, "diff_vs_base_med": float(np.median(d)) if d is not None else None,
              "rms_beta": fs["rms_beta"], "rms_beta_ci": rb, "rms_beta_hi": fitscore(hi, f, a)["rms_beta"],
              "rms_beta_lo": fitscore(lo, f, a)["rms_beta"], "rms_inv": fs["rms_inv"], "par": fs["par"]}
        J["scores"][c] = sc
        rows_out.append((c, sc))
    rows_out.sort(key=lambda t: (t[1]["xscatter"] is None, t[1]["xscatter"] or t[1]["rms_beta"]))
    L += ["## 4. Collapse scores over all omega", "",
          "Scatter = rms over the crossings of ln chi_i - ln chi*(nu_i), chi* the threshold in chi at fixed nu that the "
          "candidate predicts with one constant per format (the log scatter of V divided by the exponent a of chi in V; "
          f"a = 0 cannot place a threshold in chi).  95 % intervals: bootstrap over crossings within format ({nb} "
          f"resamples); 'vs baseline' = paired difference with {BASE}.  beta rms: per-format fit of "
          f"beta = -1/(1 + (V/V0)^p) to the {len(fitrows)} design points ({len(hi)} with omega > 1, {len(lo)} below), "
          f"intervals from {nbf} design-point resamples.  inv: rms of the per-row inverted ln chi* of rows with "
          "-0.9 < beta < -0.1.", "",
          "| candidate | a | scatter ln chi* (95 %) | without near-1 | vs baseline (95 %) | beta rms all (95 %) | "
          "omega > 1 | omega < 1 | inv | p fp16, bf16 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c, sc in rows_out:
        sx = f"{sc['xscatter']:.3f} ({sc['xscatter_ci'][0]:.3f}-{sc['xscatter_ci'][1]:.3f})" if sc["a"] else "n/a"
        dv = sc["diff_vs_base_ci"]
        sd = f"{sc['diff_vs_base_med']:+.3f} ({dv[0]:+.3f}, {dv[1]:+.3f})" if dv and c != BASE else ""
        rb = sc["rms_beta_ci"]
        L.append(f"| {c} | {sc['a']:g} | {sx} | {f3(sc['xscatter_far'])} | {sd} | {sc['rms_beta']:.3f} "
                 f"({rb[0]:.3f}-{rb[1]:.3f}) | {sc['rms_beta_hi']:.3f} | {sc['rms_beta_lo']:.3f} | {f3(sc['rms_inv'])} | "
                 f"{sc['par']['fp16']['p']:.1f}, {sc['par']['bf16']['p']:.1f} |")
    ou = J["scores"]["chi g2^(1/2) (OU rms)"]["par"]
    L += ["", f"Thresholds of the OU-rms form (beta fit): fp16 {ou['fp16']['V0']:.3f}, bf16 {ou['bf16']['V0']:.3f} "
          f"(ratio {ou['bf16']['V0'] / ou['fp16']['V0']:.2f}).  tau k thresholds: fp16 "
          f"{J['scores']['tau k']['par']['fp16']['V0']:.4f}, bf16 {J['scores']['tau k']['par']['bf16']['V0']:.4f}.", ""]
    ps = np.round(np.arange(0.0, 1.51, 0.05), 2)
    pn = profile(xs, fitrows, "nu", ps, nb, rng)
    pk = profile(xs, fitrows, "kin", np.round(np.arange(0.0, 2.51, 0.05), 2), nb, rng)
    J["profiles"] = {"nu": pn, "kin": pk}
    L += ["### Adjusted (one fitted exponent, reported apart from the fixed forms)", "",
          "| family | best exponent by crossing scatter (95 %) | scatter there | best exponent by beta rms |",
          "|---|---|---|---|",
          f"| chi / nu^q = chi^(1-q) (k^2/eps)^q | q = {pn['best']:.2f} ({pn['best_ci'][0]:.2f}-{pn['best_ci'][1]:.2f}) | "
          f"{min(pn['xscatter']):.3f} | q = {pn['best_rms_beta_p']:.2f} |",
          f"| chi (6 g2)^p = chi^(1-p) ((tau k)^2/eps)^p | p = {pk['best']:.2f} ({pk['best_ci'][0]:.2f}-"
          f"{pk['best_ci'][1]:.2f}) | {min(pk['xscatter']):.3f} | p = {pk['best_rms_beta_p']:.2f} |", "",
          "p = 1/2 is the OU-rms form (the geometric mean of chi and (tau k)^2/eps, the analogue of "
          "chi/sqrt(nu) = (chi k^2/eps)^(1/2) with tau k in place of k); p = 1 is tau k (with one constant per format "
          "tau k = (6 eps chi g2)^(1/2), so 'chi g2' and 'tau k' are the same collapse).", ""]

    # 4b. robustness: omega = 0.5 exactly (sigma = 1.5, a second arithmetic point, Sec. 6) left out
    keys = ("chi g2^(1/2) (OU rms)", "tau k", "chi (2 sigma)^-1/2", "chi/sqrt(nu)", "chi (q = 0)")
    rows_h = [r for r in rows if not r["omega_half"]]
    xs_h = crossings(rows_h)
    fit_h = [r for r in fitrows if not r["omega_half"]]
    bh = boot_x(xs_h, {c: cand[c] for c in keys}, nb, rng)
    J["robust_no_half"] = {}
    L += ["### Robustness: omega = 0.5 exactly left out", "",
          f"omega = 0.5 rows ({sum(r['omega_half'] for r in fitrows)} in the fits) sit on a steep edge of beta "
          f"(-1 at omega = 0.49, about 0 at 0.51 for chi <= 1; Sec. 6c), the end of the sampled range; without them: "
          f"{len(xs_h)} crossings, {len(fit_h)} rows.", "",
          "| candidate | scatter ln chi* (95 %) | beta rms all | omega < 1 |", "|---|---|---|---|"]
    for c in keys:
        f, a = cand[c]
        sc = {"xscatter": xscatter(xs_h, f, a), "ci": ci(bh[c]), "rms_beta": fitscore(fit_h, f, a)["rms_beta"],
              "lo": fitscore([r for r in fit_h if r["omega"] < 1], f, a)["rms_beta"]}
        J["robust_no_half"][c] = sc
        L.append(f"| {c} | {sc['xscatter']:.3f} ({sc['ci'][0]:.3f}-{sc['ci'][1]:.3f}) | {sc['rms_beta']:.3f} | "
                 f"{sc['lo']:.3f} |")
    L.append("")

    # 5. nu vs L
    wc = window_centres(rows)
    J["window_centres"] = wc
    L += ["## 5. Is the variable more than nu alone or L alone?", "",
          "* nu alone (abs(1 - omega)) and L alone (k) are in the table above: neither places the threshold "
          f"(beta rms {J['scores']['|1 - omega|']['rms_beta']:.3f} and {J['scores']['k = 2 pi/N']['rms_beta']:.3f} "
          f"against {J['scores']['chi g2^(1/2) (OU rms)']['rms_beta']:.3f} for the OU-rms form).",
          "* The stall window is pinned to omega = 1, a viscosity feature: its centre stays near omega = 1 on every "
          "chi line of both formats, while N at the centre changes with (chi eps)^-1/2.", "",
          "| format | chi line | stalled rows | omega range | centre omega | N range | centre N | N at omega = 1 |",
          "|---|---|---|---|---|---|---|---|"]
    for w in wc:
        L.append(f"| {w['prec']} | {w['line']:g} | {w['rows']} | {w['omega_range'][0]:.2f}-{w['omega_range'][1]:.2f} | "
                 f"{w['omega_c']:.3f} | {w['n_range'][0]}-{w['n_range'][1]} | {w['n_c']:.0f} | {w['n_at_omega1']:.0f} |")
    so = float(np.std([math.log(w["omega_c"]) for w in wc]))
    sn = float(np.std([math.log(w["n_c"]) for w in wc]))
    J["window_spread"] = {"ln_omega": so, "ln_n": sn}
    L += ["", f"Spread (s.d.) of the centres over the {len(wc)} windows: ln omega {so:.3f}, ln N {sn:.3f}.", ""]

    # 6. kicks and amplitudes
    L += ["## 6. Direct check: round-off kick and free-mode amplitude through omega = 1", "",
          "Exact kick per step and level (mean of a+, a-), in ulp of the crest diagonal, from the early window "
          "(before lambda t = 0.2); m = stationary rms of the free Pi and Q about the replica mean (valid for a "
          "flipping and for a non-flipping free mode); D = s [omega(2 - omega)]^-1/2, the OU amplitude with the "
          "measured kick.", "", "| format | b in s = s1 omega^b | s1 | rms of ln s | runs |", "|---|---|---|---|---|"]
    for p in PRECS:
        L.append(f"| {p} | {kl[p]['b']:.2f} | {kl[p]['s_at_1']:.2f} | {kl[p]['rms']:.3f} | {kl[p]['n']} |")
    rr = [r for r in runs if not r["omega1"]]
    amp = {"chi/sqrt(nu)": lambda r: r["chi"] / math.sqrt(r["nu"]),
           "chi [omega(2-omega)]^-1/2 (constant kick)": lambda r: r["chi"] * math.sqrt(g2(r)),
           "chi D (OU, measured kick)": lambda r: r["chi"] * r["D"],
           "chi m (measured amplitude)": lambda r: r["chi"] * r["m"], "chi": lambda r: r["chi"]}
    J["amp_scores"] = {}
    L += ["", f"beta rms of the crossover fit on these runs ({len(rr)} rows, omega != 1):", "",
          "| variable | all | omega > 1 | omega < 1 |", "|---|---|---|---|"]
    for c, f in amp.items():
        sc = [fitscore(s, f)["rms_beta"] for s in (rr, [r for r in rr if r["omega"] > 1], [r for r in rr if r["omega"] < 1])]
        J["amp_scores"][c] = sc
        L.append(f"| {c} | {sc[0]:.3f} | {sc[1]:.3f} | {sc[2]:.3f} |")
    L += ["", "| format | chi0 | omega | beta | kick s | m | D |", "|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["prec"], r["chi0"], r["omega"])):
        L.append(f"| {r['prec']} | {r['chi0']:g} | {r['omega']:.2f} | {r['beta']:+.3f} | {r['s']:.2f} | {r['m']:.2f} | "
                 f"{r['D']:.2f} |")
    L.append("")

    # 6b. kick split
    sp = rj("kinetic_kick_split.json")
    J["kick_split"] = sp
    L += ["### Where the kick comes from (leave-one-out split, `results/kinetic_kick_split.json`)", "",
          "One collision of the stored state (16 states over lambda t = 0.05-0.2, tag N) with every rounding, and with "
          "one group at a time evaluated in fp64; the part of a group is the rms change of the kick per level (a+, a-) "
          "when that group alone is exact.  G_eq: moment sums, R, rho, u, u^2, P and f_eq; neq: rnd(G - G_eq); "
          "bracket: rnd(rnd(sigma neq) - neq); final: rnd(G_eq + bracket).  Only the bracket and the final rounding "
          "carry the non-equilibrium state; the G_eq part is a function of the rounded mass and momentum alone.", "",
          "| format | chi0 | omega | stored sigma | all | G_eq | neq | bracket | final |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sp:
        s_ = r["s"]
        L.append(f"| {r['prec']} | {r['chi0']:g} | {r['omega0']:g} | {r['sigma_stored']:.6g} | {s_['all']:.3f} | "
                 f"{s_['G_eq']:.3f} | {s_['neq']:.3f} | {s_['bracket']:.3f} | {s_['final']:.3f} |")
    L.append("")

    # 6c. arithmetic points omega = 0.5, 1.5 against their neighbours
    J["points"] = points_section(L)

    # 7. models
    L += ["## 7. Two-stage model and first-principles predictions", "",
          "Predictions with no fitted exponent (one constant per format), scored on the crossings as in Sec. 4 "
          f"(the measured-kick exponent b = {bkick:.2f} comes from Sec. 6, not from the thresholds):", "",
          "| model | scatter ln chi* (95 %) | without near-1 | beta rms all | omega > 1 | omega < 1 |",
          "|---|---|---|---|---|---|"]
    J["models"] = {}
    bm = boot_x(xs, models, nb, rng)
    for c, (f, a) in models.items():
        s = fitscore(fitrows, f, a)
        sc = {"xscatter": xscatter(xs, f, a), "ci": ci(bm[c]), "far": xscatter(xs_far, f, a), "rms_beta": s["rms_beta"],
              "hi": fitscore(hi, f, a)["rms_beta"], "lo": fitscore(lo, f, a)["rms_beta"], "par": s["par"]}
        J["models"][c] = sc
        L.append(f"| {c} | {sc['xscatter']:.3f} ({sc['ci'][0]:.3f}-{sc['ci'][1]:.3f}) | {sc['far']:.3f} | "
                 f"{sc['rms_beta']:.3f} | {sc['hi']:.3f} | {sc['lo']:.3f} |")
    ts = [dict(two_stage(x), omega=x["omega"], prec=x["prec"], line=x["line"]) for x in xs]
    J["two_stage"] = ts
    L += ["", "Pathway increments at the crossings (units eps J per step; stage-1 ulps = tau k / (2 eps), the size of "
          "G_neq in ulp of the crest diagonal):", "",
          "| format | chi line | omega | E (via G_eq) | N (via (1-omega) G_neq) | E + N = chi | stage-1 ulps |",
          "|---|---|---|---|---|---|---|"]
    for t in ts:
        L.append(f"| {t['prec']} | {t['line']:g} | {t['omega']:.3f} | {t['E']:.2f} | {t['N']:+.2f} | {t['E'] + t['N']:.2f} | "
                 f"{t['stage1_ulps']:.0f} |")
    L.append("")
    with open(os.path.join(ROOT, "results", "kinetic_collapse.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "results", "kinetic_collapse.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, separators=(",", ":"), default=float)
    print("\n".join(L))
    try:
        figure(rows, xs, ns, runs, J)
    except ImportError:
        print("matplotlib missing: run with `uv run --with matplotlib` for the figure")


COL = {"fp16": "#0072B2", "bf16": "#D55E00"}


def figure(rows, xs, ns, runs, J):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.2))
    lines_shown = (0.5, 0.7, 1.0, 1.4, 2.0)
    shades = plt.get_cmap("Blues")(np.linspace(0.45, 1.0, len(lines_shown)))
    shades_o = plt.get_cmap("Oranges")(np.linspace(0.45, 1.0, len(lines_shown)))
    for a, prec, sh in ((ax[0, 0], "fp16", shades), (ax[0, 1], "bf16", shades_o)):
        for c, line in zip(sh, lines_shown):
            rs = sorted([r for r in rows if r["prec"] == prec and abs(r["line"] - line) < 1e-9 and not r["omega1"]],
                        key=lambda r: r["omega"])
            if len(rs) < 3:
                continue
            a.plot([r["omega"] for r in rs], [r["beta"] for r in rs], "-o", color=c, ms=2.2, lw=0.8,
                   label=rf"$\chi={line:g}$")
            o1 = [r for r in rows if r["prec"] == prec and abs(r["line"] - line) < 1e-9 and r["omega1"]]
            for r in o1:
                a.plot(r["omega"], r["beta"], "x", color=c, ms=4, mew=0.9)
        a.axvline(1, color="0.6", lw=0.5, ls=":")
        a.axhline(-0.5, color="0.6", lw=0.5, ls=":")
        a.set_xlabel(r"$\omega$")
        a.set_ylabel(r"$\beta$")
        a.set_ylim(-1.08, 0.25)
        a.set_title(rf"({'a' if prec == 'fp16' else 'b'}) {prec}, fixed-$\chi$ lines (x: $\omega=1$ exactly)",
                    fontsize=7, loc="left")
        a.legend(fontsize=5.5, loc="lower right", framealpha=0.9, edgecolor="none")
    a = ax[1, 0]
    om = np.linspace(0.5, 1.99, 300)
    nu = (1 / om - 0.5) / 3
    for prec in PRECS:
        x = [c for c in xs if c["prec"] == prec]
        a.plot([c["omega"] for c in x if not c["near1"]], [c["chi"] for c in x if not c["near1"]], "o", color=COL[prec],
               ms=3.5, label=f"{prec} crossings")
        a.plot([c["omega"] for c in x if c["near1"]], [c["chi"] for c in x if c["near1"]], "o", mfc="none",
               color=COL[prec], ms=3.5, mew=0.8)
        v_ou = np.exp(np.mean([math.log(c["chi"] * math.sqrt(g2(c))) for c in x]))
        v_b = np.exp(np.mean([math.log(c["chi"] / math.sqrt(c["nu"])) for c in x]))
        a.plot(om, v_ou * np.sqrt(om * (2 - om)), "-", color=COL[prec], lw=1.0)
        a.plot(om, v_b * np.sqrt(nu), "--", color=COL[prec], lw=0.8)
    a.plot([], [], "-", color="0.3", lw=1.0, label=r"$\chi^\ast\propto[\omega(2-\omega)]^{1/2}$")
    a.plot([], [], "--", color="0.3", lw=0.8, label=r"$\chi^\ast\propto\nu^{1/2}$")
    a.axvline(1, color="0.6", lw=0.5, ls=":")
    a.set_yscale("log")
    a.set_ylim(0.2, 3)
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_yticks([0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 3])
    a.set_xlabel(r"$\omega$")
    a.set_ylabel(r"threshold $\chi^\ast$ ($\beta=-1/2$)")
    a.set_title("(c) thresholds, one constant per format (open: |1-ω|<0.05)", fontsize=7, loc="left")
    a.legend(fontsize=5.5, loc="lower center", framealpha=0.9, edgecolor="none")
    a = ax[1, 1]
    for prec in PRECS:
        rs = sorted(runs, key=lambda r: r["omega"])
        rs = [r for r in rs if r["prec"] == prec]
        a.plot([r["omega"] for r in rs], [r["s"] for r in rs], "o", color=COL[prec], ms=2.5, label=f"{prec} kick $s$")
        kl = J["kick_law"][prec]
        a.plot(om, kl["s_at_1"] * om ** kl["b"], "-", color=COL[prec], lw=0.8,
               label=f"{prec} fit, b = {kl['b']:.2f}")
        ou = [kl["s_at_1"] * o ** kl["b"] / math.sqrt(o * (2 - o)) for o in om]
        a.plot(om, ou, ":", color=COL[prec], lw=0.9)
    a.plot([], [], ":", color="0.3", lw=0.9, label=r"OU amplitude $D=s\,[\omega(2-\omega)]^{-1/2}$")
    a.axvline(1, color="0.6", lw=0.5, ls=":")
    a.set_yscale("log")
    a.set_xlabel(r"$\omega$")
    a.set_ylabel("ulp of the crest diagonal")
    a.set_title(r"(d) round-off kick per step and level, $s\propto\omega^{b}$", fontsize=7, loc="left")
    a.legend(fontsize=5.5, loc="upper left", framealpha=0.9, edgecolor="none")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_kinetic_collapse.{ext}"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="store_true")
    ap.add_argument("--adapt-split", action="store_true", help="kick split at the detected steps")
    ap.add_argument("--prereg", action="store_true", help="adaptive options act on the preregistered lines")
    ap.add_argument("--prereg-analyse", action="store_true", help="-> results/kinetic_prereg.{md,json}, figure")
    ap.add_argument("--prereg-jobs", metavar="BATCH", help="write the preregistered stencil jobs")
    ap.add_argument("--adapt-analyse", action="store_true", help="-> results/kinetic_adaptive.md, figure")
    ap.add_argument("--adapt-next", nargs=2, metavar=("JSONL", "BATCH"), help="write the next adaptive batch")
    ap.add_argument("--adapt-run", nargs=2, metavar=("BATCH", "JSONL"), help="run a batch, append to JSONL")
    ap.add_argument("--points", action="store_true", help="omega = 0.5 / 1.5 and neighbours -> DIR/kinetic_points.jsonl")
    ap.add_argument("--split", action="store_true", help="kick split by rounding group -> results/kinetic_kick_split.json")
    ap.add_argument("--raw", default="results")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--figure", action="store_true", help="redraw the figure from results/kinetic_collapse.json")
    args = ap.parse_args()
    if args.figure:
        rows_, _ = load()
        figure(rows_, crossings(rows_), None, load_runs(), rj("kinetic_collapse.json"))
        sys.exit()
    if args.adapt_split:
        adapt_split(args.jobs)
        sys.exit()
    if args.adapt_analyse:
        adaptive_figure(*adaptive_section())
        sys.exit()
    if args.prereg:
        ADAPT_LINES, ADAPT_BUDGET, ADAPT_TAG = PREREG_LINES, PREREG_BUDGET, PREREG_TAG
    if args.prereg_analyse:
        prereg_figure(*prereg_analyse())
        sys.exit()
    if args.prereg_jobs:
        json.dump(prereg_jobs(), open(args.prereg_jobs, "w"))
        sys.exit()
    if args.adapt_next:
        adapt_next(*args.adapt_next)
        sys.exit()
    if args.adapt_run:
        adapt_run(args.adapt_run[0], args.adapt_run[1], args.jobs)
        sys.exit()
    if args.points:
        point_runs(args.raw, args.jobs)
        sys.exit()
    if args.split:
        split_runs(args.jobs)
        sys.exit()
    if args.runs:
        runs(args.raw, args.jobs)
        sys.exit()
    analyse(args.boot)
