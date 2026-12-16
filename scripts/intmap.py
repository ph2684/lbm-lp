"""Is the 16-bit BGK collision the quantised integer recursion j* = RN((sigma_hat - 1) j)?

    uv run python scripts/intmap.py selftest
    uv run python scripts/intmap.py run --set census|band|steps [--jobs 4] [--raw DIR]
        -> DIR/intmap_<set>.jsonl (appended; finished keys are skipped)
    uv run python scripts/intmap.py census [--raw DIR]      -> results/intmap_census.{md,json}
    uv run --with matplotlib python scripts/intmap.py band [--raw DIR]   -> results/intmap_band.{md,json}, figure
    uv run python scripts/intmap.py prereg                 -> prints the registered positions and job count
    uv run --with matplotlib python scripts/intmap.py steps [--raw DIR]  -> results/intmap_steps.{md,json}, figure

Scheme and initial states as ``scripts/theory_lab.py`` (``Col``): BGK column shear wave, shifted int36 storage,
sigma form, full equilibrium, RNE, every operation rounded to the format.  The collision of one population is

    neq = RN(G - G_eq),  v = RN(RN(sigma_hat neq) - neq),  G* = RN(G_eq + v).

When G and G_eq lie in the same binade (spacing u), neq = j u exactly with integer j; when G* stays in that binade
too, the single-rounded update would give G* = G_eq + RN((sigma_hat - 1) j) u, ties to even on the absolute grid.
``census`` measures, per step and population, how often the kernel's G* equals that (the "integer domain"), the
distribution of |j|, the fraction of non-zero j erased, exact ties of the final addition, and the change of the
equilibrium between consecutive steps along a characteristic (d = (G_eq(t, y - c) - G_eq(t + 1, y)) / u), which is
the forcing of the recursion j(t + 1, y) = j*(t, y - c) + d.

``band`` (WP2) and ``steps`` (WP3, registered in notes/intmap-prereg.md) measure beta as ``kinetic_collapse.beta_one``
(lambda t in [0.2, 1] against the fp64 run of the same flow, 16 replicas) with an amplitude U and a seed tag.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

from lbmlp.fast import _FMT, _round  # noqa: E402

EPS = {"fp16": 2.0**-11, "bf16": 2.0**-8}
PRECS = ("fp16", "bf16")


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def n_of(prec, chi0, om):
    return round(2 * math.pi * math.sqrt(nu_of(om) / (chi0 * EPS[prec])))


# --- WP1: instrumented collision ------------------------------------------------------------------------------

# counters per (replica, population class: rest / axis / diagonal)
C_N, C_SAME, C_DOM, C_NZ, C_ID, C_ERASED, C_PERASED, C_SINGLE, C_TIE, C_NZTIE, C_PTIE, C_XSINGLE, C_OUTSINGLE, \
    C_DBLFAIL = range(14)
JB = tuple(range(65)) + (128, 256, 512, 1024, 2048, 4096)  # |j| bins: 0, 1, ..., 64, 65-128, ..., > 4096
C_J = 14
DB = (0.0, 0.5, 1.0, 2.0, 4.0, 16.0, 64.0, 256.0, 1024.0)  # |d| bins: 0, (0, .5], (.5, 1], ..., (256, 1024], > 1024
C_D = C_J + len(JB) + 1
C_DZJ = C_D + len(DB) + 1  # d == 0 and j* == 0 at the source (a population that stays exactly at equilibrium)
NC = C_DZJ + 1
CLS = (0, 1, 1, 1, 1, 2, 2, 2, 2)


@nb.njit(inline="always")
def _ulp(x, fmt):
    """Spacing of the format grid in the binade of x (subnormal spacing for |x| below the normal range)."""
    p, emin = fmt[0], fmt[1]
    if x == 0.0:
        return fmt[4]
    _, e = math.frexp(x)  # |x| = m 2^e, 0.5 <= m < 1
    E = e - 1
    if E < emin:
        E = emin
    return 2.0 ** (E - p + 1)


@nb.njit(cache=True, error_model="numpy")
def census_col(f, g, E, J, Eok, nsteps, fm, K, sigma, c45, c15, R_ref, st, C):
    """``theory_lab.run_col`` with the default switches (bit-identical operations), plus counters C[rep, cls, k].

    E[i, r, y]: the equilibrium the population now at (i, r, y) left behind at the previous step, J[i, r, y] its
    j* there (in ulp of that equilibrium); Eok: E and J are valid."""
    nR, NY = f.shape[1], f.shape[2]
    cx = (0, 1, 0, -1, 0, 1, -1, -1, 1)
    cy = (0, 0, 1, 0, -1, 1, 1, -1, -1)
    cls = (0, 1, 1, 1, 1, 2, 2, 2, 2)
    c3 = 3.0
    fi = np.empty(9)
    feq = np.empty(9)
    neq = np.empty(9)
    post = np.empty(9)
    En = np.empty_like(E)
    Jn = np.empty_like(E)
    js = np.empty(9)
    nj = len(JB)
    nd = len(DB)
    for t in range(nsteps):
        for r in range(nR):
            for y in range(NY):
                for i in range(9):
                    fi[i] = f[i, r, y]
                m = fi[0]
                for i in range(1, 9):
                    m = _round(m + fi[i], fm, False, st)
                jx = fi[1]
                jx = _round(jx - fi[3], fm, False, st)
                jx = _round(jx + fi[5], fm, False, st)
                jx = _round(jx - fi[6], fm, False, st)
                jx = _round(jx - fi[7], fm, False, st)
                jx = _round(jx + fi[8], fm, False, st)
                jy = fi[2]
                jy = _round(jy - fi[4], fm, False, st)
                jy = _round(jy + fi[5], fm, False, st)
                jy = _round(jy + fi[6], fm, False, st)
                jy = _round(jy - fi[7], fm, False, st)
                jy = _round(jy - fi[8], fm, False, st)
                R = _round(R_ref + m, fm, False, st)
                drho = _round(m / 36.0, fm, False, st)
                rho = _round(R / 36.0, fm, False, st)
                ux = _round(jx / R, fm, False, st)
                uy = _round(jy / R, fm, False, st)
                usq = _round(_round(ux * ux, fm, False, st) + _round(uy * uy, fm, False, st), fm, False, st)
                b = _round(c15 * usq, fm, False, st)
                for i in range(9):
                    if cx[i] == 0:
                        c = cy[i] * uy
                    elif cy[i] == 0:
                        c = cx[i] * ux
                    else:
                        c = _round(cx[i] * ux + cy[i] * uy, fm, False, st)
                    a = _round(_round(c45 * c, fm, False, st) + c3, fm, False, st)
                    a = _round(a * c, fm, False, st)
                    P = _round(a - b, fm, False, st)
                    feq[i] = _round(K[i] * _round(drho + _round(rho * P, fm, False, st), fm, False, st),
                                    fm, False, st)
                for i in range(9):
                    neq[i] = _round(fi[i] - feq[i], fm, False, st)
                for i in range(9):
                    v = _round(_round(sigma * neq[i], fm, False, st) - neq[i], fm, False, st)
                    s = feq[i] + v  # exact in fp64 (both on the format grid, small exponent gap)
                    w = _round(s, fm, False, st)
                    post[i] = w
                    # --- instrumentation (does not touch the state) ---
                    k = cls[i]
                    G, Ge = fi[i], feq[i]
                    u = _ulp(Ge, fm)
                    C[r, k, C_N] += 1
                    single = w == _round(Ge + (sigma - 1.0) * (G - Ge), fm, False, st)
                    if single:
                        C[r, k, C_SINGLE] += 1
                    tie = 2.0 * abs(s - w) == _ulp(s, fm)
                    if tie:
                        C[r, k, C_TIE] += 1
                    same = _ulp(G, fm) == u
                    jstar = (w - Ge) / u
                    if same:
                        C[r, k, C_SAME] += 1
                        jj = (G - Ge) / u  # exact integer
                        if _ulp(w, fm) == u:
                            C[r, k, C_DOM] += 1
                            if single:
                                C[r, k, C_ID] += 1
                            if jj != 0.0:
                                C[r, k, C_NZ] += 1
                                if w == Ge:
                                    C[r, k, C_ERASED] += 1
                                x = (sigma - 1.0) * jj
                                if abs(x) < 0.5 or (abs(x) == 0.5 and (Ge / u) % 2.0 == 0.0):
                                    C[r, k, C_PERASED] += 1
                                if tie:
                                    C[r, k, C_NZTIE] += 1
                                if abs(x - math.floor(x) - 0.5) == 0.0:
                                    C[r, k, C_PTIE] += 1
                                if not single:
                                    C[r, k, C_DBLFAIL] += 1
                            aj = abs(jj)
                            q = nj
                            for kk in range(nj):
                                if aj <= JB[kk]:
                                    q = kk
                                    break
                            C[r, k, C_J + q] += 1
                        elif single:
                            C[r, k, C_OUTSINGLE] += 1
                    elif single:
                        C[r, k, C_XSINGLE] += 1
                    if Eok:
                        d = abs(E[i, r, y] - Ge) / u
                        q = nd
                        for kk in range(nd):
                            if d <= DB[kk]:
                                q = kk
                                break
                        C[r, k, C_D + q] += 1
                        if d == 0.0 and J[i, r, y] == 0.0:
                            C[r, k, C_DZJ] += 1
                    js[i] = jstar
                for i in range(9):
                    yy = (y + cy[i]) % NY
                    g[i, r, yy] = post[i]
                    En[i, r, yy] = feq[i]
                    Jn[i, r, yy] = js[i]
        for i in range(9):
            for r in range(nR):
                for y in range(NY):
                    f[i, r, y] = g[i, r, y]
                    E[i, r, y] = En[i, r, y]
                    J[i, r, y] = Jn[i, r, y]
        Eok = True
    return nsteps


CENSUS_OMEGAS = (0.6, 0.8, 0.95, 0.98, 1.0, 1.0026, 1.005, 1.02, 1.1, 1.3, 1.5, 1.7, 1.9)
CENSUS_CHIS = (0.5, 1.0, 1.4, 2.0)
CENSUS_TAG = "I"
CENSUS_NE = 2.0  # run to lambda_64 t = 2
CENSUS_BLOCKS = 40  # blocks of 0.05 / lambda_64 steps
STALL, DECAY = 0.1, 0.5  # block decay rate / lambda_64 below STALL: stalled; above DECAY: decaying


def census_jobs():
    return [{"set": "census", "prec": p, "chi0": c, "omega0": om, "n": n_of(p, c, om), "nu": nu_of(om),
             "U": 0.01, "tag": CENSUS_TAG} for p in PRECS for c in CENSUS_CHIS for om in CENSUS_OMEGAS]


def jkey(j):
    return "|".join(f"{k}={j[k]:.10g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


def make_col(j):
    from theory_lab import Col
    return Col(j["prec"], j["n"], j["nu"], U=j["U"], reps=j.get("reps", 16), tag=j["tag"])


def census_one(j):
    from kinetic_collapse import lam_exact
    t0 = time.time()
    c = make_col(j)
    lam64 = lam_exact(2 * math.pi / j["n"], 1 / (3 * j["nu"] + 0.5))
    nb_ = CENSUS_BLOCKS
    steps = math.ceil(CENSUS_NE / lam64)
    edges = np.unique(np.round(np.linspace(0, steps, nb_ + 1)).astype(int))
    R = c.f.shape[1]
    E = np.zeros_like(c.f)
    J = np.zeros_like(c.f)
    a = [c.amp()]
    cnt = []
    for b in range(len(edges) - 1):
        C = np.zeros((R, 3, NC), dtype=np.int64)
        census_col(c.f, c.g, E, J, b > 0, int(edges[b + 1] - edges[b]), c.fm, c.K, c.sigma, c.c45, c.c15, c.R_ref,
                   c.st, C)
        cnt.append(C)
        a.append(c.amp())
    a = np.array(a)  # (blocks + 1, R)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = -np.diff(np.log(np.abs(a)), axis=0) / np.diff(edges)[:, None] / lam64  # (blocks, R)
    rate = np.nan_to_num(rate, nan=0.0)
    ph = np.where(rate < STALL, 0, np.where(rate > DECAY, 1, 2))  # stalled, decaying, between
    ph[0] = 3  # first block: initial transient (no drift d either)
    cnt = np.array(cnt)  # (blocks, R, 3, NC)
    out = np.zeros((4, 3, NC), dtype=np.int64)
    for q in range(4):
        out[q] = cnt[ph == q].sum(axis=0)
    return {**j, "omega": 1 / (3 * j["nu"] + 0.5), "chi": j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[j["prec"]],
            "sigma_stored": c.sigma, "lam64": lam64, "edges": edges.tolist(), "amp": a.tolist(),
            "phase_blocks": [int((ph == q).sum()) for q in range(4)], "counts": out.tolist(),
            "seconds": time.time() - t0, "key": jkey(j)}



PHASES = ("stalled", "decaying", "between", "first")


def write_md(name, L):
    with open(os.path.join(ROOT, "results", name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def jmedian(h):
    """Median |j| from the bin counts (upper bin edge; '>4096' for the open bin)."""
    h = np.asarray(h, float)
    if h.sum() == 0:
        return None
    q = int(np.searchsorted(np.cumsum(h), 0.5 * h.sum()))
    return JB[q] if q < len(JB) else 8192


def census_stats(C):
    """Fractions from the counter vector C (summed over whatever was pooled)."""
    C = np.asarray(C, float)
    n, nz, dom = C[C_N], C[C_NZ], C[C_DOM]
    h = C[C_J:C_D]
    dh = C[C_D:C_DZJ]
    fr = lambda a, b: float(a / b) if b > 0 else None  # noqa: E731
    return {"pops": int(n), "single": fr(C[C_SINGLE], n), "same": fr(C[C_SAME], n), "dom": fr(dom, n),
            "id_dom": fr(C[C_ID], dom), "id_all": fr(C[C_ID], n), "nz_dom": fr(nz, dom),
            "erased": fr(C[C_ERASED], nz), "erased_pred": fr(C[C_PERASED], nz), "tie": fr(C[C_TIE], n),
            "tie_nz": fr(C[C_NZTIE], nz), "tie_pred_nz": fr(C[C_PTIE], nz), "dbl_nz": fr(C[C_DBLFAIL], nz),
            "fail_binade": fr(n - C[C_SAME], n), "fail_cross": fr(C[C_SAME] - dom, n),
            "fail_double": fr(dom - C[C_ID], n), "single_outside": fr(C[C_XSINGLE] + C[C_OUTSINGLE], n - dom),
            "j_med": jmedian(h), "j_le4": fr(h[:5].sum(), h.sum()), "j_le16": fr(h[:17].sum(), h.sum()),
            "j_hist": h.astype(int).tolist(), "d0": fr(dh[0], dh.sum()), "d_le1": fr(dh[:3].sum(), dh.sum()),
            "d_med": (list(DB) + [2048])[int(np.searchsorted(np.cumsum(dh), 0.5 * dh.sum()))] if dh.sum() else None,
            "d_hist": dh.astype(int).tolist(), "d0_j0": fr(C[C_DZJ], dh.sum())}


def census_report(raw):
    rows = load_set("census", raw)
    rows.sort(key=lambda r: (PRECS.index(r["prec"]), r["chi0"], r["omega0"]))
    out = []
    for r in rows:
        C = np.array(r["counts"])  # (phase, cls, NC)
        e = {k: r[k] for k in ("prec", "chi0", "omega0", "n", "omega", "chi", "sigma_stored")}
        e["phase_blocks"] = dict(zip(PHASES, r["phase_blocks"]))
        e["phase"] = {}
        for q, name in enumerate(PHASES[:3]):
            if r["phase_blocks"][q] == 0:
                continue
            e["phase"][name] = {"all": census_stats(C[q].sum(0)),
                                **{c: census_stats(C[q, k]) for k, c in enumerate(("rest", "axis", "diag"))}}
        e["all"] = census_stats(C[:3].sum((0, 1)))
        out.append(e)
    json.dump(out, open(os.path.join(ROOT, "results", "intmap_census.json"), "w"), indent=1)
    pc = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    L = ["# WP1: is the collision the integer recursion j* = RN((sigma_hat - 1) j)?", "",
         "Generated by `scripts/intmap.py census` from `intmap_census.jsonl.gz` (fresh seeds, tag I; U = 1e-2,",
         "16 replicas, run to lambda_64 t = 2 in 40 blocks).  A block of one replica is *stalled* when its decay rate",
         f"is below {STALL} lambda_64 and *decaying* above {DECAY}; the first block is left out.  Percentages of all",
         "populations x steps unless stated.  *single*: G* equals the single-rounded BGK update RN(G_eq + (sigma_hat",
         "- 1)(G - G_eq)).  *dom*: G, G_eq and G* in one binade (the integer domain).  *id*: identity holds, of dom.",
         "*erased*: G* = G_eq, of the non-zero j in dom (pred.: |(sigma_hat - 1) j| < 1/2 or a tie to the even",
         "G_eq).  *tie*: the final addition G_eq + v was an exact tie.  *dbl*: identity fails in dom (double",
         "rounding of the bracket), of non-zero j.  |j|: median (upper bin edge) and share <= 4.  d: equilibrium",
         "change along the characteristic, share with |d| <= 1 ulp.", "",
         "| fmt | chi0 | omega | sigma_hat | phase (blocks) | single | dom | id | erased (pred.) | tie | dbl |"
         " med abs j | abs j <= 4 | abs d <= 1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in out:
        for name, st in e["phase"].items():
            a = st["all"]
            L.append(f"| {e['prec']} | {e['chi0']} | {e['omega0']} | {e['sigma_stored']:.6g} | {name} "
                     f"({e['phase_blocks'][name]}) | {pc(a['single'])} | {pc(a['dom'])} | {pc(a['id_dom'])} | "
                     f"{pc(a['erased'])} ({pc(a['erased_pred'])}) | {pc(a['tie'])} | {pc(a['dbl_nz'])} | "
                     f"{a['j_med']} | {pc(a['j_le4'])} | {pc(a['d_le1'])} |")
    write_md("intmap_census.md", L)


# --- beta runs (WP2, WP3) -------------------------------------------------------------------------------------

_REF = {}


def ref64(n, nu, U):
    """fp64 decay rate over lambda t in [0.2, 1] of the same flow (one deterministic replica), as
    ``mechanism_runs.ref64`` with the amplitude U."""
    import mechanism_runs as M
    from theory_lab import Col
    k = (n, nu, U)
    if k not in _REF:
        c = Col("fp64", n, nu, U=U, reps=1, tag="R")
        steps = math.ceil(1 / c.lam)
        every = max(2, steps // M.SAMPLES)
        ts, a = [0], [c.amp()[0]]
        while c.t < steps:
            c.step(min(every, steps - c.t))
            ts.append(c.t)
            a.append(c.amp()[0])
        t, a = np.array(ts, float), np.array(a)
        sel = (c.lam * t >= 0.2) & (c.lam * t <= 1)
        _REF[k] = float(-np.polyfit(t[sel], np.log(a[sel]), 1)[0])
    return _REF[k]


def beta_u(j):
    """beta per replica over lambda t in [0.2, 1] (the sampling of ``kinetic_collapse.beta_one``) at amplitude U."""
    import mechanism_runs as M
    t0 = time.time()
    c = make_col(j)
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
    r64 = ref64(j["n"], j["nu"], j["U"])
    b = M.rates(ts, np.array(amps), 0.2, 1.0, lam) / r64 - 1
    f = b[np.isfinite(b)]
    return {**j, "omega": 1 / (3 * j["nu"] + 0.5), "chi": j["nu"] * (2 * math.pi / j["n"]) ** 2 / EPS[j["prec"]],
            "sigma_stored": c.sigma, "r64": r64, "beta": float(f.mean()),
            "se": float(f.std(ddof=1) / math.sqrt(len(f))) if len(f) > 1 else float("nan"),
            "beta_rep": [round(float(x), 5) for x in b], "finite": int(len(f)), "seconds": time.time() - t0,
            "key": jkey(j)}


BAND_CHIS = (1.0, 1.2, 1.4, 1.7)
BAND_DOM = (0.0, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3e-2, 5e-2)
BAND_US = (0.0025, 0.005, 0.01, 0.02, 0.04)
BAND_DN = 6
BAND_TAG = "B"


def band_omegas():
    return sorted({round(1 + s * d, 6) for d in BAND_DOM for s in (-1, 1)})


def band_jobs():
    seen, out = set(), []
    for p in PRECS:
        for c in BAND_CHIS:
            for om in band_omegas():
                n0 = n_of(p, c, om)
                for n in range(n0 - BAND_DN, n0 + BAND_DN + 1):
                    for U in BAND_US:
                        if (p, n, om, U) in seen:
                            continue
                        seen.add((p, n, om, U))
                        out.append({"set": "band", "prec": p, "chi0": c, "omega0": om, "n": n, "nu": nu_of(om),
                                    "U": U, "tag": BAND_TAG})
    return out


SETS = {"census": (census_jobs, census_one), "band": (band_jobs, beta_u)}


def run_set(name, raw, jobs):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    mk, fn = SETS[name]
    path = os.path.join(raw, f"intmap_{name}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(x)["key"] for x in open(path)}
    todo = [j for j in mk() if jkey(j) not in done]
    todo.sort(key=lambda j: -j["n"] / (j["nu"] * (2 * math.pi / j["n"]) ** 2))  # longest first
    print(f"{name}: {len(todo)} runs to do", flush=True)
    with ProcessPoolExecutor(jobs) as ex, open(path, "a") as fh:
        for fu in as_completed([ex.submit(fn, j) for j in todo]):
            r = fu.result()
            fh.write(json.dumps(r) + "\n")
            fh.flush()


def load_set(name, raw):
    for path in (os.path.join(raw, f"intmap_{name}.jsonl"), os.path.join(raw, f"intmap_{name}.jsonl.gz")):
        if os.path.exists(path):
            op = gzip.open if path.endswith(".gz") else open
            with op(path, "rt") as fh:
                return [json.loads(x) for x in fh]
    return []


def selftest():
    from lbmlp.fast import Fast
    from second_var_runs import build, job, key
    import zlib
    from theory_lab import run_col  # noqa: F401
    for prec in PRECS:
        j = {"set": "x", "prec": prec, "chi0": 1.4, "omega0": 1.3, "n": n_of(prec, 1.4, 1.3), "nu": nu_of(1.3),
             "U": 0.01, "tag": "I", "reps": 4}
        a, b = make_col(j), make_col(j)
        E, J = np.zeros_like(a.f), np.zeros_like(a.f)
        C = np.zeros((4, 3, NC), np.int64)
        census_col(a.f, a.g, E, J, False, 300, a.fm, a.K, a.sigma, a.c45, a.c15, a.R_ref, a.st, C)
        b.step(300)
        assert np.array_equal(a.f, b.f), prec  # the instrumentation does not change the state
        jj = job("I", "shear", prec, j["n"], j["nu"], U=0.01, reps=4)
        s, _ = build(jj, zlib.crc32(key(jj).encode()))
        fa = Fast(s)
        fa.step(300)
        assert np.array_equal(fa.f[:, :, 0, :], a.f), prec + " vs lbmlp.fast"
    print("selftest: census kernel bit-identical to run_col and to lbmlp.fast.Fast (fp16, bf16, omega = 1.3)")


# --- WP2 analysis ---------------------------------------------------------------------------------------------

_X0 = np.linspace(-2.0, 2.0, 321)
_P = np.exp(np.linspace(math.log(0.5), math.log(60.0), 30))


def logistic_fit(lchi, beta):
    """Least-squares beta = -1 / (1 + exp(p (ln chi - x0))) on a grid of (x0, p); returns x0, p, rms."""
    z = _P[:, None, None] * (lchi[None, None, :] - _X0[None, :, None])
    m = -1.0 / (1.0 + np.exp(np.clip(z, -50, 50)))
    ss = ((m - beta[None, None, :]) ** 2).sum(-1)
    i, k = np.unravel_index(int(np.argmin(ss)), ss.shape)
    return float(_X0[k]), float(_P[i]), float(math.sqrt(ss[i, k] / len(beta)))


def crossing(rows, levels=(-0.5, -0.95), nboot=200, seed=0):
    """chi where the logistic fit crosses each level, with a bootstrap over the runs (one run = one N and U).
    Returns {level: (estimate, lo, hi, kind)}, kind 'fit', or '>' / '<' when every run lies on one side."""
    lc = np.log([r["chi"] for r in rows])
    be = np.array([r["beta"] for r in rows])
    rng = np.random.default_rng(seed)
    fits = [logistic_fit(lc, be)]
    for _ in range(nboot):
        ix = rng.integers(0, len(lc), len(lc))
        fits.append(logistic_fit(lc[ix], be[ix]))
    out = {}
    for level in levels:
        if np.all(be <= level):
            out[level] = (float(np.exp(lc.max())), None, None, ">")
            continue
        if np.all(be > level):
            out[level] = (float(np.exp(lc.min())), None, None, "<")
            continue
        off = math.log(-1.0 / level - 1.0)  # level = -1 / (1 + e^{p (x - x0)})  ->  x = x0 + off / p
        xs = np.array([x0 + off / p for x0, p, _ in fits])
        lo, hi = np.percentile(xs[1:], [2.5, 97.5]) if nboot else (np.nan, np.nan)
        out[level] = (float(np.exp(xs[0])), float(np.exp(lo)), float(np.exp(hi)), "fit")
    return out


def band_report(raw):
    rows = load_set("band", raw)
    grp = defaultdict(list)
    for r in rows:
        grp[(r["prec"], r["omega0"], r["U"])].append(r)
        grp[(r["prec"], r["omega0"], "all")].append(r)
    res = []
    for (p, om, U), rs in sorted(grp.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
        cr = crossing(rs)
        c50, c95 = cr[-0.5], cr[-0.95]
        res.append({"prec": p, "omega0": om, "U": U, "runs": len(rs), "sigma_stored": rs[0]["sigma_stored"],
                    "chi_range": [min(r["chi"] for r in rs), max(r["chi"] for r in rs)],
                    "chi50": c50, "chi95": c95,
                    "beta_mean": float(np.mean([r["beta"] for r in rs])),
                    "stall_frac": float(np.mean([r["beta"] <= -0.95 for r in rs]))})
    json.dump(res, open(os.path.join(ROOT, "results", "intmap_band.json"), "w"), indent=1)
    f = lambda c: (f"{c[0]:.3g} [{c[1]:.3g}, {c[2]:.3g}]" if c[3] == "fit" else f"{c[3]} {c[0]:.3g}")  # noqa: E731
    L = ["# WP2: the stalled band around omega = 1", "",
         "Generated by `scripts/intmap.py band` from `intmap_band.jsonl.gz` (tag B, fresh seeds, 16 replicas each).",
         "Per (format, omega, U): every N within +-6 of the nominal N of the lines chi0 = 1, 1.2, 1.4, 1.7 (so chi",
         "varies with N).  chi50 / chi95: chi at which a logistic fit of beta against ln chi crosses -1/2 / -0.95",
         "(95 % bootstrap over runs); '>' x: every run has beta below the level up to chi = x; '<' x: none does down",
         "to x.  stall: share of runs with beta <= -0.95.", "",
         "| fmt | omega | sigma_hat | U | runs | chi range | chi50 | chi95 | stall |", "|---|---|---|---|---|---|---|---|---|"]
    for e in res:
        L.append(f"| {e['prec']} | {e['omega0']} | {e['sigma_stored']:.6g} | {e['U']} | {e['runs']} | "
                 f"{e['chi_range'][0]:.2f}-{e['chi_range'][1]:.2f} | {f(e['chi50'])} | {f(e['chi95'])} | "
                 f"{e['stall_frac']:.2f} |")
    write_md("intmap_band.md", L)


# --- WP3: registered step positions (notes/intmap-prereg.md) --------------------------------------------------

STEP_LINES = [(p_, c_) for p_ in PRECS for c_ in (0.6, 1.1, 1.6, 2.4)]
STEP_TAG = "S"
STEP_SEED = 20261112
STEP_OMEGA = (0.35, 1.95)
STEP_STENCIL = (-5e-3, -2e-3, -1e-3, 0.0, 1e-3, 2e-3, 5e-3)  # outside the stored-sigma plateau; 0 = omega0
STEP_NRAND = 6
STEP_MINJ = 0.05  # |detrended jump| above this
STEP_Z = 3.0  # and above this many s.e.
STEP_SAT = -0.95  # saturated: beta <= this at all four outer points


def thresholds(cmax=5):
    """x = sigma_hat - 1 = a / (2c), a odd, gcd(a, 2c) = 1: the values of x at which j* = RN(x j) jumps for every
    j in c x (odd), inside the omega range.  Returns [(c, a, sigma)]."""
    out = []
    lo, hi = 2 - STEP_OMEGA[1] - 1, 2 - STEP_OMEGA[0] - 1
    for c in range(1, cmax + 1):
        for a in range(-2 * c + 1, 2 * c, 2):
            if math.gcd(abs(a), 2 * c) == 1 and lo < a / (2 * c) < hi:
                out.append((c, a, 1 + a / (2 * c)))
    return out


def step_positions():
    """Per format: the threshold positions with c <= 5 and STEP_NRAND random-omega controls (uniform in omega,
    rejected within 0.02 in sigma of any threshold with c <= 5 and of sigma = 1, so that no stencil reaches a
    threshold plateau), drawn with [STEP_SEED, format]."""
    out = []
    th = thresholds()
    for fi, prec in enumerate(PRECS):
        rng = np.random.default_rng([STEP_SEED, fi])
        rnd = []
        while len(rnd) < STEP_NRAND:
            om = float(rng.uniform(*STEP_OMEGA))
            if min(abs((2 - om) - s) for s in [t[2] for t in th] + [1.0]) > 0.02:
                rnd.append(round(om, 6))
        pos = [{"cls": f"c{c}", "c": c, "a": a, "sigma0": s, "omega0": 2 - s} for c, a, s in th]
        pos += [{"cls": "random", "c": None, "a": None, "sigma0": 2 - om, "omega0": om} for om in sorted(rnd)]
        for p_ in pos:
            p_["prec"] = prec
            p_["pid"] = f"{prec}:{p_['cls']}:{p_['sigma0']:.6f}"
            p_["representable"] = bool(p_["c"] is not None and stored_sigma(prec, p_["omega0"]) == p_["sigma0"])
        out += pos
    return out


def stored_sigma(prec, om):
    from kinetic_collapse import stored_sigma as ss
    return ss(prec, om)


def step_jobs():
    from kinetic_collapse import plateau
    js = []
    for p_ in step_positions():
        a, b, s0 = plateau(p_["prec"], p_["omega0"])
        for prec, chi0 in STEP_LINES:
            if prec != p_["prec"]:
                continue
            n = n_of(prec, chi0, p_["omega0"])
            for off in STEP_STENCIL:
                om = p_["omega0"] if off == 0 else (a + off if off < 0 else b + off)
                js.append({"set": "steps", "prec": prec, "chi0": chi0, "pid": p_["pid"], "offset": off,
                           "omega0": round(om, 7), "n": n, "nu": nu_of(om), "U": 0.01, "tag": STEP_TAG,
                           "plateau": [round(a, 7), round(b, 7)], "sigma_plateau": s0})
    return js


SETS["steps"] = (step_jobs, beta_u)


def step_score(rows):
    """Per (position, line): detrended jump across the plateau, its s.e., saturation and outcome (registered)."""
    by = defaultdict(dict)
    for r in rows:
        by[(r["pid"], r["chi0"])][r["offset"]] = r
    out = []
    for (pid, chi0), d in sorted(by.items()):
        if len(d) < len(STEP_STENCIL):
            continue
        LL, L, M, R, RR = (d[o] for o in (-5e-3, -1e-3, 0.0, 1e-3, 5e-3))
        a, b = d[0.0]["plateau"]
        w = (b - a + 2e-3) / 8e-3
        raw_jump = R["beta"] - L["beta"]
        jump = raw_jump - w * (L["beta"] - LL["beta"] + RR["beta"] - R["beta"])
        se = math.sqrt((1 + w) ** 2 * (R["se"] ** 2 + L["se"] ** 2) + w * w * (LL["se"] ** 2 + RR["se"] ** 2))
        sat = all(x["beta"] <= STEP_SAT for x in (LL, L, R, RR))
        pos = (not sat) and abs(jump) > STEP_MINJ and abs(jump) > STEP_Z * se
        # robustness: the 2e-3 points instead of 1e-3, no detrending
        j2 = d[2e-3]["beta"] - d[-2e-3]["beta"]
        s2 = math.hypot(d[2e-3]["se"], d[-2e-3]["se"])
        dj = R["beta"] - L["beta"]
        phi = (M["beta"] - L["beta"]) / dj if abs(dj) > 1e-9 else None
        out.append({"pid": pid, "chi0": chi0, "n": M["n"], "beta": [d[o]["beta"] for o in STEP_STENCIL],
                    "se_pts": [d[o]["se"] for o in STEP_STENCIL], "jump": jump, "se": se, "raw_jump": raw_jump,
                    "saturated": sat, "positive": bool(pos),
                    "positive_raw2": bool((not sat) and abs(j2) > STEP_MINJ and abs(j2) > STEP_Z * s2),
                    "phi": phi, "sigma_mid": M["sigma_stored"],
                    "sigma_sides": [L["sigma_stored"], R["sigma_stored"]]})
    return out


def step_verdicts(score, positions):
    """Per position: 'steps' if positive on >= 2 lines and on at least half of the non-saturated lines,
    'no step' otherwise; 'undetermined' with fewer than 2 non-saturated lines."""
    res = {}
    for p_ in positions:
        sc = [s for s in score if s["pid"] == p_["pid"]]
        ns = [s for s in sc if not s["saturated"]]
        npos = sum(s["positive"] for s in ns)
        v = "undetermined" if len(ns) < 2 else ("steps" if npos >= 2 and 2 * npos >= len(ns) else "no step")
        res[p_["pid"]] = {**p_, "lines": len(sc), "nonsat": len(ns), "npos": npos, "verdict": v,
                          "med_abs_jump": float(np.median([abs(s["jump"]) for s in ns])) if ns else None}
    return res


def fisher_one(k1, n1, k2, n2):
    """One-sided Fisher exact p of a higher positive share in group 1 (reported only, not used for verdicts)."""
    from math import comb
    K, N = k1 + k2, n1 + n2
    tot = comb(N, K)
    return sum(comb(n1, k) * comb(n2, K - k) for k in range(k1, min(n1, K) + 1)) / tot if tot else float("nan")


def spearman_one(x, y):
    """Spearman rho (average ranks) and the one-sided permutation p of rho <= observed (20000 permutations)."""
    def rk(v):
        v = np.asarray(v, float)
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[o] = np.arange(len(v))
        for u in np.unique(v):
            m = v == u
            r[m] = r[m].mean()
        return r
    rx, ry = rk(x), rk(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(STEP_SEED)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(20000)])
    return rho, float((perm <= rho + 1e-12).mean())


def verdict_of(v, ctrl_classes):
    det = [x for x in v.values() if x["verdict"] != "undetermined"]
    S = [x for x in det if x["c"] is not None and x["c"] <= 3]
    Cn = [x for x in det if (x["c"] is None and "random" in ctrl_classes) or (x["c"] is not None and x["c"] >= 4
                                                                           and f"c{x['c']}" in ctrl_classes)]
    fs = sum(x["verdict"] == "steps" for x in S) / len(S) if S else float("nan")
    fc = sum(x["verdict"] == "steps" for x in Cn) / len(Cn) if Cn else float("nan")
    if fs >= 0.75 and fc <= 0.25:
        w = "supported"
    elif fs < 0.5 or fc > 0.5:
        w = "refuted"
    else:
        w = "partly supported"
    return {"S_steps": sum(x["verdict"] == "steps" for x in S), "S_det": len(S),
            "C_steps": sum(x["verdict"] == "steps" for x in Cn), "C_det": len(Cn), "F_S": fs, "F_C": fc,
            "verdict": w}


def steps_report(raw):
    rows = load_set("steps", raw)
    positions = step_positions()
    score = step_score(rows)
    out = {"score": score, "formats": {}}
    for prec in PRECS:
        ps = [p_ for p_ in positions if p_["prec"] == prec]
        sc = [x for x in score if x["pid"].startswith(prec)]
        v = step_verdicts(sc, ps)
        main_ = verdict_of(v, ("c4", "c5", "random"))
        no8 = verdict_of(v, ("c5", "random"))
        sc2 = [{**x, "positive": x["positive_raw2"]} for x in sc]
        raw2 = verdict_of(step_verdicts(sc2, ps), ("c4", "c5", "random"))
        det = [x for x in v.values() if x["verdict"] != "undetermined"]
        rho, pr = spearman_one([x["c"] if x["c"] is not None else 6 for x in det],
                               [x["med_abs_jump"] for x in det]) if len(det) > 3 else (None, None)
        ties = {}
        for rep in (True, False):
            ph = [x["phi"] for x in sc if x["positive"] and x["phi"] is not None
                  and next(p_ for p_ in ps if p_["pid"] == x["pid"])["representable"] == rep
                  and next(p_ for p_ in ps if p_["pid"] == x["pid"])["c"] is not None]
            ties["representable" if rep else "not representable"] = {
                "pairs": len(ph), "median_phi": float(np.median(ph)) if ph else None}
        sign = {}
        for cl in ("c1", "c2", "c3", "c4", "c5", "random"):
            pp = [x for x in sc if x["positive"] and x["pid"].split(":")[1] == cl]
            sign[cl] = {"positive_pairs": len(pp), "up": sum(x["jump"] > 0 for x in pp)}
        out["formats"][prec] = {"positions": v, "verdict": main_, "verdict_no_eighths": no8,
                                "verdict_raw2": raw2, "spearman": {"rho": rho, "p": pr}, "ties": ties,
                                "sign": sign}
    vs = [out["formats"][p]["verdict"]["verdict"] for p in PRECS]
    out["overall"] = ("supported" if all(x == "supported" for x in vs) else
                      "refuted" if all(x == "refuted" for x in vs) else "partly supported")
    json.dump(out, open(os.path.join(ROOT, "results", "intmap_steps.json"), "w"), indent=1)
    L = ["# WP3: registered step positions (notes/intmap-prereg.md)", "",
         "Generated by `scripts/intmap.py steps` from `intmap_steps.jsonl.gz`.  J: detrended jump of beta across the",
         "stored-sigma plateau (s.e.); '+' positive, '.' not, 's' saturated.  Verdict per position: steps / no step /",
         "undetermined (fewer than 2 non-saturated lines).", ""]
    for prec in PRECS:
        F = out["formats"][prec]
        lines = [c for p_, c in STEP_LINES if p_ == prec]
        L += [f"## {prec}", "", "| position | class | omega0 | " + " | ".join(f"chi0 = {c}" for c in lines)
              + " | verdict |", "|---|---|---|" + "---|" * len(lines) + "---|"]
        for p_ in [x for x in positions if x["prec"] == prec]:
            cells = []
            for c in lines:
                x = next((y for y in score if y["pid"] == p_["pid"] and y["chi0"] == c), None)
                if x is None:
                    cells.append("-")
                else:
                    m = "s" if x["saturated"] else ("+" if x["positive"] else ".")
                    cells.append(f"{x['jump']:+.3f} ({x['se']:.3f}) {m}")
            vv = F["positions"][p_["pid"]]
            L.append(f"| {p_['sigma0']:.4f} | {p_['cls']} | {p_['omega0']:.4f} | " + " | ".join(cells)
                     + f" | {vv['verdict']} ({vv['npos']}/{vv['nonsat']}) |")
        m, n8, r2 = F["verdict"], F["verdict_no_eighths"], F["verdict_raw2"]
        L += ["", f"* Verdict: **{m['verdict']}** (S steps {m['S_steps']}/{m['S_det']}, controls step "
              f"{m['C_steps']}/{m['C_det']}).",
              f"* Without eighths in the controls: {n8['verdict']} (controls {n8['C_steps']}/{n8['C_det']}).  "
              f"Raw 2e-3 jumps: {r2['verdict']} (S {r2['S_steps']}/{r2['S_det']}, controls {r2['C_steps']}/"
              f"{r2['C_det']}).",
              f"* (e1) Spearman(c, median |J|) = {F['spearman']['rho']}, one-sided p = {F['spearman']['p']}.",
              f"* (e2) median phi: " + "; ".join(f"{k} {v['median_phi']} ({v['pairs']} pairs)"
                                                for k, v in F["ties"].items()),
              f"* (e3) upward / positive pairs: " + ", ".join(f"{k} {v['up']}/{v['positive_pairs']}"
                                                         for k, v in F["sign"].items()), ""]
    L.append(f"Overall: **{out['overall']}**.")
    write_md("intmap_steps.md", L)


def figs_report(raw):
    """Figures of WP1 and WP2 from the committed result tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"fp16": "#1f6fb4", "bf16": "#d1495b"}
    cen = json.load(open(os.path.join(ROOT, "results", "intmap_census.json")))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for e in cen:
        k = 2 * math.pi / e["n"]
        X = abs(e["sigma_stored"] - 1) * k / EPS[e["prec"]]
        for ph, mk in (("stalled", "o"), ("decaying", "^")):
            st = e["phase"].get(ph)
            if st is None or e["phase_blocks"][ph] < 40:
                continue
            a = st["all"]
            if X > 0:
                ax[0].scatter(X, a["erased"], c=col[e["prec"]], marker=mk, s=18,
                              facecolors="none" if ph == "decaying" else col[e["prec"]])
            ax[1].scatter(k / EPS[e["prec"]], a["j_med"], c=col[e["prec"]], marker=mk, s=18)
            ax[2].scatter(e["omega"], a["id_dom"], c=col[e["prec"]], marker=mk, s=18)
    xx = np.logspace(-1.3, 1.5, 100)
    ax[0].set(xscale="log", xlabel=r"$|\hat\sigma-1|\,k/\epsilon_u$", ylabel="share of non-zero j erased",
              title="(a) erasure by the collision")
    ax[1].plot(xx * 30, 0.28 * xx * 30, "k:", lw=1)
    ax[1].set(xscale="log", yscale="log", xlabel=r"$k/\epsilon_u$", ylabel="median |j|",
              title="(b) size of the non-equilibrium (ulp)")
    ax[2].set(xlabel=r"$\omega$", ylabel="identity holds (integer domain)", ylim=(0.85, 1.005),
              title="(c) j* = RN((sigma-1) j)")
    for p_ in PRECS:
        ax[0].scatter([], [], c=col[p_], label=p_)
    ax[0].scatter([], [], c="gray", marker="o", label="stalled blocks")
    ax[0].scatter([], [], facecolors="none", edgecolors="gray", marker="^", label="decaying blocks")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_intmap_census.{ext}"), dpi=150)
    band = json.load(open(os.path.join(ROOT, "results", "intmap_band.json")))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, p_ in enumerate(PRECS):
        for U, c in zip(BAND_US + ("all",), plt.cm.viridis(np.linspace(0, 0.9, len(BAND_US))).tolist() + ["k"]):
            es = sorted([e for e in band if e["prec"] == p_ and e["U"] == U], key=lambda e: e["omega0"])
            om = np.array([e["omega0"] for e in es])
            y = np.array([e["chi50"][0] for e in es])
            lo = np.array([e["chi50"][1] if e["chi50"][1] else np.nan for e in es])
            hi = np.array([e["chi50"][2] if e["chi50"][2] else np.nan for e in es])
            ax[i].errorbar(om, y, yerr=[y - lo, hi - y], color=c, lw=2 if U == "all" else 1, marker=".",
                           capsize=2, label=f"U = {U}")
        ax[i].axvline(1, color="gray", lw=0.5)
        ax[i].set(xlabel=r"$\omega$", title=f"{p_}: chi* (beta = -1/2)")
    ax[0].set_ylabel(r"$\chi^*$")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_intmap_band.{ext}"), dpi=150)
    path = os.path.join(ROOT, "results", "intmap_steps.json")
    if not os.path.exists(path):
        return
    st = json.load(open(path))
    cls = ("c1", "c2", "c3", "c4", "c5", "random")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, p_ in enumerate(PRECS):
        for x in st["score"]:
            if not x["pid"].startswith(p_):
                continue
            k = cls.index(x["pid"].split(":")[1])
            xx = k + 0.6 * (STEP_LINES.index((p_, x["chi0"])) % 4 - 1.5) / 4
            if x["saturated"]:
                ax[i].scatter(xx, x["jump"], marker="x", c="lightgray", s=14)
            else:
                ax[i].errorbar(xx, x["jump"], yerr=x["se"], fmt="o", ms=3,
                               c=col[p_] if x["positive"] else "gray", lw=0.6)
        ax[i].axhline(0, c="k", lw=0.5)
        for y in (STEP_MINJ, -STEP_MINJ):
            ax[i].axhline(y, c="k", lw=0.5, ls=":")
        ax[i].set_xticks(range(len(cls)), ["1/2", "1/4", "1/6", "1/8", "1/10", "random"])
        ax[i].set(xlabel="threshold class x = a/(2c)", title=f"{p_}: detrended jump J (registered test)")
    ax[0].set_ylabel("J")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ROOT, "results", f"fig_intmap_steps.{ext}"), dpi=150)


def prereg_report(raw):
    ps = step_positions()
    for p_ in ps:
        print(p_["pid"], p_["cls"], f"omega0 = {p_['omega0']:.6f}", "representable" if p_["representable"] else "")
    js = step_jobs()
    print(len(ps), "positions,", len(js), "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "run", "census", "band", "prereg", "steps", "wp4", "figs"))
    ap.add_argument("--set", default="census")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--raw", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "run":
        for s in a.set.split(","):
            run_set(s, a.raw, a.jobs)
    else:
        globals()[a.cmd + "_report"](a.raw)


if __name__ == "__main__":
    main()
