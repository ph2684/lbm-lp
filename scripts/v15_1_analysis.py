"""v15.1: registered analysis of blocks A-E (notes/v15.1-prereg.md) -> results/v15_1.md, results/v15_1.json.

    uv run python scripts/v15_1_analysis.py            # from results/v15_1_runs.jsonl.gz, results/v15_1_stab.jsonl.gz
    V15_1_MINI=1 uv run python scripts/v15_1_analysis.py # the small-lattice files (code paths only; verdicts meaningless)

Committed before the production runs.  Every band below is the one of the registration.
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
from v15_1_review_check import trunc  # noqa: E402  (fp64 scheme: truncation error, numpy only)

MINI = bool(os.environ.get("V15_1_MINI"))
MASS = bool(os.environ.get("V15_1_MASS"))  # section 10 of the registration: the correction of mass and momentum
BASE = "v15_1mini" if MINI else "v15_1"
NAME = BASE + ("_mass" if MASS else "")
EPS = {"bf16": 2.0**-8, "fp16": 2.0**-11}
M_MARKS = 20
REST, CROSS, ALONG = (0.0, 0.0), (0.0, 0.08), (0.08, 0.0)
CORR = (REST, CROSS, ALONG)
NS = {24: 8, 38: 12, 48: 16, 66: 22, 96: 32} if MINI else {n: n for n in (24, 38, 48, 66, 96)}
C_FIELD, KAPPA = 0.43, 0.14  # registered: field error = C_FIELD eps nu^(-1/2); kappa of the increment collision
RNG = np.random.default_rng(16)
NBOOT = 1000


def nu_of(om):
    return (1.0 / om - 0.5) / 3.0


def _read(nm):
    p = os.path.join(RES, f"{nm}.jsonl.gz")
    if not os.path.exists(p):
        return []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def jkey(j):  # as v13_counter.jkey
    return "|".join(f"{k}={j[k]:.12g}" if isinstance(j[k], float) else f"{k}={j[k]}" for k in sorted(j))


_FILE = {"A": "runs", "B": "runs", "C": "runs", "D": "runs", "F": "multi", "G": "mech", "H": "mech"}


def load(nm, mass=None):
    """The records of ``results/v15_1_<nm>.jsonl.gz``.  With V15_1_MASS (or ``mass``): every record of an arm with the
    correction of the total momentum is replaced by the record of the same arm with the correction of mass and
    momentum (``results/v15_1_mass.jsonl.gz``, or the run of block M with the same keys), where there is one."""
    rows = _read(f"{BASE}_{nm}")
    if not (MASS if mass is None else mass):
        return rows
    new = {r["key"]: r for r in _read(f"{BASE}_mass")}
    blkm = {r["key"]: r for r in _read(f"{BASE}_mech") if r["spec"]["blk"] == "M"}
    out, used = [], set()
    for r in rows:
        s = r["spec"]
        if s.get("qcorr") and not s.get("qmass"):
            k = jkey(dict(s, qmass=1))
            km = jkey(dict(s, qmass=1, blk="M"))
            if k in new:
                r = new[k]
                used.add(k)
            elif km in blkm:
                r = dict(blkm[km], spec=dict(s, qmass=1), key=k)
        out.append(r)
    out += [r for k, r in new.items() if k not in used and _FILE[r["spec"]["blk"][0]] == nm]
    return out


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def st(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = v.size
    m, s = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    se = s / math.sqrt(n) if n else 0.0
    return {"n": n, "mean": m, "sd": s, "se": se, "rms": float(np.sqrt((v**2).mean())), "z": m / se if se else 0.0}


def boot_se(fn, n):
    """Standard error of log fn(index array) by bootstrap over the replicas."""
    if n < 2:
        return 0.0
    v = [fn(RNG.integers(0, n, n)) for _ in range(NBOOT)]
    v = np.log(np.array([x for x in v if x > 0]))
    return float(v.std(ddof=1)) if v.size > 1 else 0.0


class Arm:
    def __init__(self, r):
        s = self.s = r["spec"]
        self.r = r
        self.blk, self.prec, self.N, self.nx = s["blk"], s["prec"], s["ny"], s["nx"]
        self.flow = (s.get("U0x", 0.0), s.get("U0y", 0.0))
        self.coll, self.rnd, self.U, self.om = s["coll"], s["rounding"], s["U"], s["om"]
        self.arith = "fp32" if s.get("arith") else "16"
        self.corr = bool(s.get("qcorr"))
        self.mw = s.get("mw", 1)
        self.nu = nu_of(self.om)
        self.full = len(r["t"]) == M_MARKS + 1
        i = self.i = len(r["t"]) - 1
        th = np.unwrap(np.array([arr(x) for x in r["theta"][: i + 1]]), axis=0)
        self.th_t = th
        self.theta, self.dA = th[-1], arr(r["dA"][i])
        self.erel = arr(r["erel"][i])
        self.n = int(np.isfinite(self.theta).sum())
        self.T, self.A = st(self.theta), st(self.dA)
        self.e_mode = math.hypot(self.T["rms"], self.A["rms"])
        self.e_field = float(np.sqrt(np.nanmean(self.erel)))
        ok = np.isfinite(self.theta) & np.isfinite(self.dA) & np.isfinite(self.erel)
        t, a, e = self.theta[ok], self.dA[ok], self.erel[ok]
        m = t.size
        self.se_mode = boot_se(lambda ix: math.sqrt((t[ix] ** 2).mean() + (a[ix] ** 2).mean()), m)
        self.se_field = boot_se(lambda ix: math.sqrt(e[ix].mean()), m)
        self.se_sd = boot_se(lambda ix: a[ix].std(ddof=1) if np.ptp(a[ix]) > 0 else 0.0, m)
        self.se_th = boot_se(lambda ix: math.sqrt((t[ix] ** 2).mean()), m)
        self.nf = r["nf"][i]

    def q(self, key, i=None):
        """Mean over replicas of a recorded quantity at the last mark (or mark i)."""
        return float(np.nanmean(arr(self.r[key][self.i if i is None else i])))

    def stq(self, key):
        return st(arr(self.r[key][self.i]))

    def lab(self):
        return f"{self.prec.upper()} {self.nx} × {self.N}"


def ratio(a, b, what):
    """log ratio of an error measure of arm a over arm b with its standard error."""
    va, sa = (a.e_mode, a.se_mode) if what == "mode" else (a.e_field, a.se_field)
    vb, sb = (b.e_mode, b.se_mode) if what == "mode" else (b.e_field, b.se_field)
    return math.log(va / vb), math.hypot(sa, sb)


def pool(lr):
    """Inverse-variance pooled ratio with its 95 % interval."""
    lr = [(x, s) for x, s in lr if s > 0 and math.isfinite(x)]
    if not lr:
        return {"n": 0, "ratio": float("nan"), "lo": float("nan"), "hi": float("nan")}
    w = np.array([1 / s**2 for _, s in lr])
    m = float((w * np.array([x for x, _ in lr])).sum() / w.sum())
    se = float(1 / math.sqrt(w.sum()))
    return {"n": len(lr), "ratio": math.exp(m), "lo": math.exp(m - 1.96 * se), "hi": math.exp(m + 1.96 * se)}


def slope(ns, vals, ses):
    """Weighted least-squares exponent of vals against ns with its standard error."""
    x, y = np.log(np.array(ns, float)), np.log(np.array(vals, float))
    w = 1 / np.maximum(np.array(ses, float), 1e-3) ** 2
    xm = (w * x).sum() / w.sum()
    sxx = (w * (x - xm) ** 2).sum()
    p = float((w * (x - xm) * y).sum() / sxx)
    return p, float(1 / math.sqrt(sxx)), float(math.exp((w * (y - p * x)).sum() / w.sum()))


def inside(p, band):
    return band[0] <= p["lo"] and p["hi"] <= band[1]


def fl(f):
    return f"({f[0]:g}, {f[1]:g})"


def pr(p, d=3):
    return f"{p['ratio']:.{d}g} [{p['lo']:.{d}g}, {p['hi']:.{d}g}]"


def ms(s, sc=1.0, d=3):
    return f"{sc * s['mean']:+.{d}g} ± {sc * s['se']:.2g} ({s['z']:+.1f})"


def pf(b):
    return "pass" if b else "fail"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    arms = [Arm(r) for r in load("runs")]
    stab = load("stab")
    V14 = json.load(open(os.path.join(RES, "v14V.json"), encoding="utf-8"))["rows"]
    res, o = {}, []

    def find(blk, prec, n, flow, coll="irb", rnd="sr", arith="16", corr=True, nx=None, U=0.08, **kw):
        n = NS[n]
        out = [a for a in arms if a.blk == blk and (a.prec, a.N, a.flow, a.coll, a.rnd, a.arith, a.corr, a.U)
               == (prec, n, flow, coll, rnd, arith, corr, U) and a.nx == (nx or n)
               and all(a.s.get(k) == v for k, v in kw.items())]
        assert len(out) == 1, (blk, prec, n, flow, coll, rnd, arith, corr, nx, U, kw, len(out))
        return out[0]

    tcache = {}

    def etr(n, om, flow=REST, init="ce", m=1):
        key = (NS[n], om, flow, init, m)
        if key not in tcache:
            t = trunc(NS[n], 2.0 - om, 0.08, flow[0], flow[1], init, m=m)
            tcache[key] = math.hypot(t["dA"], t["theta"])
        return tcache[key]

    def om_for(chi, n):  # as v13_counter.om_for, BF16
        return 1.0 / (3 * chi * EPS["bf16"] * n * n / (4 * math.pi**2) + 0.5)

    OB = om_for(0.03, 38)  # the two relaxation rates of the design (scripts/v15_1_runs.py)
    OA = OB if MINI else om_for(0.03, 24)
    o += ["# v15.1: conditions and error measure (against notes/v15.1-prereg.md)", "",
          "Generated by `scripts/v15_1_analysis.py` from `results/v15_1_runs.jsonl.gz` and `results/v15_1_stab.jsonl.gz`. Flow: "
          "u_x = U sin(k y) + U0x, u_y = U0y, U = 0.08 unless stated, N × N periodic nodes, values after one decay time "
          "1 / (nu k²). *16-bit* = every operation rounded to the format; *control* = the step in FP32 (RtN), then one "
          "rounding of the populations to the format; collision: increment-form MRT with every rate equal to omega (irb) "
          "unless stated; *corrected* = " + ("total mass and total momentum" if MASS else "total momentum")
          + " restored every step. *mode error* e_mode = (<theta²> + <dA²>)^(1/2) "
          "of the Fourier coefficient of u_x at the wavenumber of the wave, *field error* e_field = rms of the velocity "
          "difference to the double-precision companion over the rms of the companion's wave; both without subtracting "
          "the mean over the replicas. e_tr = error of the double-precision scheme against the analytic wave from the "
          "consistently initialised state at rest (equal in both measures). Ratios are given with 95 % intervals "
          "(bootstrap over the replicas; pooled by inverse variance). Means are given as mean ± standard error (z).", ""]
    if MINI:
        o += ["**Small-lattice test of the code paths (V15_1_MINI): no verdict below means anything.**", ""]
    if MASS:
        o += ["Section 10 of the registration: every arm that had the correction of the total momentum is replaced by the "
              "same arm with the correction of mass and momentum (`results/v15_1_mass.jsonl.gz`). The five 16-bit arms of "
              "block A with the flow across the wave on 24–66 nodes are the runs of block M (`results/v15_1_mech.jsonl.gz`: "
              "the same keys but for the name of the block, the same seeds, the same code) and were not run again. The "
              "criteria and bands are those of sections 2–5; rows without a corrected arm repeat `results/v15_1.md`.", ""]

    # ================================================================================================= block A ====
    A_N = ((24, 32), (38, 32), (66, 16), (96, 8))
    o += ["## A. Lattice size: corrected SR arms, 16-bit against control, same collision, 2 − omega = 0.0501", "",
          "| lattice | (U0x, U0y) | replicas | e_mode: 16-bit | control | ratio | e_field: 16-bit | control | ratio | "
          "mean dA, %: 16-bit | control | difference (z) | sd(dA): 16-bit | e_tr | R_mode | R_field |", "|" + "---|" * 16]
    pairs, rows = [], []
    for n, _ in A_N:
        for prec in ("bf16", "fp16"):
            for f in CORR:
                if any(f) and (n == 96 or (n == 66 and prec == "fp16")):
                    continue
                a = find("A", prec, n, f)
                c = find("A", prec, n, f, arith="fp32") if n < 96 else None
                e = etr(n, OB)
                x = {"prec": prec, "N": n, "flow": f, "a": a, "c": c, "e_tr": e}
                rows.append(x)
                if c:
                    x["rm"], x["rf"] = ratio(a, c, "mode"), ratio(a, c, "field")
                    x["dz"] = (a.A["mean"] - c.A["mean"]) / math.hypot(a.A["se"], c.A["se"])
                    pairs.append(x)
                o.append(f"| {a.lab()} | {fl(f)} | {a.n} | {a.e_mode:.3g} | " + (f"{c.e_mode:.3g} | {math.exp(x['rm'][0]):.2f}"
                         if c else "– | –") + f" | {a.e_field:.3g} | " + (f"{c.e_field:.3g} | {math.exp(x['rf'][0]):.2f}"
                         if c else "– | –") + f" | {ms(a.A, 100)} | " + (f"{ms(c.A, 100)} | "
                         f"{100 * (a.A['mean'] - c.A['mean']):+.3g} ({x['dz']:+.1f})" if c else "– | –")
                         + f" | {a.A['sd']:.3g} | {e:.3g} | {a.e_mode / e:.3g} | {a.e_field / e:.3g} |")
    pm, pfd = pool([x["rm"] for x in pairs]), pool([x["rf"] for x in pairs])
    perN = {n: pool([x["rf"] for x in pairs if x["N"] == n]) for n in (24, 38, 66)}
    perNm = {n: pool([x["rm"] for x in pairs if x["N"] == n]) for n in (24, 38, 66)}
    a1 = "equal" if inside(pm, (0.85, 1.18)) else "different" if pm["lo"] > 1.18 or pm["hi"] < 0.85 else "unresolved"
    a2 = ("equal" if inside(pfd, (0.85, 1.18)) else "larger by a constant factor"
          if inside(pfd, (1.25, 1.55)) and all(1.2 <= perN[n]["ratio"] <= 1.6 for n in perN) else "other")
    zs = [x["dz"] for x in pairs]
    own = [y.A["z"] for x in rows for y in (x["a"], x["c"]) if y]
    a3 = sum(abs(z) <= 3 for z in zs) >= len(zs) - 1 and sum(abs(z) <= 3 for z in own) >= len(own) - 2
    zc = [y.stq(q)["z"] for x in rows for y in (x["a"], x["c"]) if y for q in ("dJx", "dJy")] + \
         [y.T["z"] for x in rows for y in (x["a"], x["c"]) if y]
    ex, lv_f, lv_a = {}, [], []
    for prec in ("bf16", "fp16"):
        rr = [x for x in rows if x["prec"] == prec and x["flow"] == REST]
        ns = [x["N"] for x in rr]
        ex[(prec, "rest", "mode")] = slope(ns, [x["a"].e_mode for x in rr], [x["a"].se_mode for x in rr])
        ex[(prec, "rest", "field")] = slope(ns, [x["a"].e_field for x in rr], [x["a"].se_field for x in rr])
        for x in rr:
            a = x["a"]
            lv_f.append(a.e_field / (C_FIELD * EPS[prec] / math.sqrt(a.nu)))
            lv_a.append(a.A["sd"] / (EPS[prec] * math.sqrt(KAPPA / (4 * math.pi**2 * a.nu))))
    for f, nm in ((CROSS, "cross"), (ALONG, "along")):
        rr = [x for x in rows if x["prec"] == "bf16" and x["flow"] == f]
        ns = [x["N"] for x in rr]
        ex[("bf16", nm, "mode")] = slope(ns, [x["a"].e_mode for x in rr], [x["a"].se_mode for x in rr])
        ex[("bf16", nm, "field")] = slope(ns, [x["a"].e_field for x in rr], [x["a"].se_field for x in rr])
    BM, BF = (-0.25, 0.25), (-0.10, 0.35)
    a4 = all(BM[0] <= ex[(p, "rest", "mode")][0] <= BM[1] and BF[0] <= ex[(p, "rest", "field")][0] <= BF[1]
             for p in ("bf16", "fp16"))
    a5 = all(0.8 <= v <= 1.25 for v in lv_f) and sum(0.8 <= v <= 1.6 for v in lv_a) >= len(lv_a) - 1
    a6 = all(BM[0] <= ex[("bf16", nm, "mode")][0] <= BM[1] and BF[0] <= ex[("bf16", nm, "field")][0] <= BF[1]
             for nm in ("cross", "along"))
    o += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| A1 mode error, 16-bit / control, pooled over {pm['n']} pairs: interval inside [0.85, 1.18] | {pr(pm)}; per N "
          + "; ".join(f"{n}: {pr(perNm[n])}" for n in perNm) + f" | {a1} |",
          f"| A2 field error, 16-bit / control, pooled: predicted inside [1.25, 1.55] and per N within [1.2, 1.6] | {pr(pfd)}; "
          "per N " + "; ".join(f"{n}: {pr(perN[n])}" for n in perN) + f" | {a2} |",
          f"| A3 mean dA: difference within 3 se at all but one pair; each arm's own mean within 3 se at all but two | "
          f"difference {sum(abs(z) <= 3 for z in zs)}/{len(zs)} (max \\|z\\| {max(abs(z) for z in zs):.1f}); own "
          f"{sum(abs(z) <= 3 for z in own)}/{len(own)} (max \\|z\\| {max(abs(z) for z in own):.1f}) | {pf(a3)} |",
          f"| A4 at rest, 16-bit, N = 24–96: exponent of e_mode in [−0.25, 0.25], of e_field in [−0.10, 0.35], both formats | "
          + "; ".join(f"{p.upper()} mode {ex[(p, 'rest', 'mode')][0]:+.2f} ± {ex[(p, 'rest', 'mode')][1]:.2f}, field "
                      f"{ex[(p, 'rest', 'field')][0]:+.2f} ± {ex[(p, 'rest', 'field')][1]:.2f}" for p in ("bf16", "fp16"))
          + f" | {pf(a4)} |",
          f"| A5 levels at rest: e_field / (0.43 eps nu^(−1/2)) in [0.8, 1.25] at 8/8; sd(dA) / (eps [0.14 / (4 π² nu)]^(1/2)) "
          f"in [0.8, 1.6] at ≥ 7/8 | field {', '.join(f'{v:.2f}' for v in lv_f)}; sd(dA) "
          f"{', '.join(f'{v:.2f}' for v in lv_a)} | {pf(a5)} |",
          f"| A6 BF16 with a mean flow of 0.08, N = 24–66: the same bands | "
          + "; ".join(f"{nm} mode {ex[('bf16', nm, 'mode')][0]:+.2f} ± {ex[('bf16', nm, 'mode')][1]:.2f}, field "
                      f"{ex[('bf16', nm, 'field')][0]:+.2f} ± {ex[('bf16', nm, 'field')][1]:.2f}" for nm in ("cross", "along"))
          + f" | {pf(a6)} |",
          f"| (reported) zero mean of theta, dJ_x, dJ_y of the SR arms | {sum(abs(z) <= 3 for z in zc)}/{len(zc)} within "
          f"3 se; max \\|z\\| {max(abs(z) for z in zc):.1f} | |", ""]
    # A7: laws and crossing
    o += ["Fitted laws at rest (16-bit; e = c N^p) and the lattice size N* at which they equal the truncation error "
          "k² / 12 = 3.29 / N² of the consistently initialised wave:", ""]
    cross = {}
    for prec in ("bf16", "fp16"):
        for what in ("mode", "field"):
            p, _, c = ex[(prec, "rest", what)]
            ns_ = (4 * math.pi**2 / 12 / c) ** (1 / (2 + p))
            cross[f"{prec}|{what}"] = ns_
            o.append(f"- {prec.upper()} {what}: e = {c:.3g} N^{p:+.2f}; N* = {ns_:.0f}")
    comp = []
    o += ["", "Composition of the field error (energy fractions; 16-bit, corrected):", "",
          "| lattice | (U0x, U0y) | uniform | wave mode | other modes at \\|q\\| = k | above | part that depends on x |",
          "|" + "---|" * 7]
    for x in rows:
        a = x["a"]
        tot = a.q("erel")
        c = {q: a.q(q) / tot for q in ("ek0", "ewave", "eshell", "ehigh", "e2d")}
        comp.append({"prec": x["prec"], "N": x["N"], "flow": x["flow"], **c})
        o.append(f"| {a.lab()} | {fl(x['flow'])} | {c['ek0']:.2g} | {c['ewave']:.2g} | {c['eshell']:.2g} | {c['ehigh']:.2g} | "
                 f"{c['e2d']:.2g} |")
    res["A"] = {"rows": [{"prec": x["prec"], "N": x["N"], "flow": x["flow"], "reps": x["a"].n,
                          "e_mode": x["a"].e_mode, "e_field": x["a"].e_field, "e_tr": x["e_tr"],
                          "theta_rms": x["a"].T["rms"], "dA": x["a"].A,
                          "ctl": None if not x["c"] else {"e_mode": x["c"].e_mode, "e_field": x["c"].e_field,
                                                           "theta_rms": x["c"].T["rms"], "dA": x["c"].A},
                          "ratio_mode": math.exp(x["rm"][0]) if x["c"] else None,
                          "ratio_field": math.exp(x["rf"][0]) if x["c"] else None} for x in rows],
                "A1": {"pooled": pm, "perN": perNm, "verdict": a1}, "A2": {"pooled": pfd, "perN": perN, "verdict": a2},
                "A3": {"dz": zs, "own": own, "pass": a3}, "A4": {"pass": a4}, "A5": {"field": lv_f, "sd": lv_a, "pass": a5},
                "A6": {"pass": a6}, "exponents": {"|".join(k): v for k, v in ex.items()}, "Nstar": cross,
                "composition": comp, "zero_mean": zc}

    # ================================================================================================= block B ====
    o += ["", "## B. Mean amplitude error of the corrected SR arms, 2 − omega = 0.0203", "",
          "| lattice | U | (U0x, U0y) | 16-bit irb: mean dA, % | 16-bit projected | control irb | 16-bit irb − control (z) | "
          "e_field: 16-bit irb | control | mean modulus per column, %: 16-bit irb | phase variance over columns |",
          "|" + "---|" * 11]
    Bc = (("bf16", 24, 0.08, REST), ("bf16", 24, 0.08, CROSS), ("bf16", 38, 0.08, REST), ("bf16", 38, 0.08, CROSS),
          ("fp16", 24, 0.08, CROSS), ("bf16", 24, 0.04, (0.0, 0.04)))
    B = {}
    for prec, n, U, f in Bc:
        a, p, c = (find("B", prec, n, f, coll=cl, arith=ar, U=U) for cl, ar in (("irb", "16"), ("proj", "16"), ("irb", "fp32")))
        dz = (a.A["mean"] - c.A["mean"]) / math.hypot(a.A["se"], c.A["se"])
        B[(prec, n, U, f)] = {"a": a, "p": p, "c": c, "dz": dz}
        o.append(f"| {a.lab()} | {U} | {fl(f)} | {ms(a.A, 100)} | {ms(p.A, 100)} | {ms(c.A, 100)} | "
                 f"{100 * (a.A['mean'] - c.A['mean']):+.3g} ({dz:+.1f}) | {a.e_field:.3g} | {c.e_field:.3g} | "
                 f"{ms(a.stq('colmod'), 100)} | {a.q('deph'):.3g} |")

    def qr(x, y):
        """Ratio of two means with its standard error (delta method)."""
        r = x["mean"] / y["mean"]
        return r, abs(r) * math.hypot(x["se"] / x["mean"], y["se"] / y["mean"])

    b1 = B[("bf16", 24, 0.08, CROSS)]
    d16, dc = b1["a"].A, b1["c"].A
    B1 = d16["mean"] <= -0.006 and d16["z"] <= -5 and d16["mean"] - dc["mean"] <= -0.004 and b1["dz"] <= -3
    qN = qr(B[("bf16", 38, 0.08, CROSS)]["a"].A, d16)
    qE = qr(B[("fp16", 24, 0.08, CROSS)]["a"].A, d16)
    qU = qr(B[("bf16", 24, 0.04, (0.0, 0.04))]["a"].A, d16)
    aA = find("A", "bf16", 24, CROSS).A
    qS = qr(aA, d16)

    def cls(q, lo=0.4, mid=(0.5, 1.6), hi=1.8):
        return "falls" if q <= lo else "independent" if mid[0] <= q <= mid[1] else "grows" if q >= hi else "unresolved"

    qP = [qr(B[k]["p"].A, B[k]["a"].A) for k in (("bf16", 24, 0.08, CROSS), ("bf16", 38, 0.08, CROSS))]
    B5 = all(0.5 <= q[0] <= 2 for q in qP)
    cE = "eps² or faster" if abs(qE[0]) <= 0.05 else "eps" if 0.08 <= qE[0] <= 0.25 else "unresolved"
    o += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| B1 BF16 24 × 24, cross-flow 0.08: mean dA of the 16-bit irb ≤ −0.6 % at z ≤ −5, and below the control by ≥ 0.4 % at "
          f"z ≤ −3 | {ms(d16, 100)} %; control {ms(dc, 100)} %; difference z {b1['dz']:+.1f} | {pf(B1)} |",
          f"| B2 lattice size at fixed viscosity: mean dA (38 × 38) / (24 × 24); predicted ≥ 0.5 (does not fall) | "
          f"{qN[0]:.2f} ± {qN[1]:.2f} | {cls(qN[0])}; prediction {pf(qN[0] >= 0.5)} |",
          f"| B3 format: mean dA (FP16) / (BF16) at 24 × 24; predicted ≤ 0.1 | {qE[0]:.3f} ± {qE[1]:.3f} | {cE}; prediction "
          f"{pf(abs(qE[0]) <= 0.1)} |",
          f"| B4 U and U0 halved (0.04, cross-flow 0.04) / B1 (no prediction) | {qU[0]:.2f} ± {qU[1]:.2f} | {cls(qU[0])} |",
          f"| B5 projected / irb at the two BF16 cross-flow conditions in [0.5, 2] | "
          f"{', '.join(f'{q[0]:.2f} ± {q[1]:.2f}' for q in qP)} | {pf(B5)} |",
          f"| (reported) 2 − omega = 0.0501 (block A, 24 × 24, cross-flow) / B1 | {qS[0]:.2f} ± {qS[1]:.2f} | |",
          f"| (reported) (U + U0) k / (2 − omega) at the six conditions | "
          + ", ".join(f"{(U + max(f)) * 2 * math.pi / NS[n] / (2 - OA):.2f}" for _, n, U, f in Bc) + " | |"]
    res["B"] = {"rows": [{"prec": k[0], "N": k[1], "U": k[2], "flow": k[3], "irb": v["a"].A, "proj": v["p"].A,
                          "ctl": v["c"].A, "dz": v["dz"], "e_field": v["a"].e_field, "e_field_ctl": v["c"].e_field,
                          "e_field_proj": v["p"].e_field, "colmod": v["a"].stq("colmod"), "colmod_ctl": v["c"].stq("colmod"),
                          "deph": v["a"].q("deph"), "deph_ctl": v["c"].q("deph"), "e2d": v["a"].q("e2d"),
                          "e2d_ctl": v["c"].q("e2d")} for k, v in B.items()],
                "B1": B1, "qN": qN, "qE": qE, "qU": qU, "qS": qS, "qP": qP, "B5": B5, "class_N": cls(qN[0]),
                "class_U": cls(qU[0]), "class_eps": cE}

    # ================================================================================================= block C ====
    lats = (("bf16", 38, OB), ("fp16", 38, OB), ("bf16", 24, OA))
    v14 = {(x["part"], x["prec"], x["N"], tuple(x["flow"]), x["coll"], x["rnd"], x["corr"]): x for x in V14 if x["part"] != "d"}
    o += ["", "## C. Round-to-nearest, fully 16-bit, irb", "",
          "### C1. Deterministic start: the exact state rounded to the format by RtN (replica r shifted by r / 32 of a "
          "spacing in y)", ""]
    sq = [find("C1", "bf16", 24, f, rnd="rne", corr=False, start="rtn") for f in (REST, CROSS)]
    col = [find("C1", "bf16", 24, f, rnd="rne", corr=False, nx=1, start="rtn") for f in (REST, CROSS)]
    e2 = max(float(np.nanmax(np.abs(arr(x)))) for a in sq for x in a.r["e2d"])
    same = max(float(np.nanmax(np.abs(a.dA - b.dA))) for a, b in zip(sq, col))
    C1a = e2 == 0.0 and same <= 1e-5
    o += [f"N × N (BF16 24 × 24, at rest and with the cross-flow): largest energy of the part that depends on x over the run "
          f"{e2:.3g}; largest difference of dA to the 1 × N_y run, replica by replica, {same:.2g}. C1a (stays independent "
          f"of x and equals the 1 × N_y lattice): **{pf(C1a)}**.", "",
          "| lattice (1 × N_y) | (U0x, U0y) | correction | mean dA, % | sd over the shifts | decay rate over the second half / "
          "companion's | mean theta | stalled | \\|mean dA\\| ≥ 5 % |", "|" + "---|" * 9]
    c1 = []
    for prec, n, om in lats:
        for f in ((0.0, 0.0), (0.0, 0.02), (0.0, 0.08), (0.02, 0.0), (0.08, 0.0)):
            for cr in (False, True):
                if cr and f not in CORR:
                    continue
                a = find("C1", prec, n, f, rnd="rne", corr=cr, nx=1, start="rtn")
                h_ = M_MARKS // 2
                rate = 1 - 2 * float(np.nanmean(np.log1p(arr(a.r["dA"][a.i])) - np.log1p(arr(a.r["dA"][h_]))))
                stl = a.A["mean"] >= 0.3 or rate <= 0.5
                c1.append({"prec": prec, "N": n, "flow": f, "corr": cr, "dA": a.A, "rate": rate, "theta": a.T,
                           "stalled": bool(stl), "big": abs(a.A["mean"]) >= 0.05})
                o.append(f"| {prec.upper()} 1 × {NS[n]} | {fl(f)} | {'every step' if cr else 'none'} | {100 * a.A['mean']:+.3g} | "
                         f"{100 * a.A['sd']:.2g} | {rate:.3f} | {a.T['mean']:+.3g} | {'yes' if stl else 'no'} | "
                         f"{'yes' if abs(a.A['mean']) >= 0.05 else 'no'} |")
    ub = [x for x in c1 if x["prec"] == "bf16" and not x["corr"]]
    uf = [x for x in c1 if x["prec"] == "fp16" and not x["corr"]]
    C1b = sum(x["stalled"] or x["big"] for x in ub) >= 8
    C1c = not any(x["stalled"] or x["big"] for x in uf)
    o += ["", f"C1b (predicted: BF16 stalled or \\|mean dA\\| ≥ 5 % at ≥ 8 of 10 uncorrected conditions): "
          f"{sum(x['stalled'] or x['big'] for x in ub)} of {len(ub)} ({sum(x['stalled'] for x in ub)} stalled) — "
          f"**{pf(C1b)}**. C1c (predicted: FP16 neither at 5 of 5): {sum(x['stalled'] or x['big'] for x in uf)} of "
          f"{len(uf)} — **{pf(C1c)}**.", "",
          "### C2. Deterministic start with a perturbation that depends on x (1 % of U at the box wavelength), 8 replicas", "",
          "| lattice | (U0x, U0y) | mean dA, % | v14 (SR-dithered start), % | ratio | mean theta | v14 | e_field | stalled |",
          "|" + "---|" * 9]
    c2 = []
    for prec, n, om in lats:
        for f in (REST, CROSS):
            a = find("C2", prec, n, f, rnd="rne", corr=False, start="rtn")
            ref = v14.get(("a", prec, n, f, "irb", "RtN", False))
            q = a.A["mean"] / ref["dA"]["mean"] if ref else float("nan")
            c2.append({"prec": prec, "N": n, "flow": f, "dA": a.A, "ref": ref["dA"]["mean"] if ref else None, "q": q,
                       "theta": a.T, "stalled": a.A["mean"] >= 0.3, "e_field": a.e_field})
            o.append(f"| {a.lab()} | {fl(f)} | {ms(a.A, 100)} | " + (f"{100 * ref['dA']['mean']:+.3g}" if ref else "–")
                     + f" | {q:.2f} | {ms(a.T)} | " + (f"{ref['theta']['mean']:+.3g}" if ref else "–")
                     + f" | {a.e_field:.3g} | {'yes' if a.A['mean'] >= 0.3 else 'no'} |")
    C2 = not any(x["stalled"] for x in c2) and all(0.5 <= x["q"] <= 2 for x in c2)
    o += ["", f"C2 (predicted: not stalled at 6 of 6 and mean dA within [0.5, 2] of the SR-dithered value of v14): "
          f"{sum(not x['stalled'] for x in c2)} of 6 not stalled, {sum(0.5 <= x['q'] <= 2 for x in c2)} of 6 within — "
          f"**{pf(C2)}**.", "",
          "### C3. RtN with the correction (SR-dithered start), against SR with the correction", "",
          "| lattice | (U0x, U0y) | mean dA, % (z) | mean theta (z) | uncorrected mean theta (v14) | e_mode RtN | e_mode SR | "
          "ratio | e_field RtN / SR |", "|" + "---|" * 9]
    c3 = []
    for prec, n, om in lats:
        for f in CORR:
            a = find("C3", prec, n, f, rnd="rne", corr=True, ysh=1)
            s = find("A", prec, n, f) if n == 38 else find("B", prec, n, f) if f != ALONG or MASS else None
            sv = v14.get(("b", prec, n, f, "irb", "SR", True))
            em, ef = (s.e_mode, s.e_field) if s else (sv["e_ro"], sv["erel"])
            un = v14.get(("a", prec, n, f, "irb", "RtN", False))
            c3.append({"prec": prec, "N": n, "flow": f, "dA": a.A, "theta": a.T, "e_mode": a.e_mode, "e_mode_sr": em,
                       "ratio": a.e_mode / em, "field_ratio": a.e_field / ef, "theta_unc": un["theta"]["mean"] if un else None,
                       "sr_from": "v15.1" if s else "v14"})
            o.append(f"| {a.lab()} | {fl(f)} | {ms(a.A, 100)} | {ms(a.T)} | " + (f"{un['theta']['mean']:+.3g}" if un else "–")
                     + f" | {a.e_mode:.3g} | {em:.3g} | {a.e_mode / em:.2f} | {a.e_field / ef:.2f} |")
    cr_ = [x for x in c3 if x["flow"] == CROSS and x["theta_unc"]]
    C3i = all(abs(x["theta"]["mean"]) <= 0.1 * abs(x["theta_unc"]) for x in cr_)
    b_, f_ = [x for x in c3 if x["prec"] == "bf16"], [x for x in c3 if x["prec"] == "fp16"]
    C3ii = sum(x["ratio"] >= 2 for x in b_) >= 5 and all(x["dA"]["mean"] <= -0.01 and x["dA"]["z"] <= -5 for x in b_)
    C3iii = all(0.5 <= x["ratio"] <= 2 for x in f_) and sum(abs(x["dA"]["z"]) >= 3 for x in f_) >= 2
    o += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| C3 (i) cross-flow: \\|mean theta\\| ≤ 0.1 × uncorrected at 3/3 | "
          + ", ".join(f"{abs(x['theta']['mean']) / abs(x['theta_unc']):.3g}" for x in cr_) + f" | {pf(C3i)} |",
          f"| C3 (ii) BF16: e_mode RtN / SR ≥ 2 at ≥ 5/6 and mean dA ≤ −1 % at z ≤ −5 at 6/6 | ratios "
          + ", ".join(f"{x['ratio']:.2f}" for x in b_) + "; mean dA " + ", ".join(f"{100 * x['dA']['mean']:+.2g}" for x in b_)
          + f" % | {pf(C3ii)} |",
          f"| C3 (iii) FP16: ratio in [0.5, 2] at 3/3 and \\|z\\| of mean dA ≥ 3 at ≥ 2/3 | ratios "
          + ", ".join(f"{x['ratio']:.2f}" for x in f_) + "; z " + ", ".join(f"{x['dA']['z']:+.1f}" for x in f_)
          + f" | {pf(C3iii)} |", "",
          "### C4. Lattice size (2 − omega = 0.0501; 38 × 38 from v14 block V and C3)", "",
          "| format | arm | N = 24 | N = 38 | N = 66 | exponent of \\|mean dA\\| |", "|" + "---|" * 6]
    c4, C4p = {}, []
    for prec in ("bf16", "fp16"):
        for f, cr, nm in ((REST, False, "rest, uncorrected"), (CROSS, False, "cross-flow, uncorrected"),
                          (CROSS, True, "cross-flow, corrected")):
            vals = {}
            for n in (24, 66):
                vals[n] = find("C4", prec, n, f, rnd="rne", corr=cr, ysh=1).A
            if cr:
                vals[38] = find("C3", prec, 38, f, rnd="rne", corr=True, ysh=1).A
            else:
                x = v14.get(("a", prec, 38, f, "irb", "RtN", False))
                vals[38] = x["dA"] if x else None
            ns = [n for n in (24, 38, 66) if vals[n]]
            p = slope(ns, [abs(vals[n]["mean"]) for n in ns], [abs(vals[n]["se"] / vals[n]["mean"]) for n in ns])
            c4[f"{prec}|{nm}"] = {"dA": {n: vals[n] for n in ns}, "p": p[0], "p_se": p[1]}
            if not cr and f == REST:
                C4p.append(p[0])
            o.append(f"| {prec.upper()} | {nm} | " + " | ".join(ms(vals[n], 100) if vals[n] else "–" for n in (24, 38, 66))
                     + f" | {p[0]:+.2f} ± {p[1]:.2f} |")
    sr66 = find("A", "fp16", 66, REST).A["sd"]
    rt66 = abs(find("C4", "fp16", 66, REST, rnd="rne", corr=False, ysh=1).A["mean"])
    C4 = all(0.5 <= p <= 2.5 for p in C4p) and rt66 >= sr66
    o += ["", f"C4 (predicted: \\|mean dA\\| at rest grows as N^p with p in [0.5, 2.5] in both formats, and in FP16 at 66 × 66 "
          f"it is at least the sd(dA) of the corrected SR arm): p = {', '.join(f'{p:+.2f}' for p in C4p)}; FP16 66 × 66 "
          f"{100 * rt66:.3g} % against {100 * sr66:.3g} % — **{pf(C4)}**."]
    res["C"] = {"C1a": C1a, "e2d_max": e2, "col_diff": same, "C1": c1, "C1b": C1b, "C1c": C1c, "C2": c2, "C2_pass": C2,
                "C3": c3, "C3i": C3i, "C3ii": C3ii, "C3iii": C3iii, "C4": c4, "C4_pass": C4}

    # ================================================================================================= block D ====
    o += ["", "## D. The correction", "", "### D1. m wavelengths per box, 24 nodes per wavelength (BF16, at rest, 16-bit irb)",
          "", "| lattice | m | theta_rms: none | corrected | e_mode: none | corrected | e_field: none | corrected | corrected / none | "
          "energy below the wave (0 < \\|q\\| < k): none | corrected | mean dA, % corrected |", "|" + "---|" * 12]
    d1 = []
    for n, m in ((24, 1), (48, 2), (96, 4)):
        kw = {"mw": m} if m > 1 else {}
        u = find("D1", "bf16", n, REST, corr=False, **kw)
        c = find("D1", "bf16", n, REST, **kw) if m > 1 else find("A", "bf16", 24, REST)
        lr = ratio(c, u, "field")
        d1.append({"N": n, "m": m, "th_u": u.T["rms"], "th_c": c.T["rms"], "mode_u": u.e_mode, "mode_c": c.e_mode,
                   "field_u": u.e_field, "field_c": c.e_field, "f": math.exp(lr[0]), "f_se": lr[1],
                   "low_u": u.q("elow"), "low_c": c.q("elow"), "dA_c": c.A, "se_th": u.se_th})
        x = d1[-1]
        o.append(f"| BF16 {NS[n]} × {NS[n]} | {m} | {x['th_u']:.3g} | {x['th_c']:.3g} | {x['mode_u']:.3g} | {x['mode_c']:.3g} | "
                 f"{x['field_u']:.3g} | {x['field_c']:.3g} | {x['f']:.2f} ± {x['f'] * x['f_se']:.2f} | {x['low_u']:.3g} | "
                 f"{x['low_c']:.3g} | {ms(c.A, 100)} |")
    D1i = all(0.7 <= x["m"] * x["th_u"] / d1[0]["th_u"] <= 1.4 for x in d1[1:])
    D1ii = d1[2]["f"] >= 0.9 and d1[0]["f"] <= 0.85
    lw = d1[2]["low_c"] / d1[2]["low_u"] if d1[2]["low_u"] else float("nan")
    D1iii = 0.8 <= lw <= 1.25
    o += ["", "| criterion | result | verdict |", "|---|---|---|",
          f"| D1 (i) without the correction m × theta_rms(m) / theta_rms(1) in [0.7, 1.4] for m = 2, 4 | "
          + ", ".join(f"{x['m'] * x['th_u'] / d1[0]['th_u']:.2f}" for x in d1[1:]) + f" | {pf(D1i)} |",
          f"| D1 (ii) corrected / uncorrected field error ≥ 0.9 at m = 4 and ≤ 0.85 at m = 1 | "
          + ", ".join(f"m = {x['m']}: {x['f']:.2f}" for x in d1) + f" | {pf(D1ii)} |",
          f"| D1 (iii) m = 4: energy below the wave, corrected / uncorrected in [0.8, 1.25] | {lw:.2f} | {pf(D1iii)} |",
          f"| (reported) corrected field error, m = 2 and 4 over m = 1 | "
          + ", ".join(f"{x['field_c'] / d1[0]['field_c']:.2f}" for x in d1[1:]) + " | |", "",
          "### D2. Total momentum of the correction accumulated in FP32 (38 × 38, cross-flow 0.08, 16-bit irb)", "",
          "| format | accumulation | theta_rms | e_mode | e_field | rms dJ_y, eps | e_mode / double-precision sum | e_field / "
          "double-precision sum |", "|" + "---|" * 8]
    d2, D2 = [], True
    for prec in ("bf16", "fp16"):
        ref = find("A", prec, 38, CROSS)
        o.append(f"| {prec.upper()} | double precision (block A) | {ref.T['rms']:.3g} | {ref.e_mode:.3g} | {ref.e_field:.3g} | "
                 f"{ref.stq('dJy')['rms']:.3g} | 1 | 1 |")
        for acc in ("seq", "pair"):
            a = find("D2", prec, 38, CROSS, qacc=acc)
            rm, rf = ratio(a, ref, "mode"), ratio(a, ref, "field")
            d2.append({"prec": prec, "acc": acc, "theta_rms": a.T["rms"], "e_mode": a.e_mode, "e_field": a.e_field,
                       "dJy": a.stq("dJy")["rms"], "rm": math.exp(rm[0]), "rm_se": rm[1], "rf": math.exp(rf[0]),
                       "rf_se": rf[1], "dA": a.A})
            D2 = D2 and 0.75 <= math.exp(rm[0]) <= 1.33 and 0.75 <= math.exp(rf[0]) <= 1.33
            o.append(f"| {prec.upper()} | FP32, {'node after node' if acc == 'seq' else 'pairwise'} | {a.T['rms']:.3g} | "
                     f"{a.e_mode:.3g} | {a.e_field:.3g} | {a.stq('dJy')['rms']:.3g} | {math.exp(rm[0]):.2f} ± "
                     f"{math.exp(rm[0]) * rm[1]:.2f} | {math.exp(rf[0]):.2f} ± {math.exp(rf[0]) * rf[1]:.2f} |")
    o += ["", f"D2 (predicted: both ratios in [0.75, 1.33] for both formats and both orders): **{pf(D2)}**."]
    res["D"] = {"D1": d1, "D1i": D1i, "D1ii": D1ii, "D1iii": D1iii, "low_ratio": lw, "D2": d2, "D2_pass": D2}

    # ================================================================================================= block E ====
    o += ["", "## E. Stability of the double-precision scheme with a mean flow (from the SR-dithered BF16 state, 2 replicas)",
          "", "| lattice | (U0x, U0y) | 2 − omega | U k / (2 − omega) | (U + U0) k / (2 − omega) | flow-through times run | "
          "outcome | growth rate of the x-dependent energy per flow-through time (last third) |", "|" + "---|" * 8]
    E = []
    for r in sorted(stab, key=lambda r: (r["spec"]["ny"], r["spec"].get("U0x", 0.0), r["spec"].get("U0y", 0.0),
                                         -r["spec"]["delta"])):
        s = r["spec"]
        f = (s.get("U0x", 0.0), s.get("U0y", 0.0))
        k = 2 * math.pi / s["ny"]
        t, e = np.array(r["t"], float) / r["Ta"], np.array([arr(x) for x in r["e2d"]])
        g = float("nan")
        if r["stopped"] is None and len(t) >= 6:
            i0 = 2 * len(t) // 3
            with np.errstate(all="ignore"):
                y = np.log(e[i0:].mean(1))
            ok = np.isfinite(y)
            if ok.sum() >= 3:
                g = float(np.polyfit(t[i0:][ok], y[ok], 1)[0])
        blown = r["stopped"] is not None
        x = {"N": s["ny"], "flow": f, "delta": s["delta"], "s0": s["U"] * k / s["delta"],
             "s1": (s["U"] + max(f)) * k / s["delta"], "nta": float(t[-1]), "blown": blown,
             "unstable": blown or g > 0, "g": g}  # unstable: blown up, or the x-dependent energy still growing
        E.append(x)
        o.append(f"| {s['ny']} × {s['ny']} | {fl(f)} | {s['delta']:.4f} | {x['s0']:.2f} | {x['s1']:.2f} | {x['nta']:.0f} | "
                 f"{'blown up' if blown else 'growing' if g > 0 else 'finite'} | "
                 + (f"{g:+.3f}" if math.isfinite(g) else "–") + " |")
    used = [x for x in E if (x["N"] == NS[24] and abs(x["delta"] - (2 - OA)) < 1e-9) or x["N"] == NS[38]]
    E1 = bool(used) and all((not x["unstable"]) and x["g"] <= 0 for x in used)
    br = {}
    for f in CORR:
        xs = [x for x in E if x["N"] == NS[24] and x["flow"] == f]
        stb, uns = [x["delta"] for x in xs if not x["unstable"]], [x["delta"] for x in xs if x["unstable"]]
        br[fl(f)] = {"smallest_stable": min(stb) if stb else None, "largest_unstable": max(uns) if uns else None}
    o += ["", f"E1 (predicted: at the conditions of the comparison, 24 × 24 at 2 − omega = 0.0203 and 38 × 38 at 0.0203 and "
          f"0.0501, with each flow, the scheme is finite and the energy of the part that depends on x decays): "
          f"{sum((not x['unstable']) and x['g'] <= 0 for x in used)} of {len(used)} — **{pf(E1)}**.",
          "E2 (reported), 24 × 24: " + "; ".join(
              f"{k}: decaying down to 2 − omega = {v['smallest_stable']}, growing or blown up from {v['largest_unstable']}"
              for k, v in br.items()) + "."]
    res["E"] = {"rows": E, "E1": E1, "bracket": br}
    res["core_h"] = (sum(a.r["seconds"] for a in arms) + sum(r["seconds"] for r in stab)) / 3600
    res["nonfinite"] = [(a.blk, a.lab(), a.flow, a.rnd, a.nf) for a in arms if a.nf]
    o += ["", f"Non-finite replicas: {res['nonfinite'] or 'none'}. Core-hours (run seconds): {res['core_h']:.1f}."]
    open(os.path.join(RES, f"{NAME}.md"), "w", encoding="utf-8").write("\n".join(o) + "\n")
    json.dump(res, open(os.path.join(RES, f"{NAME}.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("\n".join(o))


if __name__ == "__main__":
    main()
