"""Numbers of the v20 manuscript, as macros \\vp...

    uv run --no-project --with numpy python paper/scripts/v20_numbers.py   -> paper/v20_numbers.tex, paper/data/v20_numbers.json

Sources: results/v20_inventory.json (scripts/v20_inventory.py: every record of the mean loss, the real-part estimator,
pooled per condition), results/v17_runs.jsonl.gz (L / e_f^2 at 2 - omega = 0.010), results/v20_spectra.json and
results/v20.json when present (notes/v20-prereg.md).
"""
from __future__ import annotations

import gzip
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
M: dict[str, str] = {}
DASH = r"\text{--}"
NU = lambda d: (1 / (2 - d) - 0.5) / 3  # noqa: E731


def rj(name):
    return json.load(open(os.path.join(ROOT, "results", name), encoding="utf-8"))


def m(name, val, f="{:.2f}"):
    assert name.isalpha() and name not in M, name
    M[name] = val if isinstance(val, str) else f.format(val)


def rng(name, xs, f="{:.2f}"):
    lo, hi = f.format(min(xs)), f.format(max(xs))
    m(name, lo if lo == hi else lo + DASH + hi)


def pmf(v, se, f="{:.2f}"):
    return f"{f.format(v)}\\pm{f.format(se)}"


def wfit(x, y, se):
    """Weighted least squares of log y on log x: slope, its s.e., chi2, dof."""
    X, Y, w = np.log(x), np.log(y), (np.array(y) / np.array(se)) ** 2
    A = np.vstack([np.ones_like(X), X]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    b = cov @ A.T @ (w * Y)
    return float(b[1]), float(math.sqrt(cov[1, 1])), float((w * (Y - A @ b) ** 2).sum()), len(x) - 2


def main():
    inv = rj("v20_inventory.json")
    P = inv["pooled"]

    def get(prec, lat, d, flow, U=0.08, scheme="16"):
        r = [x for x in P if x["prec"] == prec and x["lat"] == lat and abs(x["delta"] - d) < 2e-4 and x["flow"] == flow
             and x["U"] == U and x["scheme"] == scheme]
        assert len(r) == 1, (prec, lat, d, flow, U, scheme, len(r))
        return r[0]

    ac = "across 0.08"
    # the order in the unit roundoff: 24 x 24, 0.0203, across, fully 16-bit, formats of 7-10 significand bits
    pts = {b: get("bf16", "24x24", 0.0203, ac, scheme="16" if b == 8 else f"16 ({b}-bit significand)") for b in (7, 8, 9, 10)}
    p, s, chi, dof = wfit([2.0**-b for b in pts], [pts[b]["L"] for b in pts], [pts[b]["se"] for b in pts])
    m("pEps", pmf(p, s))
    m("pEpsChi", chi, "{:.1f}")
    m("pEpsDof", str(dof))
    p, s, _, _ = wfit([2.0**-b for b in (8, 9, 10)], [pts[b]["L"] for b in (8, 9, 10)], [pts[b]["se"] for b in (8, 9, 10)])
    m("pEpsSub", pmf(p, s))
    # the viscosity: 24 x 24, across, four viscosities 0.014-0.0501; 38 x 38 between 0.0203 and 0.0100
    ds = (0.014, 0.0203, 0.03, 0.0501)
    ys = [get("bf16", "24x24", d, ac) for d in ds]
    p, s, chi, dof = wfit([NU(d) for d in ds], [y["L"] for y in ys], [y["se"] for y in ys])
    m("pNu", pmf(p, s))
    m("pNuChi", chi, "{:.1f}")
    m("pNuDof", str(dof))
    m("pNuLo", f"{min(ds):.3f}")
    m("pNuHi", f"{max(ds):.3f}")
    a, b = get("bf16", "38x38", 0.0203, ac), get("bf16", "38x38", 0.01, ac)
    sl = math.log(b["L"] / a["L"]) / math.log(NU(0.01) / NU(0.0203))
    ss = math.hypot(a["se"] / a["L"], b["se"] / b["L"]) / abs(math.log(NU(0.01) / NU(0.0203)))
    m("pNuTt", pmf(sl, ss))
    # the trend extrapolated to 0.010 on 24 x 24 against the measured value there
    ext = ys[1]["L"] * (NU(0.01) / NU(0.0203)) ** wfit([NU(d) for d in ds], [y["L"] for y in ys], [y["se"] for y in ys])[0]
    m("pExt", ext, "{:.1f}")
    # 2 - omega = 0.0501, BF16, fully 16-bit: across (pooled per lattice), at rest (largest |z|)
    acr = {n: get("bf16", f"{n}x{n}", 0.0501, ac) for n in (24, 38, 66)}
    m("pLacr", pmf(acr[24]["L"], acr[24]["se"]))
    m("pLacrZ", acr[24]["z"], "{:.1f}")
    rng("pLacrN", [x["L"] for x in acr.values()])
    rest = [get("bf16", f"{n}x{n}", 0.0501, "rest") for n in (24, 38, 66, 96)]
    m("pRestZ", max(abs(x["z"]) for x in rest), "{:.1f}")
    # the mixed-precision share over the conditions where both schemes are pooled and the fully 16-bit loss resolved
    fr = []
    for x in P:
        if (x["prec"] == "bf16" and x["scheme"] == "16" and x["lat"] != "1x24" and x["U"] == 0.08 and x["z"] >= 3
                and "noise" not in x["scheme"]):
            c = [y for y in P if y["prec"] == "bf16" and y["scheme"] == "mix" and y["lat"] == x["lat"]
                 and abs(y["delta"] - x["delta"]) < 2e-4 and y["flow"] == x["flow"] and y["U"] == x["U"]]
            if c:
                fr.append(c[0]["L"] / x["L"])
    m("pMixMax", max(fr))
    m("pMixMed", float(np.median(fr)))
    m("pMixN", str(len(fr)))
    q16, qm = get("bf16", "24x24", 0.0203, ac), get("bf16", "24x24", 0.0203, ac, scheme="mix")
    r = qm["L"] / q16["L"]
    m("pQmix", pmf(r, r * math.hypot(qm["se"] / qm["L"], q16["se"] / q16["L"])))
    m("pQmixN", str(len(qm["recs"])))
    # L / e_f^2 at 0.010 with the flow across: fully 16-bit over mixed precision (v17 N)
    K = {}
    with gzip.open(os.path.join(ROOT, "results", "v17_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            rr = json.loads(line)
            sp = rr["spec"]
            if sp["blk"] == "N" and sp.get("U0y") and sp["prec"] == "bf16" and round(sp["delta"], 4) == 0.01:
                arr = lambda v: np.array([np.nan if z is None else z for z in v], float)  # noqa: E731
                da, th = arr(rr["dA"][-1]), arr(rr["theta"][-1])
                K[(sp["ny"], bool(sp.get("arith")))] = -np.nanmean((1 + da) * np.cos(th) - 1) / np.nanmean(arr(rr["erel"][-1]))
    rng("pKsch", [K[(n, False)] / K[(n, True)] for n in (24, 38)], "{:.1f}")
    # the two loss estimators per format on N x N nodes
    for prec, k in (("bf16", "B"), ("fp16", "H")):
        m(f"pEstD{k}", max(abs(x["L"] - x["Lmod"]) for x in inv["rows"] if x["prec"] == prec and x["lat"] != "1x24"
                            and x["corr"] == "mass+mom" and math.isfinite(x["L"])), "{:.3f}" if k == "B" else "{:.4f}")
    # the 95 % interval of a standard-deviation ratio from 8 replicas (chi-square, 7 degrees of freedom)
    g = np.random.default_rng(1).chisquare(7, 2_000_000)
    lo, hi = np.sqrt(np.quantile(g, [0.025, 0.975]) / 7)
    m("pSdLo", lo)
    m("pSdHi", hi)
    # the run values of 2 - omega and the rule (chi = 0.03 in BF16 on 1 x 24 and 1 x 38 nodes)
    m("pDa", "0.0501")
    m("pDb", "0.0203")
    m("pDc", "0.0100")
    m("pChiRule", "0.03")
    eps = 2.0**-8
    for n, d in ((24, 0.0203), (38, 0.0501)):
        assert abs(NU(d) - 0.03 * eps * n * n / (4 * math.pi**2)) < 1e-5 * NU(d) or abs(d - (2 - 1 / (3 * 0.03 * eps * n * n / (4 * math.pi**2) + 0.5))) < 1e-4

    # stage 3 (results/v20.json, v20_spectra.json; notes/v20-prereg.md)
    V = rj("v20.json")
    Sp = rj("v20_spectra.json")
    assert V["M_verdict"] == "named" and Sp["track"]
    Mr = {(x["blk"], x["N"], x["mix"]): x for x in V["M"]}
    m("pPLs", f"{Mr[('M', 38, False)]['ratio']:.2f}" + r"\text{ and }" + f"{Mr[('M', 24, False)]['ratio']:.2f}")
    x = Mr[("M", 38, True)]
    m("pPLm", pmf(x["ratio"], x["rse"]))
    x = Mr[("U", 24, False)]
    m("pPLu", f"{x['ratio']:.2f}")
    m("pLu", pmf(x["L"], x["se"]))
    share = max(abs(y["parts"]["lp1"]) + abs(y["parts"]["lk"]) for y in V["M"]) / min(abs(y["P"]) for y in V["M"])
    m("pPx", 100 * share, "{:.1f}")
    m("pTrk", Sp["spread"], "{:.1f}")
    U = V["U"]
    assert U["closer"] == "trend"
    m("pRU", U["RU"])
    m("pTrend", U["trend"])
    m("pNear", U["near"])
    # the 0.010 values on 38 x 38 alone (the 24 x 24 values leave, section 6 of the registration)
    c38, m38 = get("bf16", "38x38", 0.01, ac), get("bf16", "38x38", 0.01, ac, scheme="mix")
    m("pLossC", c38["L"], "{:.1f}")
    m("pMixC", m38["L"] / c38["L"])
    n6 = {r["arm"]: r for r in rj("v17.json")["N"]["N6"]}["bf16 38 0.01 across"]
    m("pShareC", n6["share"])
    m("pRatC", n6["rm"], "{:.1f}")
    m("pLtf", get("bf16", "24x24", 0.01, ac)["L"], "{:.1f}")
    # block S: the component at the grid scale (shells n^2 > 40) that does not decay
    rates, shares = [], []
    with gzip.open(os.path.join(ROOT, "results", "v20_runs.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            rr = json.loads(line)
            if rr["spec"]["blk"] != "S":
                continue
            t = np.array(rr["t"], float) / rr["T"]
            late = t >= t[-1] * 2 / 3
            E = {q: np.nanmean(np.array(rr[q], float), axis=1) for q in ("ux_2d", "ux_1d", "uy_2d", "uy_1d", "rho_2d", "rho_1d")}
            e0 = sum(v[0].sum() for v in E.values())
            q = max(E, key=lambda k: E[k][late, -1].mean())
            y = E[q][late, -1]
            rates.append(abs(np.polyfit(t[late], np.log(y), 1)[0]))
            shares.append(y.mean() / e0)
    m("pGsRate", f"10^{{{math.ceil(math.log10(max(rates)))}}}")
    rng("pGsShare", [100 * x for x in shares], "{:.1f}")

    # v20.1 (text-only revision; no new runs)
    # the conditions labeled by omega, with the run values and the viscosities
    oms = {"A": 0.050146652204348996, "B": 0.020309192357464756, "C": 0.01, "D": 0.03, "E": 0.014}
    assert all(any(abs(x["delta"] - d) < 1e-9 for x in P) for d in oms.values())
    for k, d in oms.items():
        m(f"pOm{k}", f"{2 - d:.3f}".rstrip("0") if k in "DE" else f"{2 - d:.2f}")
        m(f"pNu{k}", f"{1e3 * NU(d):.2f}")
    m("pOmAx", f"{2 - oms['A']:.7f}")
    m("pOmBx", f"{2 - oms['B']:.7f}")
    m("pOmCx", f"{2 - oms['C']:.7f}")
    # the fit in nu on 24 x 24 over all five viscosities, the 24 x 24 point at omega = 1.99 kept
    d5 = (0.01, 0.014, 0.0203, 0.03, 0.0501)
    y5 = [get("bf16", "24x24", d, ac) for d in d5]
    p, s, chi, dof = wfit([NU(d) for d in d5], [y["L"] for y in y5], [y["se"] for y in y5])
    m("pNuFive", pmf(p, s))
    m("pNuFiveChi", chi, "{:.1f}")
    m("pNuFiveDof", str(dof))
    m("pNuSpan", NU(oms["A"]) / NU(oms["C"]), "{:.1f}")
    # U k / (2 - omega) on 24 x 24 at omega = 1.986 and on 38 x 38 at 1.99 (2.09 on 24 x 24 at 1.99 is \vqUkd)
    m("pUkdE", 0.08 * 2 * math.pi / 24 / 0.014)
    m("pUkdC", 0.08 * 2 * math.pi / 38 / 0.01)
    # the values at omega = 1.99 with the flow across over both lattices
    c24, m24 = get("bf16", "24x24", 0.01, ac), get("bf16", "24x24", 0.01, ac, scheme="mix")
    rng("pLossCr", [c24["L"], c38["L"]], "{:.1f}")
    rng("pMixCr", [m24["L"] / c24["L"], m38["L"] / c38["L"]])
    n6b = {r["arm"]: r for r in rj("v17.json")["N"]["N6"]}
    rng("pShareCr", [n6b[f"bf16 {n} 0.01 across"]["share"] for n in (24, 38)])
    rng("pRatCr", [n6b[f"bf16 {n} 0.01 across"]["rm"] for n in (24, 38)], "{:.1f}")
    # the budget: the three fully 16-bit checks (ratio range) and the per-replica correlation
    f16 = [y for y in V["M"] if not y["mix"]]
    assert len(f16) == 3
    rng("pPLr", [y["ratio"] for y in f16])
    rng("pCorr", [y["corr"] for y in f16])
    # FP16 on 38 x 38 at 1.98 across: the BF16 value scaled to first order and to the order over BF16 and finer
    b38 = get("bf16", "38x38", 0.0203, ac)["L"]
    p8 = wfit([2.0**-b for b in (8, 9, 10)], [pts[b]["L"] for b in (8, 9, 10)], [pts[b]["se"] for b in (8, 9, 10)])[0]
    m("pFpFirst", b38 * 2.0**-3, "{:.2f}")
    m("pFpSub", b38 * 2.0 ** (-3 * p8), "{:.3f}")
    m("pEpsSubV", p8)
    # block S: the share of the wave mode in the late seed-only energy
    rng("pWaveLate", [x["wave_mode_late_share"] for x in V["S"]])
    out = ["% generated by paper/scripts/v20_numbers.py; do not edit"]
    out += [f"\\newcommand{{\\v{k}}}{{{val}}}" for k, val in M.items()]
    with open(os.path.join(ROOT, "paper", "v20_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    json.dump(M, open(os.path.join(ROOT, "paper", "data", "v20_numbers.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for k, val in M.items():
        print("\\v" + k, val)


if __name__ == "__main__":
    main()
