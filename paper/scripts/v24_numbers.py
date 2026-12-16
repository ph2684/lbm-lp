"""v24: the numbers of the text in the standard quantities (notes/v24-design.md, sections 11 and 12), read after
paper/v22_numbers.tex.

    uv run --no-project --with numpy --with scipy python paper/scripts/v24_numbers.py
        -> paper/v24_numbers.tex, paper/data/v24_numbers.json

Three kinds of macros.
- Regenerated under their v22 names, because their definition changes: the mean loss becomes the mean viscosity
  error <dnu>, dnu = -ln(1 + a) per replica at one decay time, and the scatter of the amplitude becomes the scatter of
  dnu.  The blocks of paper/scripts/v21_numbers.py run unchanged on the rows of paper/scripts/v22_numbers.py, with the
  loss, the modulus loss, the budget row and the final amplitude of v16_analysis replaced by their dnu forms.
- New on 1 x N nodes: the scatter of dnu against N (exponents, the lattice size where it reaches k^2/12, predicted and
  fitted, as v16_analysis.block_L did for the mode error) and its ratio of the fully 16-bit to the mixed-precision
  scheme.
- New on N x N nodes (prefix vb): the relative L2 error of the velocity of the fully 16-bit scheme, its ratio to the
  baseline (BGK in FP32 with the FP16C store of Lehmann et al., v24) and to the mixed-precision scheme, the mean
  viscosity and phase errors, from scripts/v24_posthoc.compute (results/v24_posthoc.md).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import v21_numbers as V  # noqa: E402
import v22_numbers as V22  # noqa: E402
import v22_pool as P  # noqa: E402
import v16_analysis as L16  # noqa: E402
import v20_analysis as V20  # noqa: E402

A = V.A
STAT = {}
# v22 names whose value is regenerated in the dnu form (all cited by the v24 text)
REGEN = ("vpMixN vpMixMax vpMixMed vpEps vqFpOrder vpPLs vpPLm vqLz vuLsd vuLth vuLnu vwSdTol").split()
# v21 names retaken on the set of Fig. 1 (steps from lambda t = 0.6), no longer pooled with the start (v24.1.55-56)
STEPS = ("vuWbgkD vuWbgkM vuWbgkK vuWtrtD vuWtrtM vuWtrtK vuWin vuWinc vuWctlLate").split()
PAIRS = (("Dy", "floor_y"), ("Dx", "floor_x"), ("Dm", "floor_m"), ("kappa", "kappa_floor"))


def dnu(v):
    return -np.log1p(np.asarray(v, float))


def stat_dnu(v):
    """v17_analysis.stat with dnu: L = 100 <dnu> in percent, its s.e., z and sd."""
    x = dnu(v)
    x = x[np.isfinite(x)]
    n = x.size
    L, sd = float(100 * x.mean()), float(100 * x.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": int(n), "L": L, "se": se, "z": L / se if se else 0.0, "sd": sd}


def loss_dnu(r):
    d = stat_dnu(A.arr(r["dA"][-1]))
    return {"L": d["L"], "se": d["se"], "z": d["z"]}


def patch():
    """The loss, the modulus loss, the budget row and the final amplitude in their dnu forms."""
    V.loss = loss_dnu
    V.lmod = lambda r: stat_dnu(A.arr(r["dA"][-1]))
    orig = V20.mrow

    def mrow(r):
        d = orig(r)
        s = stat_dnu(A.arr(r["dA"][-1]))
        d["L"], d["se"], d["z"] = s["L"], s["se"], s["z"]
        d["ratio"] = d["P"] / d["L"]
        d["rse"] = abs(d["ratio"]) * math.hypot(d["pse"] / d["P"], d["se"] / d["L"])
        return d
    V20.mrow = mrow

    def final(r):
        th = np.unwrap(np.array(r["theta"], float), axis=0)
        return th[-1], dnu(np.array(r["dA"], float)[-1])
    L16.final = final


def fmt2(x):
    """Two decimals from 0.095 up, two significant digits below (as the text prints ratios)."""
    return f"{x:.2f}" if abs(x) >= 0.095 else V.sg(x, 2)


def rngs(xs, f="{:.2f}"):
    lo, hi = f.format(min(xs)), f.format(max(xs))
    return lo if lo == hi else lo + V.DASH + hi


def line(C):
    """1 x N, delta form, without a uniform flow (G3): the scatter of dnu of the fully 16-bit scheme with the
    correction, its exponent in N at 1.95, where its fit reaches k^2/12 (fitted and predicted from Eq. (sd) with the
    binade-average store floor), and its ratio to the mixed-precision scheme."""
    g3 = [r for r in C.rows if r["spec"]["blk"] == "G3" and not any(V.flow(r["spec"]))]
    out = {}
    L16.block_L([dict(r, spec=dict(r["spec"], blk="L")) for r in g3], out, [])  # final() patched: sd_a of dnu
    rows = out["L"]["rows"]
    at = lambda d: abs(d["om"] - V.OA) < 1e-3  # noqa: E731
    c16 = [d for d in rows if d["arm"] == "16-bit corr"]
    res = {}
    for prec, k in (("bf16", "B"), ("fp16", "H")):
        sel = sorted((d for d in c16 if d["prec"] == prec and at(d)), key=lambda d: d["N"])
        p, c = L16.fit_p([d["N"] for d in sel], [d["sd_a"] for d in sel])
        ns = ((4 * math.pi**2 / 12) / c) ** (1 / (p + 2))
        nu = L16.nu_of(V.OA)
        ns_pred = None
        prev = None
        for n in range(4, 400):
            g = math.log(L16.EPS[prec] * math.sqrt(L16.kappa_mean(prec, n, 0.08) * n / (4 * math.pi**2 * nu))
                         / (math.pi**2 / 3 / n**2))
            if prev is not None and prev[1] < 0 <= g:
                ns_pred = prev[0] + (n - prev[0]) * (-prev[1]) / (g - prev[1])
                break
            prev = (n, g)
        res[prec] = {"p": p, "Nstar": ns, "Nstar_pred": ns_pred, "N": [d["N"] for d in sel],
                     "sd": [d["sd_a"] for d in sel]}
        V.m(f"vbLp{k}", p)
        V.m(f"vbLns{k}", ns, "{:.0f}")
    V.m("vbNsPred", f"{res['bf16']['Nstar_pred']:.0f}" + V.AND + f"{res['fp16']['Nstar_pred']:.0f}")
    pairs = []
    for d in c16:
        mx = [e for e in rows if e["arm"] == "mixed" and e["prec"] == d["prec"] and e["N"] == d["N"]
              and abs(e["om"] - d["om"]) < 1e-6]
        if mx:
            pairs.append((at(d), d["sd_a"] / mx[0]["sd_a"]))
    a = [x for o, x in pairs if o]
    assert len(a) == 10 and len(pairs) == 18, (len(a), len(pairs))
    V.m("vbLmix", float(np.exp(np.mean(np.log(a)))))
    V.rng("vbLmixr", [x for _, x in pairs])
    return res


def lz(C):
    """\\vqLz in the dnu form: the largest |z| of the mean viscosity error over the 1 x 24 arms (G4)."""
    g4 = {}
    for r in C.rows:
        s = r["spec"]
        if s["blk"] == "G4":
            g4.setdefault((round(s["om"], 4), V.flow(s), bool(s.get("arith"))), []).append(r)
    assert len(g4) == 12, len(g4)
    V.m("vqLz", max(abs(stat_dnu(np.concatenate([A.arr(r["dA"][-1]) for r in rs]))["z"]) for rs in g4.values()),
        "{:.1f}")


def sd_tol(C):
    """\\vwSdTol in the dnu form: the scatter of dnu of the fully 16-bit scheme at 1.95 without a uniform flow on
    N x N nodes (pooled cells) over Eq. (sd) with kappa = 3 gamma / 8."""
    x = []
    for prec in ("bf16", "fp16"):
        for n in V.NLIST:
            a = C.arm(C.find("G1", prec, n, n, V.OA, V.REST, **V.CORR))
            s = stat_dnu(a.dA)["sd"] / 100
            x.append(s / (V.EPS[prec] * math.sqrt(V.KAP_ST / (4 * math.pi**2 * a.nu))))
    V.rng("vwSdTol", x)


def steps_late():
    """The single steps over their store floors (G15) on the set that Fig. 1 plots, the steps from the state at
    lambda t = 0.6 (v21_numbers.stage3_steps pools them with those from the start): BGK and TRT at omega >= 1.9, and
    the delta form and the mixed-precision scheme at every omega, over the four totals and kappa."""
    late = [d for d in V.s3()["G15"]["rows"] if d["blk"] == "G15" and d["lamt"] == 0.6]
    for arm, k in (("proj/bgk", "in"), ("mixed proj/bgk", "ctl")):
        sel = [d for d in late if d["arm"] == arm]
        assert len(sel) == 10, (arm, len(sel))  # two formats at five omega
        q = [d[a] / d[b] for d in sel for a, b in PAIRS]
        if k == "in":
            V.m("vuWin", f"{sum(0.9 <= x <= 1.1 for x in q)}\\text{{ of }}{len(q)}")
            V.rng("vuWinc", q)
        else:
            V.rng("vuWctlLate", q)
        STAT[f"steps_{k}"] = [min(q), max(q), len(sel)]
    rows = [d for d in late if d["om"] >= 1.9]
    for arm, k in (("std/bgk", "bgk"), ("std/l4w", "trt")):
        sel = [d for d in rows if d["arm"] == arm]
        assert len(sel) == 8, (arm, len(sel))  # two formats at four omega
        f = "{:.0f}" if k == "bgk" else "{:.1f}"
        V.rng(f"vuW{k}D", [d["Dy"] / d["floor_y"] for d in sel], f)
        V.rng(f"vuW{k}M", [d["Dm"] / d["floor_m"] for d in sel], "{:.0f}")
        V.rng(f"vuW{k}K", [d["kappa"] / d["kappa_floor"] for d in sel], f)


def square(res):
    """The v24 comparison on N x N nodes (scripts/v24_posthoc.compute)."""
    a, b = res["a"], [r for r in res["b"] if r["prec"] == "fp16"]
    bf = [r for r in res["b"] if r["prec"] == "bf16"]
    rb = [r["fp16c_ratio"] for r in a]
    V.m("vbBaseLo", V.sg(min(x["r"] for x in rb), 1))
    V.m("vbBaseHi", f"{max(x['r'] for x in rb):.1f}")
    V.m("vbBaseLoB", fmt2(min(x["r"] for x in rb)))
    V.m("vbBaseHiB", fmt2(max(x["r"] for x in rb)))
    rm = [r["ratio_mix"]["r"] for r in b]
    V.m("vbMixLo", f"{min(rm):.1f}")
    V.m("vbMixHi", f"{max(rm):.1f}")
    V.m("vbMixR", rngs(rm))
    V.m("vbMixBf", rngs([r["ratio_mix"]["r"] for r in bf]))
    # the L2 error of the fully 16-bit scheme in percent, FP16, at 1.95 and 1.99
    for om, k in (("1.95", "A"), ("1.99", "C")):
        for fl, f in (("rest", "R"), ("across", "X")):
            xs = [100 * r["16"]["L2"] for r in a if r["om"] == om and r["flow"] == fl]
            V.m(f"vbLt{f}{k}", rngs(xs, "{:.2f}" if fl == "rest" and om == "1.95" else "{:.1f}"))
    # without a uniform flow: the range of the ratio, where the mean phase error of the baseline is not resolved
    rest = [r for r in a if r["flow"] == "rest"]
    assert len(rest) == 9, len(rest)
    zr = max(abs(r["fp16c"]["th_z"]) for r in rest)
    assert zr < 3, zr  # the paper's rule: a mean is resolved when |mean| / s.e. >= 3
    V.m("vbBaseRestLo", fmt2(min(r["fp16c_ratio"]["r"] for r in rest)))
    STAT["rest_theta_zmax"] = zr
    # the other two stores of Lehmann et al. (checks of the registration), over the same 19 conditions
    other = [r[st + "_ratio"]["r"] for r in a for st in ("fp16", "fp16s")]
    assert len(other) == 38, len(other)
    V.m("vbStoreLo", fmt2(min(other)))
    V.m("vbStoreHi", fmt2(max(other)))
    above = [r for r in a if r["fp16c_ratio"]["lo"] > 1]
    below = [r for r in a if r["fp16c_ratio"]["hi"] < 1]
    assert all(r["N"] <= 38 and r["om"] in ("1.95", "1.98") for r in above), above
    c = [r for r in a if r["om"] == "1.99"]
    assert all(r in below for r in c)
    V.m("vbAbove", str(len(above)))
    V.m("vbBelow", str(len(below)))
    V.m("vbNcond", str(len(a)))
    V.m("vbNcondC", str(len(c)))
    V.m("vbThBase", max(abs(r["fp16c"]["th"]) for r in a), "{:.1f}")
    zs = [abs(r["fp16c"]["dnu_z"]) for r in a]
    assert min(zs) >= 3, min(zs)  # the baseline's mean viscosity error is resolved at every condition
    V.m("vbDnuBase", f"{100 * min(r['fp16c']['dnu'] for r in a):.2f}")
    d16 = max(a, key=lambda r: abs(r["16"]["dnu"]))
    assert d16["om"] == "1.99" and d16["flow"] == "across", d16
    V.m("vbDnuMax", f"{100 * abs(d16['16']['dnu']):.2f}")
    assert max(abs(r["16"]["dnu_z"]) for r in a if r["om"] == "1.95") < 3
    # Table I: ratio of L2 errors, FP16 to the baseline (values in order of N), to the mixed-precision scheme (range)
    for om, k in (("1.95", "A"), ("1.98", "B"), ("1.99", "C")):
        for fl, f in (("rest", "R"), ("across", "X")):
            s = sorted((r for r in a if r["om"] == om and r["flow"] == fl), key=lambda r: r["N"])
            V.m(f"vbTB{f}{k}", ", ".join(fmt2(r["fp16c_ratio"]["r"]) for r in s))
            V.m(f"vbTF{f}{k}", rngs([r["ratio_mix"]["r"] for r in b if r["om"] == om and r["flow"] == fl]))
            V.m(f"vbTH{f}{k}", rngs([r["ratio_mix"]["r"] for r in bf if r["om"] == om and r["flow"] == fl]))
    cr = sorted((r for r in bf if r["om"] == "1.99" and r["flow"] == "across"), key=lambda r: r["N"])
    assert all(x["16"]["dnu"] < y["16"]["dnu"] for x, y in zip(cr, cr[1:]))
    V.m("vbDnuBfC", f"{100 * cr[-1]['16']['dnu']:.1f}")
    V.m("vbDnuBfCm", f"{100 * cr[-1]['mix']['dnu']:.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(ROOT, "paper", "data", "v22_numbers.json"), encoding="utf-8") as fh:
        old = json.load(fh)["values"]
    patch()
    rows, _ = P.pooled_rows()
    C = V22.run_blocks(sorted(rows, key=lambda r: r["key"]))
    for k in REGEN + STEPS:
        assert k in V.M, k
    for k in ("vqLz", "vwSdTol") + tuple(STEPS):
        del V.M[k]
    steps_late()
    lz(C)
    sd_tol(C)
    line_res = line(C)
    import v24_posthoc as PH
    square(PH.compute())
    new = [k for k in V.M if k.startswith("vb")]
    keep = {k: V.M[k] for k in REGEN + STEPS + new}
    head = ("% generated by paper/scripts/v24_numbers.py; do not edit.\n"
            "% Read after v22_numbers.tex: the standard quantities of notes/v24-design.md (sections 11, 12).\n")
    out = [head]
    for k in sorted(keep):
        out.append((f"\\providecommand{{\\{k}}}{{}}" if k in new else "") + f"\\renewcommand{{\\{k}}}{{{keep[k]}}}\n")
    with open(os.path.join(ROOT, "paper", "v24_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(out))
    with open(os.path.join(ROOT, "paper", "data", "v24_numbers.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"values": keep, "regenerated_from": {k: old.get(k) for k in REGEN + STEPS}, "line": line_res, "checks": STAT}, fh,
                  indent=1, ensure_ascii=False)
    for k in sorted(keep):
        print(f"{k:12s} {keep[k]:28s}" + (f" (v22: {old.get(k)})" if k in REGEN + STEPS else ""))


if __name__ == "__main__":
    main()
