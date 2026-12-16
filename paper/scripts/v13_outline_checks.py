"""Read-only recomputation of the numbers that carry v13 claims (paper/v13-outline.md, v13-claims.md,
v13-response.md), from committed records only.  Writes paper/data/v13_outline_checks.md.

    uv run --no-project python paper/scripts/v13_outline_checks.py
"""
import json
import math
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results"
OUT = Path(__file__).resolve().parents[1] / "data" / "v13_outline_checks.md"
L = []


def J(name):
    return json.load(open(R / name))


def rng(xs, f="{:.3g}"):
    return f"{f.format(min(xs))}–{f.format(max(xs))}"


def nu(om):
    return (1 / om - 0.5) / 3


# 1. The common factor 1/chi against the growth of kappa (omega 1 -> 1.98)
L += ["## 1. 1/chi against kappa between omega = 1 and 1.98", ""]
L.append(f"chi ∝ nu at a fixed lattice: nu(1)/nu(1.98) = {nu(1.0) / nu(1.98):.1f}; nu(1)/nu(1.9) = {nu(1.0) / nu(1.9):.1f}")
k1 = J("v11_K1.json")
for coll in ("std", "proj", "mrt"):
    for prec in ("fp16", "bf16"):
        ks = {}
        for x in k1["sr"]:
            if x["block"] == "K1c" and x["coll"] == coll and x["prec"] == prec and x["om_m"] is None:
                ks.setdefault(x["om"], []).append(np.mean(x["kappa_pred"]))
        k_1, k_198 = np.mean(ks[1.0]), np.mean(ks[1.98])
        L.append(f"- sampled kappa {coll} {prec}: {k_1:.2f} (omega 1) -> {k_198:.2f} (1.98), x{k_198 / k_1:.2f}; "
                 f"Var(beta) at fixed lattice x{k_198 / k_1 * nu(1.0) / nu(1.98):.0f}")
mom = J("v12_momentum.json")["rows"]
for prec in ("fp16", "bf16"):
    for coll in ("std", "mrt", "proj"):
        v = {x["om"]: x["rms_dJ"] for x in mom if x["prec"] == prec and x["coll"] == coll}
        L.append(f"- rms dJ {coll} {prec}: {rng(list(v.values()))} eps over omega {min(v)}–{max(v)}; "
                 f"omega 1: {v[1.0]:.2f}, 1.98: {v[1.98]:.2f}")
rz = J("v12_rz_twosum.json")["rows"]
c = {(x["prec"], x["coll"], x["om"]): x["c_v12"] for x in rz if x["block"] in ("K1z32", "K1z16")}
L.append(f"- RZ fp32 std c(1.9)/c(1.0) = {c[('fp32', 'std', 1.9)] / c[('fp32', 'std', 1.0)]:.2f} "
         f"(c = {c[('fp32', 'std', 1.0)]:.2f} -> {c[('fp32', 'std', 1.9)]:.2f}); nu(1)/nu(1.9) = {nu(1) / nu(1.9):.0f}")
L.append(f"- RZ fp32 std/proj at omega 1.0: {c[('fp32', 'std', 1.0)] / c[('fp32', 'proj', 1.0)]:.1f}, "
         f"at 1.9: {c[('fp32', 'std', 1.9)] / c[('fp32', 'proj', 1.9)]:.1f}")
mrt_rz = [x["c"] for x in k1["rz"] if x["coll"] == "mrt"]
L.append(f"- moment-space collision (v11 K1, 'mrt'): RZ c {rng(mrt_rz)}; sampled kappa "
         + rng([np.mean(x["kappa_pred"]) for x in k1["sr"] if x["block"] == "K1c" and x["coll"] == "mrt"
                and x["om_m"] is None]))
L.append("")

# 2. Write-back classes at omega >= 1.9 (v13 M1-M4)
L += ["## 2. Standard BGK against the increment collisions and TRT at Lambda = 1/4, omega >= 1.9", ""]
pred = J("v13_pred.json")
kap = {}
for x in pred:
    if x.get("kind") == "sr" and x["om"] >= 1.89:
        kap[(x["prec"], x["n"], x["om"], x["chi_t"], f"{x['coll']}/{x['rates']}")] = np.mean(x["kappa"])
ratios = {}
for key, v in kap.items():
    s = kap.get(key[:4] + ("std/bgk",))
    if s and key[4] != "std/bgk":
        ratios.setdefault(key[4], []).append(s / v)
for k, v in sorted(ratios.items()):
    L.append(f"- sampled kappa std/bgk over {k}: {rng(v, '{:.0f}')} ({len(v)} points)")
p4 = J("v13.json")["M3"]["P4"]
for k in ("std", "proj", "imx", "irb"):
    a, b = p4[k]["kappa_eff_ratio_range"]
    L.append(f"- run-level kappa_eff std/bgk over {k}/l4: {1 / b:.0f}–{1 / a:.0f}")
m4 = J("v13.json")["M4"]["rows"]
cs = {(x["prec"], x["om"], x["coll"], x["rates"]): x["c"] for x in m4}
for k in ("proj/bgk", "imx/bgk", "irb/bgk", "std/l4"):
    co, ra = k.split("/")
    v = [cs[(p, o, "std", "bgk")] / cs[(p, o, co, ra)] for (p, o, cc, rr) in cs if cc == co and rr == ra and o >= 1.89]
    L.append(f"- RZ c std/bgk over {k}, omega >= 1.9: {rng(v, '{:.1f}')}")
L.append("")

# 3. The corner where the SR variance law fails (registered WP2 design), by format and amplitude
L += ["## 3. WP2 corner (omega >= 1.7, chi <= 0.1) by format and amplitude", ""]
pts = J("sr_law_wp2.json")["points"]
for prec in ("fp16", "bf16"):
    for r in (2.56, 20.48):
        q = [p for p in pts if p["prec"] == prec and abs(p["r"] - r) < 1e-6 and p["omega"] >= 1.69 and p["chi0"] <= 0.1001]
        ratio = [p["sd"] / p["sd_pred"] for p in q]
        inb = sum(0.8 <= x <= 1.25 for x in ratio)
        eps = 2 ** -11 if prec == "fp16" else 2 ** -8
        L.append(f"- {prec} U/eps = {r} (U = {r * eps:.3g}): {inb}/{len(q)} in band, gm {math.exp(np.mean(np.log(ratio))):.2f}, "
                 f"mean beta {rng([p['mean'] for p in q])}")
amps = sorted({(p["prec"], p["r"]) for p in pts})
L.append("- amplitudes of the 196 points: " + ", ".join(
    f"{p} U = {r * (2 ** -11 if p == 'fp16' else 2 ** -8):.3g} ({sum(1 for x in pts if x['prec'] == p and x['r'] == r)})"
    for p, r in amps))
L.append("")

# 4. Phase diffusion: out-of-sample test and the square lattices
L += ["## 4. Phase diffusion", ""]
d = J("v13d.json")["T3"]
L.append(f"- T3 out of sample: {d['3_pass'][0]}/{d['3_pass'][1]} counted pairs within 1.5x; gm {d['ratio_gm']:.2f}, range {rng(d['ratio_range'], '{:.2f}')}")
I = 0.25 - math.exp(-2) / 4
A = J("v13c.json")["A"]
L.append(f"- walk model on a square lattice: theta = sqrt(d I) eps Re / (36 (2 pi)^2 sqrt(nu)), I = {I:.4f}; "
         f"coefficient for d = 6.5 (store floor): {math.sqrt(6.5 * I) / (36 * 4 * math.pi ** 2):.3g}")
for x in A:
    if x["rounding"] == "sr" and x["nx"] == x["ny"]:
        eps = 2 ** -11 if x["prec"] == "fp16" else 2 ** -8
        n_ = nu(x["om"])
        re = x["U"] * x["ny"] / n_
        th_floor = math.sqrt(6.5 * I) * eps * re / (36 * 4 * math.pi ** 2 * math.sqrt(n_))
        rel = math.sqrt(x["Etot_rel"])
        L.append(f"- {x['prec']} {x['ny']}x{x['ny']} omega {x['om']:.2f} U {x['U']} Re {re:.0f} {x['coll']}: "
                 f"theta {x['theta_rms']:.3f} (floor model {th_floor:.3f}, ratio {x['theta_rms'] / th_floor:.2f}); "
                 f"Y {x['Y_rms']:.2f} spacings; E_ph/E {x['Eph']:.2f}; rms error / amplitude {rel:.3f}; "
                 f"z(sin-mod) {x['excess_z']:.1f}")
L.append("")

OUT.write_text("# v13 outline: numbers recomputed from committed records\n\n"
               "Generated by `paper/scripts/v13_outline_checks.py` (read-only).\n\n" + "\n".join(L) + "\n",
               encoding="utf-8")
print("\n".join(L))
