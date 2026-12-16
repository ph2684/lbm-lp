"""Check the macros that the numbers scripts write as literals against the runs they describe, and recompute \\vwCf.

    uv run python artifact/checks.py [--out artifact/out]     # reads results/ of this tree; exit 1 on a failure

These values are inputs of the design, not outputs of a run (artifact/README.md, "Exceptions").  Each check reads the
committed or rerun records of this tree and asserts that the literal printed in the paper is the parameter the runs
used.  \\vwCf = 0.43 is the field-error constant fixed in notes/v15.1-prereg.md (A5) from the corrected BF16 38 x 38
rest condition of v14; it is recomputed here and must round, as the paper prints it, to 0.43.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
NU = lambda om: (1 / om - 0.5) / 3  # noqa: E731


def recs(name):
    with gzip.open(os.path.join(RES, name), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def sp(r):
    return r.get("spec", r)


def macro(v, name):
    t = open(os.path.join(ROOT, "paper", f"{v}_numbers.tex"), encoding="utf-8").read()
    return dict(re.findall(r"\\newcommand\{\\(v[a-z][A-Za-z]+)\}\{(.*)\}", t))[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args()
    res = {}

    def check(name, ok, detail):
        res[name] = {"pass": bool(ok), "detail": detail}
        print(f"{'pass' if ok else 'FAIL'}  {name:12s} {detail}")

    m15 = recs("v15_1_mass.jsonl.gz")
    mb = [sp(r) for r in m15 if sp(r)["blk"] == "B"]  # N x N at 2 - omega = 0.0203 (the lattices of Sec. IV)
    ns = sorted({s["ny"] for s in mb})
    check("vyNb", macro("v14", "vyNb") == "24" and 24 in ns, f"\\vyNb={macro('v14', 'vyNb')}; N of v15_1_mass B: {ns}")
    check("vyNa", macro("v14", "vyNa") == "38" and 38 in ns, f"\\vyNa={macro('v14', 'vyNa')}; N of v15_1_mass B: {ns}")
    r15 = [sp(r) for r in recs("v15_1_runs.jsonl.gz")]
    us = sorted({s["U"] for s in r15})
    check("vyUo", float(macro("v14", "vyUo")) == 0.08 and 0.08 in us, f"\\vyUo={macro('v14', 'vyUo')}; U of v15_1_runs: {us}")
    flows = sorted({abs(s.get("U0y") or 0) for s in r15} | {abs(s.get("U0x") or 0) for s in r15})
    check("vyFlowHi", float(macro("v14", "vyFlowHi")) == max(flows),
          f"\\vyFlowHi={macro('v14', 'vyFlowHi')}; mean flows of v15_1_runs: {flows}")
    v16 = [sp(r) for r in recs("v16_runs.jsonl.gz")]
    reps = sorted({s["reps"] for s in v16 if s["blk"] == "L" and s["nx"] == 1})
    check("vuReps", reps == [int(macro("v16", "vuReps"))], f"\\vuReps={macro('v16', 'vuReps')}; reps of v16 L (1 x N): {reps}")
    wn = sorted({s["ny"] for s in v16 if s["blk"] == "W"})
    check("vuWn", wn == [int(macro("v16", "vuWn"))], f"\\vuWn={macro('v16', 'vuWn')}; N of v16 W: {wn}")
    import v11_controls as vc
    check("vxUcoll", float(macro("v13", "vxUcoll")) == vc.U_DEF,
          f"\\vxUcoll={macro('v13', 'vxUcoll')}; U of the one-step momentum design (v11_controls.U_DEF): {vc.U_DEF}")
    oms = sorted({float(k.split("|")[1]) for k in json.load(open(os.path.join(RES, "sr_law_wp2.json")))["T6"]["by_omega"]})
    check("vxomtop", float(macro("v13", "vxomtop")) == max(oms), f"\\vxomtop={macro('v13', 'vxomtop')}; omega of WP2: {oms}")
    k1r = [r for r in recs("v11_runs.jsonl.gz") if r.get("test") == "K1" and r["block"] == "K1r"]
    om_std = sorted({round(r["om"], 4) for r in k1r if r["coll"] == "std"})
    om_proj = sorted({round(r["om"], 4) for r in k1r if r["coll"] == "proj"})
    check("vxtSom", macro("v13", "vxtSom") == f"{min(om_std):g}\\text{{--}}{max(om_std):g}",
          f"\\vxtSom={macro('v13', 'vxtSom')}; omega of the BGK RtN scan: {om_std}")
    check("vxtPom", float(macro("v13", "vxtPom")) == min(om_proj), f"\\vxtPom={macro('v13', 'vxtPom')}; proj: {om_proj}")
    hi = [float(x) for x in macro("v13", "vxtPomhi").split("\\text{ and }")]
    check("vxtPomhi", set(hi) <= set(om_proj) and min(hi) > min(om_proj), f"\\vxtPomhi={macro('v13', 'vxtPomhi')}; proj: {om_proj}")
    eps = 2.0**-8
    rule = float(macro("v20", "vpChiRule"))
    exact = sorted({r["delta"] for r in json.load(open(os.path.join(RES, "v20_inventory.json")))["pooled"]})
    om_lab = {k: float(macro("v20", f"vpOm{k}x")) for k in "ABC"}
    dex = {k: min(exact, key=lambda d: abs(d - (2 - v))) for k, v in om_lab.items()}
    check("vpOm", all(abs(dex[k] - (2 - v)) < 5e-8 for k, v in om_lab.items()),
          f"\\vpOm*x={om_lab}; 2 - omega of the pooled records: {[round(d, 9) for d in exact]}")
    chi = {k: NU(2 - dex[k]) * 4 * math.pi**2 / (eps * n * n) for k, n in (("A", 38), ("B", 24))}
    check("vpChiRule", all(abs(x - rule) < 1e-6 * rule for x in chi.values()),
          f"\\vpChiRule={rule}; chi in BF16 of omega A on 1 x 38 and B on 1 x 24: {chi}")
    row = [x for x in json.load(open(os.path.join(RES, "v19.json")))["rows"]
           if (x["prec"], x["N"], x["delta"], x["flow"]) == ("bf16", 24, 0.01, "rest")][0]
    check("vqUkd", macro("v19", "vqUkd") == f"{row['ukd']:.2f}", f"\\vqUkd={macro('v19', 'vqUkd')}; v19 record ukd: {row['ukd']:.4f}")
    # \vwCf: e_field / (eps nu^(-1/2)) at the corrected BF16 38 x 38 rest condition of v14 (block Vb)
    V = [x for x in json.load(open(os.path.join(RES, "v14V.json")))["rows"]
         if x["part"] == "b" and x["corr"] and x["flow"] == [0.0, 0.0]]
    c = {(x["prec"], x["N"]): x["erel"] / ({"bf16": 2.0**-8, "fp16": 2.0**-11}[x["prec"]] * NU(x["om"]) ** -0.5) for x in V}
    cf = c[("bf16", 38)]
    check("vwCf", f"{cf:.2f}" == macro("v15_1", "vwCf"),
          f"\\vwCf={macro('v15_1', 'vwCf')}; recomputed {cf:.4f} (FP16 38: {c[('fp16', 38)]:.4f}, BF16 24: {c[('bf16', 24)]:.4f})")
    os.makedirs(os.path.join(a.out, "compare"), exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "compare", "checks.json"), "w", encoding="utf-8"), indent=1)
    sys.exit(0 if all(x["pass"] for x in res.values()) else 1)


if __name__ == "__main__":
    main()
