"""v23: the registered analysis of notes/v23-design.md, on the records of scripts/v23_runs.py.

    uv run --no-project --with numpy --with scipy python scripts/v23_analysis.py          # -> results/v23.json, .md
    uv run --no-project --with numpy --with scipy python scripts/v23_analysis.py --rec <jsonl> --smoke  # counts only
    uv run --no-project --with numpy --with scipy python scripts/v23_analysis.py --context  # the earlier omegas only

Per condition (format, N, flow) the replicas of all runs are concatenated (replica-equal weighting); e_mode and e_field
by ``v15_1_analysis.Arm`` (bootstrap s.e. over replicas, a generator per arm seeded by the crc32 of its label);
x = ln(e_16 / e_mix) with s = hypot of the two s.e. (``A.ratio``).  Run-level check per error: batch means over the
runs of 32 (f as v22 check E); s is multiplied by f if f > 1.25 and the lower end of its 95 % interval > 1.  Pooled
per format and error: the random-effects centre and 95 % interval of ``re_pool`` over the 6 conditions.  Verdicts
with the margin M (registration section 5); outcome A, B, C or the exit (section 6).  Context (descriptive only):
the same estimators on the v21b G1 records at 1.95, 1.98 and 1.99 (at 1.95 at rest with the v22 and v22b replicas).
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import zlib

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, HERE)

import v15_1_analysis as A  # noqa: E402
from v15_2_analysis import re_pool  # noqa: E402
from v22_pool import merge  # noqa: E402

OM = 1.9
M = 1.15  # the margin (approved 2026-12-10)
NS = (24, 38, 66)
FMTS = ("fp16", "bf16")
FLOWS = {(0.0, 0.0): "rest", (0.0, 0.08): "across"}
ERRS = ("mode", "field")
Z = 1.96
CONTEXT = (("v21b_runs.jsonl.gz", ("G1",)), ("v22_runs.jsonl.gz", ("V22",)), ("v22b_runs.jsonl.gz", ("V22B",)))
OLD = (1.9498533478, 1.9796908, 1.99)


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def target(s, om, blks):
    """A corrected SR pair arm of the v21b G1 configuration on N x N at omega, at rest or with the flow across."""
    return (s["blk"] in blks and abs(s["om"] - om) < 1e-6 and s["nx"] == s["ny"] and s["ny"] in NS
            and (s.get("U0x", 0.0), s.get("U0y", 0.0)) in FLOWS and s.get("qcorr") == 1 and s.get("qmass") == 1
            and s.get("qround") == "sr" and s["drv"] == "run" and s["coll"] == "proj" and s["rates"] == "bgk"
            and s["rounding"] == "sr" and s["U"] == 0.08)


def cells(rows, om, blks):
    """{(prec, N, flow): {"16": [records], "mix": [records]}}, records in the order (block, chunk, key)."""
    out = {}
    for r in sorted(rows, key=lambda r: (r["spec"]["blk"] != "G1", r["spec"]["blk"], r["spec"].get("chunk", 0),
                                         r["key"])):
        s = r["spec"]
        if target(s, om, blks):
            c = (s["prec"], s["ny"], FLOWS[(s.get("U0x", 0.0), s.get("U0y", 0.0))])
            out.setdefault(c, {"16": [], "mix": []})["mix" if s.get("arith") else "16"].append(r)
    return out


def arm(recs, label):
    A.RNG = np.random.default_rng(zlib.crc32(label.encode()))
    r = merge(recs, label, recs[0]["spec"]) if len(recs) > 1 else recs[0]
    return A.Arm(r)


def condition(c, d, tag):
    prec, n, flow = c
    lab = f"{tag}|{prec}|{n}|{flow}"
    a, m = arm(d["16"], lab + "|16"), arm(d["mix"], lab + "|mix")
    reps = {k: sum(r["spec"]["reps"] for r in d[k]) for k in ("16", "mix")}
    bad = [f"{k}: {why}" for k, x in (("16", a), ("mix", m)) for why, ok in
           (("incomplete record", x.full), ("non-finite replica", x.n == reps[k] and not x.nf),
            ("non-finite statistic", all(math.isfinite(v) for v in (x.e_mode, x.e_field, x.se_mode, x.se_field))))
           if not ok]
    etr = math.pi**2 / 3 / n**2
    out = {"prec": prec, "N": n, "flow": flow, "reps": reps["16"], "runs": len(d["16"]), "bad": bad,
           "Re": 0.08 * n / A.nu_of(a.om), "e16_mode/etr": a.e_mode / etr, "emix_mode/etr": m.e_mode / etr,
           "e16_field/etr": a.e_field / etr, "emix_field/etr": m.e_field / etr}
    for q in ERRS:
        x, s = A.ratio(a, m, q)
        out[q] = {"x": x, "s": s, "r": math.exp(x), "lo": math.exp(x - Z * s), "hi": math.exp(x + Z * s)}
    # batch means over runs (pairs share the start: the k-th 16-bit record goes with the k-th mixed record)
    if len(d["16"]) > 1 and not bad and len({r["spec"]["reps"] for r in d["16"] + d["mix"]}) == 1:
        assert [r["spec"].get("chunk") for r in d["16"]] == [r["spec"].get("chunk") for r in d["mix"]]
        per = [(arm([r16], f"{lab}|k{i}|16"), arm([rmx], f"{lab}|k{i}|mix"))
               for i, (r16, rmx) in enumerate(zip(d["16"], d["mix"]))]
        for q in ERRS:
            xs = np.array([A.ratio(p, pm, q)[0] for p, pm in per])
            out[q]["sK"] = float(xs.std(ddof=1) / math.sqrt(len(xs)))
            out[q]["x_runs"] = xs.tolist()
    return out


def run_check(conds, q):
    """f^2 = sum (K - 1) (s_K / s)^2 / sum (K - 1) over conditions with K > 1 runs, as v22 check E."""
    num = dof = 0.0
    for c in conds:
        if "sK" in c[q]:
            num += (c["runs"] - 1) * (c[q]["sK"] / c[q]["s"]) ** 2
            dof += c["runs"] - 1
    if not dof:
        return {"f": float("nan"), "lo": float("nan"), "hi": float("nan"), "dof": 0, "used": 1.0}
    f2 = num / dof
    lo, hi = math.sqrt(f2 * dof / stats.chi2.ppf(0.975, dof)), math.sqrt(f2 * dof / stats.chi2.ppf(0.025, dof))
    f = math.sqrt(f2)
    return {"f": f, "lo": lo, "hi": hi, "dof": int(dof), "used": f if (f > 1.25 and lo > 1.0) else 1.0}


def verdict(conds, q, fu):
    """The rule of registration section 5 for one format and one error."""
    lr = [(c[q]["x"], fu * c[q]["s"]) for c in conds]
    p = re_pool(lr)
    r, L, U = p["re"]
    above = [f"{c['N']} {c['flow']}" for c, (x, s) in zip(conds, lr) if math.exp(x - Z * s) > M]
    if L > M or above:
        v = "departs"
    elif 1 / M < L and U < M:
        v = "equivalent"
    elif U < 1 / M:
        v = "below 1/m (not equivalent)"
    else:
        v = "inconclusive"
    return {"verdict": v, "r": r, "lo": L, "hi": U, "Q": p["Q"], "df": p["df"], "above_m": above, "f_used": fu}


def judge(C, tag, full=True):
    conds = {c: condition(c, d, tag) for c, d in sorted(C.items())}
    bad = {f"{c[0]} {c[1]} {c[2]}": x["bad"] for c, x in conds.items() if x["bad"]}
    missing = [f"{p} {n} {fl}" for p in FMTS for n in NS for fl in FLOWS.values() if (p, n, fl) not in conds]
    good = [x for x in conds.values() if not x["bad"]]
    F = {q: run_check(good, q) for q in ERRS}
    V = {}
    for p in FMTS:
        sel = [x for x in good if x["prec"] == p]
        if sel:
            V[p] = {q: verdict(sel, q, F[q]["used"]) for q in ERRS}
    out = {"conditions": list(conds.values()), "f": F, "verdicts": V, "bad": bad, "missing": missing}
    if full:
        if bad or missing:
            out["outcome"] = "exit"
            out["why"] = "non-finite or incomplete cell" if bad else "missing cells"
        else:
            hold = {q: all(V[p][q]["verdict"] == "equivalent" for p in FMTS) for q in ERRS}
            out["holds"] = hold
            out["outcome"] = "A" if hold["mode"] and hold["field"] else "B" if hold["mode"] else "C"
            out["why"] = {"A": "holds in both errors", "B": "holds in the mode error only",
                          "C": "does not hold in the mode error"}[out["outcome"]]
    return out


def context():
    rows = [r for f, _ in CONTEXT if os.path.exists(os.path.join(RES, f)) for r in load(os.path.join(RES, f))]
    blks = tuple(b for _, bs in CONTEXT for b in bs)
    out = {}
    for om in OLD:
        C = cells(rows, om, blks if abs(om - OLD[0]) < 1e-6 else ("G1",))
        C = {c: d for c, d in C.items() if d["16"] and d["mix"]}
        out[f"{om:.4f}"] = judge(C, f"v23ctx|{om:.4f}", full=False)
    return out


def fmt(x):
    return f"{x['r']:.3f} ({x['lo']:.3f}-{x['hi']:.3f})"


def table(res):
    L = ["| format | N | flow | replicas (runs) | Re | e16/e_tr mode | emix/e_tr mode | r_m (95 %) | r_f (95 %) | "
         "s_K/s mode, field | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["conditions"]:
        sk = ", ".join(f"{c[q]['sK'] / c[q]['s']:.2f}" if "sK" in c[q] else "–" for q in ERRS)
        L.append(f"| {c['prec'].upper()} | {c['N']} | {c['flow']} | {c['reps']} ({c['runs']}) | {c['Re']:.0f} | "
                 f"{c['e16_mode/etr']:.3f} | {c['emix_mode/etr']:.3f} | {fmt(c['mode'])} | {fmt(c['field'])} | {sk} | "
                 f"{'; '.join(c['bad'])} |")
    return L


def verdict_lines(res):
    L = []
    for q in ERRS:
        f = res["f"][q]
        L.append(f"- run-level check, {q}: f = {f['f']:.2f} (95 % {f['lo']:.2f}-{f['hi']:.2f}), {f['dof']} dof; "
                 f"s multiplied by {f['used']:.2f}")
    for p, d in res["verdicts"].items():
        for q in ERRS:
            v = d[q]
            L.append(f"- **{p.upper()} {q}: {v['verdict']}**: {v['r']:.3f} (95 % {v['lo']:.3f}-{v['hi']:.3f}), "
                     f"Q = {v['Q']:.1f} on {v['df']} dof" + (f"; above m: {', '.join(v['above_m'])}"
                                                              if v["above_m"] else ""))
    return L


def md(res, ctx):
    L = ["# v23: results of the registered test (notes/v23-design.md)", "",
         "Generated by `scripts/v23_analysis.py` from `results/v23_runs.jsonl.gz`.", "",
         f"## Outcome {res['outcome']}: {res['why']}", "", f"Margin m = {M}; omega = {OM}.", ""]
    if res["bad"] or res["missing"]:
        L += [f"- not judged: {k}: {'; '.join(v)}" for k, v in res["bad"].items()]
        L += [f"- missing: {k}" for k in res["missing"]] + [""]
    L += verdict_lines(res) + ["", "## Per condition (descriptive)", ""] + table(res) + [""]
    L += ["## Context: the same estimators and rule on the earlier records (descriptive only, not re-judged)", ""]
    for om, r in ctx.items():
        L += [f"### omega = {om}", ""] + verdict_lines(r) + [""] + table(r) + [""]
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=os.path.join(RES, "v23_runs.jsonl.gz"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--context", action="store_true")
    a = ap.parse_args()
    if a.context:
        ctx = context()
        for om, r in ctx.items():
            print(f"## omega = {om}")
            print("\n".join(verdict_lines(r) + table(r)))
        return
    rows = load(a.rec)
    C = cells(rows, OM, ("V23",))
    if a.smoke:
        res = judge(C, "v23smoke", full=False)
        reps = sum(c["reps"] * 2 for c in res["conditions"])
        fin = all(math.isfinite(c[q][k]) for c in res["conditions"] for q in ERRS for k in ("x", "s"))
        print("\n".join(table(res)))
        print(f"smoke: {len(rows)} records, {len(res['conditions'])} cells, {reps} replicas, "
              f"{sum(len(c['bad']) for c in res['conditions'])} problems, every statistic finite: {fin}")
        return
    res = judge(C, "v23")
    ctx = context()
    with open(os.path.join(RES, "v23.json"), "w", encoding="utf-8") as fh:
        json.dump({"M": M, "OM": OM, "v23": res, "context": ctx}, fh, indent=1, default=float)
    with open(os.path.join(RES, "v23.md"), "w", encoding="utf-8") as fh:
        fh.write(md(res, ctx))
    print(md(res, ctx))


if __name__ == "__main__":
    main()
