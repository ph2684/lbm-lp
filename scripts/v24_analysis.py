"""v24: the registered analysis of notes/v24-design.md, on the records of scripts/v24_runs.py.

    uv run --no-project --with numpy --with scipy python scripts/v24_analysis.py          # -> results/v24.json, .md
    uv run --no-project --with numpy --with scipy python scripts/v24_analysis.py --rec <jsonl> --smoke  # counts only

Numerator: the fully 16-bit FP16 arm of Table I (v21b G1; at 1.95 at rest pooled with v22 and v22b).  Denominator:
BGK in FP32 with the store S of Lehmann et al., no correction (v24), S in {fp16c, fp16, fp16s}.  Per condition the replicas
of all runs are concatenated (replica-equal weighting); e_mode and e_field by ``v15_1_analysis.Arm`` (bootstrap s.e.
over replicas, a generator per arm seeded by crc32 of "v24|S|w|N|flow|arm"); x = ln(e_16 / e_S), s = hypot of the two
s.e. (``A.ratio``).  Revision 4: every baseline cell in two runs; the run-level check (batch means over the two
runs against the baseline's s.e.) gives f, and if f > 1.25 with the lower end of its interval above 1 the baseline's
s.e. is multiplied by f in every cell before pooling.  Per (S, error, omega): the random-effects centre and 95 % interval of ``re_pool`` over the
conditions of omega; verdict smaller / larger / not resolved (section 5); the count check before any verdict; the
outcome O1-O4 from the FP16C verdicts (section 6).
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

OMS = (1.9498533478, 1.9796908, 1.99)
OMLAB = {OMS[0]: "1.95", OMS[1]: "1.98", OMS[2]: "1.99"}
STORES = ("fp16c", "fp16", "fp16s")  # FP16S added in revision 4
ERRS = ("mode", "field")
FLOWS = {(0.0, 0.0): "rest", (0.0, 0.08): "across"}
Z = 1.96
MARKS = A.M_MARKS + 1
REUSED = (("v21b_runs.jsonl.gz", "G1"), ("v22_runs.jsonl.gz", "V22"), ("v22b_runs.jsonl.gz", "V22B"))
# registered conditions (omega, N, flow): replicas of the fully 16-bit arm (the counts the paper prints; at 1.95 at
# rest \vkRepsFp) and of one baseline run; the FP16C rest cells have two runs
COND = {}
for _n, _r, _p in ((24, 32, 2208), (38, 32, 1696), (66, 16, 80), (96, 8, 40)):
    COND[(OMS[0], _n, "rest")] = (_p, _r)
    COND[(OMS[0], _n, "across")] = (_r, _r)
for _n, _r in ((24, 32), (38, 32), (66, 16)):
    COND[(OMS[1], _n, "rest")] = (_r, _r)
    COND[(OMS[1], _n, "across")] = (64 if _n == 24 else _r,) * 2
for _n, _f, _r in ((24, "across", 32), (38, "rest", 32), (38, "across", 32), (66, "rest", 16), (66, "across", 16)):
    COND[(OMS[2], _n, _f)] = (_r, _r)


def nruns(store, flow):
    return 2  # revision 4: every baseline cell in two runs


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def _cond(s):
    om = next((w for w in OMS if abs(s["om"] - w) < 1e-6), None)
    fl = FLOWS.get((s.get("U0x", 0.0), s.get("U0y", 0.0)))
    c = (om, s["ny"], fl)
    return c if c in COND and s["nx"] == s["ny"] and s["U"] == 0.08 and s["prec"] == "fp16" else None


def fully16(rows):
    """{condition: [records]} of the fully 16-bit FP16 arm (corrected SR pair arm without ``arith``)."""
    out = {}
    for r in sorted(rows, key=lambda r: (r["spec"]["blk"] != "G1", r["spec"]["blk"], r["spec"].get("chunk", 0),
                                         r["key"])):
        s = r["spec"]
        if (s["blk"] in ("G1", "V22", "V22B") and not s.get("arith") and s.get("qcorr") == 1 and s.get("qmass") == 1
                and s.get("qround") == "sr" and s["drv"] == "run" and s["coll"] == "proj" and s["rates"] == "bgk"
                and s["rounding"] == "sr" and _cond(s) and (s["blk"] == "G1" or _cond(s)[0] == OMS[0])):
            out.setdefault(_cond(s), []).append(r)
    return out


def baseline(rows):
    """{(store, condition): [records]} of v24 (block V24), in chunk order."""
    out = {}
    for r in sorted(rows, key=lambda r: (r["spec"].get("chunk", 0), r["key"])):
        s = r["spec"]
        if s["blk"] == "V24" and s.get("store") in STORES and _cond(s) and s["coll"] == "std" \
                and s.get("arith") == "fp32" and s["rounding"] == "rne" and not s.get("qcorr") and s.get("ysh") == 1:
            out.setdefault((s["store"], _cond(s)), []).append(r)
    return out


def arm(recs, label):
    A.RNG = np.random.default_rng(zlib.crc32(label.encode()))
    r = merge(recs, label, recs[0]["spec"]) if len(recs) > 1 else recs[0]
    return A.Arm(r)


def count(recs, reps, runs):
    """None if the cell has its registered count (every run complete or ended by divergence), else the reason."""
    if not recs:
        return "missing"
    if len(recs) != runs or sum(r["spec"]["reps"] for r in recs) != reps:
        return f"{len(recs)} runs, {sum(r['spec']['reps'] for r in recs)} replicas (registered {runs}, {reps})"
    short = [r for r in recs if len(r["t"]) != MARKS and not (r["nf"] and r["nf"][-1] == r["spec"]["reps"])]
    return f"{len(short)} runs short of {MARKS} marks" if short else None


def diverged(recs):
    """(k, R): non-finite replicas at the end with a finite double-precision companion."""
    k = sum(r["nf"][-1] for r in recs if r["nf"] and not (r.get("nf_b") and r["nf_b"][-1]))
    return k, sum(r["spec"]["reps"] for r in recs)


def condition(store, c, num, den):
    om, n, flow = c
    lab = f"v24|{store}|{OMLAB[om]}|{n}|{flow}"
    out = {"store": store, "om": OMLAB[om], "N": n, "flow": flow, "reps16": COND[c][0],
           "reps": COND[c][1] * nruns(store, flow), "runs": nruns(store, flow)}
    why = [f"16: {w}" for w in [count(num, COND[c][0], len(num) or 1)] if w]
    why += [f"{store}: {w}" for w in [count(den, out["reps"], out["runs"])] if w]
    out["incomplete"] = why
    if why:
        return out
    k16, _ = diverged(num)
    k, R = diverged(den)
    out["sat"] = sum(r.get("store_sat", 0) for r in den)
    out["small"] = sum(r.get("store_small", 0) for r in den) / max(1, sum(r.get("store_n", 0) for r in den))
    if k16:
        out["incomplete"] = [f"16: {k16} non-finite replicas"]
        return out
    if k:
        out["diverges"] = f"{k} of {R}"
        return out
    a, b = arm(num, lab + "|16"), arm(den, lab + "|" + store)
    out["arms"] = (a, b)
    etr = math.pi**2 / 3 / n**2
    out.update({"e16_mode/etr": a.e_mode / etr, "eS_mode/etr": b.e_mode / etr, "e16_field": a.e_field,
                "eS_field": b.e_field, "S_theta_mean": b.T["mean"], "S_dA_mean": b.A["mean"]})
    for q in ERRS:
        x, s = A.ratio(a, b, q)
        sS = b.se_mode if q == "mode" else b.se_field
        out[q] = {"x": x, "s": s, "s16": math.sqrt(max(0.0, s * s - sS * sS)), "sS": sS}
        _ends(out[q], 1.0)
    if len(den) > 1:  # run level: the two runs against the common numerator (batch means)
        per = [arm([r], f"{lab}|{store}|k{i}") for i, r in enumerate(den)]
        for q in ERRS:
            xs = np.array([A.ratio(a, p, q)[0] for p in per])
            out[q]["sK"] = float(xs.std(ddof=1) / math.sqrt(len(xs)))
            out[q]["x_runs"] = xs.tolist()
    return out


def _ends(d, f):
    """Ratio and 95 % interval with the baseline's s.e. multiplied by f (f = 1: as estimated)."""
    d["s_used"] = s = math.hypot(d["s16"], f * d["sS"])
    d.update(r=math.exp(d["x"]), lo=math.exp(d["x"] - Z * s), hi=math.exp(d["x"] + Z * s))


def run_check(conds, q):
    """Revision 4, the run-level check of v23 section 5: f^2 = sum (K - 1) (s_K / s_S)^2 / sum (K - 1) over the
    baseline cells with K = 2 runs (one dof each), s_K the batch-means s.e. of the run-level log ratios (common
    numerator) and s_S the baseline's bootstrap s.e. of the cell; chi^2 interval; used if f > 1.25 and the lower end
    of the 95 % interval > 1."""
    num = dof = 0.0
    for c in conds:
        if q in c and "sK" in c[q]:
            k = len(c[q]["x_runs"])
            num += (k - 1) * (c[q]["sK"] / c[q]["sS"]) ** 2
            dof += k - 1
    if not dof:
        return {"f": float("nan"), "lo": float("nan"), "hi": float("nan"), "dof": 0, "used": 1.0}
    f2 = num / dof
    lo, hi = math.sqrt(f2 * dof / stats.chi2.ppf(0.975, dof)), math.sqrt(f2 * dof / stats.chi2.ppf(0.025, dof))
    f = math.sqrt(f2)
    return {"f": f, "lo": lo, "hi": hi, "dof": int(dof), "used": f if (f > 1.25 and lo > 1.0) else 1.0}


def verdict(conds, q):
    """Section 5 for one store, error and omega."""
    if any(c["incomplete"] for c in conds):
        return {"verdict": "incomplete", "why": [f"{c['N']} {c['flow']}: {'; '.join(c['incomplete'])}"
                                                 for c in conds if c["incomplete"]]}
    div = [f"{c['N']} {c['flow']}: diverges ({c['diverges']})" for c in conds if "diverges" in c]
    if len(div) > 1:
        return {"verdict": "no verdict", "why": div}
    good = [c for c in conds if q in c]
    p = re_pool([(c[q]["x"], c[q]["s_used"]) for c in good])
    r, L, U = p["re"]
    above = [f"{c['N']} {c['flow']}" for c in good if c[q]["lo"] > 1.0]
    v = "larger" if (L > 1.0 or above) else "smaller" if U < 1.0 else "not resolved"
    return {"verdict": v, "r": r, "lo": L, "hi": U, "Q": p["Q"], "df": p["df"], "above_1": above, "why": div}


def judge(num, den):
    conds = [condition(s, c, num.get(c, []), den.get((s, c), [])) for s in STORES for c in sorted(COND)]
    FR = {q: run_check(conds, q) for q in ERRS}
    for c in conds:
        for q in ERRS:
            if q in c:
                _ends(c[q], FR[q]["used"])
    V = {s: {OMLAB[w]: {q: verdict([c for c in conds if c["store"] == s and c["om"] == OMLAB[w]], q) for q in ERRS}
             for w in OMS} for s in STORES}
    M = {w: V["fp16c"][w]["mode"]["verdict"] for w in V["fp16c"]}
    F = {w: V["fp16c"][w]["field"]["verdict"] for w in V["fp16c"]}
    if any(v in ("incomplete", "no verdict") for v in M.values()):
        out, why = "none", "an omega is incomplete or without a verdict for M_a: the cells are reported, no outcome"
    elif all(v == "smaller" for v in M.values()):
        if any(v == "larger" for v in F.values()):
            out, why = "O2", "M_a smaller at all three omegas, F_a larger at " + ", ".join(
                w for w, v in F.items() if v == "larger")
        elif any(v in ("incomplete", "no verdict") for v in F.values()):
            out, why = "none", "M_a smaller at all three omegas; F_a incomplete at an omega (O1 or O2 not decided)"
        else:
            out, why = "O1", "M_a smaller at all three omegas, F_a not larger at any"
    elif any(v == "smaller" for v in M.values()):
        out, why = "O3", "M_a smaller at " + ", ".join(w for w, v in M.items() if v == "smaller") + " only"
    else:
        out, why = "O4", "M_a smaller at no omega (exit)"
    cross = []
    for c in sorted(COND):
        got = {x["store"]: x for x in conds if (x["om"], x["N"], x["flow"]) == (OMLAB[c[0]], c[1], c[2])
               and "arms" in x}
        if "fp16" in got:
            cross.append({"om": OMLAB[c[0]], "N": c[1], "flow": c[2],
                          **{f"{st}/fp16 {q}": math.exp(A.ratio(got[st]["arms"][1], got["fp16"]["arms"][1], q)[0])
                             for st in ("fp16c", "fp16s") if st in got for q in ERRS}})
    for c in conds:
        c.pop("arms", None)
    return {"conditions": conds, "f": FR, "verdicts": V, "outcome": out, "why": why, "over_fp16": cross}


def side(path, den):
    """Checks 4 and 6 (descriptive): FP16S over FP16, and FP64 over FP32 arithmetic with the FP16C store."""
    if not os.path.exists(path):
        return []
    rows = {(r["spec"]["blk"], r["spec"]["store"], r["spec"]["om"], r["spec"].get("arith")): r for r in load(path)}
    out = []
    a, b = (next((r for k, r in rows.items() if k[:2] == ("V24S", st) and abs(k[2] - OMS[0]) < 1e-6), None)
            for st in ("fp16s", "fp16"))
    if a and b:
        x, y = arm([a], "v24side|fp16s"), arm([b], "v24side|fp16")
        out.append({"check": "4: FP16S / FP16, 24 x 24, 1.95, across",
                    **{q: dict(zip(("x", "s"), A.ratio(x, y, q))) for q in ERRS}})
    for w in OMS[:2]:
        a = next((r for k, r in rows.items() if k[0] == "V24A" and abs(k[2] - w) < 1e-6 and k[3] == "fp64"), None)
        b = next((r for k, r in rows.items() if k[0] == "V24A" and abs(k[2] - w) < 1e-6 and k[3] == "fp32"), None)
        if a and b:
            x, y = arm([a], f"v24side|fp64|{w}"), arm([b], f"v24side|fp32|{w}")
            out.append({"check": f"6: FP64 / FP32 arithmetic, FP16C store, 38 x 38, {OMLAB[w]}, across",
                        **{q: dict(zip(("x", "s"), A.ratio(x, y, q))) for q in ERRS}})
    return out


def fmt(x):
    return f"{x['r']:.3f} ({x['lo']:.3f}-{x['hi']:.3f})"


def table(res):
    L = ["| store | omega | N | flow | replicas 16 / S | e16/e_tr mode | eS/e_tr mode | mode ratio (95 %) | "
         "field ratio (95 %) | saturated | 0 < abs(f - w) < 2^-14 | note |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["conditions"]:
        note = "; ".join(c["incomplete"]) or (f"diverges ({c['diverges']})" if "diverges" in c else "")
        if "mode" in c:
            L.append(f"| {c['store']} | {c['om']} | {c['N']} | {c['flow']} | {c['reps16']} / {c['reps']} | "
                     f"{c['e16_mode/etr']:.3f} | {c['eS_mode/etr']:.3f} | {fmt(c['mode'])} | {fmt(c['field'])} | "
                     f"{c['sat']} | {c['small']:.2e} | {note} |")
        else:
            L.append(f"| {c['store']} | {c['om']} | {c['N']} | {c['flow']} | {c['reps16']} / {c['reps']} | "
                     f"– | – | – | – | {c.get('sat', '–')} | – | {note} |")
    return L


def verdict_lines(res):
    L = []
    for q in ERRS:
        f = res["f"][q]
        L.append(f"- run-level check, {q}: f = {f['f']:.2f} (95 % {f['lo']:.2f}-{f['hi']:.2f}), {f['dof']} dof "
                 f"(two runs per cell, one dof each); baseline s.e. multiplied by {f['used']:.2f}")
    for s in STORES:
        for w, d in res["verdicts"][s].items():
            for q in ERRS:
                v = d[q]
                if "r" in v:
                    L.append(f"- **{s} {q} {w}: {v['verdict']}**: {v['r']:.3f} (95 % {v['lo']:.3f}-{v['hi']:.3f}), "
                             f"Q = {v['Q']:.1f} on {v['df']} dof" +
                             (f"; own interval above 1: {', '.join(v['above_1'])}" if v["above_1"] else "") +
                             (f"; {'; '.join(v['why'])}" if v["why"] else ""))
                else:
                    L.append(f"- **{s} {q} {w}: {v['verdict']}**: {'; '.join(v['why'])}")
    return L


def md(res, sd):
    L = ["# v24: results of the registered comparison (notes/v24-design.md)", "",
         "Generated by `scripts/v24_analysis.py` from `results/v24_runs.jsonl.gz` and the reused fully 16-bit records.",
         "Ratio = fully 16-bit (FP16) over BGK in FP32 with the store of Lehmann et al., without a correction.", "",
         f"## Outcome {res['outcome']}: {res['why']}", ""] + verdict_lines(res)
    L += ["", "## Per condition", ""] + table(res)
    L += ["", "## Descriptive: baseline FP16C and FP16S over baseline FP16 (same starts)", "",
          "| omega | N | flow | FP16C mode | FP16C field | FP16S mode | FP16S field |", "|---|---|---|---|---|---|---|"]
    L += [f"| {c['om']} | {c['N']} | {c['flow']} | " + " | ".join(
          f"{c[k]:.3f}" if k in c else "–" for k in ("fp16c/fp16 mode", "fp16c/fp16 field", "fp16s/fp16 mode",
                                                      "fp16s/fp16 field")) + " |" for c in res["over_fp16"]]
    if sd:
        L += ["", "## Checks 4 and 6 (descriptive)", ""]
        L += [f"- {d['check']}: mode {math.exp(d['mode']['x']):.3f} (s {d['mode']['s']:.3f}), field "
              f"{math.exp(d['field']['x']):.3f} (s {d['field']['s']:.3f})" for d in sd]
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=os.path.join(RES, "v24_runs.jsonl.gz"))
    ap.add_argument("--side", default=os.path.join(RES, "v24_side.jsonl.gz"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rows = load(a.rec)
    if a.smoke:  # counts only, no verdict
        for r in rows:
            s = r["spec"]
            print(f"{s['store']} {s['om']:.4f} {s['ny']} {FLOWS.get((s.get('U0x', 0.0), s.get('U0y', 0.0)))}: "
                  f"{len(r['t'])} marks, {s['reps']} replicas, non-finite {r['nf'][-1] if r['nf'] else '-'}, "
                  f"saturated {r.get('store_sat')}")
        return
    num = fully16([r for f, _ in REUSED for r in load(os.path.join(RES, f))])
    den = baseline(rows)
    res = judge(num, den)
    sd = side(a.side, den)
    with open(os.path.join(RES, "v24.json"), "w", encoding="utf-8") as fh:
        json.dump({"v24": res, "side": sd}, fh, indent=1, default=float)
    with open(os.path.join(RES, "v24.md"), "w", encoding="utf-8") as fh:
        fh.write(md(res, sd))
    print(md(res, sd))


if __name__ == "__main__":
    main()
