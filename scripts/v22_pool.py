"""v22 pool (notes/v22pool-prereg.md): the omega = 1.95 no-flow numbers of the paper from every independent replica of
v21b, v22 and v22b, through the unchanged generators.

    uv run --no-project --with numpy --with scipy --with matplotlib python scripts/v22_pool.py
        -> results/v22_pool.md, results/v22_pool.json, results/v22_pool_numbers.tex, results/fig_v22_pool_square.pdf

Each configuration (baseline = v21b as recorded, pool = the 16 no-flow G1 records at 1.95 with the v22 and v22b
replicas appended) runs in its own process, so that the module-level bootstrap generator starts as in the generators.
Nothing under paper/ is written.
"""
from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
import os
import re
import subprocess
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
PAP = os.path.join(ROOT, "paper")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PAP, "scripts"))
import v15_1_analysis as A  # noqa: E402

OA = 1.9498533478
SETS = (("v21b", "v21b_runs.jsonl.gz"), ("v22", "v22_runs.jsonl.gz"), ("v22b", "v22b_runs.jsonl.gz"))
SCALAR = ("steps", "T", "sigma")  # equal in every set of a cell (checked)


def load(name):
    with gzip.open(os.path.join(RES, name), "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


def target(s):
    """A record of the pool: G1 (or V22, V22B) at 1.95, no mean flow, corrected, the configuration of v21b G1."""
    return (s["blk"] in ("G1", "V22", "V22B") and abs(s["om"] - OA) < 1e-6 and s.get("U0x", 0.0) == 0.0
            and s.get("U0y", 0.0) == 0.0 and s.get("qcorr") == 1 and s.get("qmass") == 1 and s["drv"] == "run"
            and s["nx"] == s["ny"] and s["coll"] == "proj" and s["rates"] == "bgk" and s["rounding"] == "sr"
            and s["U"] == 0.08)


def ckey(s):
    return (s["prec"], s["ny"], "mix" if s.get("arith") else "16")


SAME = ("prec", "nx", "ny", "om", "U", "coll", "rates", "rounding", "ne", "delta", "ndt", "qcorr", "qround", "qmass",
        "drv", "flow", "arith")


def merge(recs, key, spec):
    """One record of the replicas of ``recs`` (same cell, same marks), in order: per-replica lists concatenated per
    mark, per-mark counts summed."""
    t = recs[0]["t"]
    out = {"key": key, "spec": dict(spec, reps=sum(r["spec"]["reps"] for r in recs)), "t": t,
           "seconds": sum(r.get("seconds", 0.0) for r in recs)}
    for r in recs:
        assert r["t"] == t and all(r[k] == recs[0][k] for k in SCALAR), r["key"]
        assert all(r["spec"].get(k) == recs[0]["spec"].get(k) for k in SAME), r["key"]
    for k in SCALAR:
        out[k] = recs[0][k]
    for k, v in recs[0].items():
        if k in out or not isinstance(v, list):
            continue
        col = []
        for i in range(len(t)):
            xs = [r[k][i] for r in recs]
            if all(isinstance(x, list) for x in xs):
                assert all(len(x) == r["spec"]["reps"] for x, r in zip(xs, recs)), (k, i)
                col.append([y for x in xs for y in x])
            elif all(isinstance(x, (int, float)) for x in xs):
                col.append(sum(xs))
            else:
                col.append(None)
        out[k] = col
    return out


def by_set():
    """{cell: {set: [records]}} for the pool, in the order v21b, v22 by chunk, v22b by run; and the v21b rows."""
    out, v21b = {}, None
    for nm, f in SETS:
        rows = load(f)
        if nm == "v21b":
            v21b = rows
        for r in sorted(rows, key=lambda r: (r["spec"].get("chunk", 0), r["key"])):
            if target(r["spec"]):
                out.setdefault(ckey(r["spec"]), {}).setdefault(nm, []).append(r)
    for c, d in out.items():
        assert len(d["v21b"]) == 1, c
    return out, v21b


def pooled_rows():
    """The v21b rows with each of the 16 records replaced by the pool of its cell (keeping key and spec of v21b, and
    the v21b record under "_pool" for the generator order of section 2)."""
    S, rows = by_set()
    rep = {}
    for c, d in S.items():
        old = d["v21b"][0]
        recs = [r for nm, _ in SETS for r in d.get(nm, [])]
        new = merge(recs, old["key"], old["spec"]) if len(recs) > 1 else dict(old)
        new["_pool"] = old
        rep[old["key"]] = new
    assert len(rep) == 16, len(rep)
    return [rep.get(r["key"], r) for r in rows], {c: {nm: sum(r["spec"]["reps"] for r in v) for nm, v in d.items()}
                                                   for c, d in S.items()}


def patch_arm():
    """Section 2: a pooled arm is built after the v21b arm of its cell (discarded, so that the module generator
    advances as in the v21b run), with its own generator seeded by the crc32 of the key."""
    orig = A.Arm

    def arm(r):
        if "_pool" not in r:
            return orig(r)
        orig(r["_pool"])
        g = A.RNG
        A.RNG = np.random.default_rng(zlib.crc32(r["key"].encode()))
        try:
            return orig(r)
        finally:
            A.RNG = g
    A.Arm = arm


# ------------------------------------------------------------------------------------- child processes ---------

def child(mode, out):
    filed = pooled_rows()[0] if mode == "pool" else load("v21b_runs.jsonl.gz")  # file order (stage 1 reads it so)
    rows = sorted(filed, key=lambda r: r["key"])  # the order of v21_numbers.read
    patch_arm()
    import v21_numbers as V
    V.read = lambda: rows
    C = V.Cells(rows)
    for name, stage, fn, macros in V.BLOCKS:
        V.block(name, stage, fn, C, macros)
    import v21_figures as FIG
    saved = []

    def save(fig, name):
        if mode == "pool" and name == "fig_v21_square":
            fig.savefig(os.path.join(RES, "fig_v22_pool_square.pdf"))
        saved.append(name)
        FIG.plt.close(fig)
    FIG.V.save = save
    sq = FIG.fig_square(V.Cells(rows))
    # stage 1 (scripts/v21b_s1_analysis.py), printed only: argv makes it a test run, read returns these rows
    import v21b_s1_analysis as S1
    S1.read = lambda path: list({r["key"]: r for r in filed}.values())
    A.RNG = np.random.default_rng(16)  # as v15_1_analysis starts it: stage 1 runs in a process of its own
    argv, sys.argv = sys.argv, ["v21b_s1_analysis.py", "(pool)"]
    class Buf(io.StringIO):
        def reconfigure(self, **kw):
            pass
    buf = Buf()
    with contextlib.redirect_stdout(buf):
        S1.main()
    sys.argv = argv
    s1, sec = {}, ""
    for line in buf.getvalue().splitlines():
        if line.startswith("## "):
            sec = line[3:].split(":")[0]
        mt = re.match(r"- \*\*(.+?)\*\*: (\{.*\})$", line)
        if mt:
            s1[f"{sec} | {mt.group(1)}"] = json.loads(mt.group(2))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"M": V.M, "VERD": V.VERD, "WAIT": V.WAIT, "json_only": sorted(V.JSON_ONLY), "NEW": sorted(V.NEW),
                   "fig4a": sq["a"], "fig4b": sq["b"], "s1": s1}, fh, default=float)


# ------------------------------------------------------------------------------------- consistency (section 4) -

def consistency(S):
    """Per cell and arm: ln e_mode, ln (amplitude sd / Eq. (sd)) and the pair ln r_m of each set, with a seeded
    bootstrap s.e. over its replicas; chi^2 against the inverse-variance mean."""
    from scipy.stats import chi2
    import v21_numbers as V
    A.RNG = np.random.default_rng(zlib.crc32(b"v22 pool consistency"))
    rows = []
    for prec in ("fp16", "bf16"):
        for n in (24, 38, 66, 96):
            d16, dmx = S.get((prec, n, "16"), {}), S.get((prec, n, "mix"), {})
            sets = [nm for nm, _ in SETS if nm in d16]
            if len(sets) < 2:
                continue
            q = {"mode 16": {}, "mode mix": {}, "sd 16": {}, "sd mix": {}, "ratio": {}}
            for nm in sets:
                a = A.Arm(merge(d16[nm], "a", d16[nm][0]["spec"]) if len(d16[nm]) > 1 else d16[nm][0])
                c = A.Arm(merge(dmx[nm], "c", dmx[nm][0]["spec"]) if len(dmx[nm]) > 1 else dmx[nm][0])
                den = V.EPS[prec] * math.sqrt(V.KAP_ST / (4 * math.pi**2 * a.nu))
                q["mode 16"][nm] = (math.log(a.e_mode), a.se_mode, a.n)
                q["mode mix"][nm] = (math.log(c.e_mode), c.se_mode, c.n)
                q["sd 16"][nm] = (math.log(a.A["sd"] / den), a.se_sd, a.n)
                q["sd mix"][nm] = (math.log(c.A["sd"] / den), c.se_sd, c.n)
                q["ratio"][nm] = (*A.ratio(a, c, "mode"), a.n)
            for qn, v in q.items():
                y = np.array([v[s][0] for s in sets])
                s = np.array([v[s][1] for s in sets])
                w = 1 / s**2
                yb = float((w * y).sum() / w.sum())
                x2 = float((((y - yb) / s) ** 2).sum())
                rows.append({"prec": prec, "N": n, "q": qn, "sets": {k: {"value": math.exp(v[k][0]), "se_ln": v[k][1],
                                                                          "reps": v[k][2]} for k in sets},
                             "z": {k: (v[k][0] - yb) / v[k][1] for k in sets}, "chi2": x2, "dof": len(sets) - 1,
                             "p": float(chi2.sf(x2, len(sets) - 1))})
    joint = {}
    for lab, fn in (("all", lambda r: True), ("fp16", lambda r: r["prec"] == "fp16"),
                    ("bf16", lambda r: r["prec"] == "bf16")):
        for qn in ("mode 16", "mode mix", "sd 16", "sd mix", "ratio"):
            sel = [r for r in rows if r["q"] == qn and fn(r)]
            x2, df = sum(r["chi2"] for r in sel), sum(r["dof"] for r in sel)
            joint[f"{lab}, {qn}"] = {"chi2": x2, "dof": df, "p": float(chi2.sf(x2, df)) if df else None,
                                      "tests": len(sel)}
    return rows, joint


# ------------------------------------------------------------------------------------- report -----------------

def paper_macros():
    out = {}
    with open(os.path.join(PAP, "v21_numbers.tex"), encoding="utf-8") as fh:
        for line in fh:
            mt = re.search(r"\\renewcommand\{\\(\w+)\}\{(.*)\}$", line.rstrip("\n"))
            if mt:
                out[mt.group(1)] = mt.group(2)
    return out


def text_uses(names):
    """Lines of paper/main.tex that use each macro (line number, trimmed text)."""
    with open(os.path.join(PAP, "main.tex"), encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    out = {}
    for k in names:
        pat = re.compile(r"\\" + k + r"(?![A-Za-z])")
        out[k] = [(i + 1, ln.strip()[:160]) for i, ln in enumerate(lines) if pat.search(ln)]
    return out


def close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
    return a == b


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) == 4 and sys.argv[1] == "_child":
        child(sys.argv[2], sys.argv[3])
        return
    scratch = os.path.join(RES, ".v22_pool_tmp")
    os.makedirs(scratch, exist_ok=True)
    R = {}
    for mode in ("base", "pool"):
        p = os.path.join(scratch, f"{mode}.json")
        subprocess.run([sys.executable, os.path.abspath(__file__), "_child", mode, p], check=True)
        with open(p, encoding="utf-8") as fh:
            R[mode] = json.load(fh)
        os.remove(p)
    os.rmdir(scratch)
    B, P = R["base"], R["pool"]
    S, _ = by_set()
    counts = pooled_rows()[1]

    # baseline check (section 2)
    pm = paper_macros()
    printed = {k: v for k, v in B["M"].items() if k not in B["json_only"]}
    bad_tex = sorted(k for k in set(pm) | set(printed) if pm.get(k) != printed.get(k))
    with open(os.path.join(PAP, "data", "v21_figures.json"), encoding="utf-8") as fh:
        fig_ok = close(json.load(fh)["fig_v21_square"]["a"], B["fig4a"])
    with open(os.path.join(RES, "v21b_s1.json"), encoding="utf-8") as fh:
        s1j = json.load(fh)["G1_verdicts"]
    s1_ok = all(close(json.loads(json.dumps(s1j[k], default=float)), v) for k, v in
                ((k.split(" | ")[1], v) for k, v in B["s1"].items() if k.startswith("G1 at ω = 1.95"))
                if k in s1j)
    base_ok = not bad_tex and fig_ok and s1_ok
    res = {"baseline": {"tex_mismatch": bad_tex, "fig4a_equal": fig_ok, "s1_G1_verdicts_equal": s1_ok, "ok": base_ok},
           "replicas": {f"{p} {n} {a}": v for (p, n, a), v in sorted(counts.items())}}
    if not base_ok:
        with open(os.path.join(RES, "v22_pool.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        sys.exit(f"baseline check failed: {res['baseline']}")

    changed = sorted(k for k in set(B["M"]) | set(P["M"]) if B["M"].get(k) != P["M"].get(k))
    printed_changed = [k for k in changed if k not in B["json_only"]]
    verd = {k: {"registered (v21b)": B["VERD"][k]["verdict"], "pool (descriptive)": P["VERD"][k]["verdict"],
                "inside": [B["VERD"][k]["inside"], P["VERD"][k]["inside"], B["VERD"][k]["of"]],
                "cells": {c: [x, y] for (c, x), (_, y) in zip(B["VERD"][k]["cells"], P["VERD"][k]["cells"])}}
            for k in B["VERD"] if B["VERD"][k].get("cells") is not None and "band" in B["VERD"][k]}
    s1d = {k: {"registered (v21b)": B["s1"][k], "pool (descriptive)": P["s1"].get(k)} for k in B["s1"]
           if not close(B["s1"][k], P["s1"].get(k))}
    cons, joint = consistency(S)
    uses = text_uses(printed_changed)
    res.update({"changed_macros": {k: {"v21b": B["M"].get(k), "pool": P["M"].get(k), "printed": k in printed,
                                       "main.tex lines": [i for i, _ in uses.get(k, [])]} for k in changed},
                "text_verdicts": verd, "s1_verdicts_changed": s1d,
                "fig4a": [{"prec": x["prec"], "N": x["N"], "e_m_16": [x["e_m_16"], y["e_m_16"]],
                           "e_m_mix": [x["e_m_mix"], y["e_m_mix"]], "e_m_uncorr": [x["e_m_uncorr"], y["e_m_uncorr"]]}
                          for x, y in zip(B["fig4a"], P["fig4a"])],
                "fig4b_unchanged": close(B["fig4b"], P["fig4b"]),
                "consistency": cons, "consistency_joint": joint, "text_uses": uses})
    with open(os.path.join(RES, "v22_pool.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False, default=float)

    # candidate macro file, the format of paper/v21_numbers.tex
    with open(os.path.join(RES, "v22_pool_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("% generated by scripts/v22_pool.py from results/v21b_runs.jsonl.gz with the omega = 1.95 no-flow G1 "
                 "records pooled\n% with results/v22_runs.jsonl.gz and results/v22b_runs.jsonl.gz "
                 "(notes/v22pool-prereg.md); candidate for paper/v21_numbers.tex; do not edit.\n")
        for k in sorted(P["M"]):
            if k in P["json_only"]:
                continue
            if k in P["NEW"]:
                fh.write(f"\\providecommand{{\\{k}}}{{}}")
            fh.write(f"\\renewcommand{{\\{k}}}{{{P['M'][k]}}}\n")

    o = ["# v22 pool: the omega = 1.95 no-flow numbers from v21b + v22 + v22b (notes/v22pool-prereg.md)", "",
         "Generated by `scripts/v22_pool.py`. A post-hoc departure from the registered consequence (v21b as the "
         "source), decided by the first author after v22 and v22b; the registered verdicts stand as registered and the "
         "pooled values next to them are descriptive.", "",
         "## Baseline check", "",
         f"The unchanged generators on v21b alone reproduce every value of `paper/v21_numbers.tex` ({len(pm)} macros), "
         "the Fig. 4(a) values of `paper/data/v21_figures.json` and the G1 verdicts of `results/v21b_s1.json`.", "",
         "## Replicas per arm", "", "| format | N | arm | v21b | v22 | v22b | pooled |", "|---|---|---|---|---|---|---|"]
    for (p, n, a), v in sorted(counts.items(), key=lambda x: (x[0][0] != "fp16", x[0][1], x[0][2])):
        o.append(f"| {p.upper()} | {n} | {a} | {v.get('v21b', '–')} | {v.get('v22', '–')} | {v.get('v22b', '–')} | "
                 f"{sum(v.values())} |")
    o += ["", "## Macros that change (v21b -> pool)", "",
          "Macro names are unchanged. \"printed\": in `paper/v21_numbers.tex` (otherwise json only).", "",
          "| macro | v21b | pool | printed | main.tex lines |", "|---|---|---|---|---|"]
    for k in changed:
        d = res["changed_macros"][k]
        o.append(f"| `\\{k}` | {d['v21b']} | {d['pool']} | {'yes' if d['printed'] else 'no'} | "
                 f"{', '.join(map(str, d['main.tex lines'])) or '–'} |")
    o += ["", "## Registered text verdicts (bands on printed values)", "",
          "| test | registered (v21b) | pool (descriptive) | inside v21b / pool / of |", "|---|---|---|---|"]
    for k, v in verd.items():
        o.append(f"| {k} | {v['registered (v21b)']} | {v['pool (descriptive)']} | "
                 f"{v['inside'][0]} / {v['inside'][1]} / {v['inside'][2]} |")
    for k, v in verd.items():
        if v["inside"][0] != v["inside"][1] or v["registered (v21b)"] != v["pool (descriptive)"]:
            o += ["", f"{k}, per cell (v21b -> pool):", ""]
            o += [f"- {c}: {x:.3f} -> {y:.3f}" for c, (x, y) in v["cells"].items() if not close(x, y)]
    o += ["", "## Stage-1 verdicts that read differently on the pool (`scripts/v21b_s1_analysis.py`)", ""]
    for k, v in s1d.items():
        o += [f"- **{k}**", f"  - registered (v21b): `{json.dumps(v['registered (v21b)'], default=float)}`",
              f"  - pool (descriptive): `{json.dumps(v['pool (descriptive)'], default=float)}`"]
    o += ["", "## Fig. 4(a): e_m at rest (v21b -> pool)", "",
          "| format | N | fully 16-bit | mixed | without the correction |", "|---|---|---|---|---|"]
    for x in res["fig4a"]:
        f = lambda v: f"{v[0]:.3g}" + ("" if close(v[0], v[1]) else f" -> {v[1]:.3g}")  # noqa: E731
        o.append(f"| {x['prec'].upper()} | {x['N']} | {f(x['e_m_16'])} | {f(x['e_m_mix'])} | {f(x['e_m_uncorr'])} |")
    o += ["", f"Fig. 4(b) unchanged: {'yes' if res['fig4b_unchanged'] else 'NO'}. Candidate figure: "
          "`results/fig_v22_pool_square.pdf`.", "",
          "## Consistency of the three sets (descriptive, section 4)", "",
          "Per cell: each set's value, z against the inverse-variance mean, chi^2 / dof and p. e_m 16 and e_m mix are the "
          "mode errors, sd 16 and sd mix the amplitude scatter over Eq. (sd), r_m the pair ratio.", "",
          "| format | N | quantity | " + " | ".join(nm for nm, _ in SETS) + " | z per set | chi^2 / dof | p |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in cons:
        vals = " | ".join(f"{r['sets'][nm]['value']:.3g} (n {r['sets'][nm]['reps']})" if nm in r["sets"] else "–"
                          for nm, _ in SETS)
        zs = ", ".join(f"{r['z'][nm]:+.1f}" for nm, _ in SETS if nm in r["z"])
        o.append(f"| {r['prec'].upper()} | {r['N']} | {r['q']} | {vals} | {zs} | {r['chi2']:.1f} / {r['dof']} | "
                 f"{r['p']:.3g} |")
    o += ["", "| joint | chi^2 / dof | p | tests |", "|---|---|---|---|"]
    o += [f"| {k} | {v['chi2']:.1f} / {v['dof']} | {v['p']:.3g} | {v['tests']} |" for k, v in joint.items()]
    o += ["", f"Tests in the table: {len(cons)} (look-elsewhere: the smallest p among them is to be read against "
          f"that count).", ""]
    with open(os.path.join(RES, "v22_pool.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o))
    print("\n".join(o))


if __name__ == "__main__":
    main()
