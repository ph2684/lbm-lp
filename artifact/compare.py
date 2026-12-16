"""Compare a rerun with the committed records, then regenerate the analyses, numbers and figure data from it.

    uv run --with matplotlib==3.11.2 python artifact/compare.py records GROUP   # rerun records vs committed, per key
    uv run --with matplotlib==3.11.2 python artifact/compare.py regen           # swap in, re-analyse, macros, figures
    uv run --with matplotlib==3.11.2 python artifact/compare.py summary         # the verdict table (artifact/CRITERIA.md)

The reference is the commit the tree was cloned at (git show REF:path; REF = HEAD unless --ref).  A record matches
when its JSON object, without the field ``seconds`` (the run time), equals the committed one: every number as the
record stores it (repr of a binary64), every list and every spec field.  Results go to OUT/compare/.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
MAN = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
VOLATILE = ("seconds",)
# run-time fields that the analyses carry from the records into their outputs (CRITERIA.md, revision of 2026-11-24)
RUN_TIME = ("seconds", "core_h")
# records written by a driver into OUT/raw (name there) rather than into results/
RAW_NAME = {f: f.replace(".jsonl.gz", ".jsonl") for f, e in MAN["files"].items() if f.endswith(".jsonl.gz")}
RAW_NAME["sr_law_predict.json.gz"] = None  # written into results/ by the driver


def git_bytes(path, ref):
    return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, check=True, capture_output=True).stdout


def parse(name, data):
    """Records of a result file's bytes: {key: record}, or the whole object for a 'whole' file.

    Gzip is recognised by its content: drivers write plain jsonl into OUT/raw for files committed gzipped."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    txt = data.decode("utf-8")
    if ".jsonl" in name:
        rows = [json.loads(x) for x in txt.splitlines() if x.strip()]
    else:
        rows = json.loads(txt)
    if MAN["files"][name]["kind"] == "whole":
        return rows
    return {r["key"]: r for r in rows}


def strip(x, drop=VOLATILE):
    if isinstance(x, dict):
        return {k: strip(v, drop) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [strip(v, drop) for v in x]
    return x


def same_result(name, a, b):
    """R2: a result file is identical when its bytes are, or (JSON) when it is, without the run-time fields."""
    if a == b:
        return "identical"
    if name.endswith(".json"):
        ja, jb = json.loads(a), json.loads(b)
        if json.dumps(strip(ja, RUN_TIME)) == json.dumps(strip(jb, RUN_TIME)):
            return "identical except run time"
    return "different"


def first_diff(a, b, path=""):
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'rerun' if k in a else 'committed'}"
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    if a != b and not (isinstance(a, float) and a != a and b != b):
        return f"{path}: {a!r} != {b!r}"
    return ""


def rerun_rows(name, out):
    """The rerun version of a manifest file: from OUT/raw (driver raw output) or from results/ (in-place writers)."""
    rn = RAW_NAME.get(name)
    p = os.path.join(out, "raw", rn) if rn else os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    return parse(name, open(p, "rb").read())


def records(group, out, ref, limit=0):
    res = {}
    for name, e in MAN["files"].items():
        if e["group"] != group:
            continue
        if limit and e.get("seconds"):  # the smoke test of run.py --limit
            e = dict(e, keys=[k for _, k in sorted(zip(e["seconds"], e["keys"]))[:limit]])
        com = parse(name, git_bytes(f"results/{name}", ref))
        new = rerun_rows(name, out)
        if e["kind"] == "whole":
            ok = new is not None and strip(new) == strip(com)
            res[name] = {"kind": "whole", "identical": ok,
                         "diff": "" if ok else ("missing" if new is None else first_diff(strip(new), strip(com)))}
            continue
        miss, bad, same = [], {}, 0
        for k in e["keys"]:
            if new is None or k not in new:
                miss.append(k)
            else:
                d = first_diff(strip(new[k]), strip(com[k]))
                if d:
                    bad[k] = d
                else:
                    same += 1
        res[name] = {"kind": "records", "needed": len(e["keys"]), "identical": same, "missing": len(miss),
                     "different": len(bad), "first_differences": dict(list(bad.items())[:20]),
                     "missing_keys": miss[:20]}
    os.makedirs(os.path.join(out, "compare"), exist_ok=True)
    json.dump(res, open(os.path.join(out, "compare", f"records_{group}.json"), "w", encoding="utf-8"), indent=1)
    for name, r in res.items():
        if r["kind"] == "whole":
            print(f"{name:26s} whole file {'identical' if r['identical'] else 'DIFFERENT: ' + r['diff']}")
        else:
            print(f"{name:26s} {r['identical']:5d}/{r['needed']} identical, {r['missing']} missing, "
                  f"{r['different']} different")
            for k, d in list(r["first_differences"].items())[:3]:
                print("    ", k[:90], "->", d[:160])
    return res


# --- regeneration -----------------------------------------------------------------------------------------------
# the analyses that produce the result files the numbers and figure scripts read, in dependency order
ANALYSES = [
    ({}, ["scripts/sr_law.py", "analyse"]),
    ({}, ["scripts/v11_controls.py", "analyse", "--test", "K1"]),
    ({}, ["scripts/v13_counter_analysis.py"]),
    ({}, ["scripts/v13_drift_analysis.py"]),
    ({}, ["scripts/v14_highomega.py", "analyse-U"]),
    ({}, ["scripts/v14_highomega.py", "analyse-V"]),
    ({}, ["scripts/v14_highomega.py", "analyse-M"]),
    ({}, ["scripts/v14_highomega.py", "analyse-P"]),
    ({}, ["scripts/v14_highomega.py", "analyse-R"]),
    ({}, ["scripts/v15_1_analysis.py"]),
    ({"V15_1_MASS": "1"}, ["scripts/v15_1_analysis.py"]),
    ({}, ["scripts/v15_1_mass_analysis.py"]),
    ({"V15_1_MASS": "1"}, ["scripts/v15_1_mech_analysis.py"]),
    ({}, ["scripts/v15_1_post.py"]),
    ({}, ["scripts/v15_1_review_check.py"]),
    ({}, ["scripts/v15_2_analysis.py"]),
    ({}, ["scripts/v15_2_recheck.py"]),
    ({}, ["scripts/v16_stage1.py"]),
    ({}, ["scripts/v16_analysis.py"]),
    ({}, ["scripts/v17_analysis.py"]),
    ({}, ["scripts/v18_analysis.py"]),
    ({}, ["scripts/v19_analysis.py"]),
    ({}, ["scripts/v20_inventory.py"]),
    ({}, ["scripts/v20_analysis.py", "spectra"]),
    ({}, ["scripts/v20_analysis.py", "runs"]),
]
NUMBERS = ["v13", "v14", "v15_1", "v15_2", "v16", "v17", "v18", "v19", "v20"]
FIGURES = ["v18_figures", "v13_figures", "v16_figures"]
# the result files the numbers and figure scripts read (the Stage 0 trace)
READ = ["sr_law_wp2.json", "v11_K1.json", "v12_momentum.json", "v13_momentum.json", "v13c.json", "v13d.json",
        "v13d_T4.md", "v14M.json", "v14P.json", "v14R.json", "v14U.json", "v14V.json", "v15_1.json",
        "v15_1_mass.json", "v15_1_mass_cmp.json", "v15_1_mass_mech.json", "v15_1_post.json", "v15_1_review_check.json",
        "v15_2.json", "v15_2_recheck.json", "v16.json", "v16_stage1.json", "v17.json", "v18.json", "v19.json",
        "v20.json", "v20_inventory.json", "v20_spectra.json"]


def swap_in(out, ref):
    """results/<file> := committed records with every rerun record substituted (same key), in the committed order."""
    log = {}
    for name, e in MAN["files"].items():
        if e["kind"] != "records" or not RAW_NAME.get(name):
            continue  # whole files and in-place writers are already the rerun versions in results/
        new = rerun_rows(name, out) or {}
        data = git_bytes(f"results/{name}", ref)
        lines = (gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data).decode("utf-8").splitlines()
        rows, n, want = [], 0, set(e["keys"])
        for x in lines:
            if not x.strip():
                continue
            r = json.loads(x)
            if r["key"] in new and r["key"] in want:
                r, n = new[r["key"]], n + 1
            rows.append(json.dumps(r, separators=(",", ":")))
        with gzip.open(os.path.join(RES, name), "wt", encoding="utf-8") as fh:
            fh.write("\n".join(rows) + "\n")
        log[name] = n
    return log


def py(env, args, logf):
    cmd = [sys.executable, *args]
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=logf, stderr=subprocess.STDOUT)
    return r.returncode


def macros(txt):
    return dict(re.findall(r"\\newcommand\{\\(v[a-z][A-Za-z]+)\}\{(.*)\}", txt))


def used_macros(ref):
    src = git_bytes("paper/main.tex", ref).decode("utf-8") + git_bytes("paper/ack.tex", ref).decode("utf-8")
    return set(re.findall(r"\\(v[a-z][A-Za-z]+)", re.sub(r"(?<!\\)%.*", "", src)))


def regen(out, ref):
    cdir = os.path.join(out, "compare")
    os.makedirs(cdir, exist_ok=True)
    rep = {"swapped": swap_in(out, ref), "analyses": {}, "results": {}, "numbers": {}, "figures": {}}
    with open(os.path.join(cdir, "regen.log"), "w", encoding="utf-8") as logf:
        for env, args in ANALYSES:
            rep["analyses"][" ".join(args)] = py(env, args, logf)
        for v in NUMBERS:
            rep["numbers"][v] = {"exit": py({}, [f"paper/scripts/{v}_numbers.py"], logf)}
    for name in READ:
        a = open(os.path.join(RES, name), "rb").read().replace(b"\r\n", b"\n")
        b = git_bytes(f"results/{name}", ref).replace(b"\r\n", b"\n")
        rep["results"][name] = same_result(name, a, b)
    used = used_macros(ref)
    for v in NUMBERS:
        new = macros(open(os.path.join(ROOT, "paper", f"{v}_numbers.tex"), encoding="utf-8").read())
        com = macros(git_bytes(f"paper/{v}_numbers.tex", ref).decode("utf-8"))
        diff = {k: (com.get(k), new.get(k)) for k in sorted(set(com) | set(new)) if com.get(k) != new.get(k)}
        rep["numbers"][v].update(macros=len(com), used=len(used & set(com)), different=diff,
                                 different_used={k: d for k, d in diff.items() if k in used})
    # figure data: the plotted arrays from the rerun results against those from a pristine copy of the commit
    pristine = os.path.join(out, "pristine")
    if not os.path.isdir(pristine):
        os.makedirs(pristine)
        tar = subprocess.run(["git", "archive", ref], cwd=ROOT, check=True, capture_output=True).stdout
        import tarfile
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(pristine)
    for f in FIGURES:
        a = figdata(ROOT, f, os.path.join(cdir, f"figdata_rerun_{f}.json"))
        b = figdata(pristine, f, os.path.join(cdir, f"figdata_commit_{f}.json"))
        rep["figures"][f] = "identical" if a == b else first_diff(a, b) or "different"
    json.dump(rep, open(os.path.join(cdir, "regen.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"analyses_failed": [k for k, v in rep["analyses"].items() if v],
                      "results_different": [k for k, v in rep["results"].items() if v == "different"],
                      "results_run_time_only": [k for k, v in rep["results"].items()
                                                if v == "identical except run time"],
                      "macros_different_used": {v: r["different_used"] for v, r in rep["numbers"].items()
                                                if r.get("different_used")},
                      "figures": rep["figures"]}, indent=1))
    return rep


def figdata(root, script, path):
    subprocess.run([sys.executable, os.path.join(HERE, "figdata.py"), script, path], cwd=root, check=True)
    return json.load(open(path, encoding="utf-8"))


def summary(out):
    cdir = os.path.join(out, "compare")
    rows = []
    for g in MAN["groups"]:
        p = os.path.join(cdir, f"records_{g}.json")
        if not os.path.exists(p):
            rows.append((g, "not compared"))
            continue
        r = json.load(open(p, encoding="utf-8"))
        n = sum(x.get("needed", 1) for x in r.values())
        ok = sum(x["identical"] if x["kind"] == "records" else int(x["identical"]) for x in r.values())
        rows.append((g, f"{ok}/{n} identical"))
    for g, s in rows:
        print(f"{g:14s} {s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("records", "regen", "summary"))
    ap.add_argument("group", nargs="?")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--limit", type=int, default=0, help="as run.py --limit (smoke test)")
    a = ap.parse_args()
    if a.cmd == "records":
        res = records(a.group, a.out, a.ref, a.limit)
        if any(r["missing"] if r["kind"] == "records" else r["diff"] == "missing" for r in res.values()):
            sys.exit("records missing from the rerun (a failure of the run, not a difference)")
    elif a.cmd == "regen":
        regen(a.out, a.ref)
    else:
        summary(a.out)


if __name__ == "__main__":
    main()
