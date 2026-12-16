"""Local test of the plumbing of run.py and compare.py, without running a driver (works on Windows).

    uv run --frozen python artifact/test_compare.py

1. For every group, the committed records are written as a rerun would leave them: plain jsonl in OUT/raw for the
   files a driver writes there, the committed files in results/ for the in-place writers.  `compare.py records`
   must then find the cheapest record of every file (as with --limit 1) and every record of every file identical,
   and must report a perturbed record as different.
2. `compare.swap_in` must rebuild every committed record file from those raw records.
3. `run.drive` must restore the spec functions it restricts, so that a later task of the same driver sees them whole
   (sr_law predict after sr_law run).
4. `figdata.py` must dump the plotted data of a figure that uses LaTeX text without LaTeX on PATH, and write no file
   (the run host need not have LaTeX).
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare as C  # noqa: E402
import run as R  # noqa: E402


def committed(name):
    return C.parse(name, C.git_bytes(f"results/{name}", "HEAD"))


def fake_rerun(out):
    """OUT/raw as the drivers write it: one compact JSON object per line, not gzipped."""
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)
    for name, e in C.MAN["files"].items():
        rn = C.RAW_NAME.get(name)
        if e["kind"] != "records" or not rn:
            continue
        with open(os.path.join(raw, rn), "w", encoding="utf-8", newline="\n") as fh:
            for r in committed(name).values():
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def in_place_unchanged():
    """The in-place writers' files in results/ must be the committed ones for this test."""
    for name, e in C.MAN["files"].items():
        if e["kind"] == "whole" or not C.RAW_NAME.get(name):
            with open(os.path.join(C.RES, name), "rb") as fh:
                assert C.parse(name, fh.read()) == committed(name), f"results/{name} differs from HEAD"


def test_records(out):
    for limit in (1, 0):
        for g in C.MAN["groups"]:
            res = C.records(g, out, "HEAD", limit)
            for name, r in res.items():
                if r["kind"] == "whole":
                    assert r["identical"], (g, name, r)
                else:
                    assert r["identical"] == r["needed"] and not r["missing"] and not r["different"], (g, name, r)
    # a perturbed record must be reported, with its first difference
    name = "v19_stab.jsonl.gz"
    p = os.path.join(out, "raw", C.RAW_NAME[name])
    rows = [json.loads(x) for x in open(p, encoding="utf-8")]
    k = rows[0]["key"]
    rows[0]["perturbed"] = 1
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    r = C.records("v19_20", out, "HEAD")[name]
    assert r["different"] == 1 and k in r["first_differences"], r
    del rows[0]["perturbed"]
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)


def test_swap_in(out):
    res, C.RES = C.RES, os.path.join(out, "results")
    os.makedirs(C.RES)
    try:
        log = C.swap_in(out, "HEAD")
        for name, n in log.items():
            assert n == len(C.MAN["files"][name]["keys"]), (name, n)
            with open(os.path.join(C.RES, name), "rb") as fh:
                assert C.parse(name, fh.read()) == committed(name), name
    finally:
        C.RES = res


def test_drive_restores():
    name = "v19_stab.jsonl.gz"
    keys = C.MAN["files"][name]["keys"]
    mod = types.ModuleType("fake_driver")
    mod.key = lambda j: j["key"]
    mod.specs = lambda: [{"key": k} for k in keys] + [{"key": "not in the manifest"}]
    seen = []
    mod.main = lambda: seen.append(len(mod.specs()))
    sys.modules["fake_driver"] = mod
    orig = mod.specs
    R.drive("fake_driver", [], [("specs", name)])
    R.drive("fake_driver", [])
    assert mod.specs is orig and seen == [len(keys), len(keys) + 1], seen


FAKE_FIG = r'''import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = True
fig, ax = plt.subplots()
ax.plot([1.0, 2.0], [0.1, 0.3], marker="o")
ax.set_xlabel(r"$\omega$")
fig.savefig("fig_fake.pdf")
'''


def test_figdata(tmp):
    os.makedirs(os.path.join(tmp, "paper", "scripts"))
    with open(os.path.join(tmp, "paper", "scripts", "fake_figures.py"), "w", encoding="utf-8") as fh:
        fh.write(FAKE_FIG)
    out = os.path.join(tmp, "dump.json")
    env = {**os.environ, "PATH": os.path.dirname(sys.executable)}  # no latex
    subprocess.run([sys.executable, os.path.join(HERE, "figdata.py"), "fake_figures", out], cwd=tmp, env=env,
                   check=True, capture_output=True)
    d = json.load(open(out, encoding="utf-8"))["fig_fake.pdf"][0]
    assert d["xlabel"] == r"$\omega$" and d["lines"][0]["xy"] == [[1.0, 0.1, 2.0, 0.3], [2, 2]], d
    assert not os.path.exists(os.path.join(tmp, "fig_fake.pdf"))


def main():
    in_place_unchanged()
    with tempfile.TemporaryDirectory() as out:
        fake_rerun(out)
        test_records(out)
        test_swap_in(out)
    with tempfile.TemporaryDirectory() as tmp:
        test_figdata(tmp)
    test_drive_restores()
    print("test_compare: all passed")


if __name__ == "__main__":
    main()
