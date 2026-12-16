"""Rerun the records of artifact/manifest.json with the original drivers and seeds.

    uv run --with matplotlib==3.11.2 python artifact/run.py GROUP [--jobs 6] [--out artifact/out]

For each task of the group this imports the original driver from scripts/, restricts the driver's own spec
function to the manifest keys, and calls the driver's own main() with the command line it was run with.  The pool,
the warm-up, the seeds (derived from each spec) and the record format are therefore the driver's.  Drivers that
append to a file and skip keys already in it resume after an interruption.  Raw records go to OUT/raw; drivers that
write into results/ write there (the committed versions stay in git and are the reference of artifact/compare.py).
Linux only (the drivers fork their workers).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
SCR = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCR)
os.environ.setdefault("OMP_NUM_THREADS", "1")
MAN = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))


LIMIT = [0]  # > 0: only the LIMIT cheapest manifest records of each file (a smoke test of the plumbing)


def need(name):
    e = MAN["files"][name]
    if LIMIT[0] and e.get("seconds"):
        return {k for _, k in sorted(zip(e["seconds"], e["keys"]))[:LIMIT[0]]}
    return set(e["keys"])


def keyfn(mod):
    """The key function the driver uses to skip done records."""
    for nm in ("jkey", "key"):
        if hasattr(mod, nm) and callable(getattr(mod, nm)):
            return getattr(mod, nm)
    import v13_counter as c13
    return c13.jkey


def restrict(mod, fname, keys, kf):
    """Replace mod.fname by the same function filtered to keys (lists of specs, or tuples of such lists)."""
    orig = getattr(mod, fname)

    def filt(xs):
        return [j for j in xs if kf(j) in keys]

    def f(*a, **k):
        r = orig(*a, **k)
        if isinstance(r, tuple) or (r and isinstance(r[0], list)):
            out = type(r)(filt(x) for x in r) if isinstance(r, tuple) else [filt(x) for x in r]
            n = sum(len(x) for x in out)
        else:
            out = filt(r)
            n = len(out)
        print(f"[artifact] {mod.__name__}.{fname}: {n} of the manifest's {len(keys)} keys", flush=True)
        return out

    setattr(mod, fname, f)
    return orig


def drive(modname, argv, patches=(), keymod=None):
    """Import the driver, restrict its spec functions, run its main() with argv, then restore the functions.

    Restoring matters when a later task calls the same function unrestricted (sr_law predict after sr_law run)."""
    mod = __import__(modname)
    kf = keyfn(__import__(keymod) if keymod else mod)
    saved = [(fname, restrict(mod, fname, need(recfile), kf)) for fname, recfile in patches]
    old = sys.argv
    sys.argv = [os.path.join(SCR, modname + ".py")] + argv
    try:
        t0 = time.time()
        mod.main()
        print(f"[artifact] {modname} {' '.join(argv)}: {time.time() - t0:.0f} s", flush=True)
    finally:
        sys.argv = old
        for fname, orig in saved:
            setattr(mod, fname, orig)


def sub(modname, *args):
    """A step the original ran as a separate process (kernel compile or warm-up)."""
    cmd = [sys.executable, os.path.join(SCR, modname + ".py"), *args]
    print("[artifact]", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def strip_results(name, keys=None):
    """Drop records (all, or the given keys) from a results/ file the driver appends to and skips by key."""
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return
    if keys is None:
        os.remove(p)
        return
    with open(p, encoding="utf-8") as fh:
        rows = [x for x in fh if x.strip()]
    kept = [x for x in rows if json.loads(x)["key"] not in keys]
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(kept)
    print(f"[artifact] {name}: {len(rows) - len(kept)} records removed for the rerun, {len(kept)} kept", flush=True)


def tasks(raw, j):
    """task -> callable.  The command lines are those of the drivers' docstrings and of the original run logs."""
    R = ["--raw", raw]
    J = ["--jobs", str(j)]
    j3 = ["--jobs", str(min(j, 3))]  # v17 block N peaks at about 1.65 GiB per job
    return {
        "v19": lambda: (sub("v19_stab", "warm"), drive("v19_stab", ["run", *R, *J], [("specs", "v19_stab.jsonl.gz")])),
        "v20": lambda: (sub("v20_runs", "warm"), drive("v20_runs", ["run", *R, *J], [("specs", "v20_runs.jsonl.gz")])),
        "v11": lambda: drive("v11_controls", ["run", "--test", "K1,K1rtn", *R, *J], [("specs", "v11_runs.jsonl.gz")]),
        "v11_pred": lambda: drive("v11_controls", ["predict", "--test", "K1", *J]),
        "v12_mom": lambda: drive("v12_checks", ["momentum"]),
        "v13_mom": lambda: drive("v13_mrt", ["momentum"]),
        "v18": lambda: (sub("v18_tgv", "warm"), drive("v18_tgv", ["run", *R, *J], [("specs", "v18_runs.jsonl.gz")])),
        "v18_smoke": lambda: drive("v18_tgv", ["smoke", *R, *J], [("smoke_specs", "v18_smoke.jsonl.gz")]),
        "v16": lambda: drive("v16_runs", ["run", "--block", "W,R,M,L", *R, *J], [("specs", "v16_runs.jsonl.gz")]),
        "sr_law": lambda: drive("sr_law", ["run", "--set", "WP2", *R, *J], [("specs", "sr_law_runs.jsonl.gz")]),
        "sr_law_pred": lambda: drive("sr_law", ["predict", *J]),
        "v13s_pred": lambda: drive("v13_square", ["predict", *J]),
        "v13s": lambda: drive("v13_square", ["run", *R, *J], [("specs", "v13s_runs.jsonl.gz")], keymod="v13_counter"),
        "v14M": lambda: drive("v14_highomega", ["mrun", "--block", "T", *R, *J], [("m_specs", "v14M_runs.jsonl.gz")],
                              keymod="v13_counter"),
        "v14P": lambda: drive("v14_highomega", ["prun", *R, *J], [("p_specs", "v14P_runs.jsonl.gz")],
                              keymod="v13_counter"),
        "v14U": lambda: drive("v14_highomega", ["urun", *R, *J], [("u_trunc_specs", "v14U_trunc.jsonl.gz"),
                                                                  ("u_specs", "v14U_runs.jsonl.gz")], keymod="v13_counter"),
        "v14V": lambda: drive("v14_highomega", ["vrun", *R, *J], [("vd_trunc_specs", "v14V_trunc.jsonl.gz"),
                                                                  ("vc_specs", "v14V_kicks.jsonl.gz"),
                                                                  ("v_specs", "v14V_runs.jsonl.gz")], keymod="v13_counter"),
        "v14R": lambda: (strip_results("v14R_traj.jsonl", need("v14R_traj.jsonl")),
                         drive("v14_highomega", ["traj", *J], [("traj_specs", "v14R_traj.jsonl")], keymod="v13_counter")),
        "v13c": lambda: drive("v13_counter", ["run", "--block", "A", *R, *J], [("specs", "v13c_runs.jsonl.gz")]),
        "v13d_cand": lambda: (strip_results("v13d_cand.jsonl"), drive("v13_drift", ["cand", *J])),
        "v13d_pred": lambda: pred13d(j),
        "v13d": lambda: drive("v13_drift", ["run", "--design", "T1,T3,T4a,T4b,T4c", *R, *J],
                              [("specs", "v13d_runs.jsonl.gz")]),
        "v15_2_sums": lambda: drive("v15_2_runs", ["sums"]),
        "v15_2": lambda: (sub("v15_2_kern", "compile"),
                          drive("v15_2_runs", ["run", "--block", "R,S,Q,Z", *R, *J], [("specs", "v15_2_runs.jsonl.gz")])),
        "v17": lambda: (drive("v17_runs", ["run", "--block", "G,U,L", *R, *J], [("specs", "v17_runs.jsonl.gz")]),
                        drive("v17_runs", ["run", "--block", "N", *R, *j3], [("specs", "v17_runs.jsonl.gz")])),
        "v15_1_mech": lambda: drive("v15_1_mech", ["run", *R, *J], [("specs", "v15_1_mech.jsonl.gz")]),
        "v15_1_multi": lambda: drive("v15_1_runs", ["multi", *R, *J], [("multi_specs", "v15_1_multi.jsonl.gz")]),
        "v15_1_stab": lambda: drive("v15_1_runs", ["stab", *R, *J], [("stab_specs", "v15_1_stab.jsonl.gz")]),
        "v15_1_mass": lambda: drive("v15_1_mass", ["run", "--part", "main,mech", *R, *J], [("specs", "v15_1_mass.jsonl.gz")]),
        "v15_1_runs": lambda: drive("v15_1_runs", ["run", *R, *J], [("specs", "v15_1_runs.jsonl.gz")]),
    }


def pred13d(j):
    """v13d_pred.jsonl: the predictions of every committed point, by the driver's predict() on the recorded specs."""
    import v13_drift as d
    with open(os.path.join(RES, "v13d_pred.jsonl"), encoding="utf-8") as fh:
        specs = [json.loads(x)["spec"] for x in fh if x.strip()]
    assert {d.key(s) for s in specs} == set(MAN["files"]["v13d_pred.jsonl"]["keys"])
    strip_results("v13d_pred.jsonl")
    d.predict(specs, j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=MAN["groups"] + ["list"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--task", default="", help="run only these tasks of the group (comma separated)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: the N cheapest manifest records of each file")
    a = ap.parse_args()
    LIMIT[0] = a.limit
    if a.group == "list":
        for g in MAN["groups"]:
            t = MAN["totals"][g]
            print(g, t["records"], "records", t["hours"], "h:",
                  " ".join(dict.fromkeys(e["task"] for e in MAN["files"].values() if e["group"] == g)))
        return
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    T = tasks(raw, a.jobs)
    order = list(dict.fromkeys(e["task"] for e in MAN["files"].values() if e["group"] == a.group))
    if a.task:
        order = [t for t in order if t in a.task.split(",")]
    for t in order:
        print(f"[artifact] {time.strftime('%F %T %Z')} task {t} start", flush=True)
        T[t]()
        print(f"[artifact] {time.strftime('%F %T %Z')} task {t} done", flush=True)


if __name__ == "__main__":
    main()
