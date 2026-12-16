"""Build artifact/manifest.json: the runs the paper's numbers and figures depend on.

    uv run python artifact/make_manifest.py          # -> artifact/manifest.json (from the committed records)

Each entry names a committed record file, the rerun task that regenerates it (artifact/run.py), and the keys of the
records the paper reads (the Stage 0 inventory, artifact/README.md).  A selection rule below picks those keys from the
committed records; every other record of the file is taken as committed when the analyses are regenerated.
"""
from __future__ import annotations

import gzip
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def load(name):
    """Records of a committed result file: jsonl(.gz) or a JSON list."""
    p = os.path.join(RES, name)
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as fh:
        if ".jsonl" in name:
            return [json.loads(x) for x in fh if x.strip()]
        return json.load(fh)


def sp(r):
    return r.get("spec", r)


ALL = None  # every record of the file
# record file -> (group, task, selection rule); the groups are queued in this order (short ones first)
FILES = {
    "v19_stab.jsonl.gz": ("v19_20", "v19", ALL),
    "v20_runs.jsonl.gz": ("v19_20", "v20", ALL),
    "v11_runs.jsonl.gz": ("v11_12_13mom", "v11", lambda r: r.get("test") == "K1" and r["block"] in ("K1r", "K1c")),
    "v11_pred_K1.json": ("v11_12_13mom", "v11_pred", ALL),
    "v12_momentum.json": ("v11_12_13mom", "v12_mom", "whole"),
    "v13_momentum.json": ("v11_12_13mom", "v13_mom", "whole"),
    "v18_runs.jsonl.gz": ("v18", "v18", ALL),
    "v18_smoke.jsonl.gz": ("v18", "v18_smoke", ALL),
    "v16_runs.jsonl.gz": ("v16", "v16", ALL),
    "sr_law_runs.jsonl.gz": ("sr_law", "sr_law", lambda r: r["set"] == "WP2"),
    "sr_law_predict.json.gz": ("sr_law", "sr_law_pred", ALL),
    "v13s_pred.jsonl": ("v13s", "v13s_pred", ALL),
    "v13s_runs.jsonl.gz": ("v13s", "v13s", ALL),
    "v14M_runs.jsonl.gz": ("v14", "v14M", lambda r: sp(r)["blk"] == "T" and sp(r)["rounding"] == "rne"
                           and sp(r).get("arith") == "fp32"),
    "v14P_runs.jsonl.gz": ("v14", "v14P", lambda r: (sp(r)["coll"], sp(r)["rates"], sp(r)["rounding"], sp(r).get("arith"))
                           == ("std", "bgk", "sr", "fp32") and sp(r)["nx"] == sp(r)["ny"] and sp(r)["delta"] > 0.01),
    "v14U_trunc.jsonl.gz": ("v14", "v14U", ALL),
    "v14U_runs.jsonl.gz": ("v14", "v14U", lambda r: (sp(r).get("arith"), sp(r)["rounding"], sp(r)["coll"], sp(r)["rates"],
                                                     sp(r).get("qcorr")) == ("fp32", "sr", "std", "bgk", None)),
    "v14V_trunc.jsonl.gz": ("v14", "v14V", ALL),
    "v14V_kicks.jsonl.gz": ("v14", "v14V", ALL),
    "v14V_runs.jsonl.gz": ("v14", "v14V", lambda r: sp(r)["blk"] == "Vb" or (
        sp(r)["blk"] == "Va" and sp(r)["coll"] == "std" and sp(r)["prec"] == "bf16"
        and 0.08 in (sp(r).get("U0x"), sp(r).get("U0y")))),
    "v14R_traj.jsonl": ("v14", "v14R", lambda r: sp(r)["coll"] == "std" and sp(r)["nx"] > 1),
    "v13c_runs.jsonl.gz": ("v13c", "v13c", lambda r: r["blk"] == "A"),
    "v13d_cand.jsonl": ("v13d", "v13d_cand", ALL),
    "v13d_pred.jsonl": ("v13d", "v13d_pred", ALL),
    "v13d_runs.jsonl.gz": ("v13d", "v13d", "designs"),  # the keys of designs T1, T3, T4a-c (run.py, DESIGNS_13D)
    "v15_2_sums.json": ("v15_2", "v15_2_sums", "whole"),
    "v15_2_runs.jsonl.gz": ("v15_2", "v15_2", lambda r: sp(r)["blk"] in ("Q", "S", "Z") or (
        sp(r)["blk"] == "R" and sp(r)["prec"] == "bf16" and sp(r)["ny"] == 96)),
    "v17_runs.jsonl.gz": ("v17", "v17", ALL),
    "v15_1_mech.jsonl.gz": ("v15_1_mech", "v15_1_mech", ALL),
    "v15_1_multi.jsonl.gz": ("v15_1_mech", "v15_1_multi", ALL),
    "v15_1_stab.jsonl.gz": ("v15_1_mech", "v15_1_stab", ALL),
    "v15_1_mass.jsonl.gz": ("v15_1_mass", "v15_1_mass", ALL),
    "v15_1_runs.jsonl.gz": ("v15_1_runs", "v15_1_runs", ALL),
}
GROUPS = list(dict.fromkeys(g for g, _, _ in FILES.values()))
DESIGNS_13D = "T1,T3,T4a,T4b,T4c"


def designs_13d():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import v13_drift as d
    return {d.key(j) for j in d.specs(DESIGNS_13D)}


def main():
    out = {"commit_note": "keys of committed records; seconds = recorded run time of each record", "groups": GROUPS,
           "files": {}}
    for name, (group, task, rule) in FILES.items():
        e = {"group": group, "task": task}
        if rule == "whole":
            e.update(kind="whole", keys=[], hours=0.0)
        else:
            rs = load(name)
            if rule == "designs":
                want = designs_13d()
                rs = [r for r in rs if r["key"] in want]
                assert len(rs) == len(want), (name, len(rs), len(want))
            elif rule is not ALL:
                rs = [r for r in rs if rule(r)]
            rs.sort(key=lambda r: r["key"])
            keys = [r["key"] for r in rs]
            assert len(set(keys)) == len(keys), name
            e.update(kind="records", keys=keys, seconds=[round(r.get("seconds", 0.0), 1) for r in rs],
                     hours=round(sum(r.get("seconds", 0.0) for r in rs) / 3600, 3))
        out["files"][name] = e
    tot = {}
    for e in out["files"].values():
        tot.setdefault(e["group"], [0, 0.0])
        tot[e["group"]][0] += len(e["keys"])
        tot[e["group"]][1] += e["hours"]
    out["totals"] = {g: {"records": n, "hours": round(h, 2)} for g, (n, h) in tot.items()}
    with open(os.path.join(HERE, "manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    for g, t in out["totals"].items():
        print(f"{g:14s} {t['records']:5d} records {t['hours']:7.2f} h")
    print("total", sum(t["records"] for t in out["totals"].values()), "records",
          round(sum(t["hours"] for t in out["totals"].values()), 1), "h")


if __name__ == "__main__":
    main()
