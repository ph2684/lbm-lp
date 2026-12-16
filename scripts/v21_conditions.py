"""The list of run conditions of v21b, generated from the run specs of the records.

    uv run --no-project python scripts/v21_conditions.py   -> results/v21_conditions.md

Sources: results/v21b_runs.jsonl.gz (stages 1, 2), results/v21b_s3.jsonl.gz (stage 3) and, for the sum-only tests,
results/v15_2_sums.json with scripts/v15_2_runs.py (older records, not rerun in v21b).  Every row is one set of records
that differ only in format, lattice size, omega and replicas; nothing is typed in by hand except the purpose of each
group and the meaning of the spec keys.
"""
import collections
import gzip
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

PURPOSE = {  # group -> what the runs are for (the order of the list)
    "G15": "Single SR steps on 1 × N: the write-back of each collision against its store floor",
    "G15m": "Single SR steps on 1 × N at a small amplitude (TRT)",
    "G3": "1 × N: the two schemes, the walk arm without the correction, and the mass lag with a uniform flow",
    "G11": "The walk of the phase on 1 × N (fully 16-bit, uncorrected)",
    "G11k": "Single-step kicks along the trajectory of the walk runs on 1 × N (prediction of the walk)",
    "G5": "RtN: 1 × N and N × N, with and without the correction",
    "G1": "N × N: the grid of corrected pairs of the two schemes",
    "G1s": "N × N with the flow along x: more replicas",
    "G2": "N × N, fully 16-bit: without the correction and with the momentum correction alone",
    "G13": "The walk of the phase on N × N (fully 16-bit, uncorrected)",
    "G13k": "Single-step kicks along the trajectory on N × N (prediction of the walk; attribution)",
    "G14": "Attribution on N × N (uncorrected), and RtN with BGK and with an RtN store",
    "G4": "The mean loss on 1 × 24 with many replicas",
    "G7": ("Tests of the mean loss: amplitude, significand bits, synthetic noise, momentum budget, "
           "late seed-only energy"),
    "G8": "Totals summed in FP32 (node after node, pairwise) and flush to zero",
    "G9": "Taylor–Green vortex",
    "G10": "Seed-only stability controls",
    "G6": "Superseded (salt of the older block V); cited by nothing",
}
DRV = {"run": "time stepping", "line": "time stepping", "stress": "time stepping, Reynolds stress recorded",
       "tgv": "time stepping", "stab": "double precision from the rounded initial state (seed only)",
       "seed": "double precision from the rounded initial state (seed only)", "v14m": "time stepping",
       "v14c": "single steps", "w": "single steps"}


def load():
    rows = []
    for f in ("v21b_runs.jsonl.gz", "v21b_s3.jsonl.gz"):
        with gzip.open(os.path.join(RES, f), "rt", encoding="utf-8") as fh:
            rows += [json.loads(x)["spec"] for x in fh if x.strip()]
    return rows


def const(path, pat):
    with open(os.path.join(ROOT, "scripts", path), encoding="utf-8") as fh:
        m = re.search(pat, fh.read(), re.M)
    assert m, (path, pat)
    return m.groups()


W_STATES, W_DRAWS = (int(x) for x in const("v16_runs.py", r"^W_STATES, W_DRAWS = (\d+), (\d+)"))
W_LAMTS = const("v16_runs.py", r"^W_LAMTS = \(([^)]*)\)")[0]
V_DRAWS = int(const("v14_highomega.py", r"^RM = (\d+)")[0])
V_LAMTS = const("v14_highomega.py", r"^V_LAMTS = \(([^)]*)\)")[0]


def flow(s):
    if s.get("flow") == "tgv":
        return "none (Taylor–Green vortex)"
    if s.get("U0x"):
        return f"along x, U0x = {s['U0x']:g}"
    if s.get("U0y"):
        return f"across, U0y = {s['U0y']:g}"
    return "none"


def scheme(s):
    if s["drv"] in ("stab", "seed"):
        return "double precision"
    return "mixed (FP32 arithmetic, 16-bit store)" if s.get("arith") == "fp32" else "fully 16-bit"


def collision(s):
    if s.get("coll") == "proj":
        return "delta form"
    return {"bgk": "BGK", "l4w": "TRT"}[s.get("rates", "bgk")]


def rounding(s):
    if s["drv"] in ("stab", "seed"):
        return "initial state only (SR)"
    out = ["SR" if s.get("rounding") == "sr" else "RtN"]
    if s.get("pb"):
        out.append(f"{s['pb']} significand bits")
    if s.get("noise"):
        out.append(f"synthetic noise ({s['noise']}, amplitude {s['namp']:g})")
    if s.get("start") == "rtn":
        out.append("start rounded by RtN")
    if s.get("ysh"):
        out.append("shifted starts")
    return "; ".join(out)


def correction(s):
    if s["drv"] in ("stab", "seed"):
        return "–"
    if not s.get("qcorr"):
        out = "none"
    else:
        by = {"sr": "SR", "rne": "RtN", "quant": "in quanta of the spacing"}[s.get("qround", "sr")]
        out = ("mass and momentum" if s.get("qmass") else "momentum only") + (
            f", added {by}" if by.startswith("in") else f", added by {by}")
    if s.get("qacc"):
        out += {"seq": "; totals in FP32 node after node", "pair": "; totals in FP32 pairwise"}[s["qacc"]]
    if s.get("qftz"):
        out += "; flush to zero"
    return out


def duration(s):
    if s["drv"] == "w":
        return f"single steps at λt = {W_LAMTS}"
    if s["drv"] == "v14c":
        return f"single steps at λt = {V_LAMTS}"
    d = f"{s['ndt']:g} decay time" + ("s" if s["ndt"] != 1 else "")
    return d + (f", {s['marks']} records per decay time" if s.get("marks") else "")


def replicas(s):
    if s["drv"] == "w":
        return W_STATES, f"{W_STATES} states × {W_DRAWS} draws"
    if s["drv"] == "v14c":
        return s["reps"], f"{s['reps']} states × {V_DRAWS} draws"
    return s["reps"], None


def lattice(s, n):
    return f"1 × {n}" if s["nx"] == 1 else f"{n} × {n}"


def main():
    rows = load()
    groups = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(int)))
    count = collections.Counter()
    for s in rows:
        key = (DRV[s["drv"]], scheme(s), collision(s), rounding(s), correction(s), flow(s), f"{s['U']:g}",
               duration(s), "1 × N" if s["nx"] == 1 else "N × N", replicas(s)[1])
        groups[s["blk"]][key][(round(s["om"], 3), s["ny"], s["prec"])] += replicas(s)[0]
        count[(s["blk"], key)] += 1
    assert set(groups) <= set(PURPOSE), set(groups) - set(PURPOSE)
    o = ["# Run conditions of v21b",
         "",
         "Generated by `scripts/v21_conditions.py` from the run specs of `results/v21b_runs.jsonl.gz` and "
         "`results/v21b_s3.jsonl.gz`; do not edit. "
         f"{len(rows)} records. Each row is one set of records that differ only in format, lattice size, ω and "
         "replicas; the cells give, for each ω, the lattices with the replicas of each run in parentheses "
         "(summed over chunks of one condition), and the formats where not both.",
         "",
         "Defaults of every row unless the row says otherwise: the shear wave u_x = U sin(2π y / N) on N_x × N "
         "nodes, the 16-bit scheme stores populations as deviations from the rest state, replicas start from "
         "independent SR roundings of the exact initial populations, and the two schemes of a pair start from the "
         "same rounding. \"Mixed\" is the mixed-precision scheme: FP32 arithmetic and the 16-bit store. "
         "RtN runs with \"shifted starts\" start replica r from the wave shifted by r / R of a spacing along y. "
         "For the double-precision (seed-only) runs, the format is that of the rounded initial state.",
         ""]
    for g in PURPOSE:
        if g not in groups:
            continue
        o += [f"## {PURPOSE[g]} ({g})", "",
              "| what | scheme | collision | rounding | correction | uniform flow | U | duration | replicas | cells "
              "(ω: lattice (replicas)) | records |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for key in sorted(groups[g], key=str):
            what, sch, col, rnd, cor, fl, U, dur, geo, rep = key
            cells = groups[g][key]
            by_om = collections.defaultdict(list)
            for (om, n, prec), r in sorted(cells.items()):
                by_om[om].append((n, prec, r))
            parts = []
            for om in sorted(by_om):
                lat = collections.defaultdict(set)
                for n, prec, r in by_om[om]:
                    lat[(n, r)].add(prec)
                s0 = {"nx": 1 if geo == "1 × N" else 2}
                items = []
                for (n, r), precs in sorted(lat.items()):
                    f = "" if precs == {"bf16", "fp16"} else " " + "/".join(sorted(p.upper() for p in precs))
                    items.append(f"{lattice(s0, n)} ({r}){f}" if rep is None else f"{lattice(s0, n)}{f}")
                parts.append(f"{om:g}: " + ", ".join(items))
            o.append(f"| {what} | {sch} | {col} | {rnd} | {cor} | {fl} | {U} | {dur} | {rep or 'see cells'} | "
                     + "; ".join(parts) + f" | {count[(g, key)]} |")
        o.append("")
    assert sum(count.values()) == len(rows)
    # the sum-only tests: older records (not rerun in v21b)
    with open(os.path.join(RES, "v15_2_sums.json"), encoding="utf-8") as fh:
        z = json.load(fh)
    lo, hi = (int(x) for x in const("v15_2_runs.py", r"reps = (\d+) if n <= 192 else (\d+)"))
    ns = sorted({r["N"] for r in z})
    o += ["## Sums only, without time stepping (older records, not rerun in v21b)", "",
          "From `results/v15_2_sums.json`, written by `scripts/v15_2_runs.py sums`: the errors of the total mass and "
          "momentum summed in FP32 (node after node; pairwise) against double-precision sums, on SR-rounded states of "
          "the shear wave with the flow across (U0y = 0.08, U = 0.08, 2 − ω = 0.0501), the increment-form collision "
          "of the older drivers.", "",
          "| formats | lattices | sums | replicas |", "|---|---|---|---|",
          f"| {', '.join(sorted({r['prec'].upper() for r in z}))} | "
          f"{', '.join(f'{n} × {n}' for n in ns)} | {', '.join(sorted({r['acc'] for r in z}))} | "
          f"{lo} (N ≤ 192), {hi} (N > 192) states |", ""]
    with open(os.path.join(RES, "v21_conditions.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(o))
    print(f"results/v21_conditions.md: {len(rows)} records, {len(PURPOSE)} groups")


if __name__ == "__main__":
    main()
