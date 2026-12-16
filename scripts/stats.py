"""z-scores against the coefficient prediction and a chi^2 per table.

    uv run python scripts/stats.py [--res results]

Reads whichever of ``sweep``, ``followup``, ``storage``, ``dense``,
``poiseuille``, ``replicas`` and ``ceiling`` JSON files exist in ``--res`` and
writes ``stats.md`` there.

For each measured bias ``b`` with standard error ``s`` over ``k`` replicas
and coefficient prediction ``p``: ``z = (b - p) / s`` and the 95 % interval
``b +- t_{k-1} s`` (Student t).  The chi^2 of a table sums ``z^2`` over its
SR rows only: SR replicas are independent, whereas RNE replicas are
deterministic sub-cell phase shifts of one flow (not iid; their spread is a
sensitivity to the phase, and their z is shown for reference only).
"""

from __future__ import annotations

import argparse
import json
import math
import os

from lbmlp.d2q9 import Config
from lbmlp.poiseuille import predicted_bias
from lbmlp.predict import nu_of_omega

# two-sided 95 % Student t quantiles
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000, 120: 1.980}


def t95(dof: int) -> float:
    if dof <= 0:
        return float("nan")
    return _T95[max(k for k in _T95 if k <= dof)] if dof < 1000 else 1.960


def chi2_sf(x: float, k: int) -> float:
    """P(chi^2_k > x): regularised upper incomplete gamma Q(k/2, x/2)."""
    a, y = k / 2.0, x / 2.0
    if y <= 0:
        return 1.0
    if y < a + 1:  # series for P
        term = s = 1.0 / a
        n = a
        while abs(term) > 1e-15 * abs(s):
            n += 1
            term *= y / n
            s += term
        return 1.0 - s * math.exp(-y + a * math.log(y) - math.lgamma(a))
    # continued fraction for Q (Lentz)
    b, c, d = y + 1 - a, 1e300, 1.0 / (y + 1 - a)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h * math.exp(-y + a * math.log(y) - math.lgamma(a))


def load(res, name):
    p = os.path.join(res, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def items(res):
    """(table, row label, bias, s.e., replicas, prediction, sr, iid)"""
    out = []
    sw = load(res, "sweep")
    for name, data in (("sweep", sw), ("storage", load(res, "storage"))):
        if not data:
            continue
        for r in data:
            c = r["cfg"]
            if c["precision"] == "fp64":
                continue
            ref = next(x["lam"] for x in data if (x["case"], x["n"], x["omega"]) == (r["case"], r["n"], r["omega"])
                       and x["cfg"]["precision"] == "fp64")
            sr = (c.get("store_rounding") or c["rounding"]) == "sr"
            out.append((f"{name}: {r['case']} N={r['n']} omega={r['omega']}", r["label"], r["lam"] / ref - 1,
                        r["lam_err"] / ref, r["replicas"], r["pred"], sr, sr))
    fu = load(res, "followup")
    for r in fu or []:
        if r["bias_err"] is None:
            continue
        sr = " sr" in r["label"]
        out.append((f"followup {r['section']}", f"{r['case']} N={r['n']} omega={r['omega']} U={r['u0']} "
                    f"{'lin ' if r['linear_eq'] else ''}{r['label']}", r["bias"], r["bias_err"], len(r["lams"]),
                    r["pred"], sr, sr))
    for r in load(res, "dense") or []:
        c = r["cfg"]
        sr = (c.get("store_rounding") or c["rounding"]) == "sr"
        out.append((f"dense {r['layer']}", f"N={r['n']} omega={r['omega']} U={r['u0']} {r['label']}", r["bias"],
                    r["bias_err"], r["replicas"], r["pred"], sr, sr))
    for r in load(res, "poiseuille") or []:
        if "uc" not in r or r["section"] == "C":
            continue
        sr = r["cfg"]["rounding"] == "sr"
        out.append((f"poiseuille {r['section']} (uc)", f"H={r['H']} omega={r['omega']} U={r['U']} {r['label']}",
                    r["uc"], r["uc_err"], r["replicas"], r["pred"]["uc"], sr, sr))
    for r in load(res, "replicas") or []:
        tb = r["table"] if r["table"].startswith("dense") else f"{r['table']}: {r['case']} N={r['n']} omega={r['omega']}"
        out.append((f"replicas {tb}", f"{r['case']} N={r['n']} omega={r['omega']} U={r['u0']} {r['label']}", r["bias"], r["bias_err"], r["finite"], r["pred"], False, True))
    for r in load(res, "ceiling") or []:
        if r["sec"] != "M" or r["kind"] != "poiseuille" or r["mode"] != "dith" or r["err_se"] is None:
            continue
        cfg = Config(r["prec"], True, "sigma", "int36", 0, r["rounding"])
        pred = predicted_bias(cfg, r["n"], nu_of_omega(r["omega"]), r["U"])["q"]
        out.append((f"ceiling M (q) {r['rounding'].upper()} {r['start']}", f"H={r['n']} omega={r['omega']} {r['prec']}",
                    r["err"], r["err_se"], r["reps"], pred, r["rounding"] == "sr", True))
    return out


def fmt(x):
    return "nan" if x != x else f"{x:+.2e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    args = ap.parse_args()
    its = items(args.res)
    tables = []
    for it in its:
        if it[0] not in tables:
            tables.append(it[0])
    L = ["# z-scores against the coefficient prediction\n",
         "z = (measured - predicted) / s.e.; 95 % interval with Student t (k - 1 dof).  chi^2 over rows with "
         "independent replicas only, SR and RNE separately (RNE: dithered replicas of `replicas` and `ceiling`; "
         "the original RNE replicas are deterministic phase shifts, not iid).  For a sigma row the 95 % upper "
         "bound of |bias| is max(|lo|, |hi|).\n",
         "## Summary\n", "| table | SR rows | chi^2 | p | max abs z | iid RNE rows | chi^2 | p | max abs z |",
         "|---|---|---|---|---|---|---|---|---|"]
    body = []
    for tb in tables:
        rows = [it for it in its if it[0] == tb]
        cells = []
        for want_sr in (True, False):
            zs = [(b - p) / s for _, _, b, s, k, p, sr, iid in rows
                  if iid and sr == want_sr and k > 1 and s == s and s > 0 and p == p and b == b]
            chi = sum(z * z for z in zs)
            cells.append(f"{len(zs)} | {chi:.1f} | {chi2_sf(chi, len(zs)) if zs else float('nan'):.2g} "
                         f"| {max((abs(z) for z in zs), default=float('nan')):.1f}")
        L.append(f"| {tb} | {cells[0]} | {cells[1]} |")
        body += [f"\n## {tb}\n", "| run | rounding | k | measured | s.e. | 95 % interval | predicted | z |",
                 "|---|---|---|---|---|---|---|---|"]
        for _, lab, b, s, k, p, sr, iid in rows:
            ok = k > 1 and s == s and s > 0
            z = (b - p) / s if ok and p == p else float("nan")
            iv = f"[{fmt(b - t95(k - 1) * s)}, {fmt(b + t95(k - 1) * s)}]" if ok else "-"
            body.append(f"| {lab} | {'SR' if sr else ('RNE iid' if iid else 'RNE')} | {k} | {fmt(b)} | {s:.1e} | {iv} | {fmt(p)} "
                        f"| {z:+.1f} |")
    with open(os.path.join(args.res, "stats.md"), "w") as f:
        f.write("\n".join(L + body) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
