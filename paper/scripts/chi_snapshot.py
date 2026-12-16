"""Data of the chi figure (fig_chi.pdf): RNE runs started from rest.

    git show <computation commit>:results/ceiling.json > ceiling.json
    git show <computation commit>:results/collapse.json > collapse.json
    uv run --no-project python paper/scripts/chi_snapshot.py ceiling.json collapse.json paper/data/chi_points.json

ceiling.json: forced runs of scripts/ceiling.py (Kolmogorov and channel, all sections);
collapse.json: decaying rows of scripts/collapse.py.
"""

import json
import sys

FLOW = {"kolmogorov": "kolmogorov", "poiseuille": "channel"}


def main(ceiling, collapse, out):
    pts = []
    for r in json.load(open(ceiling, encoding="utf-8")):
        if (r["rounding"] == "rne" and r["start"] == "rest" and r["prec"] != "fp64" and r["finite"]
                and r["nx"] == 1):
            pts.append({"flow": FLOW[r["kind"]], "prec": r["prec"], "n": r["n"], "omega": r["omega"], "U": r["U"],
                        "sec": r["sec"], "mode": r["mode"], "chi": r["chi"], "Re": r["Re"], "err": r["err"],
                        "drift": r["drift"]})
    for r in json.load(open(collapse, encoding="utf-8"))["points"]:
        if r["variant"] != "plain" or r["err"] is None or r["flow"] not in ("shear", "tgv"):
            continue
        pts.append({"flow": "decaying", "prec": r["prec"], "n": r["n"], "omega": r["omega"], "U": r["U"],
                    "mode": r["src"], "chi": r["chi"], "err": r["err"]})
    json.dump({"points": pts}, open(out, "w", encoding="utf-8"), indent=0)
    print(len(pts), "points")


if __name__ == "__main__":
    main(*sys.argv[1:4])
