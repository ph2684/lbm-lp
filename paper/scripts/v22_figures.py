"""v22: Fig. 4 (paper/scripts/v21_figures.fig_square, unchanged) with the omega = 1.95 no-flow G1 cells pooled over
v21b, v22 and v22b (notes/v22pool-prereg.md).  The other figures do not read those cells and stay those of v21.

    uv run --no-project --with numpy --with scipy --with matplotlib python paper/scripts/v22_figures.py
        -> paper/fig_v22_square.pdf (and .png), paper/data/v22_figures.json

First the same function on v21b alone must reproduce the Fig. 4 values of paper/data/v21_figures.json; otherwise
nothing is written.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import v21_figures as FIG  # noqa: E402
import v22_pool as P  # noqa: E402

N = FIG.N


def main():
    save = FIG.V.save
    FIG.V.save = lambda fig, name: FIG.plt.close(fig)
    base = FIG.fig_square(N.Cells(N.read()))
    with open(os.path.join(ROOT, "paper", "data", "v21_figures.json"), encoding="utf-8") as fh:
        if not P.close(json.load(fh)["fig_v21_square"], base):
            sys.exit("baseline check failed: v21b alone does not reproduce fig_v21_square; nothing written")
    P.patch_arm()
    FIG.V.save = lambda fig, name: save(fig, "fig_v22_square" if name == "fig_v21_square" else name)
    rows = sorted(P.pooled_rows()[0], key=lambda r: r["key"])
    data = FIG.fig_square(N.Cells(rows))
    with open(os.path.join(ROOT, "paper", "data", "v22_figures.json"), "w", encoding="utf-8") as fh:
        json.dump({"fig_v22_square": data}, fh, indent=1)
    print("fig_v22_square")


if __name__ == "__main__":
    main()
