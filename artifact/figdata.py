"""Run a figure script of paper/scripts and dump the data it plots, figure by figure, as JSON.

    python artifact/figdata.py v18_figures OUT.json      # run from the tree whose results/ the figures should read

Every call of Figure.savefig records, for each axes, the x-y data of its lines, the offsets and segments of its
collections (markers, error bars), its bars and its text, with every float as stored (repr of a binary64).  Two trees
plot the same figures when their dumps are equal.  Nothing is rendered or written: the figures use LaTeX text, which a
compute host need not have, and the dump reads the artists, not the drawing.
"""
from __future__ import annotations

import json
import math
import os
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import numpy as np  # noqa: E402

DUMP = {}


def num(a):
    a = np.asarray(a, dtype=float)
    return [None if not math.isfinite(x) else float(x) for x in a.ravel()], list(a.shape)


def axes_data(ax):
    d = {"title": ax.get_title(loc="left") + "|" + ax.get_title(), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
         "xscale": ax.get_xscale(), "yscale": ax.get_yscale(), "xlim": num(ax.get_xlim())[0],
         "ylim": num(ax.get_ylim())[0], "lines": [], "collections": [], "patches": [], "texts": []}
    for ln in ax.get_lines():
        d["lines"].append({"xy": num(ln.get_xydata()), "ls": str(ln.get_linestyle()), "marker": str(ln.get_marker())})
    for c in ax.collections:
        e = {"offsets": num(c.get_offsets())}
        if hasattr(c, "get_segments"):
            e["segments"] = [num(s) for s in c.get_segments()]
        d["collections"].append(e)
    for p in ax.patches:
        if hasattr(p, "get_xy") and hasattr(p, "get_width"):
            d["patches"].append(num([*p.get_xy(), p.get_width(), p.get_height()])[0])
    for t in ax.texts:
        d["texts"].append(t.get_text())
    return d


def savefig(self, fname, *a, **k):
    name = os.path.basename(str(fname))
    DUMP[name] = [axes_data(ax) for ax in self.axes]


matplotlib.figure.Figure.savefig = savefig


def main():
    script, out = sys.argv[1], sys.argv[2]
    path = os.path.join("paper", "scripts", script + ".py")
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    sys.argv = [path]
    runpy.run_path(path, run_name="__main__")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(DUMP, fh, indent=0, sort_keys=True)
    print(f"{script}: {len(DUMP)} figures -> {out}")


if __name__ == "__main__":
    main()
