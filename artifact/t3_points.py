"""Rebuild results/v13d_T3_points.json, the design input of v13 drift test T3, which no repository script writes.

    uv run python artifact/t3_points.py [--write]     # compare with the committed file; --write replaces it

notes/v13-drift-prereg.md (T3) names 21 points x {std, proj} on the candidate grid of scripts/v13_drift.py; the
selection is the whole grid, cand_points(), in its order.  The check is on the parsed JSON (the same list of dicts).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def main():
    import v13_drift as d
    pts = d.cand_points()
    path = os.path.join(ROOT, "results", "v13d_T3_points.json")
    com = json.load(open(path, encoding="utf-8"))
    same = pts == com
    print(f"v13d_T3_points.json: {len(pts)} points from cand_points(), committed {len(com)}: "
          f"{'identical' if same else 'DIFFERENT'}")
    if "--write" in sys.argv:
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(pts, fh, indent=0)
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
