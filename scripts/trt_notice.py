"""Notice on every table and note that holds rows of the two-relaxation-time collision in the old form of its odd
constant (rates "l4": odd constant stored as fl(omega)).

    uv run --no-project python scripts/trt_notice.py          # write the notice (idempotent)
    uv run --no-project python scripts/trt_notice.py --check  # exit 1 if a file lacks the current notice

The analysis scripts that write these tables do not carry the notice: run this script after regenerating any of them.
An earlier notice (a line starting with "> **TRT rows") is replaced in place; a file without one receives the
notice after its first line.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FILES = [
    "results/v12_lambda4.md", "results/v13_M1.md", "results/v13_M2.md", "results/v13_M3.md",
    "results/v13_M3_ghost.md", "results/v13_M4.md", "results/v13_M5.md", "results/v13c_B.md", "results/v13c_D.md",
    "results/v13c_G.md", "results/v13d_L5.md", "results/v13d_T1.md", "results/v13s.md", "results/v14hw_prelim.md",
    "results/v14M.md", "results/v14P.md", "results/v14U.md", "results/v14_diag_tables.md",
    "notes/registrations.md", "notes/v13-mrt.md", "notes/v13-square.md", "notes/v14-highomega.md",
    "paper/v14-claims.md", "paper/v14-outline.md",
]
MARK = "> **TRT rows"
NOTICE = (
    "> **TRT rows: old form of the odd constant (2026-11-17).** The rows of the two-relaxation-time collision here "
    "(`std/l4`, and the `l4` rates of the other collisions) were run with the odd constant stored as fl(omega): the "
    "effective Lambda is 0.21–0.27 in BF16 and 0.248–0.256 in FP16, not 1/4, and there is no odd relaxation at "
    "2 − omega ≤ 0.002 in BF16 (≤ 0.0002 in FP16); see `results/v14W_consts.md`. They are kept as the record of that "
    "form. The manuscript uses the well-conditioned form (odd rate stored as fl(2 − omega)), measured in block W with "
    "the old form rerun beside it: `results/v14W.md` (nine registered criteria, all passed; "
    "`notes/v14-highomega.md`, section W; current claims `paper/v15-claims.md`). Every other row is unaffected."
)


def main():
    check = "--check" in sys.argv[1:]
    bad = []
    for name in FILES:
        path = os.path.join(ROOT, name)
        lines = open(path, encoding="utf-8").read().split("\n")
        old = [i for i, ln in enumerate(lines) if ln.startswith(MARK)]
        if len(old) == 1 and lines[old[0]] == NOTICE:
            continue
        bad.append(name)
        if check:
            continue
        assert len(old) <= 1, name
        if old:
            lines[old[0]] = NOTICE
        else:
            lines[1:1] = ["", NOTICE] if lines[1] == "" else ["", NOTICE, ""]
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines))
    print(("missing or stale: " if check else "written: ") + (", ".join(bad) or "none"))
    return 1 if check and bad else 0


if __name__ == "__main__":
    sys.exit(main())
