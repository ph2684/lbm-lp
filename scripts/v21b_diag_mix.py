"""Diagnostic (not a run of the design): total mass and momentum defects after 1 and 40 steps, for proj and irb,
fully 16-bit and mixed precision, on the spec of v21b_runs.check_mix; plus the spread over 8 seeds."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))  # scripts/ (was a copy of it on the run host)
import numpy as np
import v21b_runs as v
import v13_counter as c13
import v14_highomega as h
runs = v.runs
eps = c13.EPS["bf16"]
for coll in ("proj", "irb"):
    for ar in ("fp32", None):
        out = []
        for s in range(8):
            j = c13.P("T", "shear", "bf16", 6, 6, v.OB, 0.08, 2, coll, "bgk", "sr", ne=0.0, salt=f"t21b{s or ''}",
                      delta=2.0 - v.OB, ndt=1.0, U0y=0.08, **v.COR)
            if ar:
                j["arith"] = ar
            a = runs.Lat16(j)
            t0 = h.tot(a.f)
            a.step(40)
            out.append(max(float(np.abs(x - y).max()) / eps for x, y in zip(h.tot(a.f), t0)))
        print(coll, ar or "16", "max defect after 40 steps (eps), 8 seeds:", [round(x, 2) for x in out], flush=True)
